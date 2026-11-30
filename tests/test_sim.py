import inspect

import numpy as np

from src import config
from src.planning.corridor import BLOCKED, CAUTION, CLEAR, CorridorResult
from src.preprocess.filters import preprocess_mask
from src.sim import drive as drive_mod
from src.sim import perceive
from src.sim.drive import (
    CREEP, DRIVE, LANE_RIGHT_M, STOP, CarState, DriveParams, choose_arc, command_curvature, contacts, road_target, step,
)
from src.sim.lidar import LidarModel, hit_box, pose_matrix, ray_dirs, scan
from src.sim.perceive import PerceiveParams, arc_grid, drive_lengths, edge_clearance
from src.sim.world import (
    FOOTWAY_M, KERB_H_M, ROAD_HALF_M, Box, World, build_route, demo_world, on_route, side_strips,
)
from src.temporal.fusion import TemporalFoveatedMap
from scripts.eval_temporal import PARAMS

# SIMULATION DEMO (NON-BENCHMARK) tests: geometry + frame convention + determinism of the sim pieces only.

M = LidarModel()


# flat road sits at velo z = -mount height (-1.73 m), same convention as KITTI
def test_flat_ground_at_minus_mount_height() -> None:
    pts = scan(pose_matrix(0.0, 0.0, 0.3, M), [], M, np.random.default_rng(0))
    assert np.all(pts[:, 2] < 0)
    assert abs(np.median(pts[:, 2]) + M.mount_h_m) < 0.01


# box straight ahead: first hit at its near face, ground behind it hidden
def test_box_occludes_and_range_is_exact() -> None:
    box = Box(12.0, 0.0, 0.0, 2.0, 2.0, 0.0, 3.0, "car")
    o = np.array([0.0, 0.0, M.mount_h_m])
    assert np.isclose(hit_box(o, np.array([[1.0, 0.0, 0.0]]), box)[0], 11.0)
    pts = scan(pose_matrix(0.0, 0.0, 0.0, M), [box], M, np.random.default_rng(0))
    ahead = pts[(np.abs(pts[:, 1]) < 0.5) & (pts[:, 0] > 0)]
    assert ahead[:, 0].max() < 11.1  # nothing seen past the near face in that column
    assert np.any(ahead[:, 2] > -1.0)  # box face points above ground


# azimuth culling gives same hits as testing every ray against every box
def test_culling_matches_brute_force() -> None:
    w = demo_world(0)
    p, h = w.at_station(40.0)
    T = pose_matrix(p[0], p[1], h, M)
    d = ray_dirs(M)
    fast = scan(T, w.boxes(0.0), M, np.random.default_rng(1), d)
    R, o = T[:3, :3], T[:3, 3]
    dw = d @ R.T
    t = np.where(dw[:, 2] < 0, -o[2] / dw[:, 2], np.inf)
    for b in w.boxes(0.0):
        t = np.minimum(t, hit_box(o, dw, b))
    assert fast.shape[0] == int(np.sum(t < M.max_range_m))


# same seed, same scan; route turns sum to built angle
def test_deterministic_and_route_heading() -> None:
    T = pose_matrix(3.0, -1.0, 0.1, M)
    w = demo_world(0)
    a = scan(T, w.boxes(0.0), M, np.random.default_rng(7))
    b = scan(T, w.boxes(0.0), M, np.random.default_rng(7))
    assert np.array_equal(a, b)
    _, heading, _ = build_route([("straight", 10.0), ("turn", 90.0, 20.0), ("turn", -45.0, 10.0)])
    assert np.isclose(np.degrees(heading[-1]), 45.0, atol=1.0)


# arc choice: nearest road target among pickable; creep only when rejected for unseen, never past a block
def test_choose_arc_modes() -> None:
    k = np.linspace(-0.1, 0.1, 5)
    r = CorridorResult(curvatures=k, verdict=np.array([CLEAR, CLEAR, BLOCKED, CAUTION, CLEAR]),
                       block_m=np.full(5, 20.0), hazard=np.zeros(5), unknown=np.zeros(5),
                       score=np.array([1.0, 1.0, -np.inf, 1.0, 1.0]), pick=0)
    p = DriveParams()
    road = np.full(5, 30.0)
    assert choose_arc(r, 0.0, road, 20.0, p) == (1, DRIVE)  # straight blocked: neighbour clear arc, not caution one
    road[:2] = 5.0  # lidar sees kerb 5 m down the right arcs: take the other side
    assert choose_arc(r, 0.0, road, 20.0, p)[0] in (3, 4)
    r.score[:] = -np.inf
    assert choose_arc(r, 0.0, road, 20.0, p)[1] == CREEP
    assert choose_arc(r, 0.0, road, 20.0, p)[0] != 2
    r.verdict[:] = BLOCKED
    assert choose_arc(r, 0.0, road, 20.0, p) == (-1, STOP)


# road target: open fan middle + lane term from right edge; command stays within half an arc gap of choice
def test_road_target_and_command() -> None:
    k = np.linspace(-0.1, 0.1, 15)
    p = DriveParams()
    road = np.full(15, 5.0)
    road[9:12] = 30.0  # road opens to the left (bend): fan middle is arc 10
    assert np.isclose(road_target(k, road, LANE_RIGHT_M, 5.25, p), k[10])
    road[:] = 5.0
    road[7] = 30.0  # straight road
    assert road_target(k, road, LANE_RIGHT_M + 2.0, 3.25, p) < 0  # too far left: pull right
    assert road_target(k, road, LANE_RIGHT_M - 0.5, 5.75, p) > 0  # too near right kerb: pull left
    assert road_target(k, road, np.inf, np.inf, p) == 0.0
    r = CorridorResult(curvatures=k, verdict=np.zeros(15, int), block_m=np.full(15, 20.0), hazard=np.zeros(15),
                       unknown=np.zeros(15), score=np.ones(15), pick=7)
    gap = k[1] - k[0]
    assert np.isclose(command_curvature(r, 7, 0.05, 0.0), k[7] + gap / 2)
    assert command_curvature(r, -1, 0.05, 0.02) == 0.02


# arc grid: straight arc along +x, left arc bends to +y, lateral probes on left normal
def test_arc_grid_geometry() -> None:
    g = arc_grid(np.array([0.0, 0.1]), np.array([0.0, 10.0]), np.array([-1.0, 0.0, 1.0]))
    assert np.allclose(g[0, 1, 1], [10.0, 0.0]) and np.allclose(g[0, 1, 2], [10.0, 1.0])
    assert np.allclose(g[1, 1, 1], [np.sin(1.0) / 0.1, (1 - np.cos(1.0)) / 0.1])
    assert np.allclose(np.hypot(*g[1, 1, 1] - [0.0, 10.0]), 10.0)  # on radius-10 circle about (0, 10)


# fused map of a few raycast scans of a small synthetic scene (not the demo street), car standing at origin
def _map_of(route_pieces: list[tuple], extra: list[Box], car: tuple[float, float, float]) -> tuple:
    route, heading, station = build_route(route_pieces)
    kerb = side_strips(route, heading, ROAD_HALF_M + FOOTWAY_M / 2, FOOTWAY_M, 0.0, KERB_H_M, "kerb")
    w = World(route=route, heading=heading, station=station, static=kerb + extra)
    m = TemporalFoveatedMap(config.FOVEATED_BANDS, PARAMS)
    rng = np.random.default_rng(0)
    T = pose_matrix(*car, M)
    for i in range(3):
        pts = scan(T, w.boxes(0.0), M, rng)
        pts = pts[preprocess_mask(pts, config.RANGE_MIN_M, config.RANGE_MAX_M, config.EGO_BOX_VELO)]
        m.integrate(pts, T, 0.1 * i)
    return m.render(), m.terrain, T, w


K = np.round(np.linspace(-0.1, 0.1, 15), 6)


# lidar sees right kerb at lane-centre distance; straight road is longest; car stays in lane
def test_perceive_kerb_and_straight_road() -> None:
    fov, ter, T, _ = _map_of([("straight", 80.0)], [], (5.0, -1.75, 0.0))
    pp = PerceiveParams()
    right, left = edge_clearance(fov, ter, T, pp)
    assert abs(right - (ROAD_HALF_M - 1.75)) <= 0.3 and abs(left - (ROAD_HALF_M + 1.75)) <= 0.3
    road = drive_lengths(fov, ter, T, K, pp)
    assert road[7] >= 25.0 and road[0] < 8.0  # hard right runs onto right kerb quickly
    assert abs(road_target(K, road, right, left, DriveParams())) < 0.02


# parked car ahead in lane: straight road ends at it, target swings left, chosen arc goes left
def test_perceive_obstacle_ahead_steers_left() -> None:
    route, heading, station = build_route([("straight", 80.0)])
    car = on_route(route, heading, station, 20.0, -1.6, 4.4, 1.8, 1.5, "car")
    fov, ter, T, _ = _map_of([("straight", 80.0)], [car], (5.0, -1.75, 0.0))
    pp = PerceiveParams()
    road = drive_lengths(fov, ter, T, K, pp)
    assert road[7] < 14.0  # parked car near face 12.8 m ahead
    assert int(np.argmax(road)) > 7  # longest road runs left of the parked car
    right, left = edge_clearance(fov, ter, T, pp)
    assert road_target(K, road, right, left, DriveParams()) > 0


# left bend ahead: road along left arcs runs longer than straight, so target turns left (no route read)
def test_perceive_bend_turns_into_curve() -> None:
    fov, ter, T, _ = _map_of([("straight", 10.0), ("turn", 90.0, 25.0), ("straight", 40.0)], [], (8.0, -1.75, 0.0))
    pp = PerceiveParams()
    road = drive_lengths(fov, ter, T, K, pp)
    assert road[9:12].max() > road[7]
    right, left = edge_clearance(fov, ter, T, pp)
    assert road_target(K, road, right, left, DriveParams()) > 0.01


# steering code never takes the world or its route: only corridor result, map and perception numbers
def test_steering_never_reads_route() -> None:
    for f in (road_target, choose_arc, command_curvature, drive_mod.target_speed,
              perceive.drive_lengths, perceive.edge_clearance):
        assert all(a.annotation is not World for a in inspect.signature(f).parameters.values())
    assert not hasattr(drive_mod, "route_curvature")
    assert "route" not in inspect.getsource(perceive).replace("world.route", "")


# kinematics: rate-limited curvature, speed limits; footprint contact with box in path
def test_step_and_contact() -> None:
    p = DriveParams()
    c = step(CarState(0.0, 0.0, 0.0, 5.0), 0.1, 20.0, 0.1, p)
    assert np.isclose(c.k, p.dk_max) and np.isclose(c.v, 5.0 + p.accel * 0.1)
    ego = (-1.2, 2.8, -0.9, 0.9)
    assert contacts(CarState(0.0, 0.0, 0.0, 0.0), ego, [Box(2.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.5, "car")]) == ["car"]
    assert contacts(CarState(0.0, 0.0, 0.0, 0.0), ego, [Box(6.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.5, "car")]) == []
