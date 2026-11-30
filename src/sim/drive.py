from dataclasses import dataclass

import numpy as np

from src.planning.corridor import BLOCKED, CAUTION, CLEAR, CorridorResult
from src.sim.world import ROAD_HALF_M, Box, World

# SIMULATION DEMO (NON-BENCHMARK). closed loop for a virtual car in a synthetic scene.
# the car steers on LiDAR only, kept visible in the export:
#   corridor check (real code, unchanged) = which arcs are clear / caution / blocked, from map labels
#   road perception (sim only, perceive.py) = drivable length per arc + kerb / wall clearance, from the fused map
# it never reads world.route or world boxes to steer. route + boxes are used only for truth accounting
# (contact, off-road, end of street).

LANE_RIGHT_M = 1.75  # right-hand traffic: wanted clearance from car centre to right road edge (lane centre)
ROAD_W_M = 7.0  # two lanes; used only when right edge unseen and left edge seen


@dataclass(frozen=True)
class DriveParams:
    cruise_ms: float = 8.0  # ~ KITTI seq 00 mean speed
    caution_ms: float = 4.0  # chosen arc caution, or straight not clear
    creep_ms: float = 1.5  # no pickable arc only because map has not seen enough yet: roll slowly so it fills
    accel: float = 2.0  # m/s^2
    brake: float = 4.0  # m/s^2
    dk_max: float = 0.03  # curvature change per scan (1/m): steering rate limit
    w_caution: float = 0.3  # arc choice: penalty for caution arc, in units of full curvature span
    w_short: float = 0.5  # ... and for corridor clear length short of full arc
    w_road: float = 1.5  # ... and for drivable road length short of need_m
    need_m: float = 15.0  # road length that counts as enough: stopping room at cruise + margin
    fan_tol_m: float = 1.0  # arcs within this of the longest drivable length form the open fan
    lane_gain: float = 0.02  # curvature (1/m) per metre of lane offset from wanted right clearance
    lane_k_max: float = 0.03  # cap on lane-keeping curvature
    a_lat: float = 2.5  # m/s^2 lateral accel cap in bends
    stop_buffer_m: float = 5.0  # stop this short of end of drivable road


@dataclass
class CarState:
    x: float
    y: float
    yaw: float
    v: float
    k: float = 0.0  # current path curvature


# road-following target curvature from perception only: middle of open fan (arcs whose drivable length is
# near the longest) + lane keeping toward wanted right-edge clearance. edges inf = unseen, no lane term.
def road_target(curvatures: np.ndarray, lengths: np.ndarray, right_m: float, left_m: float, p: DriveParams) -> float:
    fan = lengths >= lengths.max() - p.fan_tol_m
    k_fan = float(np.mean(curvatures[fan]))
    if np.isfinite(right_m):
        err = right_m - LANE_RIGHT_M  # + = too far left of wanted lane
    elif np.isfinite(left_m):
        err = (ROAD_W_M - LANE_RIGHT_M) - left_m
    else:
        return k_fan
    return k_fan - float(np.clip(p.lane_gain * err, -p.lane_k_max, p.lane_k_max))


DRIVE, CREEP, STOP = "drive", "creep", "stop"


# arc to drive + mode. DRIVE: among arcs the corridor check would let be picked (not blocked, mostly seen), the one
# nearest the perceived road target, penalised for caution, short corridor clear length and drivable road < need_m.
# CREEP: none pickable, but some arcs are rejected only for being unseen (not blocked): take the longest-road one
# at creep speed so the map fills (unseen is still never called free). STOP: every arc blocked.
def choose_arc(r: CorridorResult, k_target: float, road_m: np.ndarray, length_m: float, p: DriveParams) -> tuple[int, str]:
    span = max(np.ptp(r.curvatures), 1e-9)
    cost = (np.abs(r.curvatures - k_target) / span + p.w_caution * (r.verdict == CAUTION)
            + p.w_short * (1.0 - r.block_m / length_m) + p.w_road * (1.0 - np.minimum(road_m, p.need_m) / p.need_m))
    ok = np.isfinite(r.score)
    if ok.any():
        return int(np.argmin(np.where(ok, cost, np.inf))), DRIVE
    unseen_only = r.verdict != BLOCKED
    if unseen_only.any():
        return int(np.argmin(np.where(unseen_only, cost, np.inf))), CREEP
    return -1, STOP


# curvature to command: chosen arc, nudged toward road target but never more than half an arc gap off it
def command_curvature(r: CorridorResult, choice: int, k_target: float, k_now: float) -> float:
    if choice < 0:
        return k_now
    k = float(r.curvatures[choice])
    half = 0.5 * float(np.min(np.diff(np.sort(r.curvatures)))) if len(r.curvatures) > 1 else 0.0
    return float(np.clip(k_target, k - half, k + half))


# speed target from chosen arc, mode + straight verdict; brake to stop when no arc. also capped by drivable road
# ahead on the chosen arc (stop before its end) and by lateral accel in bends.
def target_speed(r: CorridorResult, choice: int, mode: str, straight: int, road_m: float, k_cmd: float,
                 p: DriveParams) -> float:
    if mode == STOP:
        return 0.0
    if mode == CREEP:
        v = p.creep_ms
    elif r.verdict[choice] == CLEAR and r.verdict[straight] == CLEAR:
        v = p.cruise_ms
    else:
        # slow inside caution / when straight is not clear; clear length short -> slower still
        v = min(p.caution_ms, p.cruise_ms * float(r.block_m[choice]) / 20.0 + 1.0)
    v = min(v, np.sqrt(p.a_lat / max(abs(k_cmd), 1e-6)))
    return float(min(v, np.sqrt(2.0 * p.brake * max(road_m - p.stop_buffer_m, 0.0))))


# one scan of kinematic motion: speed toward target within accel / brake, curvature toward chosen within rate limit
def step(car: CarState, k_cmd: float, v_cmd: float, dt: float, p: DriveParams) -> CarState:
    dv = np.clip(v_cmd - car.v, -p.brake * dt, p.accel * dt)
    v = max(car.v + dv, 0.0)
    k = car.k + float(np.clip(k_cmd - car.k, -p.dk_max, p.dk_max))
    yaw_mid = car.yaw + 0.5 * k * v * dt
    return CarState(car.x + v * dt * np.cos(yaw_mid), car.y + v * dt * np.sin(yaw_mid), car.yaw + k * v * dt, v, k)


# ground-truth contact check: sample car footprint (ego box xy, velo frame) and test inside any tall box.
# kerb strips are drivable-height (12 cm) and not counted; walls and obstacles are.
def contacts(car: CarState, ego_box: tuple, boxes: list[Box]) -> list[str]:
    x0, x1, y0, y1 = ego_box[:4]
    gx, gy = np.meshgrid(np.linspace(x0, x1, 9), np.linspace(y0, y1, 5))
    c, s = np.cos(car.yaw), np.sin(car.yaw)
    px = car.x + c * gx.ravel() - s * gy.ravel()
    py = car.y + s * gx.ravel() + c * gy.ravel()
    hit = []
    for b in boxes:
        if b.kind == "kerb" or np.hypot(b.cx - car.x, b.cy - car.y) > 8.0:
            continue
        cb, sb = np.cos(-b.yaw), np.sin(-b.yaw)
        lx = cb * (px - b.cx) - sb * (py - b.cy)
        ly = sb * (px - b.cx) + cb * (py - b.cy)
        if np.any((np.abs(lx) <= b.length / 2) & (np.abs(ly) <= b.width / 2)):
            hit.append(b.kind)
    return hit


# signed lateral offset of car from road centreline (+ left), for off-road accounting
def lateral_offset(world: World, car: CarState) -> float:
    s = world.nearest_station(np.array([car.x, car.y]))
    c, h = world.at_station(s)
    return float(-np.sin(h) * (car.x - c[0]) + np.cos(h) * (car.y - c[1]))


# car outside carriageway (any part on footway)
def off_road(world: World, car: CarState, half_width: float) -> bool:
    return abs(lateral_offset(world, car)) + half_width > ROAD_HALF_M
