from dataclasses import dataclass

import numpy as np

from src.planning.corridor import probes_to_world

# SIMULATION DEMO (NON-BENCHMARK). road perception for the virtual car, from the live fused map only.
# reads map layers (z_max, logodds) + map terrain at world xy. never reads world.route or world boxes.
# a probe is "not drivable" when the map saw a step over local terrain (kerb, debris, car, wall, person)
# or obstacle evidence (log-odds > 0). unseen (NaN) is "unknown": it never ends a drivable run by itself,
# the corridor check (real code) still treats unseen as not free.


@dataclass(frozen=True)
class PerceiveParams:
    horizon_m: float = 30.0  # how far along each arc to look for road
    s0_m: float = 4.0  # first station: lidar sees ground from ~3.7 m (lowest beam -24.8 deg at 1.73 m)
    step_m: float = 0.5  # station spacing along arc
    half_width_m: float = 1.2  # ego half width 0.9 + 0.3 m margin
    lateral_n: int = 5  # probes across footprint
    step_h_m: float = 0.07  # height over terrain that is not road: 12 cm kerb yes, road noise (2 cm) no
    edge_x_m: tuple[float, ...] = (3.0, 5.0, 7.0)  # where to look sideways for road edges, metres ahead
    edge_max_m: float = 8.0  # sideways search distance
    edge_step_m: float = 0.25


# arc centreline + lateral offsets in velo frame, constant curvature k from origin heading +x. (arcs, s, lat, 2)
def arc_grid(curvatures: np.ndarray, s: np.ndarray, lat: np.ndarray) -> np.ndarray:
    k = np.asarray(curvatures, dtype=float)[:, None]
    th = k * s[None, :]
    small = np.abs(k) < 1e-9
    kk = np.where(small, 1.0, k)
    cx = np.where(small, s[None, :], np.sin(th) / kk)
    cy = np.where(small, 0.0, (1.0 - np.cos(th)) / kk)
    nx, ny = -np.sin(th), np.cos(th)  # left normal of arc
    gx = cx[:, :, None] + nx[:, :, None] * lat[None, None, :]
    gy = cy[:, :, None] + ny[:, :, None] * lat[None, None, :]
    return np.stack([gx, gy], axis=-1)


# per world xy: 1 drivable, 0 not drivable (step over terrain or obstacle evidence), NaN unseen
def drivable(fov, terrain, xy: np.ndarray, p: PerceiveParams) -> np.ndarray:
    lay = fov.sample_many(xy, ["z_max", "logodds"])
    rel = lay["z_max"] - terrain.sample(xy)
    out = np.full(len(xy), np.nan)
    seen = np.isfinite(rel)
    out[seen] = 1.0
    bad = seen & ((rel > p.step_h_m) | (np.nan_to_num(lay["logodds"]) > 0))
    out[bad] = 0.0
    return out


# drivable length per arc: distance along arc to first station where any footprint probe is not drivable
def drive_lengths(fov, terrain, pose: np.ndarray, curvatures: np.ndarray, p: PerceiveParams) -> np.ndarray:
    s = np.arange(p.s0_m, p.horizon_m + 1e-9, p.step_m)
    lat = np.linspace(-p.half_width_m, p.half_width_m, p.lateral_n)
    g = arc_grid(curvatures, s, lat)
    d = drivable(fov, terrain, probes_to_world(g, pose).reshape(-1, 2), p).reshape(g.shape[:3])
    stop = np.any(d == 0.0, axis=2)  # (arcs, s)
    first = np.where(stop.any(axis=1), np.argmax(stop, axis=1), len(s))
    return np.where(first < len(s), s[np.minimum(first, len(s) - 1)], p.horizon_m)


# sideways clearance to first not-drivable probe, right and left of car (velo frame), median over look points.
# inf when no edge seen within edge_max_m.
def edge_clearance(fov, terrain, pose: np.ndarray, p: PerceiveParams) -> tuple[float, float]:
    lat = np.arange(p.edge_step_m, p.edge_max_m + 1e-9, p.edge_step_m)
    xs = np.array(p.edge_x_m)
    out = []
    for side in (-1.0, 1.0):
        g = np.stack(np.broadcast_arrays(xs[:, None], side * lat[None, :]), axis=-1)  # (x, lat, 2)
        d = drivable(fov, terrain, probes_to_world(g, pose).reshape(-1, 2), p).reshape(g.shape[:2])
        hit = d == 0.0
        per = np.where(hit.any(axis=1), lat[np.argmax(hit, axis=1)], np.inf)
        out.append(float(np.median(per)))
    return out[0], out[1]
