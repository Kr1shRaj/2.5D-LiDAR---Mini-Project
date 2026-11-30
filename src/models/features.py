from collections.abc import Callable

import numpy as np

from src.mapping.uniform_grid import GridLayers, point_to_cell

STEP_D_M = 0.2  # probe offset for height step: ground change across 40 cm
SLOPE_D_M = 0.5  # probe offset for slope: ground change across 1 m
PROBE_OFFSETS = np.array([
    (STEP_D_M, 0.0), (-STEP_D_M, 0.0), (0.0, STEP_D_M), (0.0, -STEP_D_M),
    (SLOPE_D_M, 0.0), (-SLOPE_D_M, 0.0), (0.0, SLOPE_D_M), (0.0, -SLOPE_D_M),
], dtype=np.float64)

FEATURES = [
    "rel_mean",  # z mean over local terrain
    "rel_max",  # z max over local terrain = obstacle height
    "rel_ground",  # cell ground over local terrain
    "roughness",  # z std inside cell
    "relief",  # z max - z min inside cell
    "step",  # biggest ground change across 2 * STEP_D_M, x or y
    "slope",  # ground gradient over 2 * SLOPE_D_M
    "range",  # distance to sensor
    "resolution",  # cell size at this spot
    "count",  # observations (fused: scans, reference: points)
    "weight",  # decayed confidence
    "age",  # seconds since last seen
    "logodds",  # obstacle evidence
    "inherited",  # 1 = placeholder from coarse parent
    "density",  # laser points per m2 in cell: points / resolution^2
    "rel_local",  # z max over immediate neighbour ground (slope-immune obstacle height)
]
LAYERS = ["z_mean", "z_max", "z_min", "ground", "z_var", "count", "weight", "last_seen", "logodds", "inherited",
          "resolution", "points"]

Sampler = Callable[[np.ndarray, list[str]], dict[str, np.ndarray]]


# sampler over plain uniform grid. layers grid lacks (weight, logodds, ...) come back NaN.
def grid_sampler(layers: GridLayers) -> Sampler:
    def sample_many(xy: np.ndarray, names: list[str]) -> dict[str, np.ndarray]:
        ix, iy, valid = point_to_cell(xy, layers.spec)
        out = {}
        for n in names:
            a = np.full(len(xy), np.nan)
            if n == "resolution":
                a[valid] = layers.spec.resolution
            elif hasattr(layers, n):
                a[valid] = getattr(layers, n)[ix[valid], iy[valid]]
            out[n] = a
        return out

    return sample_many


# per-spot feature table from any map sampler. terrain_z = local terrain under each spot.
def cell_features(sample_many: Sampler, xy: np.ndarray, terrain_z: np.ndarray, sensor_xy: np.ndarray,
                  t_now: float) -> dict[str, np.ndarray]:
    c = sample_many(xy, LAYERS)
    # NaN-safe: count 0 cells have NaN layers already, missing count = 0
    count = np.nan_to_num(c["count"], nan=0.0)
    # all 8 neighbour probes in one batched lookup
    probes = (xy[None, :, :] + PROBE_OFFSETS[:, None, :]).reshape(-1, 2)
    g = sample_many(probes, ["ground"])["ground"].reshape(len(PROBE_OFFSETS), len(xy))
    step_x, step_y = np.abs(g[0] - g[1]), np.abs(g[2] - g[3])
    both_nan = np.isnan(step_x) & np.isnan(step_y)
    step = np.where(both_nan, np.nan, np.fmax(step_x, step_y))
    slope = np.hypot(g[4] - g[5], g[6] - g[7]) / (2 * SLOPE_D_M)
    # immediate 4-neighbour ground mean cancels road slopes across 40 cm
    g4 = g[:4]
    valid = ~np.isnan(g4)
    cnt = valid.sum(axis=0)
    nbr_ground = np.where(cnt > 0, np.where(valid, g4, 0.0).sum(axis=0) / np.maximum(cnt, 1), c["ground"])
    return {
        "rel_mean": c["z_mean"] - terrain_z,
        "rel_max": c["z_max"] - terrain_z,
        "rel_ground": c["ground"] - terrain_z,
        "roughness": np.sqrt(c["z_var"]),
        "relief": c["z_max"] - c["z_min"],
        "step": step,
        "slope": slope,
        "range": np.hypot(xy[:, 0] - sensor_xy[0], xy[:, 1] - sensor_xy[1]),
        "resolution": c["resolution"],
        "count": count,
        "weight": c["weight"],
        "age": t_now - c["last_seen"],
        "logodds": c["logodds"],
        "inherited": c["inherited"],
        "density": c["points"] / (c["resolution"] ** 2),
        "rel_local": c["z_max"] - nbr_ground,
    }


# dict of feature arrays -> (N, F) matrix in FEATURES order
def feature_matrix(f: dict[str, np.ndarray]) -> np.ndarray:
    return np.column_stack([f[n] for n in FEATURES])
