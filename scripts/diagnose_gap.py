# slice validation predictions into buckets. find where and why model fails on seq 05.
import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

from src import config
from src.mapping.foveated_grid import Band
from src.models.features import FEATURES
from src.models.labeler import load_model
from src.models.targets import OBSTACLE, TRAVERSABLE
from scripts.benchmark import ZONE_M
from scripts.train_hazard import LABELS, SEED, build_rows, fit_model, predict


# macro f1 and obstacle-called-traversable for a slice
def slice_scores(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    if len(y) == 0:
        return 0.0, 0.0
    f1 = f1_score(y, p, labels=LABELS, average="macro", zero_division=0)
    obst = y == OBSTACLE
    miss = float(np.mean(p[obst] == TRAVERSABLE)) if obst.any() else 0.0
    return f1, miss


# print one diagnosis table
def diag_table(title: str, names: list[str], y: np.ndarray, p: np.ndarray,
               masks: list[np.ndarray]) -> None:
    print(f"\n{title}", flush=True)
    print("| bucket | spots | macro F1 | obst->trav |")
    print("|---|---|---|---|")
    for name, mask in zip(names, masks):
        f1, miss = slice_scores(y[mask], p[mask])
        print(f"| {name} | {mask.sum()} | {f1:.3f} | {miss:.1%} |")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=Path, default=Path("data/kitti_long/sequences/00"))
    ap.add_argument("--val", type=Path, default=Path("data/kitti_long/sequences/05"))
    ap.add_argument("--model", type=Path, default=None)
    args = ap.parse_args()

    rng = np.random.default_rng(SEED)
    print(f"BUILDING TRAIN ROWS (seq {args.train.name})...", flush=True)
    train_fov = build_rows(args.train, rng, bands=config.FOVEATED_BANDS)
    print(f"BUILDING VALIDATION ROWS (seq {args.val.name})...", flush=True)
    val_fov = build_rows(args.val, np.random.default_rng(SEED), bands=config.FOVEATED_BANDS)

    uni_band = (Band(0.0, config.RANGE_MAX_M, 0.2),)
    print(f"BUILDING UNIFORM VALIDATION ROWS (seq {args.val.name})...", flush=True)
    val_uni = build_rows(args.val, np.random.default_rng(SEED), bands=uni_band)

    if args.model is not None:
        print(f"LOADING MODEL {args.model}...", flush=True)
        model_fov = load_model(args.model)
    else:
        print("TRAINING FOVEATED MODEL...", flush=True)
        model_fov = fit_model(train_fov)
    print("TRAINING UNIFORM MODEL...", flush=True)
    train_uni = build_rows(args.train, np.random.default_rng(SEED), bands=uni_band)
    model_uni = fit_model(train_uni)

    p_fov = predict(model_fov, val_fov["X"], val_fov["map_obs"])
    p_uni = predict(model_uni, val_uni["X"], val_uni["map_obs"])
    y_fov = val_fov["y"]
    y_uni = val_uni["y"]

    fi = {name: i for i, name in enumerate(FEATURES)}
    X = val_fov["X"]
    rng_col = val_fov["range"]
    res_col = X[:, fi["resolution"]]
    inherited_col = X[:, fi["inherited"]]
    count_col = X[:, fi["count"]]
    zone = rng_col < ZONE_M

    print("\n" + "=" * 60)
    print(f"DIAGNOSIS: FOVEATED MODEL ON VAL SEQ {args.val.name}, 0-{ZONE_M:g} m ZONE")
    print("=" * 60)

    diag_table(
        "1. BY CELL RESOLUTION (foveated)",
        ["10 cm cells", "20 cm cells", "50 cm cells"],
        y_fov, p_fov,
        [zone & (np.abs(res_col - 0.1) < 0.01),
         zone & (np.abs(res_col - 0.2) < 0.01),
         zone & (np.abs(res_col - 0.5) < 0.01)],
    )
    zone_uni = val_uni["range"] < ZONE_M
    f1_uni, miss_uni = slice_scores(y_uni[zone_uni], p_uni[zone_uni])
    print(f"| uniform 20 cm (reference) | {zone_uni.sum()} | {f1_uni:.3f} | {miss_uni:.1%} |")

    inh = np.nan_to_num(inherited_col, nan=0.0) > 0.5
    diag_table(
        f"2. BY INHERITED FLAG (foveated, 0-{ZONE_M:g} m)",
        ["inherited = NO (real data)", "inherited = YES (placeholder)"],
        y_fov, p_fov,
        [zone & ~inh, zone & inh],
    )

    near_10m = np.abs(rng_col - 10.0) < 0.3
    near_25m = np.abs(rng_col - 25.0) < 0.3
    away = ~near_10m & ~near_25m
    diag_table(
        f"3. NEAR RING BOUNDARIES (foveated, 0-{ZONE_M:g} m)",
        ["within 30 cm of 10 m edge", "within 30 cm of 25 m edge", "away from edges"],
        y_fov, p_fov,
        [zone & near_10m, zone & near_25m, zone & away],
    )

    diag_table(
        f"4. BY OBSERVATION COUNT (foveated, 0-{ZONE_M:g} m)",
        ["count 0-2", "count 2-5", "count 5-10", "count 10+"],
        y_fov, p_fov,
        [zone & (count_col >= 0) & (count_col < 2),
         zone & (count_col >= 2) & (count_col < 5),
         zone & (count_col >= 5) & (count_col < 10),
         zone & (count_col >= 10)],
    )

    diag_table(
        "5. BY RANGE (foveated)",
        ["2-10 m (fine ring)", "10-25 m (mid ring)"],
        y_fov, p_fov,
        [(rng_col >= 2) & (rng_col < 10),
         (rng_col >= 10) & (rng_col < 25)],
    )

    print("\n" + "=" * 60)
    print("FLAT-ROAD FALSE OBSTACLES: model says OBSTACLE, truth says TRAVERSABLE")
    print("=" * 60)
    false_obst = zone & (p_fov == OBSTACLE) & (y_fov == TRAVERSABLE)
    true_obst = zone & (p_fov == OBSTACLE) & (y_fov == OBSTACLE)
    print(f"\nTotal false obstacle cells (0-{ZONE_M:g} m): {false_obst.sum()}")
    print(f"Total correct obstacle cells (0-{ZONE_M:g} m): {true_obst.sum()}")
    print(f"False obstacle rate: {false_obst.sum() / max((p_fov[zone] == OBSTACLE).sum(), 1):.1%}")

    if false_obst.any():
        print("\nFalse obstacle cell statistics (median / mean / std):")
        for feat_name in ["rel_max", "rel_local", "logodds", "roughness", "density", "count", "inherited", "resolution"]:
            if feat_name not in fi:
                continue
            vals = X[false_obst, fi[feat_name]]
            vals = vals[~np.isnan(vals)]
            if len(vals):
                print(f"  {feat_name:12s}: median {np.median(vals):7.3f}  mean {np.mean(vals):7.3f}  std {np.std(vals):7.3f}")

        print("\nrel_max histogram (false obstacles):")
        bins = [0.0, 0.1, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 1.0, 5.0]
        vals = X[false_obst, fi["rel_max"]]
        vals = vals[~np.isnan(vals)]
        counts, _ = np.histogram(vals, bins=bins)
        for i in range(len(bins) - 1):
            bar = "#" * min(int(counts[i] / max(counts.max(), 1) * 40), 40)
            print(f"  {bins[i]:5.2f}-{bins[i+1]:5.2f} m: {counts[i]:6d} {bar}")

        print("\nlogodds histogram (false obstacles):")
        lo_bins = [-3.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 4.0]
        vals = X[false_obst, fi["logodds"]]
        vals = vals[~np.isnan(vals)]
        counts, _ = np.histogram(vals, bins=lo_bins)
        for i in range(len(lo_bins) - 1):
            bar = "#" * min(int(counts[i] / max(counts.max(), 1) * 40), 40)
            print(f"  {lo_bins[i]:5.1f} to {lo_bins[i+1]:5.1f}: {counts[i]:6d} {bar}")

    print("\n" + "=" * 60)
    print("SUMMARY NUMBERS")
    print("=" * 60)
    f1_fov_zone, miss_fov_zone = slice_scores(y_fov[zone], p_fov[zone])
    print(f"Foveated + model, 0-{ZONE_M:g} m: macro F1 = {f1_fov_zone:.3f}, obst->trav = {miss_fov_zone:.1%}")
    print(f"Uniform  + model, 0-{ZONE_M:g} m: macro F1 = {f1_uni:.3f}, obst->trav = {miss_uni:.1%}")
    print(f"Gap: {f1_uni - f1_fov_zone:.3f}")


if __name__ == "__main__":
    main()
