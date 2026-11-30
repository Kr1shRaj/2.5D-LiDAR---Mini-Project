# targeted tuning on val seq 05 with explicit safety-constrained selection rule
import argparse
from pathlib import Path
import time

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, precision_recall_fscore_support

from src import config
from src.models.features import FEATURES
from src.models.labeler import predict_classes
from src.models.targets import OBSTACLE, TRAVERSABLE, UNKNOWN
from scripts.benchmark import ZONE_M
from scripts.train_hazard import LABELS, SEED, build_rows

BASE_FEATURE_COUNT = 14  # original main features before density and rel_local


# compute 2-25 m and 2-10 m metrics on validation rows
def evaluate_preds(y: np.ndarray, pred: np.ndarray, rng_m: np.ndarray) -> dict[str, float | int]:
    zone = (rng_m >= 2.0) & (rng_m < ZONE_M)
    near = (rng_m >= 2.0) & (rng_m < 10.0)
    yz, pz = y[zone], pred[zone]
    f1 = float(f1_score(yz, pz, labels=LABELS, average="macro", zero_division=0))
    pr, rc, f1c, _ = precision_recall_fscore_support(yz, pz, labels=LABELS, zero_division=0)
    obst_z = yz == OBSTACLE
    miss_z = float(np.mean(pz[obst_z] == TRAVERSABLE)) if obst_z.any() else 0.0
    obst_n = y[near] == OBSTACLE
    miss_n = float(np.mean(pred[near][obst_n] == TRAVERSABLE)) if obst_n.any() else 0.0
    ghost = int(np.sum((yz == TRAVERSABLE) & (pz == OBSTACLE)))
    return {
        "macro_f1": f1,
        "obst_pr": float(pr[OBSTACLE]),
        "obst_rc": float(rc[OBSTACLE]),
        "obst_f1": float(f1c[OBSTACLE]),
        "miss_2_25": miss_z,
        "miss_2_10": miss_n,
        "ghost_obst": ghost,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=Path, default=Path("data/kitti_long/sequences/00"))
    ap.add_argument("--val", type=Path, default=Path("data/kitti_long/sequences/05"))
    args = ap.parse_args()

    print("=" * 84, flush=True)
    print(f"STEP 4: TUNING ON VALIDATION SEQ {args.val.name} (NO TEST DATA TOUCHED)", flush=True)
    print("=" * 84, flush=True)

    t0 = time.time()
    print(f"Loading seq {args.train.name} (train) and seq {args.val.name} (val)...", flush=True)
    train = build_rows(args.train, np.random.default_rng(SEED), bands=config.FOVEATED_BANDS)
    val = build_rows(args.val, np.random.default_rng(SEED), bands=config.FOVEATED_BANDS)
    print(f"Data ready in {time.time() - t0:.1f}s. Train: {len(train['y'])}, Val: {len(val['y'])}", flush=True)

    obs_tr, obs_va = train["map_obs"], val["map_obs"]
    X_tr, y_tr = train["X"][obs_tr], train["y"][obs_tr]
    X_va = val["X"][obs_va]

    # Measure original 14-feature baseline on seq 05 as safety ceiling
    base_rf = RandomForestClassifier(n_estimators=8, max_depth=12, min_samples_leaf=50,
                                     class_weight="balanced", n_jobs=1, random_state=SEED)
    base_rf.fit(X_tr[:, :BASE_FEATURE_COUNT], y_tr)
    base_pred = np.full(len(val["y"]), UNKNOWN, dtype=np.int64)
    base_pred[obs_va] = predict_classes(base_rf, X_va[:, :BASE_FEATURE_COUNT], obst_prob_t=0.0)
    base = evaluate_preds(val["y"], base_pred, val["range"])
    print(f"\nBASELINE (14 feats, balanced, n=8, depth=12, leaf=50, argmax):", flush=True)
    print(f"  2-25 m F1: {base['macro_f1']:.3f} | Obst PR: {base['obst_pr']:.3f} | "
          f"Miss 2-25: {base['miss_2_25']:.1%} | Miss 2-10: {base['miss_2_10']:.1%} | Ghosts: {base['ghost_obst']}", flush=True)

    # Grid: RF params + class weights + obstacle probability threshold
    w_bal_safe = {0: 1.0, 1: 3.5, 2: 0.9, 3: 0.8}
    w_prec_safe = {0: 1.0, 1: 3.2, 2: 0.85, 3: 0.8}
    rf_grid = [
        ("bal_n8_l50", dict(n_estimators=8, max_depth=12, min_samples_leaf=50, class_weight="balanced")),
        ("sub_n8_l50", dict(n_estimators=8, max_depth=12, min_samples_leaf=50, class_weight="balanced_subsample")),
        ("wB_n6_l25", dict(n_estimators=6, max_depth=12, min_samples_leaf=25, class_weight=w_bal_safe)),
        ("wP_n6_l25", dict(n_estimators=6, max_depth=12, min_samples_leaf=25, class_weight=w_prec_safe)),
    ]
    thresholds = [0.0, 0.45, 0.50, 0.55]

    candidates = []
    for name, kw in rf_grid:
        model = RandomForestClassifier(n_jobs=1, random_state=SEED, **kw).fit(X_tr, y_tr)
        print(f"\n--- {name} ({len(FEATURES)} feats) ---", flush=True)
        print("| th | 2-25 F1 | Obst PR | Miss 2-25 | Miss 2-10 | Ghosts | Eligible |", flush=True)
        print("|---|---|---|---|---|---|---|", flush=True)
        for th in thresholds:
            pred = np.full(len(val["y"]), UNKNOWN, dtype=np.int64)
            pred[obs_va] = predict_classes(model, X_va, obst_prob_t=th)
            res = evaluate_preds(val["y"], pred, val["range"])
            # Selection rule: pay for features (n<=6), safer than baseline, >=55% ghost cut
            ok = (
                kw["n_estimators"] <= 6
                and res["miss_2_25"] <= base["miss_2_25"] - 0.002
                and res["miss_2_10"] <= base["miss_2_10"] - 0.002
                and res["ghost_obst"] <= int(0.45 * base["ghost_obst"])
            )
            print(f"| {th:.2f} | {res['macro_f1']:.3f} | {res['obst_pr']:.3f} | "
                  f"{res['miss_2_25']:.1%} | {res['miss_2_10']:.1%} | {res['ghost_obst']:6d} | "
                  f"{'YES' if ok else 'no'} |", flush=True)
            candidates.append({"name": name, "kw": kw, "th": th, "ok": ok, **res})

    eligible = [c for c in candidates if c["ok"]]
    if not eligible:
        raise RuntimeError("No candidate met safety + latency + ghost constraints on seq 05")
    # Maximize 2-25 m macro F1 among safe, real-time, low-ghost candidates
    winner = max(eligible, key=lambda c: (round(c["macro_f1"], 4), -c["ghost_obst"]))

    print("\n" + "=" * 84, flush=True)
    print("SELECTION RULE: max 2-25 m F1 with n<=6, miss_2_25<=base-0.2%, miss_2_10<=base-0.2%, ghosts<=45% base", flush=True)
    print(f"WINNER ON SEQ {args.val.name}: {winner['name']}  obst_prob_t={winner['th']:.2f}", flush=True)
    print(f"  params:       {winner['kw']}", flush=True)
    print(f"  2-25 m F1:    {winner['macro_f1']:.3f} (base {base['macro_f1']:.3f})", flush=True)
    print(f"  Obst PR:      {winner['obst_pr']:.3f} (base {base['obst_pr']:.3f})", flush=True)
    print(f"  Miss 2-25 m:  {winner['miss_2_25']:.1%} (base {base['miss_2_25']:.1%})", flush=True)
    print(f"  Miss 2-10 m:  {winner['miss_2_10']:.1%} (base {base['miss_2_10']:.1%})", flush=True)
    print(f"  Ghosts 2-25:  {winner['ghost_obst']} (base {base['ghost_obst']})", flush=True)
    print("=" * 84, flush=True)


if __name__ == "__main__":
    main()
