# Person 2 guide — Map core lead (mapping, fusion, benchmark)

You own the map: grid, foveated rings, temporal fusion, hand-off, refinement, snapshots and the timing benchmark.
Everything else in the project reads your `render()` output. This guide is standalone.

## 1. Project in one paragraph

KITTI LiDAR scans (~120k points, 10 Hz) become a **foveated 2.5D elevation map**, fused over time in a world frame:
- **Rings:** 10 cm cells to 10 m, 20 cm to 25 m, 50 cm to 50 m. Map v5 adds 20 cm **refined patches** in the 25–50 m ring.
- **Fusion:** weighted, with 3 s decay, obstacle log-odds and ghost clearing.

Person 1's model labels cells as candidate hazards (traversable / potentially hazardous / obstacle / unknown).
Person 3 scores 15 driving arcs on those labels (candidate corridor check) and shows it all in the browser replay viewer and simulation demo.

Research prototype: nothing here steers or controls a vehicle, and nothing predicts collisions (`AGENTS.md`).

## 2. Ownership

| You own | You read only (ask the owner) |
|---|---|
| `src/mapping/` (uniform + foveated grid, refinement) | `src/models/`, `scripts/train_hazard.py`, `scripts/tune_model.py`, `scripts/diagnose_gap.py` — Person 1 |
| `src/temporal/` (fusion, hand-off, ghost clearing, snapshots) | `src/planning/`, `scripts/eval_corridor.py`, `scripts/find_corridor_events.py` — Person 3 |
| `src/preprocess/` (range gate, ego box, transforms), `src/io/` | `scripts/export_replay.py`, `src/viz/replay.py`, `viewer/` — Person 3 |
| `scripts/benchmark.py` (timing + map sections), `scripts/eval_seams.py`, `scripts/eval_temporal.py` | `src/sim/`, `scripts/run_sim.py` — Person 3 |
| `scripts/export_snapshots.py` | |
| `src/config.MAP_VERSION`, `docs/INTERFACES.md` sections 1–2 (keep them true) | `src/config.py` thresholds and bands: joint, all three agree |

Hazard section of `scripts/benchmark.py` (P/R/F1 tables) is Person 1's. Do not edit it; run it.

## 3. Latency budget (p95 per scan, seq 08 test, 100 ms total)

| Part | Owner | Budget | Last measured |
|---|---|---|---|
| map integrate + render | **you** | **65 ms** | 50.0 median / 59.2 p95 (map v5) |
| hazard labeler | Person 1 | 30 ms | 24.8 / 29.5 (tuned model) |
| corridor check | Person 3 | 5 ms | 3.68 / 4.42 |

- Timing varies run to run: two runs of the same unchanged code differed by up to ~11 ms total p95.
- Compare against a **same-day baseline run** before claiming a change, using a git worktree of the old commit (see report).

## 4. Done so far (map v2 → v5)

| Item | Result |
|---|---|
| Ring seam fix (v2) | Observed share just past 10 m: 64.5 % → 93.7 %; past 25 m: 29.4 % → 59.6 %. Flat across edges. `scripts/eval_seams.py`. |
| `points` layer (v3) | Mean points per scan per cell, for Person 1's density feature. |
| Ego box x_max 1.6 → 2.8 m (v4) | Removes recording-car body points (x 2.5–2.6, y ±0.5, z −0.9 m; 93 % of scans) that left fake obstacles along the driven path. |
| Adaptive refinement (v5) | 20 cm overlay patches in the 25–50 m ring on step / variance / log-odds cues. Far curbs kept up to 11 %. Refine off is bit-identical to v4. |
| Map speed-ups (v5) | Sorted merges, no-copy take, squared distances. |
| Snapshots | `scripts/export_snapshots.py` + `src/temporal/snapshot.py` (exact round trip, tested). |
| See-through ghost clearing (v6 trial) | **Rejected.** Ghost area −12 %, but ~+9 ms map p95. Branch `claude/see-through-v6-trial`, report section "Rejected trial". |

## 5. Your tasks, in order

### 5.1 Map latency headroom (first: it unblocks everything else)
- Hand-off and render are still Python-heavy. Same-day map p95 has measured up to 74.6 ms on a slow day: over budget.
- **Profile first** (`cProfile` on `TemporalFoveatedMap.integrate` / `render`).
- Candidates:
  - fewer `np.unique` / `searchsorted` passes in `add_missing` and `merge_children`
  - cache annulus masks per lattice offset
- Target: map p95 ≤ 55 ms same day, so a later v6 feature fits under 65 ms.

### 5.2 Ghost clearing, cheaper
- The v6 see-through trial worked (−12 % ghost area) but cost ~9 ms. Retry only after 5.1 frees time.
- Ideas: run it only in the 0–25 m reaction zone; reuse the range image across bands; every 2nd scan.
- Keep rule is unchanged: behind a flag, keep only if same-day map p95 ≤ 65 ms and ghost area drops. Then bump `MAP_VERSION` to 6.

### 5.3 Refinement follow-ups
- Raise far curbs past 11 %: budget is the limit (uncapped reached 13 % on seq 00, but cost +10 ms p95).
- Labeler p95 is 29.5 ms (Person 1's budget 30): lookups also visit the overlay band. Talk to Person 1 before growing patches.

### 5.4 Uniform map for split-screen (for Person 3)
- Person 3 wants a uniform vs foveated split-screen in the viewer. They need a uniform 20 cm map rendered with the **same layer names** as `FoveatedLayers`.
- Agree the call with Person 3 and write it into `docs/INTERFACES.md` before they build on it.

### 5.5 Every change
- `pytest` green.
- `python -m scripts.eval_seams` still flat.
- `python -m scripts.benchmark` timing table in the commit message.
- Bump `MAP_VERSION` when `render()` output changes, update `docs/INTERFACES.md`, and tell Person 1 and Person 3.
- Re-export snapshots for Person 1.

## 6. How the pieces run

```bash
python -m scripts.benchmark                     # triad: uniform / foveated / foveated + model (train 00, test 08)
python -m scripts.eval_seams                    # observed share around ring edges
python -m scripts.eval_temporal                 # fusion: ghost area, stale cells
python -m scripts.export_snapshots --seq data/kitti_long/sequences/00   # frozen maps for Person 1
```

## 7. Rules that bite (`AGENTS.md`)

- **Frames:** sensor (velodyne), camera and world never mix silently. Every transform uses `Tr` / `poses.txt`. `src/preprocess/transforms.py` keeps exact math comments.
- **Unobserved = NaN / unknown, never 0.0.** Far empty cells are unobserved, not holes.
- **2.5D is single-surface per cell.** Do not pretend one height covers a bridge and the road under it.
- **Hand-off must not corrupt history:** copy when missing, never double count, keep history on refine and un-refine.
- **Train 00 / tune 05 / test 08:** never tune a map parameter on seq 08.
- **Sim never feeds your numbers.** `outputs/sim/` scans never enter benchmark, eval or report rows.
- **Commits:** caveman style, human author, no tool attribution. Branch first, merge to `main` on request.
