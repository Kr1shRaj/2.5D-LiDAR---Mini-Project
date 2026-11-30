# Person 3 guide — Corridor, replay viewer and simulation demo lead

You own what turns the map into a decision and a picture: the candidate corridor check, the replay export,
the browser viewer (2D + 3D) and the simulation demo. This guide is standalone.

## 1. Project in one paragraph

KITTI LiDAR scans (~120k points, 10 Hz) become a **foveated 2.5D elevation map** fused over time (Person 2).
Person 1's model labels cells as candidate hazards (traversable / potentially hazardous / obstacle / unknown).
You score 15 constant-curvature driving arcs on those labels (**candidate corridor check**: clear / caution / blocked),
export every scan to a replay, and show it in a browser viewer. A separate **SIMULATION DEMO (NON-BENCHMARK)**
lets a virtual car follow the picked arc on a synthetic road.

Research prototype: the real system never steers, plans for, or controls a vehicle, and nothing predicts collisions (`AGENTS.md`).

## 2. Ownership

| You own | You read only (ask the owner) |
|---|---|
| `src/planning/corridor.py` | `src/mapping/`, `src/temporal/`, `src/preprocess/` — Person 2 |
| `scripts/eval_corridor.py`, `scripts/find_corridor_events.py` | `scripts/benchmark.py`, `scripts/eval_seams.py`, `scripts/eval_temporal.py` — Person 2 |
| `scripts/export_replay.py`, `src/viz/replay.py` (format `fovreplay-1`, `fovpoints-1`) | `src/models/`, `scripts/train_hazard.py`, model files — Person 1 |
| `viewer/` (incl. `viewer/vendor/`, `viewer/README.md`) | `src/config.py` thresholds and bands: joint, all three agree |
| `src/sim/`, `scripts/run_sim.py`, `docs/SIM_DEMO.md`, `tests/test_sim.py` | |
| `docs/INTERFACES.md` section 4 (corridor input) | |

You **use** Person 2's `TemporalFoveatedMap` (`integrate`, `render`, `fov.bands`, `logodds` layer) and Person 1's
`HazardLabeler`. Never reach into their internals; if you need a new map field or label, ask for it as a new layer / API.

## 3. Latency budget (p95 per scan, seq 08 test, 100 ms total)

| Part | Owner | Budget | Last measured |
|---|---|---|---|
| map integrate + render | Person 2 | 65 ms | 50.0 median / 59.2 p95 (map v5) |
| hazard labeler | Person 1 | 30 ms | 24.8 / 29.5 (tuned model) |
| corridor check | **you** | **5 ms** | 3.68 / 4.42 |

Viewer frame rate is browser speed, not pipeline speed. Never quote it as a latency number.

## 4. Done so far

| Item | Result |
|---|---|
| Corridor check | 15 arcs, radius ≥ 10 m, 20 m long, 2.2 m footprint. Obstacle must be a cluster (≥ 4 probes within 1 m) **and** have map evidence (log-odds > 0). Unseen never counts as free. |
| Corridor benchmark (seq 08 test) | Verdict agreement 87.2 % with Person 1's tuned model, strict false clear 0.4 %, driven arc blocked 1.9 %. `min_hits` = 4 chosen on seq 00 (train) only. |
| Decision metric | Foveated vs uniform: arc verdicts same 95.2 %, picks within 1 arc 91.4 %, pick regret 0.66 m vs 0.71 m (58 scans). Report section "Corridor decision". |
| Viewer v2 | 2D map + 3D chase tab (Three.js 0.160.0 vendored), raw points, scene picker (`outputs/replay/index.json`), verdict card, live / reference / driver strip, ghost-clear flash, refined-patch outline, event keys N / P. |
| Multi-turn replay | seq 08 2400–2699 (3 turns, test seq) in `data/kitti_demo/`, so benchmark slices stay unchanged. Last export: 41 corridor events, total median 73.3 / p95 97.5 ms. |
| Simulation demo | Raycast synthetic street, 64-beam LiDAR, closed loop drive / creep / stop. Last run: 669 scans, 0 contacts, 0 off-road (simulation demo, not a result). `docs/SIM_DEMO.md`. |

## 5. Your tasks, in order

### 5.1 Keep the corridor honest
- The reference is a dense stack of scans i−5..i+5 (~1 s). A whole-slice stack smeared moving cars along the lane and blocked 83–97 % of arcs. Keep the window short.
- **Sanity row:** "reference blocks driven arc" must stay ~0 % on test (0.0 % on seq 08, 22.4 % on noisier seq 00). If it rises, fix the reference before trusting any corridor number.
- **Known weakness:** 30.8 % of reference-blocked arcs come out CAUTION live, not BLOCKED. Missed block, not false clear. Look at those scans in the viewer (strip row 2 red, row 1 orange) before tuning.
- Tune only on seq 00 (train) or seq 05 (validation). Final numbers on seq 08 only.

### 5.2 Corridor with model-only labels
- Person 1's tuned model cut model-only driven-arc blocks 62.3 % → 39.6 %. The evidence gate (log-odds > 0) still carries the safety load.
- Try spatial smoothing of labels along the arc (e.g. a cluster must hold over 2 consecutive probes along the arc). Measure false clear first: it must not rise.

### 5.3 Viewer follow-ups
- **Split-screen uniform vs foveated:** needs a uniform map export with the same layer names. Agree the API with Person 2 first (their task 5.4), then add an additive replay field (old replays must still load).
- **Replay size:** seq 08 replay is 131 MB gzip + 36 MB points. Try float16 for heights, or only changed cells per frame. Keep the format additive or bump `fovreplay-2` and keep a reader for `-1`.
- Re-export the replay whenever Person 1 ships a model (`--model <path>`) or Person 2 bumps `MAP_VERSION`.

### 5.4 Simulation demo upkeep
- Keep every sim frame badged **SIMULATION DEMO (NON-BENCHMARK)** and every sim output `"synthetic": true`.
- New scenes (e.g. a parked car half in lane, a pedestrian crossing) go in `src/sim/world.py` with tests in `tests/test_sim.py`.
- Sim uses the same map, model and corridor code, unchanged. Never add sim-only branches inside `src/mapping/`, `src/temporal/`, `src/models/` or `src/planning/`.

### 5.5 Every change
- `pytest` green.
- `python -m scripts.eval_corridor`: corridor ms and verdict table in the commit message.
- Viewer: open both scenes, both tabs, no console errors.

## 6. How the pieces run

```bash
python -m scripts.eval_corridor                 # corridor vs short-window reference, seq 08 test (+ decision metric)
python -m scripts.eval_corridor --seq data/kitti_long/sequences/00 --tune   # min_hits sweep, TRAIN only
python -m scripts.find_corridor_events          # frames where straight is blocked and another arc is a candidate
python -m scripts.export_replay --test data/kitti_demo/sequences/08 --scene "seq 08 2400-2699 · 3 turns (test)"
python -m scripts.run_sim                       # SIMULATION DEMO, ~4 min
python -m http.server 8000 --bind 127.0.0.1     # open http://127.0.0.1:8000/viewer/ (T = 2D / 3D)
```

## 7. Rules that bite (`AGENTS.md`)

- **Frames:** arcs live in the velodyne frame and move to world only through `T_world_velo` in `probes_to_world`. The 2D viewer flips y in one function only (`worldToScreen`).
- **Unobserved = NaN / unknown, never 0.0.** Unseen is never free in the corridor check.
- **Viewer is a pure consumer:** never imports or calls `src/`. Vendored JS is never edited by hand.
- **Wording:**
  - Say "candidate corridor check".
  - Never "obstacle avoidance", "steering", "path planning" or "collision avoidance" for the real system.
  - The KITTI car really drove; nothing was steered. Sim is "demo steering of a virtual car in a synthetic scene".
- **Sim numbers are never results.** Never in `docs/REPORT.md` metrics, benchmark, eval or training data.
- **Commits:** caveman style, human author, no tool attribution. Branch first, merge to `main` on request.
