# 2.5D-LiDAR---Mini-Project
We are building a software-based **foveated 2.5D LiDAR elevation-mapping system** intended to support safer vehicle perception.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest
```

## Report

Full project report with all five phases, architecture and benchmark tables: [`docs/REPORT.md`](docs/REPORT.md).
Team contracts (map ↔ model ↔ corridor, latency budget, data split): [`docs/INTERFACES.md`](docs/INTERFACES.md).
Team guides: [`docs/PERSON_1_GUIDE.md`](docs/PERSON_1_GUIDE.md) (model), [`docs/PERSON_2_GUIDE.md`](docs/PERSON_2_GUIDE.md) (map core), [`docs/PERSON_3_GUIDE.md`](docs/PERSON_3_GUIDE.md) (corridor, viewer, sim demo).

## Layout

- `src/io/` — KITTI / SemanticKITTI loader (`.bin`, `.label`, `calib.txt`, `poses.txt`)
- `src/preprocess/` — range gate, ego box strip, frame transforms
- `src/mapping/` — uniform 2.5D grid (Phase 1), foveated ring-band grid (Phase 2)
- `src/temporal/` — offline reference accumulation, streaming foveated fusion (decay, ghost clearing, hand-off), local terrain
- `src/models/` — 2.5D cell features, geometric safety targets, 4-class labels
- `src/viz/` — top-down elevation + roughness plots, replay frame encoder for the viewer
- `src/planning/` — candidate corridor check (15 arcs scored on the map; reports only, never steers)
- `src/sim/` — **SIMULATION DEMO (NON-BENCHMARK)**: synthetic street, raycast LiDAR, closed-loop virtual car. See [`docs/SIM_DEMO.md`](docs/SIM_DEMO.md)
- `viewer/` — browser replay of the foveated map, 2D + 3D chase tabs (static HTML + JS, reads exported files only). See [`viewer/README.md`](viewer/README.md)
- `tests/` — synthetic tests

## Real data check (KITTI odometry seq 00)

```bash
python scripts/fetch_kitti_slice.py --seq 00 --count 100   # ~190 MB, range-read from KITTI zip
python -m scripts.check_ground                              # near-field ground stats + top-down PNG in outputs/
python -m scripts.build_reference_map                      # dense world-frame reference map + alignment stats
python -m scripts.eval_foveated                            # phase 2: uniform vs foveated memory, latency, error per ring
python -m scripts.eval_preservation                        # phase 2: curb / step / obstacle preservation per ring
python -m scripts.eval_temporal                            # phase 3: streaming fusion vs single scan: coverage, curbs, ghosts, cost
python scripts/fetch_kitti_slice.py --seq 08 --start 1500 --count 100   # test slice (seq 08 frames 0-99 have broken GT poses)
python -m scripts.train_hazard                             # phase 4: hazard classifier, train seq 00, test seq 08
python scripts/fetch_kitti_slice.py --seq 00 --start 0 --count 300 --out data/kitti_long
python scripts/fetch_kitti_slice.py --seq 08 --start 1500 --count 300 --out data/kitti_long
python -m scripts.benchmark                                # phase 5: uniform vs foveated vs foveated + model (train 00, test 08)
python -m scripts.eval_seams                               # map v2: observed share around ring edges (seam check)
python -m scripts.export_snapshots --seq data/kitti_long/sequences/00   # frozen fused maps for model work (docs/INTERFACES.md)
python -m scripts.eval_refine                              # map v5 adaptive refinement variants (seq 00, train)
python -m scripts.profile_map                              # cProfile of map integrate + render
python -m scripts.eval_corridor                            # candidate corridor check vs short-window reference (seq 08 test)
python -m scripts.find_corridor_events                     # frames where straight is blocked and another arc is a candidate
```

## Replay viewer

```bash
python -m scripts.export_replay                            # writes outputs/replay/08_1500-1799/ (~124 MB)
python scripts/fetch_kitti_slice.py --seq 08 --start 2400 --count 300 --out data/kitti_demo   # 3-turn demo slice
python -m scripts.export_replay --test data/kitti_demo/sequences/08 --scene "seq 08 2400-2699 · 3 turns (test)"
python -m scripts.run_sim                                  # SIMULATION DEMO (NON-BENCHMARK) scene, pink badge in viewer
python -m http.server 8000 --bind 127.0.0.1                # open http://127.0.0.1:8000/viewer/
```

KITTI data is CC BY-NC-SA 3.0. Stays in `data/` (git ignored).
