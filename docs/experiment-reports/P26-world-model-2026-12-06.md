# P26 — World Model (`world-model-v1`), Multi-Horizon Rollouts, & Controlled JEPA Comparison (`ADR-0009`, 2026-12-06)

## Hypothesis

A scratch-trained action-conditioned 2D residual CNN transition model (`GridWorldTransitionNet`, `world-model-v1`, `< 1.5M` params) trained with multi-step Straight-Through Estimator (`STE`) rollout consistency on strictly layout-disjoint `gridworld-v1` trajectories can beat empirical `copy-state`, `naive-kinematics`, and `TRAIN`-fitted `linear-transition` baselines across horizons `H ∈ {1, 2, 5, 10}` (paired 95% bootstrap CI `> 0`), reach `>= 95.0%` `exact_state_acc@1`, `>= 80.0%` `exact_state_acc@10`, and `< 1.0%` `illegal_state_rate@1` on unseen frozen `TEST` layouts, enforce `100%` `provenance: "simulation"`, and benchmark fairly against a controlled latent/JEPA variant (`LatentJEPAWorldModel`, `world-jepa-v1`).

## Git / Environment & Freeze Provenance

- **Phase & Experiment IDs:** `P26` | `P26-WORLD-MODEL-V1` (retained) & `P26-WORLD-JEPA-V1` (controlled comparison)
- **Authority & Plans:** [`ADR-0009`](../decisions/ADR-0009-world-model-and-horizon-rollouts.md) | [`P26-world-model.md`](../phase-plans/P26-world-model.md) | [`P26-IMPLEMENTATION-PLAN.md`](../phase-plans/P26-IMPLEMENTATION-PLAN.md)
- **Hardware / Runtime:** AMD Radeon RX 7900 GRE (`gfx1100`), `PyTorch 2.12.0+rocm10.0.0`, `HIP 7.15.26333` inside pinned `docker compose` ROCm container (`configs/environments/rocm.yaml`)
- **Frozen Upstream Assets Preserved:** All `P25` & Stage 1–3 artifacts in `P26-IMPLEMENTATION-PLAN.md §0` verified byte-for-byte identical after `TEST` (`router-v4`: `52dd65b8...`, `calibrator-v4`: `de009297...`, `multimodal-routing-v1` manifest: `4de06e30...`, `multimodal-routing-test.json`: `36102edb...`).

## Data, Model Configs, and Artifact Hashes

- **Dataset (`gridworld-v1`, zero external downloads):** `data/world/gridworld-v1/manifest.json` (`sha256: 486ffaa3c81d297576abb4f3904a9aa946d5b8c87f002809f6323424af001e95`, `source_overlap_with_train: false`, `rollout_steps: 14`, `trajectories_per_layout: 6`, BFS-solvability verified on 100% of layouts):
  - `train`: `512` layouts (`3,072` trajectories, `43,008` transitions, `sha256: 7fdb68f099697f5dd2721cce29788be33b7c4fc18fe5eff754588b793d04065b`)
  - `validation_cal`: `64` layouts (`384` trajectories, `5,376` transitions, `sha256: 0aa42e131d97d2a9e3e073845b1a69452c29764076364e9d5df88cbfc0616946`)
  - `validation_eval`: `64` layouts (`384` trajectories, `5,376` transitions, `sha256: 80a15b788e3ceab7fe1c25abacd41701bf48ded12c3f66123422d968af538309`)
  - `test` (frozen): `128` layouts (`768` trajectories, `10,752` transitions, `sha256: ce64dbabd6175f46f4644abfda16831307c6d9a8bed6ec147a2ea4be2956257e`)
  - Recorded `gridworld-v1` physics events across all splits: `move: 24,920`, `wall_bump: 11,520`, `terminal_absorbed: 11,358`, `stay: 6,867`, `box_blocked: 3,604`, `door_blocked: 2,415`, `key_pickup: 981`, `hazard: 914`, `box_push: 866`, `goal: 827`, `door_unlock: 240`.
- **Models (`initialization: random`, `seed: 1337`):**
  - `configs/models/world.yaml` (`world-model-v1`, `1,037,194` params): `checkpoint.pt` (`sha256: c7dca7988bd2f140d619782bc063ba86bea118dfe7b3785b48e7a7f35e8e8385`), `calibrator.json` (`sha256: dad9444c448c390864b43eaf17e1a5738de43ff77e608ff154a415ce694a06da`, `temperature` on `validation_cal`)
  - `configs/models/world-jepa.yaml` (`world-jepa-v1`, `723,850` trainable / `962,250` total params): `checkpoint.pt` (`sha256: 3308277908fb23e269efed40cb9a0d267c92d9b5fdbbe61ceca4a1fc5516f7b8`), `calibrator.json` (`sha256: d6c75c06965795577e4410f4c09f5c6fb6344eb67de3804e9142fc1fd6f21ccd`, `isotonic` on `validation_cal`)
- **Evaluation Reports:**
  - `artifacts/world/rollout-eval-validation.json` (`sha256: 4d43f20b3691cee64547af0122c66cc023ea70b21e02623ded9106f5d3ca289e`)
  - `artifacts/world/rollout-eval-test.json` (`sha256: 69e797fbc794fc3211734d24f9823504f9ab756c19011ea1430ba3e8c4b666e4`)

## Commands Executed

```bash
# 1. Pure-Python offline data generation on host (zero torch imports)
PYTHONPATH=src python3 -m hai.cli.main world generate-gridworld-data --config configs/models/world.yaml --overwrite

# 2. ROCm training & VALIDATION rollout selection inside pinned container
docker compose run --rm hai bash -c \
  "python -m hai.cli.main world train --config configs/models/world.yaml && \
   python -m hai.cli.main world train --config configs/models/world-jepa.yaml && \
   python -m hai.cli.main world evaluate-rollouts \
     --config configs/models/world.yaml --jepa-config configs/models/world-jepa.yaml \
     --horizons 1,2,5,10 --split validation --require-real-checkpoints"

# 3. Single frozen TEST evaluation after locking world-model-v1 on VALIDATION
docker compose run --rm hai python -m hai.cli.main world evaluate-rollouts \
  --config configs/models/world.yaml --jepa-config configs/models/world-jepa.yaml \
  --horizons 1,2,5,10 --split test --require-real-checkpoints
```

## Training Telemetry (`TRAIN` + `validation_cal`)

| Model | Params (Trainable / Total) | Start Loss | Final Loss | Train Time | Peak Train VRAM | Calibrator (`validation_cal`) |
|---|---:|---:|---:|---:|---:|---|
| `world-model-v1` | `1,037,194` / `1,037,194` | `1.8033` | `7.00e-6` | `380.11 s` | `754,615,808` B (`0.70 GiB`) | `temperature` (`ECE=0.0033`, `Brier=0.0032`) |
| `world-jepa-v1` | `723,850` / `962,250` | `1.6047` | `1.46e-3` | `345.72 s` | `577,602,560` B (`0.54 GiB`) | `isotonic` (`ECE=0.0104`, `Brier=0.0207`) |

## `VALIDATION` Results (`validation_eval`, `64` Unseen Layouts / `384` Trajectories)

| Model / Baseline | `Exact@1` | `Exact@2` | `Exact@5` | `Exact@10` | `CellErr@10` | `Illegal@1` | `Cal ECE / Brier` |
|---|---:|---:|---:|---:|---:|---:|---|
| **`world-model-v1` (locked)** | **100.00%** | **100.00%** | **100.00%** | **100.00%** | **0.000000** | **0.00%** | **`0.0075` / `0.0061`** |
| `world-jepa-v1` (ablation) | 99.22% | 99.48% | 97.92% | 86.46% | 0.002380 | 0.00% | `0.0132` / `0.0209` |
| `naive-kinematics` | 70.05% | 50.26% | 23.70% | 5.99% | 0.030436 | 23.96% | `0.1250` / `0.2500` |
| `copy-state` | 31.77% | 23.70% | 11.46% | 7.03% | 0.030477 | 0.00% | `0.3151` / `0.2500` |
| `linear-transition` | 31.77% | 23.70% | 11.46% | 7.03% | 0.030477 | 0.00% | `0.8094` / `0.8057` |

**Validation variant lock:** `world-model-v1` achieved `100.00%` exact state accuracy at all horizons `1, 2, 5, 10` (`+13.54 pp` over `world-jepa-v1` at `H=10`) and was locked as `retained_variant` before evaluating frozen `TEST`.

## Frozen `TEST` Results (`128` Unseen Layouts / `768` Trajectories, `require_real_checkpoints: true`)

Bootstrap: `seeds = [1337, 2027, 31415]`, `1,000` iterations (`percentile-95`).

| Model / Baseline | `H=1` Exact (95% CI) | `H=2` Exact | `H=5` Exact | `H=10` Exact (95% CI) | `Mean Exact` | `CellErr@10` | `Illegal@1` | `Cal ECE / Brier` | `Median / p95 ms` | Peak Eval VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| **`world-model-v1` (retained)** | **100.00%** [1.000, 1.000] | **100.00%** | **99.74%** | **99.61%** [0.991, 1.000] | **99.84%** | **0.000183** | **0.00%** | **`0.0019` / `0.0018`** | `0.105` / `16.442` | `111,948,288` B |
| `world-jepa-v1` (ablation) | 100.00% [1.000, 1.000] | 99.61% | 98.05% | 89.06% [0.868, 0.911] | 96.68% | 0.001147 | 0.00% | `0.0108` / `0.0204` | `0.070` / `1.064` | `112,307,712` B |
| `naive-kinematics` | 69.40% [0.661, 0.728] | 50.52% | 22.92% | 8.20% [0.063, 0.102] | 37.76% | 0.024096 | 28.13% | `0.1224` / `0.2500` | `0.0009` / `0.0009` | — |
| `copy-state` | 37.63% [0.342, 0.409] | 29.17% | 16.28% | 8.98% [0.069, 0.111] | 23.01% | 0.024157 | 0.00% | `0.2699` / `0.2500` | `0.0005` / `0.0005` | — |
| `linear-transition` | 37.63% [0.342, 0.409] | 29.17% | 16.28% | 8.98% [0.069, 0.111] | 23.01% | 0.024157 | 0.00% | `0.7642` / `0.7611` | `0.0273` / `0.0273` | — |

### Frozen `TEST` Paired 95% Bootstrap CIs (`world-model-v1` vs Baselines)

| Horizon | Best Baseline | Delta vs `copy-state` (95% CI) | Delta vs `naive-kinematics` (95% CI) | Delta vs `linear-transition` (95% CI) |
|---:|---|---:|---:|---:|
| `H = 1` | `naive-kinematics` (`69.40%`) | `+62.37 pp` `[+59.11, +65.76]` | **`+30.60 pp`** `[+27.21, +33.85]` | `+62.37 pp` `[+59.11, +65.76]` |
| `H = 2` | `naive-kinematics` (`50.52%`) | `+70.83 pp` `[+67.71, +74.09]` | **`+49.48 pp`** `[+45.83, +52.86]` | `+70.83 pp` `[+67.71, +74.09]` |
| `H = 5` | `naive-kinematics` (`22.92%`) | `+83.46 pp` `[+80.73, +86.07]` | **`+76.82 pp`** `[+73.70, +79.82]` | `+83.46 pp` `[+80.73, +86.07]` |
| `H = 10` | `copy-state` / `linear-transition` (`8.98%`) | **`+90.63 pp`** `[+88.54, +92.71]` | `+91.41 pp` `[+89.45, +93.36]` | **`+90.63 pp`** `[+88.54, +92.71]` |

- **Additional `world-model-v1` `TEST` metrics:** `agent_l1@10 = 0.0052`, `object_acc@10 = 99.61%`, `reward_mae = 0.00068–0.00130`, `done_acc = 99.87%–100.00%`, `illegal_state_rate = 0.00%` at all 4 horizons, `simulation_provenance_rate = 100.00%`.

## Failures / Deviations

- Initial unit test run caught a trajectory-count vs layout-count loop check (`len(split_hashes) < count`) in `generate_gridworld_dataset`, fixed immediately in `WS-1` before generating `gridworld-v1`.
- No training instability, NaN losses, OOMs, or frozen-asset mutations occurred.

## Interpretation

1. **Direct STE state-space transition beats pure latent JEPA on exact discrete rollouts:** `world-model-v1` re-grounds every intermediate rollout step to an exact discrete `{0, 1}` state tensor (trained via Straight-Through Estimator `STE` feedback), preserving `99.61%` exact full-board state accuracy through `H=10`. By contrast, `world-jepa-v1` rolls out purely in continuous latent space (`0.070 ms` median rollout, `~1.5x` faster steady-state than `0.105 ms` and zero intermediate decoding), which achieves `100.00%` at `H=1` and clears all `ADR-0009` gates (`89.06%` at `H=10`), but accumulates `-10.55 pp` drift on exact multi-object state by `H=10`. Under `ADR-0009` complexity discipline, `world-model-v1` is retained and `world-jepa-v1` is preserved as the controlled comparison artifact.
2. **Physics understanding far exceeds trivial/linear baselines:** `naive-kinematics` reaches `69.40%` at `H=1` (while producing `28.13%` illegal wall/box overlaps) and collapses to `8.20%` by `H=10`; `TRAIN`-fitted `linear-transition` averages conflicting action displacements across cells and collapses to `copy-state` (`8.98%` at `H=10`).

## Gate Decision

**PASS (`P26 -> passed`, `P27 -> ready`)** — Every `ADR-0009` §5 gate passed on frozen `TEST`:
- [x] Beats `copy-state`, `naive-kinematics`, and `linear-transition` at every horizon `H ∈ {1, 2, 5, 10}` on `exact_state_acc@H` (`min_paired_ci_low = +0.2721 > 0`) and `cell_error@H`.
- [x] `exact_state_acc@1 = 100.00% >= 95.0%`, `exact_state_acc@10 = 99.61% >= 80.0%`, and `illegal_state_rate@1 = 0.00% < 1.0%`.
- [x] Horizon error curve, held-out `ECE`/`Brier`, controlled JEPA comparison, latency, and peak ROCm VRAM recorded.
- [x] `100.00%` of outputs enforce `provenance == "simulation"` and SHA-256 checkpoint verification.

## Next Action

Unlock `P27` (`Planning and counterfactual reasoning`, `state=ready`) using `WorldModelSimulator` alongside exact `GridWorldEnv` (`solve_bfs` / `A*`) baselines.
