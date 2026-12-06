# P27 — Planning (`BFS`/`A*`/`world-model-search`) & Counterfactual Reasoning (`ADR-0010`, 2026-12-06)

## Hypothesis

Exact deterministic search (`BFS` and admissible Manhattan-heuristic `A*`), batched uncertainty-aware world-model search (`world-model-search` over `world-model-v1`), and a structured counterfactual action/state-intervention API (`compare_counterfactual_actions`, `compare_counterfactual_intervention`) can solve unseen `gridworld-v1` layouts cleanly, beat empirical `random-walk` / `random` / `copy-state` baselines with paired 95% bootstrap CI `> 0`, quantify and mitigate model-induced failures via calibrated rollout confidence gating (`tau = 0.70` vs `tau = 0.00`) on controlled `world-jepa-v1` (including long-horizon `L >= 10` key-door stress layouts), and enforce `100%` `provenance: "simulation"` and `verified: False` on all neural predictions before ground-truth `GridWorldEnv` verification.

## Git / Environment & Freeze Provenance

- **Phase & Experiment ID:** `P27` | `P27-PLANNING-V1`
- **Authority & Plans:** [`ADR-0010`](../decisions/ADR-0010-planning-and-counterfactual-reasoning.md) | [`P27-planning-and-counterfactual-reasoning.md`](../phase-plans/P27-planning-and-counterfactual-reasoning.md) | [`P27-IMPLEMENTATION-PLAN.md`](../phase-plans/P27-IMPLEMENTATION-PLAN.md)
- **Hardware / Runtime:** AMD Radeon RX 7900 GRE (`gfx1100`), `PyTorch 2.12.0+rocm10.0.0`, `HIP 7.15.26333` inside pinned `docker compose` ROCm container (`configs/environments/rocm.yaml`)
- **Frozen Upstream `P26` Assets Preserved (zero retraining, verified byte-for-byte identical after `TEST`):**
  - `data/world/gridworld-v1/manifest.json`: `sha256: 486ffaa3c81d297576abb4f3904a9aa946d5b8c87f002809f6323424af001e95` (`source_overlap_with_train: false`)
  - `data/world/gridworld-v1/validation_eval.npz` (`64` unseen layouts): `sha256: 80a15b788e3ceab7fe1c25abacd41701bf48ded12c3f66123422d968af538309`
  - `data/world/gridworld-v1/test.npz` (`128` frozen unseen layouts): `sha256: ce64dbabd6175f46f4644abfda16831307c6d9a8bed6ec147a2ea4be2956257e`
  - `artifacts/world/world-model-v1/checkpoint.pt`: `sha256: c7dca7988bd2f140d619782bc063ba86bea118dfe7b3785b48e7a7f35e8e8385`
  - `artifacts/world/world-model-v1/calibrator.json`: `sha256: dad9444c448c390864b43eaf17e1a5738de43ff77e608ff154a415ce694a06da`
  - `artifacts/world/world-jepa-v1/checkpoint.pt`: `sha256: 3308277908fb23e269efed40cb9a0d267c92d9b5fdbbe61ceca4a1fc5516f7b8`
  - `artifacts/world/world-jepa-v1/calibrator.json`: `sha256: d6c75c06965795577e4410f4c09f5c6fb6344eb67de3804e9142fc1fd6f21ccd`
  - `artifacts/world/rollout-eval-test.json`: `sha256: 69e797fbc794fc3211734d24f9823504f9ab756c19011ea1430ba3e8c4b666e4`

## Planning Config & Artifact Hashes

- **Config (`configs/planning/gridworld-plan-v1.yaml`):** `max_steps = 24`, `max_expansions = 6000`, `beam_width = 12`, `min_plan_confidence (tau) = 0.70`, `verify_goal_rollout = true`, `random_walk_seed = 1337`, `stress_min_bfs_steps = 10` (`32` val @ `seed=10001`, `64` test @ `seed=20002`, zero overlap with `gridworld-v1`), `bootstrap_seeds = [1337, 2027, 31415]`, `bootstrap_iterations = 1000`.
- **Generated Reports:**
  - `artifacts/planning/plan-eval-validation.json` (`sha256: 5c2d6fe845260fd4561396ead747a97ac18247eb825c904aa7df102d7b136e6f`)
  - `artifacts/planning/plan-eval-bfs-test.json` (`sha256: b7ecd538cc34f1d34daad6ae81f355eb2d52135e8d8782179fe685c87cdca969`)
  - `artifacts/planning/plan-eval-astar-test.json` (`sha256: af02c5e0018034963c6bea304b3352cb92bd406ef7c21ee021203160f66f9cef`)
  - `artifacts/planning/plan-eval-test.json` (`sha256: fdad6ffa21b642efd9f5a8a5300503e6eeb3842effe10118e6a0d857f691b4b9`)
  - `artifacts/planning/counterfactual-eval-test.json` (`sha256: 9162680e6044afb95f1d2a4a95e19ff356ed4d8e16380bb904a99cebc487b3b5`)

## Commands Executed

```bash
# 1. Validation lock on validation_eval (64 unseen layouts, 32 stress layouts, 128 counterfactual pairs)
docker compose run --rm hai python -m hai.cli.main plan evaluate \
  --planner all --environment gridworld --split validation \
  --config configs/planning/gridworld-plan-v1.yaml \
  --include-counterfactual --require-real-checkpoints

# 2. Single frozen TEST evaluation after locking hyperparameters on VALIDATION
docker compose run --rm hai bash -c "\
  python -m hai.cli.main plan evaluate --planner bfs --environment gridworld --split test --config configs/planning/gridworld-plan-v1.yaml && \
  python -m hai.cli.main plan evaluate --planner astar --environment gridworld --split test --config configs/planning/gridworld-plan-v1.yaml && \
  python -m hai.cli.main plan evaluate --planner all --environment gridworld --split test --config configs/planning/gridworld-plan-v1.yaml --include-counterfactual --require-real-checkpoints && \
  python -m hai.cli.main plan counterfactual --config configs/planning/gridworld-plan-v1.yaml --split test --require-real-checkpoints"
```

## `VALIDATION` Results (`validation_eval`, `64` Unseen Layouts + `32` Stress Layouts + `128` Counterfactual Pairs)

| Planner / Variant | `Real Success` | `Selective` | `Coverage` | `Opt Ratio` | `MIF Rate` | `Hazard Rate` | `Mean Exp` | `Median / p95 ms` |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `bfs` (`exact_simulator`) | 100.00% | 100.00% | 100.00% | 1.000 | 0.00% | 0.00% | 18.19 | `0.86` / `3.38` |
| `astar` (`exact_simulator`) | 100.00% | 100.00% | 100.00% | 1.000 | 0.00% | 0.00% | **4.48** | `0.36` / `0.76` |
| `random-walk` (`seed=1337`) | 28.13% | 28.13% | 100.00% | 3.667 | 0.00% | 25.00% | 16.47 | `0.16` / `0.18` |
| **`world-model-v1` (`tau=0.70`)** | **100.00%** | **100.00%** | **100.00%** | **1.000** | **0.00%** | **0.00%** | 14.83 | `15.29` / `81.25` |
| `world-jepa-v1` (`tau=0.70` / `0.00`) | 100.00% | 100.00% | 100.00% | 1.000 | 0.00% | 0.00% | 14.81 / 15.06 | `10.65` / `60.09` |
| **Stress (`L>=10`, `n=32`): `world-model-v1`** | **100.00%** | **100.00%** | **100.00%** | **1.027** | **0.00%** | **0.00%** | 93.75 | `52.81` / `90.63` |
| Stress (`L>=10`): `world-jepa-v1` (`tau=0.00`) | 12.50% | 12.50% | 100.00% | 1.000 | 9.38% (`3/32`) | 0.00% | 89.06 | `43.04` / `78.13` |
| Stress (`L>=10`): `world-jepa-v1` (`tau=0.70`) | 15.63% | **83.33%** | 18.75% | 1.083 | **3.13% (`1/32`)** | 0.00% | 75.03 | `43.00` / `70.78` |

- **Validation counterfactuals (`128` pairs, balanced `64` A / `64` B):** `world-model-v1` **`100.00%`** (`reward_delta_mae = 0.0225`, `terminal_delta_acc = 100.00%`), `world-jepa-v1` `100.00%`, `majority-class` `50.00%`, `random` `43.75%`, `copy-state` `1.56%`.
- **Validation lock:** `beam_width = 12` and `min_plan_confidence = 0.70` cleared all 4 `ADR-0010` gates on `validation` and were locked prior to touching frozen `TEST`.

## Frozen `TEST` Results (`128` Unseen Layouts + `64` Long-Horizon Stress + `256` Counterfactual Pairs)

Bootstrap: `seeds = [1337, 2027, 31415]`, `1,000` iterations (`percentile-95`).

### 1. Standard Frozen `TEST` Planning (`128` Unseen Layouts)

| Planner / Variant | `Real Success` (95% CI) | `Selective` | `Acted Prec` | `Coverage` | `Opt Ratio` | `MIF Rate` | `Hazard` | `Mean Exp` | `Median / p95 ms` | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `bfs` (`exact_simulator`) | **100.00%** [1.000, 1.000] | 100.00% | 100.00% | 100.00% | **1.000** | 0.00% | 0.00% | 23.26 | `1.14` / `4.03` | — |
| `astar` (`exact_simulator`) | **100.00%** [1.000, 1.000] | 100.00% | 100.00% | 100.00% | **1.000** | 0.00% | 0.00% | **6.44** | `0.45` / `1.29` | — |
| `random-walk` (`seed=1337`) | 24.22% [0.172, 0.320] | 24.22% | 100.00% | 100.00% | 4.089 | 0.00% | 32.81% | 16.05 | `0.15` / `0.18` | — |
| **`world-model-v1` (`tau=0.70`)** | **99.22%** [0.977, 1.000] | **99.22%** | **99.22%** | **100.00%** | **1.000** | **0.78%** (`1/128`) | **0.00%** | 18.89 | `18.62` / `60.80` | `92.79 MB` |
| `world-model-v1` (`tau=0.00`) | 99.22% [0.977, 1.000] | 99.22% | 99.22% | 100.00% | 1.000 | 0.78% (`1/128`) | 0.00% | 18.89 | `10.96` / `21.35` | `92.79 MB` |
| `world-jepa-v1` (`tau=0.70`) | 98.44% [0.961, 1.000] | **100.00%** | **100.00%** | 98.44% | 1.003 | **0.00%** (`0/128`) | 0.00% | 18.98 | `12.65` / `52.72` | `94.78 MB` |
| `world-jepa-v1` (`tau=0.00`) | 99.22% [0.977, 1.000] | 99.22% | 100.00% | 100.00% | 1.003 | 0.00% (`0/128`) | 0.00% | 19.49 | `12.18` / `31.71` | `94.78 MB` |

- **Paired 95% Bootstrap CI (`world-model-v1` vs `random-walk`):** **`+75.00 pp`** `[+67.19 pp, +82.81 pp]` (`> 0`).
- **Standard `TEST` `world-jepa-v1` (`tau=0.70` vs `tau=0.00`):** `+0.78 pp` `selective_goal_success_rate` (`100.00%` [`126/126`] vs `99.22%` [`127/128`]; `1.56%` clean abstention).

### 2. Long-Horizon Key-Door `TEST` Stress Suite (`64` Disjoint Layouts, `L >= 10`, `seed=20002`)

| Planner / Variant | `Real Success` (95% CI) | `Selective` | `Acted Prec` | `Coverage` | `Opt Ratio` | `MIF Rate` | `Mean Exp` | `Median / p95 ms` |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `bfs` (`exact_simulator`) | 100.00% | 100.00% | 100.00% | 100.00% | 1.000 | 0.00% | 136.73 | `8.21` / `21.04` |
| `astar` (`exact_simulator`) | 100.00% | 100.00% | 100.00% | 100.00% | 1.000 | 0.00% | **41.06** | `2.55` / `7.26` |
| **`world-model-v1` (`tau=0.70`)** | **100.00%** [1.000, 1.000] | **100.00%** | **100.00%** | **100.00%** | **1.011** | **0.00%** (`0/64`) | 78.31 | `45.22` / `70.30` |
| `world-jepa-v1` (`tau=0.00`, blind) | 26.56% [0.156, 0.375] | 26.56% | 77.27% (`17/22`) | 100.00% | 1.059 | 7.81% (`5/64`) | 84.66 | `47.23` / `69.48` |
| **`world-jepa-v1` (`tau=0.70`, gated)** | 18.75% [0.094, 0.281] | **85.71%** (`12/14`) | **85.71%** (`12/14`) | 21.88% | 1.038 | **3.13%** (`2/64`) | 72.73 | `46.34` / `71.76` |

- **Long-horizon `world-jepa-v1` (`tau=0.70` vs `tau=0.00`):** **`+59.15 pp`** `selective_goal_success_rate` (`85.71%` vs `26.56%`), **`+8.44 pp`** `acted_goal_precision` (`85.71%` vs `77.27%`), and **`-4.69 pp`** (`2.5x` ↓) `model_induced_failure_rate` (`3.13%` vs `7.81%`, abstaining cleanly on `78.13%` of uncertain long-horizon latent rollouts).

### 3. Frozen `TEST` Counterfactual Benchmark (`256` Balanced Pairs: `128` Action + `128` Intervention)

| Model / Baseline | `Overall Acc` (95% CI) | `Action Acc` | `Intervention Acc` | `Reward Delta MAE` | `Terminal Acc` | `Provenance / Unverified` | `Median / p95 ms` |
|---|---:|---:|---:|---:|---:|---|---|
| **`world-model-v1`** | **100.00%** [1.000, 1.000] | **100.00%** | **100.00%** | **0.0277** | **99.61%** | `100%` / `100%` | `7.63` / `14.34` |
| `world-jepa-v1` | **100.00%** [1.000, 1.000] | 100.00% | 100.00% | 0.0679 | 98.44% | `100%` / `100%` | `7.09` / `13.22` |
| `majority-class` (`A`) | 50.00% [0.441, 0.563] | — | — | — | — | — | — |
| `random` (`seed=1337`) | 48.44% [0.426, 0.547] | — | — | — | — | — | — |
| `copy-state` | 0.39% [0.000, 0.012] | 0.78% | 0.00% | 1.4622 | 9.38% | `100%` / `100%` | `0.16` / `0.28` |

- **Paired 95% Bootstrap CIs (`world-model-v1`):** **`+51.56 pp`** `[+45.31, +57.42]` vs `random`, and **`+99.61 pp`** `[+98.83, +100.00]` vs `copy-state`.

## Deviations / Observations During Validation

- On initial `validation_eval` testing, `world-jepa-v1` reached `100.00%` even at `tau = 0.0` because `horizon=1` `rollout_batch` re-encoded decoded discrete states at every step, and standard `gridworld-v1` paths are short (median length `4`). To evaluate `LatentJEPAWorldModel` fairly under its true continuous-latent rollout dynamics, `_plan_latent_jepa_search` was added on `validation_eval` alongside a disjoint long-horizon key-door stress suite (`L >= 10`) before freezing config and running `TEST` once.

## Gate Decision

**PASS (`P27 -> passed`, `P28 -> ready`)** — Every `ADR-0010` §4 gate passed on frozen `TEST`:
- [x] **Gate 1 (Exact baselines):** `BFS` and `A*` both achieved `100.00%` (`128/128`) on frozen `TEST`, with `A*` cutting mean node expansions `3.61x` (`6.44` vs `23.26`) at `path_optimality_ratio == 1.000`.
- [x] **Gate 2 (Learned-model planning):** `world-model-search` (`world-model-v1`, `require_real_checkpoints=True`) achieved `99.22%` (`>= 90.0%`), beating `random-walk` (`24.22%`) by `+75.00 pp` (paired 95% CI `[+67.19, +82.81] > 0`), with `path_optimality_ratio = 1.000` (`<= 1.15`) and `model_induced_failure_rate = 0.78%` (`< 5.0%`).
- [x] **Gate 3 (Uncertainty respect):** Calibrated uncertainty gating (`tau = 0.70` vs `tau = 0.00`) on `world-jepa-v1` raised `selective_goal_success_rate` on both standard `TEST` (`100.00%` vs `99.22%`) and long-horizon `TEST` stress layouts (`85.71%` vs `26.56%`, `+59.15 pp`), cutting long-horizon `model_induced_failure_rate` `2.5x` (`3.13%` vs `7.81%`).
- [x] **Gate 4 (Counterfactuals & provenance):** Counterfactual branch ranking reached `100.00%` (`256/256 >= 90.0%`, paired CI `[+45.31, +57.42] > 0` vs `48.44%` random), with `100.00%` `provenance == "simulation"` and `verified == False` on every learned prediction.

## Next Action

Unlock `P28` (`Compute-aware reinforcement learning orchestration`, `state=ready`) to complete Milestone M7 and begin Milestone M8.
