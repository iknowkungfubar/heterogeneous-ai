# Model / System Card: planner-v1 (P27 Planning & Counterfactual Suite)

## Purpose

Exact deterministic search (`BFS`, admissible `A*`), batched uncertainty-aware world-model search (`world-model-search`), and structured counterfactual reasoning (`compare_counterfactual_actions`, `compare_counterfactual_intervention`) over `gridworld-v1` (`P27`, `ADR-0010`). Every learned-model plan and counterfactual prediction is explicitly tagged `provenance: "simulation"` (`verified: False`) and verified against exact `GridWorldEnv` execution (`execute_plan_in_env`).

## Architecture and components

- **Exact Search (`src/hai/planning/search.py`, pure Python + NumPy, zero `torch`):**
  - `plan_bfs`: breadth-first search with compact invariant state keys (`compact_state_key`).
  - `plan_astar`: `f = g + h` search using admissible, consistent Manhattan distance (`gridworld_heuristic`).
  - `plan_random_walk`: seeded non-search empirical baseline.
  - `execute_plan_in_env`: ground-truth `GridWorldEnv` execution verifier (`provenance: "exact_simulator"`, `verified: True`).
- **World-Model Search (`src/hai/planning/world_search.py`):**
  - `WorldSearchPlanner` / `plan_world_model_search`: expands frontier beam states in batched `horizon=1` `rollout_batch` calls per depth step (`world-model-v1`), or native continuous-latent rollouts (`z_t -> predict_latent -> decode`) for `LatentJEPAWorldModel` (`world-jepa-v1`).
  - Applies P26 cumulative rollout calibrators (`world-model-v1` temperature `T = 0.25`, `world-jepa-v1` isotonic), prunes hazards and invariant violations, enforces cumulative calibrated confidence threshold `min_plan_confidence` (`tau = 0.70`), and cleanly returns `status="abstain"` when no safe confident trajectory exists.
- **Counterfactual Reasoning (`src/hai/planning/counterfactual.py`):**
  - `compare_counterfactual_actions` & `compare_counterfactual_intervention`: batched simulation branch evaluation returning outcome summaries, reward/terminal deltas, minimum calibrated branch confidence, `preferred_branch`, and mandatory `provenance: "simulation"` / `verified: False` / `checkpoint_sha256`.

## Upstream learned models & datasets

- **Retained World Model:** `world-model-v1` (`GridWorldTransitionNet`, `1,037,194` params, `checkpoint.pt` `sha256: c7dca7988bd2f140d619782bc063ba86bea118dfe7b3785b48e7a7f35e8e8385`, `calibrator.json` `sha256: dad9444c448c390864b43eaf17e1a5738de43ff77e608ff154a415ce694a06da`)
- **Controlled Comparison Model:** `world-jepa-v1` (`LatentJEPAWorldModel`, `723,850` trainable / `962,250` total params, `checkpoint.pt` `sha256: 3308277908fb23e269efed40cb9a0d267c92d9b5fdbbe61ceca4a1fc5516f7b8`, `calibrator.json` `sha256: d6c75c06965795577e4410f4c09f5c6fb6344eb67de3804e9142fc1fd6f21ccd`)
- **Dataset:** `gridworld-v1` (`data/world/gridworld-v1/manifest.json`, `sha256: 486ffaa3c81d297576abb4f3904a9aa946d5b8c87f002809f6323424af001e95`, `source_overlap_with_train: false`), plus disjoint long-horizon key-door stress suites (`32` validation @ `seed=10001`, `64` test @ `seed=20002`, `L >= 10`).

## Configuration & runtime

- Config: `configs/planning/gridworld-plan-v1.yaml` (`beam_width = 12`, `min_plan_confidence = 0.70`, `max_steps = 24`, `max_expansions = 6000`, `verify_goal_rollout = true`)
- Hardware: AMD Radeon RX 7900 GRE (`gfx1100`), `PyTorch 2.12.0+rocm10.0.0`, `HIP 7.15.26333` (`configs/environments/rocm.yaml`)
- Peak ROCm VRAM: `92,792,832` B (`world-model-v1`), `94,783,488` B (`world-jepa-v1`)
- Host CPU pure-Python CLI (`hai plan evaluate --planner bfs|astar --environment gridworld`) runs with zero `torch` imports.

## Evaluation (Frozen `TEST`, `require_real_checkpoints: true`)

- **Standard `128` unseen `TEST` layouts:**
  - `bfs`: `100.00%`, `23.26` mean expansions, `1.000` optimality, `1.14 ms` median
  - `astar`: `100.00%`, `6.44` mean expansions (`3.61x` ↓ vs `BFS`), `1.000` optimality, `0.45 ms` median
  - `random-walk`: `24.22%`, `32.81%` hazard collisions
  - `world-model-v1` (`tau=0.70`): **`99.22%`** (`127/128`, 95% CI `[0.977, 1.000]`, `+75.00 pp` vs `random-walk`), `1.000` optimality, `0.78%` model-induced failures, `0.00%` hazard collisions, `18.62 ms` median
  - `world-jepa-v1` (`tau=0.70` vs `tau=0.00`): `100.00%` selective (`126/126`, `2` abstentions) vs `99.22%` (`127/128`)
- **Long-horizon key-door `TEST` stress (`64` layouts, `L >= 10`):**
  - `world-model-v1` (`tau=0.70`): **`100.00%`** (`64/64`), `1.011` optimality, `0.00%` model-induced failures
  - `world-jepa-v1`: `tau=0.70` raises `selective_goal_success_rate` from `26.56%` to **`85.71%`** (`+59.15 pp`) and `acted_goal_precision` from `77.27%` to `85.71%`, while cutting `model_induced_failure_rate` `2.5x` (`7.81% -> 3.13%`)
- **Counterfactual benchmark (`256` balanced `TEST` pairs):**
  - `world-model-v1`: **`100.00%`** (`256/256`, `reward_delta_mae = 0.0277`, `terminal_delta_acc = 99.61%`) vs `48.44%` random and `0.39%` `copy-state`

## Known limitations & safety boundaries

- Scoped to discrete `8x8` `gridworld-v1` dynamics; `world-model-v1` still had `1/128` (`0.78%`) high-confidence rare object error on frozen `TEST` and requires exact `GridWorldEnv` verification (`execute_plan_in_env`) before trusting any predicted trajectory.
- Learned latent rollouts (`world-jepa-v1`) degrade on multi-object horizons `L >= 10`, where `tau = 0.70` prevents blind execution via `78.13%` abstention.
- All outputs from `world_search.py` and `counterfactual.py` enforce `provenance == "simulation"` and `verified == False`.
