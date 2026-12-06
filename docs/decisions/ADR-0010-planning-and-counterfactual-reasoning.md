# ADR-0010: Exact Search, Uncertainty-Aware World-Model Planning, & Counterfactual Reasoning (`P27`)

## Status

Accepted — Executed (`2026-12-06`). Extends [ADR-0003](ADR-0003-evaluation-before-multimodality.md), [ADR-0008](ADR-0008-unified-multimodal-routing-and-orchestration.md), and [ADR-0009](ADR-0009-world-model-and-horizon-rollouts.md) to complete **Milestone M7 (Predictive Intelligence)** with exact `BFS`/`A*` (`100.00%`, `A*` `3.61x` fewer expansions), `world-model-search` (`world-model-v1`, `99.22%` frozen `TEST` goal success, `0.78%` model-induced failures, `1.000` optimality), calibrated uncertainty protection on native continuous-latent `world-jepa-v1` (standard `TEST` + `64`-layout `L >= 10` key-door stress suite), and `100.00%` (`256/256`) frozen `TEST` counterfactual branch-ranking accuracy; promotes `P27 -> passed` and unlocks `P28 -> ready`.

*(Validation note: `world-jepa-v1` achieved `100.00%` on short 4-step `validation_eval` layouts even in native continuous latent space, so `evaluate_planning` pairs standard `gridworld-v1` splits with a disjoint `L >= 10` key-door stress suite—`32` validation @ `seed=10001`, `64` test @ `seed=20002`—and native latent beam rollouts for `LatentJEPAWorldModel` to quantify multi-step latent uncertainty cleanly.)*

## Context

`P00`–`P26` are now `passed`: `data/world/gridworld-v1/` provides strictly layout-disjoint BFS-solvable `8x8` maps (`64` `validation_eval` + `128` frozen `TEST`), `world-model-v1` (`GridWorldTransitionNet`, `99.61%` exact at `H=10`, `ECE=0.0019`) and controlled `world-jepa-v1` (`LatentJEPAWorldModel`, `89.06%` exact at `H=10`, `ECE=0.0108`) are frozen with verified SHA-256 sidecars, and `src/hai/planning/` is currently an empty stub (`__init__.py`).

Under `MASTER_RUNBOOK.md` §10 and [P27-world-plan](../phase-plans/P27-planning-and-counterfactual-reasoning.md):
1. Deterministic search baselines (`BFS`, `A*`) must be established before learned-model planning or RL (`P28`);
2. Every plan found in the learned world model must be verified by executing it in the exact simulator (`GridWorldEnv`) to separate real goal achievement from model-induced failures;
3. Predicted futures and counterfactuals must respect calibrated rollout uncertainty and preserve explicit `provenance: "simulation"` / `verified: False` metadata.

## Decision

Implement `P27` in `src/hai/planning/` over the frozen layout-disjoint `gridworld-v1` splits (`validation_eval` `64` layouts, frozen `TEST` `128` layouts) with zero external downloads:

### 1. Exact Simulator Search Baselines (`src/hai/planning/search.py`, pure Python + NumPy)
- Implement instrumented exact `BFS` (`plan_bfs`), admissible `A*` (`plan_astar`, heuristic = Manhattan distance to `goal` over `GridWorldEnv` `step_state`), and `random-walk` baseline (`plan_random_walk`).
- Canonical compact state deduplication (`wall`/non-agent/non-object hash reuse) guarantees optimal finite-step solutions on all BFS-solvable layouts.
- Record `goal_success_rate`, optimal `path_length`, `node_expansions`, `elapsed_ms` (`median` / `p95`), and `provenance: "exact_simulator"`.
- Also expose `execute_plan_in_env(initial_state, actions, max_steps=...)` returning exact ground-truth terminal outcome (`goal_reached`, `hazard_hit`, `steps_taken`, `total_reward`, `final_state`) to audit every learned-model plan.

### 2. Uncertainty-Aware Batched World-Model Search (`src/hai/planning/world_search.py`)
- Implement `world-model-search` using batched beam / best-first search over `WorldModelSimulator.rollout_batch(states, actions)` (`horizon=1` frontier batching per depth step, keeping 128-map evaluation fast on ROCm without per-node launch bottlenecks).
- **Calibrated uncertainty gating (`tau`):** Track cumulative calibrated rollout probability along each search trajectory. When enabled (`tau > 0`, tuned on `validation_eval`), branches dropping below `tau`, violating `validate_state_invariants`, or hitting a predicted `hazard` are pruned; if no safe goal-reaching trajectory clears `tau`, the planner returns `status="abstain"` cleanly rather than acting blindly on an uncertain hallucinated path.
- Evaluate both `world-model-v1` (`99.61%` exact `H=10`) and imperfect `world-jepa-v1` (`89.06%` exact `H=10`) with uncertainty gating active (`tau > 0`) vs disabled (`tau = 0.0`) so model-induced failures and uncertainty protection are measured empirically.
- Measure against ground-truth `execute_plan_in_env`:
  - `real_goal_success_rate` (executed in `GridWorldEnv`),
  - `selective_goal_success_rate` (among non-abstained plans) and `coverage` / `abstention_rate`,
  - `path_optimality_ratio` (`executed_steps / optimal_bfs_steps` on solved layouts),
  - `model_induced_failure_rate` (simulator predicted goal reached, real execution failed or hit hazard),
  - `hazard_collision_rate`, `predicted_vs_executed_agreement_rate`, `node_expansions`, search latency (`median` / `p95` ms), peak ROCm VRAM, and `provenance: "simulation"`.

### 3. Counterfactual Reasoning API (`src/hai/planning/counterfactual.py`)
- Expose two structured APIs over `WorldModelSimulator` (or compatible simulator protocol):
  1. `compare_counterfactual_actions(state, action_seq_a, action_seq_b, simulator)` — compares two candidate action sequences from the same starting state (`outcome_a` vs `outcome_b`, predicted reward delta, predicted terminal delta, and minimum branch calibrated confidence);
  2. `compare_counterfactual_intervention(state, modified_state, action_seq, simulator)` — compares running the same actions under an intervened initial state (e.g., removing `key`, adding/removing `wall` or `box`) vs factual `state`.
- Enforce `provenance: "simulation"`, `source_type: "world_model_prediction"`, `verified: False`, and `checkpoint_sha256` on every branch and delta returned.
- Evaluate counterfactual branch-outcome ranking accuracy on unseen `validation_eval` and frozen `TEST` counterfactual pairs (optimal vs hazard/suboptimal action sequence + key/wall intervention pairs) against exact `GridWorldEnv` ground truth and empirical random (`50%`) / `copy-state` baselines.

### 4. Acceptance Gate (`P27 -> passed`, `P28 -> ready`) on Frozen `TEST` (`128` Unseen Layouts)
Promote `P27 -> passed` (and `P28 -> ready`) only when ALL hold on frozen `TEST` (`require_real_checkpoints=True`, `seeds=[1337, 2027, 31415]`, `1,000` bootstrap iterations):
1. **Exact baselines:** `BFS` and `A*` achieve `100.0%` `real_goal_success_rate` across all `128` unseen frozen `TEST` layouts, with `A*` reducing mean node expansions vs `BFS` while maintaining `path_optimality_ratio == 1.000`;
2. **Learned-model planning:** `world-model-search` (`world-model-v1`, `require_real_checkpoints=True`) achieves `>= 90.0%` `real_goal_success_rate` (beating `random-walk` with paired 95% bootstrap CI `> 0`), `path_optimality_ratio <= 1.15`, and `< 5.0%` `model_induced_failure_rate`;
3. **Uncertainty respect & imperfect-model stress test:** Controlled comparison on `world-jepa-v1` (`tau > 0` vs `tau = 0.0`) quantifies `model_induced_failure_rate` and proves calibrated uncertainty gating achieves strictly higher `selective_goal_success_rate` (or strictly lower `hazard_collision_rate` / `model_induced_failure_rate`);
4. **Counterfactual accuracy & provenance:** Counterfactual branch ranking achieves `>= 90.0%` exact outcome-ranking accuracy on unseen `TEST` pairs (vs `50%` random), and `100%` of learned predictions carry `provenance == "simulation"` and `verified == False`.

### 5. Stable `P27` CLI Contract (Lazy `torch` Discipline Preserved)
Add `hai plan` commands to `src/hai/cli/main.py` matching [P27-planning-and-counterfactual-reasoning.md](../phase-plans/P27-planning-and-counterfactual-reasoning.md) (keeping pure-Python `bfs`/`astar`/`random-walk` free of `torch` imports so CPU hosts run them directly):
- `hai plan evaluate --planner bfs --environment gridworld` (`--split validation|test`, `--config`)
- `hai plan evaluate --planner astar --environment gridworld`
- `hai plan evaluate --planner world-model-search --environment gridworld` (`--model-dir`, `--jepa-dir`, `--require-real-checkpoints`)
- `hai plan counterfactual --config configs/planning/gridworld-plan-v1.yaml --split validation|test`

## Alternatives Considered

1. **Unbatched scalar tree search (`sim.step()` per node):** Rejected; per-node ROCm kernel launches across 128 maps would inflate runtime needlessly compared to batched `rollout_batch` frontier expansion.
2. **MCTS without uncertainty gating:** Rejected unless uncertainty pruning is integrated; `P27` specifically tests respecting learned-model uncertainty (`ADR-0010` §2), and batched beam/best-first search gives deterministic, reproducible expansions matching `BFS`/`A*` comparisons cleanly (MCTS/trajectory rollouts can still build cleanly alongside in `P28`).
3. **Evaluating only near-perfect `world-model-v1` without imperfect-model stress testing:** Rejected; `world-model-v1` (`99.61%`) rarely errs, so pairing it with controlled `world-jepa-v1` (`89.06%`) turns imperfect-model failure modes and uncertainty gating into a genuine scientific test.

## Consequences

- **Positive:** Completes **Milestone M7 (Predictive Intelligence)** with exact search baselines, uncertainty-aware neural planning verified in ground-truth simulation, quantified model-induced failures, and a counterfactual API ready to inform `P28` (`Compute-aware RL orchestration`).
- **Negative / Cost:** Adds ~4 modules under `src/hai/planning/`, unit tests in `tests/unit/test_planning.py`, and fast ROCm evaluation runs over 64 validation + 128 frozen test layouts (zero new neural weight training needed).

## Evidence & References

- [MASTER_RUNBOOK.md §10: World Model & Planning Boundary](../../MASTER_RUNBOOK.md#10-world-model-and-planning-boundary)
- [ADR-0009: World Model & Multi-Horizon Rollouts](ADR-0009-world-model-and-horizon-rollouts.md)
- [P27 Phase Plan](../phase-plans/P27-planning-and-counterfactual-reasoning.md)
- [P27 Implementation Plan](../phase-plans/P27-IMPLEMENTATION-PLAN.md)
