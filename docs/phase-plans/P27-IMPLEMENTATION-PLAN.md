# `P27` Implementation Plan — Exact Search, World-Model Planning, & Counterfactual Reasoning (`ADR-0010`)

**Authority:** `docs/decisions/ADR-0010-planning-and-counterfactual-reasoning.md` (extends `MASTER_RUNBOOK.md` §10, `ADR-0009`, and `docs/phase-plans/P27-planning-and-counterfactual-reasoning.md`)  
**Scope:** Complete `P27` (`Planning and counterfactual reasoning`, `state=ready`) cleanly in `src/hai/planning/` over the frozen layout-disjoint `gridworld-v1` datasets and `P26` world-model checkpoints so `P28` (`Compute-aware reinforcement learning orchestration`) and Milestone M7 can legally unlock.  
**Verification Policy:** `.agents/rules/verification.md` (run `audit` in `MODE: BASELINE` before edits; run `make check`, `python3 scripts/verify-scaffold.py`, `sha256sum -c SHA256SUMS.txt --quiet`, and post-edit `audit` with exact `EXPECTED_FILES` before every commit).

---

## 0. Frozen Upstream `P26` Assets (DO NOT Retrain or Overwrite)

Reuse these SHA-256-verified `P26` datasets and world-model artifacts read-only (alongside all Stage 1–3 and `P25` assets listed in [`P25-IMPLEMENTATION-PLAN.md §0`](P25-IMPLEMENTATION-PLAN.md) and [`P26-IMPLEMENTATION-PLAN.md §0`](P26-IMPLEMENTATION-PLAN.md)):

| Artifact | Purpose / Validated Metric | Exact SHA-256 |
| :--- | :--- | :--- |
| `data/world/gridworld-v1/manifest.json` | Layout-disjoint `gridworld-v1` manifest (`source_overlap_with_train: false`) | `486ffaa3c81d297576abb4f3904a9aa946d5b8c87f002809f6323424af001e95` |
| `data/world/gridworld-v1/validation_eval.npz` | `64` unseen `VALIDATION` layouts (`384` trajectories) | `80a15b788e3ceab7fe1c25abacd41701bf48ded12c3f66123422d968af538309` |
| `data/world/gridworld-v1/test.npz` | `128` frozen unseen `TEST` layouts (`768` trajectories) | `ce64dbabd6175f46f4644abfda16831307c6d9a8bed6ec147a2ea4be2956257e` |
| `artifacts/world/world-model-v1/checkpoint.pt` | Retained `GridWorldTransitionNet` (`100.00%` `H=1`, `99.61%` `H=10`) | `c7dca7988bd2f140d619782bc063ba86bea118dfe7b3785b48e7a7f35e8e8385` |
| `artifacts/world/world-model-v1/calibrator.json` | Temperature rollout calibrator (`ECE = 0.0019` `TEST`) | `dad9444c448c390864b43eaf17e1a5738de43ff77e608ff154a415ce694a06da` |
| `artifacts/world/world-jepa-v1/checkpoint.pt` | Controlled `LatentJEPAWorldModel` (`89.06%` `H=10`, uncertainty stress test) | `3308277908fb23e269efed40cb9a0d267c92d9b5fdbbe61ceca4a1fc5516f7b8` |
| `artifacts/world/world-jepa-v1/calibrator.json` | Isotonic rollout calibrator for `world-jepa-v1` (`ECE = 0.0108` `TEST`) | `d6c75c06965795577e4410f4c09f5c6fb6344eb67de3804e9142fc1fd6f21ccd` |
| `artifacts/world/rollout-eval-test.json` | Frozen `P26` horizon `TEST` report (`P26-WORLD-MODEL-V1`) | `69e797fbc794fc3211734d24f9823504f9ab756c19011ea1430ba3e8c4b666e4` |

*(No external downloads and no neural weight training are required for `P27`.)*

---

## 1. Critical Pre-Flight Pitfalls & Guardrails

1. **Pitfall A — Protected Verification Anchors:**
   Zero edits to `Makefile`, `pyproject.toml`, `.github/workflows/ci.yml`, `scripts/verify-scaffold.py`, `scripts/check-phase.py`, or `.agents/*` are required in `P27`. Leave all anchor files untouched so `audit` needs zero `APPROVED_ANCHOR_CHANGES`.
2. **Pitfall B — Host CLI Lazy-Import Discipline (`src/hai/cli/main.py` & `src/hai/planning/`):**
   Keep `hai.planning.search` (`BFS`, `A*`, `random-walk`) strictly pure Python + NumPy (zero `torch`), and defer imports of `hai.planning.world_search`, `hai.planning.evaluate`, `hai.planning.counterfactual`, and `hai.world.simulator` inside CLI handlers in `src/hai/cli/main.py` so `hai plan evaluate --planner bfs|astar --environment gridworld` works directly on CPU hosts without ROCm `torch`.
3. **Pitfall C — Batched GPU Expansion & Determinism:**
   Do NOT call scalar `WorldModelSimulator.step()` in deep nested Python loops across 128 layouts; expand candidate frontier states in batches via `WorldModelSimulator.rollout_batch(states_arr, actions_arr[:, None])` (`horizon=1`) and use deterministic tie-breaking so node expansions and latencies are repeatable.
4. **Pitfall D — Network-Free, Fresh-Clone Unit Tests:**
   `tests/unit/test_planning.py` and GitHub Actions CI (`ubuntu-latest` without generated `data/world/` or `artifacts/world/`) must run cleanly offline using tiny synthetic layouts + in-memory mock simulators for search/counterfactual logic, guarding real PyTorch `WorldModelSimulator` tests with `pytest.importorskip("torch", exc_type=ImportError)`.
5. **Pitfall E — Simulation vs Exact Simulator Provenance (`MASTER_RUNBOOK.md` §10):**
   Tag exact `GridWorldEnv` results with `provenance="exact_simulator"` (`verified=True`) and ALL world-model plans/counterfactuals with `provenance="simulation"`, `source_type="world_model_prediction"`, `verified=False`, and verified `checkpoint_sha256` before verification against ground-truth `execute_plan_in_env`.
6. **Pitfall F — Manifest Discipline (`REPO_TREE.txt` & `SHA256SUMS.txt`):**
   Regenerate `REPO_TREE.txt` (`+ dir` / `- file` format) and `SHA256SUMS.txt` (excluding the 7 CI-excluded paths) cleanly before committing.

---

## 2. Ordered Workstreams (`WS-1` through `WS-6`)

### `WS-1`: Exact `BFS`, Admissible `A*`, & Execution Verifier (`src/hai/planning/search.py`, `configs/planning/gridworld-plan-v1.yaml`)
- Create `configs/planning/gridworld-plan-v1.yaml` defining `id: gridworld-plan-v1`, `environment: gridworld`, `dataset_dir: data/world/gridworld-v1`, `world_model_dir: artifacts/world/world-model-v1`, `jepa_model_dir: artifacts/world/world-jepa-v1`, `max_steps: 24`, `max_expansions: 6000`, `beam_width: 12`, `min_plan_confidence: 0.70` (tuned on `validation_eval`), `bootstrap_seeds: [1337, 2027, 31415]`, `bootstrap_iterations: 1000`, `output_dir: artifacts/planning`.
- Implement pure-Python/NumPy `src/hai/planning/search.py`:
  - `PlanResult` dataclass (`planner`, `status` [`"solved"`/`"unsolved"`/`"abstain"`], `actions`, `path_length`, `node_expansions`, `elapsed_ms`, `predicted_goal`, `predicted_confidence`, `provenance`, `source_type`, `verified`).
  - `plan_bfs(initial_state, *, max_steps=24, max_expansions=6000) -> PlanResult`: optimal shortest-path exact search using compact state keys and instrumented expansion counts.
  - `gridworld_heuristic(state) -> int`: admissible, consistent Manhattan distance from `agent` to nearest `goal` (`0` if terminal goal reached).
  - `plan_astar(initial_state, *, max_steps=24, max_expansions=6000) -> PlanResult`: optimal A* search (`f = g + h`), guaranteed `path_length == bfs.path_length` with fewer node expansions.
  - `plan_random_walk(initial_state, *, max_steps=24, seed=1337) -> PlanResult`: empirical non-search baseline.
  - `execute_plan_in_env(initial_state, actions) -> dict[str, Any]`: runs planned actions sequentially inside exact `GridWorldEnv` and returns `goal_reached`, `hazard_hit`, `steps_executed`, `total_reward`, `illegal_actions`, `final_state`, and `provenance="exact_simulator"`.

### `WS-2`: Batched Uncertainty-Aware World-Model Search (`src/hai/planning/world_search.py`)
- Implement `WorldSearchPlanner` supporting any `rollout_batch(states, actions)` simulator (`WorldModelSimulator` or lightweight test mock):
  - `plan_world_model_search(initial_state, simulator, *, beam_width=12, max_steps=24, min_plan_confidence=0.70, risk_penalty=0.0) -> PlanResult`:
    - Iteratively expands active beam states across all `4`/`5` actions in **one batched `rollout_batch(..., horizon=1)` call per depth step**, tracking cumulative calibrated confidence `c_cum = prod(step_cal_conf)` and cumulative predicted reward;
    - Prunes any predicted `hazard` transition, predicted invariant violation (`not validate_state_invariants(s_next)[0]`), duplicate predicted state hash, or branch with `c_cum < min_plan_confidence`;
    - Early-accepts when a valid candidate reaches predicted `goal == 1` at the agent cell (or highest-confidence predicted goal in frontier) with `c_cum >= min_plan_confidence`;
    - If no valid predicted path reaches goal above `min_plan_confidence`, returns `status="abstain"`, `actions=[]`, `predicted_goal=False`, preserving explicit `provenance="simulation"` and `verified=False`.
- Verify every returned plan (plus `tau=0.0` blind ablation) via `execute_plan_in_env` in `GridWorldEnv` to measure `real_goal_success_rate`, `selective_goal_success_rate`, `coverage`, `abstention_rate`, `path_optimality_ratio`, `model_induced_failure_rate` (`predicted_goal and not real_goal_reached`), `hazard_collision_rate`, and `predicted_vs_executed_agreement_rate`.

### `WS-3`: Structured Counterfactual Reasoning API (`src/hai/planning/counterfactual.py`)
- Implement:
  - `compare_counterfactual_actions(state, action_seq_a, action_seq_b, simulator) -> dict[str, Any]`
  - `compare_counterfactual_intervention(state, modified_state, action_seq, simulator) -> dict[str, Any]`
  - Both return full branch predictions (`final_state`, `total_reward`, `goal_reached`, `hazard_hit`, `calibrated_confidence`), `predicted_reward_delta`, `preferred_branch` (`"A"`/`"B"`/`"tie"`), and mandatory `provenance="simulation"`, `source_type="world_model_prediction"`, `verified=False`, `checkpoint_sha256`.
- Implement deterministic counterfactual pair builder + evaluator (`evaluate_counterfactual_benchmark`):
  - For each unique unseen layout in `validation_eval` (`64` maps) / `test` (`128` maps), constructs:
    1. **Action counterfactual pair:** optimal exact sequence `A` vs perturbed/suboptimal or hazard-directed sequence `B`;
    2. **State intervention pair:** factual layout (goal reachable) vs intervened layout (key/goal path blocked by wall or key removed) under identical action sequence `A`.
  - Scores predicted outcome ranking (`preferred_branch` / outcome delta match against exact `GridWorldEnv` ground truth) vs empirical `random` (`~50%`) and `copy-state` (`0%` outcome differentiation) baselines.

### `WS-4`: Unified Evaluation Harness & `P27` CLI (`src/hai/planning/evaluate.py`, `src/hai/planning/__init__.py`, `src/hai/cli/main.py`, `tests/unit/test_planning.py`)
- Create `src/hai/planning/evaluate.py`:
  - Loads unique starting layouts (`n=64` on `validation_eval`, `n=128` on frozen `test`, verifying `source_overlap_with_train == False` against `train` layout hashes).
  - Supports running single planners (`bfs`, `astar`, `random-walk`, `world-model-search`) AND full comparative evaluation (plus counterfactual evaluation), persisting JSON reports + `.sha256` sidecars under `artifacts/planning/`.
  - Computes paired and marginal 95% bootstrap CIs (`seeds=[1337, 2027, 31415]`, `iterations=1000`) and evaluates every `ADR-0010` §4 gate explicitly.
- Extend `src/hai/cli/main.py` with `hai plan`:
  - `hai plan evaluate --planner {bfs,astar,world-model-search,all} --environment gridworld [--split validation|test] [--config configs/planning/gridworld-plan-v1.yaml] [--require-real-checkpoints]`
  - `hai plan counterfactual [--config configs/planning/gridworld-plan-v1.yaml] [--split validation|test] [--require-real-checkpoints]`
- Write comprehensive offline unit tests in `tests/unit/test_planning.py`:
  - Pure-Python tests: `plan_bfs` optimality, `plan_astar` optimality with strictly `<=` node expansions vs BFS, `execute_plan_in_env` goal/hazard/reward verification, batched `world-model-search` with mock simulators (including uncertainty pruning `tau > 0` abstaining on low-confidence/hallucinated paths vs `tau = 0`), counterfactual action/intervention delta correctness & `provenance="simulation"` / `verified=False`, and host CLI `hai plan evaluate --planner astar --environment gridworld` on a `tmp_path` config without `torch`.
  - PyTorch/simulator test (guarded with `pytest.importorskip("torch", exc_type=ImportError)`): end-to-end tiny checkpoint `WorldModelSimulator` + `plan_world_model_search` + counterfactual call.

### `WS-5`: ROCm Container Execution, Registry/Reports, & `P28` Unlock
- Inside `docker compose run --rm hai`, execute cleanly:
  1. Validation tuning & comparison (`bfs`, `astar`, `random-walk`, `world-model-v1` [`tau > 0` & `tau = 0`], `world-jepa-v1` [`tau > 0` & `tau = 0`], plus counterfactuals) on `validation_eval` (`64` unseen layouts); lock `beam_width` and `min_plan_confidence` (`tau`) on `validation_eval` before touching `TEST`.
  2. Single frozen `TEST` evaluation (`--split test --require-real-checkpoints`) on all `128` unseen frozen `TEST` layouts + `256` counterfactual pairs.
- Apply `AGENTS.md` gate honesty:
  - Author `docs/experiment-reports/P27-planning-counterfactual-YYYY-MM-DD.md` (and `docs/model-cards/planner-v1.md` or planning system summary if appropriate, recording full validation & frozen `TEST` metrics, CIs, expansion counts, latencies, model-induced failures, and counterfactual accuracy).
  - Add `P27-PLANNING-V1` entry in `experiments/registry.yaml`.
  - If all `ADR-0010` §4 gates pass on frozen `TEST`, promote `P27 -> passed` and unlock **`P28` (`Compute-aware reinforcement learning orchestration`) -> `ready`** in `docs/status/phase-state.yaml`, update `ADR-0010` (`Accepted — Executed`), and sync `README.md`, `START_HERE.md`, `ARCHITECTURE.md`, `EVALUATION.md`, and `RESEARCH_PLAN.md`.

### `WS-6`: Offline CI Verification, Post-Edit `audit`, Two-Commit Provenance, & Push
1. Verify `make check`, `python3 scripts/verify-scaffold.py`, `python3 scripts/check-phase.py`, `sha256sum -c SHA256SUMS.txt --quiet`, `git diff --check`, `docker compose run --rm hai pytest -m 'not slow' -q`, and a fresh `/tmp/` git clone offline CI test.
2. Run post-edit `audit` with exact `EXPECTED_FILES`.
3. Commit with two-commit provenance binding (`Commit 1`: implementation/configs/docs/tests; `Commit 2`: `git_commit`/`main_commit` in `experiments/registry.yaml` + refreshed `REPO_TREE.txt` & `SHA256SUMS.txt`), pass GitHub Actions `CI` on a temporary `ci/...` branch, fast-forward `origin/main`, confirm `CI` + `CodeQL` green on `main`, and delete the temporary branch.

---

## 3. Acceptance Gate Checklist (`ADR-0010` + `P27` Plan)

- [ ] Exact `BFS` and `A*` reach `100.0%` goal success across all `128` unseen frozen `TEST` layouts (`A*` uses fewer mean expansions than `BFS` with `path_optimality_ratio == 1.000`).
- [ ] `world-model-search` (`world-model-v1`, `require_real_checkpoints=True`) achieves `>= 90.0%` `real_goal_success_rate` (beating `random-walk` with paired 95% bootstrap CI `> 0`), `path_optimality_ratio <= 1.15`, and `< 5.0%` `model_induced_failure_rate`.
- [ ] Controlled imperfect-model stress test (`world-jepa-v1`, `tau > 0` vs `tau = 0.0`) quantifies `model_induced_failure_rate` and proves calibrated uncertainty gating improves `selective_goal_success_rate` (or strictly lowers failure/hazard rates).
- [ ] Counterfactual API achieves `>= 90.0%` branch-outcome ranking accuracy on unseen `TEST` counterfactual pairs vs `50%` random baseline and enforces `100%` `provenance == "simulation"` and `verified == False` on all predictions.
- [ ] Host `make check` (`hai plan evaluate --planner astar` included), ROCm container `pytest -m 'not slow'`, fresh-clone offline CI, `SHA256SUMS.txt`, post-edit `audit`, and GitHub Actions `CI` + `CodeQL` all pass cleanly.

---

## 4. Ready-to-Paste Kickoff Prompt for Fresh `/plan` Session

```text
Follow AGENTS.md, docs/decisions/ADR-0010-planning-and-counterfactual-reasoning.md, and docs/phase-plans/P27-IMPLEMENTATION-PLAN.md strictly to implement and validate P27 (Planning and counterfactual reasoning) and unlock P28.

1. Read the mandatory AGENTS.md authority files plus ADR-0010, P27-planning-and-counterfactual-reasoning.md, and P27-IMPLEMENTATION-PLAN.md first.
2. Preserve all frozen Stage 1–3, P25, and P26 assets listed in P27-IMPLEMENTATION-PLAN.md §0 (zero retraining needed), keep pure-Python CLI paths (`hai plan evaluate --planner bfs|astar --environment gridworld`, `hai world generate-gridworld-data`, `hai data verify`) free of eager torch imports, and do NOT modify protected verification anchor files (`Makefile`, `pyproject.toml`, `.github/workflows/ci.yml`, `scripts/verify-scaffold.py`, `scripts/check-phase.py`, `.agents/*`).
3. Spawn `audit` in `MODE: BASELINE`, then implement WS-1 through WS-4 with network-free unit tests in `tests/unit/test_planning.py` (synthetic mini-grids + mock simulator fixtures, guarding PyTorch simulator tests with `pytest.importorskip("torch", exc_type=ImportError)`).
4. Once `make check` passes cleanly, execute WS-5 inside `docker compose run --rm hai`:
   - Run `hai plan evaluate` (`bfs`, `astar`, `world-model-search` on both `world-model-v1` and `world-jepa-v1` with `tau > 0` and `tau = 0`) and `hai plan counterfactual` on `--split validation` to tune and lock `beam_width` / `min_plan_confidence`
   - Run the single frozen `--split test --require-real-checkpoints` evaluation across all 128 unseen TEST layouts and counterfactual pairs
5. Complete WS-6: author `docs/experiment-reports/P27-planning-counterfactual-*.md`, update `experiments/registry.yaml` and `docs/status/phase-state.yaml` honestly (`P27 -> passed`, `P28 -> ready` only if every ADR-0010 §4 gate passes; otherwise `passed-negative-result` and remediate), update README/START_HERE/ARCHITECTURE/EVALUATION/RESEARCH_PLAN/ADR-0010, regenerate `REPO_TREE.txt` & `SHA256SUMS.txt`, pass host + ROCm container + fresh-clone offline tests + post-edit `audit`, bind two-commit git provenance + pass GitHub Actions CI/CodeQL via a temporary `ci/...` branch before fast-forwarding `origin/main`, and clean up the temporary branch.
```
