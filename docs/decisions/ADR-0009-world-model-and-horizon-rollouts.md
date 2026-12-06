# ADR-0009: World Model (`world-model-v1`), Multi-Horizon Rollout Error, & Latent JEPA Comparison (`P26`)

## Status

Accepted — Executed (`2026-12-06`). Extends [ADR-0003](ADR-0003-evaluation-before-multimodality.md), [ADR-0005](ADR-0005-core-remediation-and-hybrid-architecture.md), [ADR-0007](ADR-0007-stage-3-graph-and-multimodal-remediation.md), and [ADR-0008](ADR-0008-unified-multimodal-routing-and-orchestration.md) to define the controlled layout-disjoint `gridworld-v1` physics benchmark, scratch neural transition model, controlled latent/JEPA-style ablation, empirical baselines, simulation provenance contract, and frozen `TEST` gate for `P26` (`World model`). All §5 frozen `TEST` gates passed (`world-model-v1`: `100.00%` `H=1`, `99.61%` `H=10`, `0.00%` illegal states, `ECE=0.0019`, `100%` `simulation` provenance; retained over controlled `world-jepa-v1` `89.06%` `H=10`), unlocking `P27`.

## Context

`P00`–`P25` are now `passed` (`router-v4` unifies all `11` verified text, formal, graph, vision, VQA, audio, and CTC-ASR experts). The next dependency-ready phase is `P26` (`World model`, `state=ready`), whose scaffold `src/hai/world/` is currently empty and whose config `configs/models/world.yaml` is a minimal 9-line placeholder. Under `MASTER_RUNBOOK.md` §10:
1. World-model outputs must always be tagged explicitly as predictions/simulations (`provenance="simulation"`), never confused with real observations;
2. Rollout error must be measured quantitatively by horizon (`1, 2, 5, 10`) rather than trusting single-step loss alone;
3. A reliable, controlled world simulator must be established before `P27` (`Planning and counterfactual reasoning`) compares exact `BFS`/`A*` search against world-model planning.

## Decision

Implement `P26` cleanly in `src/hai/world/` from random initialization with zero external downloads and strict layout-disjoint splits:

### 1. Layout-Disjoint Deterministic GridWorld (`gridworld-v1`, Zero External Downloads)
- **State & Action Space:** `8x8` discrete grid encoded into `8` binary planes (`wall`, `agent`, `key`, `locked_door`, `box`, `hazard`, `goal`, `has_key` inventory bit broadcast/plane) and `5` actions (`0: stay`, `1: up`, `2: down`, `3: left`, `4: right`).
- **Non-Trivial Deterministic Physics:**
  - `wall` cells block agent and box movement;
  - Stepping onto `key` collects it (`has_key = 1`, key plane cleared, `+0.20` reward);
  - `locked_door` blocks movement when `has_key == 0` and opens cleanly (`locked_door` cleared -> passable) when `has_key == 1`;
  - Stepping into `box` pushes the box 1 cell in the action direction **only if** the destination cell is inside bounds and free (`wall == 0`, `locked_door == 0`, `box == 0`, `hazard == 0`), otherwise movement is blocked;
  - Stepping onto `hazard` terminates with `-1.0` reward (`done = True`); stepping onto `goal` terminates with `+1.0` reward (`done = True`); all non-terminal steps emit `-0.01` step reward (`+0.20 - 0.01` on key pickup).
- **Layout-Disjoint Splits & Solvability:**
  - Verify every generated map is BFS-solvable (`goal` reachable in the exact simulator) before admission.
  - Partition strictly by canonical map-layout SHA-256 hash (`source_overlap_with_train == False`): `512` `TRAIN` maps, `128` `VALIDATION` maps (split disjointly into `64` `validation_cal` / `64` `validation_eval`), and `128` frozen `TEST` maps.
  - Record multi-step trajectories (`horizon >= 12`) combining random exploration and interaction-biased actions so door-unlocking, box-pushing, wall collisions, key pickup, and terminal transitions appear richly across `TRAIN`, `VALIDATION`, and frozen `TEST` (`data/world/gridworld-v1/`, gitignored, tracked by SHA-256 manifest).

### 2. Scratch Transition Model (`world-model-v1`) & Controlled Latent/JEPA Variant (`world-jepa-v1`)
- **Primary Model (`GridWorldTransitionNet`, `configs/models/world.yaml`, `artifacts/world/world-model-v1/`):**
  - Scratch action-conditioned 2D residual CNN (`< 1.5M` params, `initialization: random`, `GroupNorm` + `GELU` + FiLM/broadcast action embeddings) predicting next-state plane logits (`[B, 8, 8, 8]`), scalar reward (`[B]`), and terminal `done` logit (`[B]`), trained with multi-horizon scheduled rollout consistency (`1`–`5` steps on `TRAIN` transitions) plus `validation_cal` confidence calibration (`calibrator.json` + `.sha256`).
- **Controlled Latent/JEPA Variant (`LatentJEPAWorldModel`, `configs/models/world-jepa.yaml`, `artifacts/world/world-jepa-v1/`):**
  - Online spatial encoder (`z_t = E_theta(s_t)`), EMA target encoder (`E_bar`), action-conditioned latent predictor (`z_hat_{t+1} = P_theta(z_t, a_t)` trained with latent cosine/MSE stop-gradient loss), and a lightweight state/reward/done decoder head (`D_theta`) trained so rollout drift can be compared **fairly and directly** at horizons `1, 2, 5, 10` against `GridWorldTransitionNet`.
  - Apply `AGENTS.md` complexity discipline: retain whichever architecture performs better empirically on `VALIDATION`/`TEST` (keeping `LatentJEPAWorldModel` only if it matches or beats `GridWorldTransitionNet` on rollout accuracy/drift).

### 3. Empirical Baselines & Multi-Horizon Rollout Metrics (`H ∈ {1, 2, 5, 10}`)
- Evaluate strictly autoregressively from initial state `s_0` and action sequence `(a_0, ..., a_{H-1})` across **all** `VALIDATION` (`validation_eval`) and frozen `TEST` trajectories (`require_real_checkpoints=True`, `seeds=[1337, 2027, 31415]`, `1,000`-iteration percentile-95% bootstrap CIs) against three **empirical** non-learned baselines:
  1. `copy-state`: identity persistence (`s_hat_{t+1} = s_t`);
  2. `naive-kinematics`: moves `agent` 1 cell per action while ignoring walls, keys/doors, boxes, hazards, and goals;
  3. `linear-transition`: `TRAIN`-fitted linear ridge predictor rolled out autoregressively across `H` steps.
- **Metrics reported at each horizon `H ∈ {1, 2, 5, 10}`:** `exact_state_acc@H`, `agent_pos_acc@H`, `agent_l1@H`, `object_acc@H` (keys/doors/boxes/inventory), `cell_error@H`, `reward_mae@H`, `done_acc@H`, `illegal_state_rate@H` (e.g., agent overlapping wall or != 1 agent cell), held-out rollout confidence `ECE` / `Brier`, rollout latency (`ms`), and peak ROCm VRAM.

### 4. Simulation Provenance Contract & `P27` Interface
- Every predicted transition, multi-step rollout, `WorldModelSimulator` step, and `WorldModelExpert` (`ExpertAdapter`) result MUST carry `provenance: "simulation"` and `source_type: "world_model_prediction"` alongside verified `checkpoint_sha256` metadata (`MASTER_RUNBOOK.md` §10).
- Provide clean `WorldModelSimulator` (`step(state, action)` / `rollout(state, actions)`) loading verified checkpoints via `verify_and_load_checkpoint` so `P27` can plug learned rollouts directly alongside exact `GridWorldEnv` search (`BFS` / `A*`).

### 5. Acceptance Gate (`P26 -> passed`, `P27 -> ready`) on Frozen `TEST` (`128` Unseen Layouts)
Promote `P26 -> passed` (and `P27 -> ready`) only when ALL hold on frozen `TEST` (`require_real_checkpoints=True`):
1. Retained world model beats all three empirical baselines (`copy-state`, `naive-kinematics`, `linear-transition`) at **every** horizon `H ∈ {1, 2, 5, 10}` on `exact_state_acc@H` (paired 95% bootstrap CI `> 0`) and `cell_error@H`;
2. Achieves `>= 95.0%` `exact_state_acc@1`, `>= 80.0%` `exact_state_acc@10`, and `< 1.0%` `illegal_state_rate@1` on completely unseen frozen `TEST` layouts;
3. Horizon rollout error curve (`H = 1, 2, 5, 10`), held-out calibration (`ECE` / `Brier`), controlled JEPA comparison, rollout latency, and peak ROCm VRAM are reported in `docs/experiment-reports/` and `experiments/registry.yaml`;
4. `100%` of predicted outputs enforce `provenance == "simulation"` and pass SHA-256 checkpoint verification.

### 6. Stable `P26` CLI Contract
Expose the `P26` operators in `src/hai/cli/main.py` (strictly keeping `hai.models.*` and PyTorch `hai.world.*` modules lazy-imported so pure-Python host CLI calls never require ROCm `torch`):
- `hai world generate-gridworld-data`
- `hai world train --config configs/models/world.yaml` (and `--config configs/models/world-jepa.yaml`)
- `hai world evaluate-rollouts --horizons 1,2,5,10` (plus `--split validation|test`, `--config`)

## Alternatives Considered

1. **Empty obstacle-free grid:** Rejected; `naive-kinematics` gets `~100%`, providing zero test of obstacle, key/door, or pushable-box physics.
2. **External RL environment/Atari/MuJoCo ROM downloads:** Rejected; introduces large binaries and license complexity when a fast, exact, deterministic GridWorld gives ground-truth physics and exact `BFS`/`A*` solvability needed for `P27`.
3. **Training only latent/JEPA without direct state-space baseline:** Rejected; violates `P26` plan item 4 (`"Add latent/JEPA-style prediction only as a later controlled variant"`).

## Consequences

- **Positive:** Fills `src/hai/world/` with a fast, layout-disjoint, BFS-verified physics environment, rigorous horizon-by-horizon evaluation against strong non-trivial baselines, fair pixel/grid vs latent/JEPA scientific comparison, and a verified simulation boundary ready for `P27`.
- **Negative / Cost:** Adds two lightweight scratch CNN/JEPA models (~2–5 min ROCm training on RX 7900 GRE), `gridworld-v1` offline data generation (~5–10 MB gitignored), and offline unit tests in `tests/unit/test_world.py`.

## Evidence & References

- [MASTER_RUNBOOK.md §10: World Model & Planning Boundary](../../MASTER_RUNBOOK.md#10-world-model-and-planning-boundary)
- [ADR-0003: Evaluation Before Multimodality](ADR-0003-evaluation-before-multimodality.md)
- [ADR-0007: Stage 3 Graph & Multimodal Remediation](ADR-0007-stage-3-graph-and-multimodal-remediation.md)
- [ADR-0008: Unified Multimodal Routing & Orchestration](ADR-0008-unified-multimodal-routing-and-orchestration.md)
- [P26 Phase Plan](../phase-plans/P26-world-model.md)
- [P26 Implementation Plan](../phase-plans/P26-IMPLEMENTATION-PLAN.md)
