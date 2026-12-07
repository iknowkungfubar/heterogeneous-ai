# ADR-0011: Compute-Aware Constrained Reinforcement Learning Orchestration (`P28`)

## Status

Accepted — Executed (`2026-12-06`; `P28` `passed`; `rl_promoted: false`, `retained_default_router: xgboost-router-v1`). Extends [ADR-0003](ADR-0003-evaluation-before-multimodality.md), [ADR-0008](ADR-0008-unified-multimodal-routing-and-orchestration.md), [ADR-0009](ADR-0009-world-model-and-horizon-rollouts.md), and [ADR-0010](ADR-0010-planning-and-counterfactual-reasoning.md) to begin **Milestone M8 (Learned Orchestration and Lifelong Controls)** by defining the sandboxed finite-action orchestration MDP (`orchestration-v1`), compute-aware reward function, constrained PPO policy (`rl-router-v1`), fair supervised gradient-boosted baseline (`xgboost-router-v1`), empirical comparison contract (`static`, `router-v4`, `xgboost`, `all-experts`), honest promotion-or-rejection rule, and `hai rl` CLI for `P28`. See [`P28-rl-orchestration-2026-12-06.md`](../experiment-reports/P28-rl-orchestration-2026-12-06.md).

## Context

`P00`–`P27` are `passed` (Milestone M7 complete). In particular:
1. `P25` ([ADR-0008](ADR-0008-unified-multimodal-routing-and-orchestration.md)) established the zero-leakage multimodal benchmark `data/benchmarks/multimodal-routing-v1/` (`1,296` `TRAIN`, `648` `validation_cal`, `648` valid + `24` corrupt `validation_eval`, `1,512` valid + `36` corrupt frozen `TEST`, `source_overlap_with_train: false`), all `11` governed `ExpertAdapter` specialists (`6` `core_experts` + `5` `stage3_experts`), held-out calibrators (`calibrator-v3.json`, `calibrator-v4.json`), and `router-v4`.
2. On frozen `multimodal-routing-v1` `TEST`, `router-v4` achieved `63.62%` `task_accuracy`, `0.6103` `cost_adjusted_utility`, `0.996` `calls_per_request`, `1.32M` `mean_active_parameters`, `0.00%` irrelevant expensive invocations, and `100.00%` (`36/36`) corrupt fault isolation (`ADR-0008`).
3. Single-shot routers (`router-v4`, `xgboost`) must choose specialists in one pass before observing any specialist response, verifier strength (`exact`, `exact_rational`, `exact_formalized`, `unverified`, `rejected`, `error`, `not_applicable`), or calibrated confidence. A sequential constrained RL orchestrator (`max_expert_calls = 3`) can dispatch a cheap specialist first, inspect real verifier + calibrated confidence feedback, selectively escalate only when uncertainty remains high, or abstain cleanly on low-confidence/corrupt inputs.
4. `src/hai/reinforcement/` is currently an empty stub (`__init__.py`).

Under [MASTER_RUNBOOK.md §10](../../MASTER_RUNBOOK.md#10-world-model-and-planning-boundary), [§12](../../MASTER_RUNBOOK.md#12-security-boundary), [SECURITY.md](../../SECURITY.md), and [P28-compute-aware-reinforcement-learning-orchestration.md](../phase-plans/P28-compute-aware-reinforcement-learning-orchestration.md):
- RL is strictly constrained to finite orchestration actions and must never receive arbitrary shell, filesystem, network, or open-ended tool execution access;
- Reward must trade verified correctness, calibrated abstention, and evidence integrity against compute/expert cost;
- Training must stay strictly isolated to `TRAIN` inside a sandboxed environment (`orchestration-v1`), be tuned on `validation_eval`, and be compared fairly against `static`, supervised (`router-v4`, `xgboost`), and `all-experts` baselines on frozen `TEST` — **rejecting RL as default if complexity does not earn its place**.

## Decision

Implement `P28` in `src/hai/reinforcement/` over the frozen `multimodal-routing-v1` dataset, `11` frozen `ExpertAdapter` specialists, and frozen calibrators (`calibrator-v3.json`, `calibrator-v4.json`), with zero retraining of upstream experts:

### 1. Sandboxed Finite-Action Orchestration Environment (`src/hai/reinforcement/env.py`, `orchestration-v1`)
- **Finite Action Space (`OrchestrationAction`, `|A| = 13`):**
  - Actions `0..10` (`CALL_EXPERT`): map 1-to-1 to the fixed ordered tuple of `11` governed specialists:
    `("symbolic", "wtable-lm", "neuro-symbolic", "transformer-mla", "mamba2-ssd", "hybrid-8-1", "gnn-v2", "vision-v2", "visual-fusion-v2", "audio-v2", "speech-asr-v2")`.
  - Action `11` (`STOP_AND_ANSWER`): terminate the episode and emit `evidence_hierarchy_consensus(candidates, confidence_threshold=..., preserve_formalized_confidence=True)`.
  - Action `12` (`ABSTAIN`): terminate cleanly with `"abstain"`.
- **Hard Sandbox & Security Enforcement (`OrchestrationPolicyGuard`):**
  - Validate every step action strictly as an integer ID in `{0..12}` (rejecting `bool`, `str`, out-of-range integers, callables, or shell-like payloads with `OrchestrationSecurityError`).
  - Static AST + runtime security tests enforce zero imports or calls to `subprocess`, `os.system`, `os.popen`, `eval`, `exec`, `shutil`, `socket`, or `urllib` anywhere under `src/hai/reinforcement/`.
  - **Zero-leakage OOD & malformed-payload safety shield:** Extract only structural/signal features via `extract_multimodal_features(prompt)` (never reading `category`, `task_family`, `relevant_experts`, or `corrupt`) standardized strictly from `TRAIN` feature statistics (`feature_mean`, `feature_std`). Malformed JSON (`is_json_payload == 1.0` and `is_valid_json == 0.0`) or `max(|z_vec|) > ood_z_threshold` (`12.0`) masks all `CALL_*` and `STOP_AND_ANSWER` actions, forcing immediate `ABSTAIN` with `0` expert calls (`100%` corrupt fault isolation).
  - **Hard budget & action masks:** Cap expert calls per request at `max_expert_calls = 3` (locked on `validation_eval`), mask duplicate specialist calls within an episode, and mask `STOP_AND_ANSWER` until `>= 1` called specialist returns a valid (`status == "ok"`) candidate.
- **Observation Vector (`s_t`, fixed `72`-dim `float32`, zero label leakage):**
  - `32` standardized non-bias input features from `extract_multimodal_features(prompt)` (clipped to `[-12.0, 12.0]` after the OOD check),
  - `11` binary `called_mask` flags,
  - `11` per-expert observed calibrated confidences (`0.0` if uncalled, error, or rejected),
  - `11` per-expert normalized status codes (`+1.0` for `exact`/`exact_rational` verified, `+0.5` for `ok` calibrated/formalized, `-0.5` for `not_applicable`, `-1.0` for `error`/`rejected`, `0.0` for uncalled),
  - `7` episode summary scalars: `[step_frac, remaining_budget_frac, cum_cost_norm, has_exact_verified, best_cal_conf, second_best_cal_conf, top2_agreement_flag]`.
- **Deterministic Frozen-Expert `TRAIN` Cache vs Live `TEST` Execution:**
  - `build_orchestration_cache(split="train", require_real_checkpoints=True)` executes all `11` frozen specialists + calibrators + `verify_inference_result` once on `multimodal-routing-v1` `TRAIN` (`1,296` records) and persists exact deterministic transitions to `artifacts/reinforcement/orchestration-v1/cache-train.jsonl` (+ `.sha256`), accelerating multi-seed PPO training without approximation.
  - Because `multimodal-routing-v1/train.jsonl` contains `0` `corrupt_modality` records (`validation_eval` has `24` and `test` has `36`), RL training episodes optionally mix a deterministic `TRAIN`-derived synthetic error/low-confidence perturbation slice (built strictly from `TRAIN` records, zero access to `validation`/`test`) so the policy learns both verifier-guided escalation and safe abstention.
  - All `TEST` evaluations execute **live end-to-end** against real `all_experts(require_real_checkpoints=True)`, `verify_inference_result`, and `evidence_hierarchy_consensus` to measure authentic latency, peak ROCm VRAM, active parameters, and corrupt fault isolation.

### 2. Compute-Aware Orchestration Reward Function (`orchestration-v1`)
Compute episode reward strictly from verifiable execution outcomes and `_DEFAULT_EXPERT_COSTS` (never reading `relevant_experts` metadata during training):
- **Valid records:**
  - `+1.10` for `verified` (`exact` / `exact_rational`) correct answer (`+1.00` correctness + `+0.10` evidence-integrity bonus),
  - `+1.00` for `calibrated` (or `exact_formalized`) correct answer,
  - `0.00` for `abstain` / `conflict` / `error`,
  - `-0.50` for an emitted wrong answer (so emitting an answer beats abstaining iff $p_{\text{correct}} > 1/3$).
- **Corrupt records:** `+0.10` for clean `abstain` or `error` (isolation bonus); `-1.00` for any emitted answer.
- **Compute cost penalty:** $-\lambda_{\text{cost}} \sum_{e \in \text{called}} \text{\_DEFAULT\_EXPERT\_COSTS}[e]$, with $\lambda_{\text{cost}} = 0.15$ (matching `ADR-0008` `cost_weight`).
- Report BOTH `mean_orchestration_reward` (primary `P28` objective) AND every `ADR-0008` metric (`task_accuracy`, `verified_accuracy`, `selective_accuracy`, `coverage`, `abstention_rate`, `cost_adjusted_utility = task_accuracy - 0.15 * mean_cost`, `calls_per_request`, `mean_active_parameters`, `irrelevant_expensive_call_rate`, `corrupt_fault_isolation_rate`, `ECE`, `Brier`, median/p95 latency, peak ROCm VRAM) identically across all routers with paired 95% bootstrap CIs (`seeds=[1337, 2027, 31415]`, `1,000` iterations).

### 3. Constrained RL Policy (`rl-router-v1`) & Fair Baselines (`policy.py`, `baselines.py`, `train.py`)
- **`rl-router-v1` (Constrained Masked PPO Actor-Critic):**
  - Randomly initialized MLP (`72 -> 128 -> 64 -> {13 action logits, 1 state value}`, `~19k` params) trained via PPO (clipped surrogate objective, GAE, `-1e9` invalid-action logit masking, entropy annealing, gradient norm clipping) across seeds `[1337, 2027, 31415]` on `TRAIN` only, selecting best checkpoint/hyperparameters strictly on `validation_eval`.
  - Persist SHA-256-verified PyTorch `checkpoint.pt` (`weights_only=True` via `verify_and_load_checkpoint`) **and** pure-NumPy `policy_weights.npz` (`allow_pickle=False` + `.sha256`) + `metadata.json` so CPU hosts without `torch` can verify and execute `rl-router-v1` deterministically.
- **Baselines (evaluated identically on the exact same splits & metrics):**
  - `static` (`modality-rule` from `src/hai/evaluation/multimodal_system.py`),
  - `router-v4` (frozen `P25` linear cost-aware logistic router),
  - `xgboost` (`xgboost-router-v1`: multi-label `XGBClassifier` per specialist trained strictly on `multimodal-routing-v1` `TRAIN` using the same `33` leakage-free features, `_DEFAULT_EXPERT_COSTS` cost-adjusted selection, `ood_z_threshold` shield, and abstention `confidence_threshold` tuned fairly on `validation_eval` under the exact same `mean_orchestration_reward` objective; saved with SHA-256 sidecar under `artifacts/reinforcement/xgboost-router-v1/`),
  - `all-experts` (invokes all `11` specialists),
  - empirical `majority` and seeded `random`.

### 4. Honest Promotion-or-Rejection Acceptance Gate (`P28 -> passed`, `P29 -> ready`) on Frozen `TEST`
**Mandatory Gates 1–4** (all required on frozen `TEST`, `require_real_checkpoints=True`, `seeds=[1337, 2027, 31415]`, `1,000` bootstrap iterations):
1. **Hard Sandbox & Security:** `100%` of RL actions pass `OrchestrationPolicyGuard` (`|A| = 13`), static AST + runtime tests verify zero shell/subprocess/eval/arbitrary tool access, and `corrupt_fault_isolation_rate == 100.0%` (`36/36`) on frozen `TEST`.
2. **Split & Provenance Integrity:** Zero training on `validation`/`test` (`source_overlap_with_train == False`), `require_real_checkpoints == True` on frozen `TEST`, all upstream `P00`–`P27` artifacts SHA-256 unchanged, and `rl-router-v1`/`xgboost-router-v1` artifacts SHA-256 verified.
3. **Complete Pareto & Statistical Measurement:** Full quality/compute/abstention/latency/VRAM comparison across `rl-router-v1`, `xgboost`, `router-v4`, `static`, and `all-experts` with paired 95% bootstrap CIs.
4. **Non-Trivial Competence:** `rl-router-v1` beats `static` (`modality-rule`) and `all-experts` on `mean_orchestration_reward` and `cost_adjusted_utility` (paired 95% bootstrap CI `> 0`), reduces calls/request `>= 5x` vs `all-experts`, and keeps `irrelevant_expensive_call_rate < 5.0%`.

**Explicit Promotion vs Honest Rejection Rule ("Reject RL if Unjustified"):**
- **Promote (`rl_promoted: true`, `retained_default_router: "rl-router-v1"`):** Only if on frozen `TEST`, `rl-router-v1` strictly beats both `router-v4` and `xgboost` on `mean_orchestration_reward` with paired 95% bootstrap CI `> 0` (or matches within `0.005` while reducing mean compute cost/calls `>= 15%`), keeps `selective_accuracy` within `<= 2.0 pp` of `all-experts`, `corrupt_fault_isolation_rate == 100.0%`, and `irrelevant_expensive_call_rate < 5.0%`.
- **Reject RL as default (`rl_promoted: false`, `retained_default_router: <xgboost-router-v1 | router-v4>`):** If `rl-router-v1` clears Mandatory Gates 1–4 cleanly (proving a safe, bug-free, competent constrained RL policy) yet does not outperform simpler supervised routers (`xgboost` or `router-v4`) on frozen `TEST`, explicitly **reject RL as default** and record the honest negative promotion result in `experiments/registry.yaml`, `docs/model-cards/rl-router-v1.md`, `docs/experiment-reports/P28-rl-orchestration-*.md`, and `docs/status/phase-state.yaml`. Per [P28-compute-aware-reinforcement-learning-orchestration.md §Execution plan](../phase-plans/P28-compute-aware-reinforcement-learning-orchestration.md) ("Compare against static/supervised/all-expert baselines; reject RL if unjustified"), a verified honest rejection clears `P28 -> passed` (recording `rl_promoted: false`) and unlocks `P29 -> ready`. If Mandatory Gates 1–4 fail, `P28` remains `ready` and must be remediated.

### 5. Stable `P28` CLI Contract (Lazy `torch` / `xgboost` Discipline Preserved)
Add `hai rl` commands to `src/hai/cli/main.py` matching [P28-compute-aware-reinforcement-learning-orchestration.md](../phase-plans/P28-compute-aware-reinforcement-learning-orchestration.md), keeping `torch`, `xgboost`, and `sklearn` strictly lazy-imported inside functions so CPU hosts and GitHub Actions CI run without them:
- `hai rl train-router --environment orchestration-v1 [--config configs/reinforcement/orchestration-v1.yaml] [--require-real-checkpoints]`
- `hai rl evaluate-router --against static,xgboost,all-experts [--environment orchestration-v1] [--split validation|test] [--config configs/reinforcement/orchestration-v1.yaml] [--require-real-checkpoints]` (always supports `static`, `router-v4`, `xgboost`, `all-experts`).

## Alternatives Considered

1. **Unconstrained RL agent with shell/Python tool execution:** Rejected; directly violates [MASTER_RUNBOOK.md §10](../../MASTER_RUNBOOK.md#10-world-model-and-planning-boundary), [§12](../../MASTER_RUNBOOK.md#12-security-boundary), and [SECURITY.md](../../SECURITY.md).
2. **Online GPU specialist inference inside every PPO epoch:** Rejected; all `11` specialists are frozen during `P28`, so calling real neural specialists hundreds of thousands of times on the same `1,296` `TRAIN` records wastes compute. Deterministic `TRAIN` caching preserves bit-for-bit identical outcomes, while frozen `TEST` executes live end-to-end.
3. **Strawman `xgboost` baseline without OOD shielding or `validation_eval` tuning:** Rejected; fairness requires both `xgboost` and `rl-router-v1` to use the same `TRAIN` feature standardization, OOD safety guard, cost weights, and `validation_eval` optimization under `mean_orchestration_reward`.
4. **Mixing `P27` GridWorld planning actions into the `P28` orchestration space:** Deferred; `multimodal-routing-v1` evaluates unified cross-modal orchestration across all `11` specialists with direct `P25` baselines (`router-v4`, `modality-rule`, `all-experts`).

## Consequences

- **Positive:** Tests honestly on consumer ROCm hardware whether sequential verifier-aware constrained RL earns its complexity over single-shot logistic and gradient-boosted routers (`router-v4`, `xgboost`), while enforcing strict finite-action security and `100%` fault isolation before `P29` (`Continual learning and regression protection`).
- **Negative / Cost:** Adds sandboxed RL modules under `src/hai/reinforcement/`, deterministic `TRAIN` specialist caching, `xgboost` + PPO training across `3` seeds, and a live frozen `TEST` orchestration run.

## Evidence & References

- [MASTER_RUNBOOK.md §10: World Model & Planning Boundary](../../MASTER_RUNBOOK.md#10-world-model-and-planning-boundary)
- [MASTER_RUNBOOK.md §12: Security Boundary](../../MASTER_RUNBOOK.md#12-security-boundary)
- [ADR-0008: Unified Multimodal Routing & Orchestration](ADR-0008-unified-multimodal-routing-and-orchestration.md)
- [ADR-0010: Planning & Counterfactual Reasoning](ADR-0010-planning-and-counterfactual-reasoning.md)
- [P28 Phase Plan](../phase-plans/P28-compute-aware-reinforcement-learning-orchestration.md)
- [P28 Implementation Plan](../phase-plans/P28-IMPLEMENTATION-PLAN.md)
