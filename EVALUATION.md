# Evaluation Policy

## Evaluation hierarchy

- **Unit tests** verify individual module invariants, security checks, and numerical/step equivalence (`pytest -m 'not gpu and not slow'`).
- **Integration tests** verify end-to-end pipelines (`TRAIN` routing → `validation_cal`/`validation_eval` calibration → verifier → consensus → ablation).
- **Smoke tests** verify miniature GPU/ROCm forward/backward, optimization, and checkpointing (`scripts/gpu-smoke.sh`, `tests/smoke/`). Note: synthetic smoke tasks (such as the historical v1 smoke baselines in `P18`, `P20`–`P24`) never pass downstream milestones (`ADR-0003`, `ADR-0005`).
- **Full-split validation** evaluates sequence models across **every block** of the `VALIDATION` split (`4,245` blocks = `2,173,440` tokens on `tinystories-smoke-v1`; single-batch `batch 0` evaluations are prohibited).
- **Frozen test evaluation** runs once per frozen milestone suite (`core-m2-v2`, `core-m2-v3`, `multimodal-routing-test`) and stays out of tuning loops.

## Domain metrics

- **Language modeling:** Full-split cross-entropy loss, perplexity, paired token-error complementarity, throughput (`tok/s`), and peak VRAM.
- **Calibration:** Held-out `ECE`, `Brier` score, and reliability per specialist (`calibrators_by_expert`) measured on `validation_eval` strictly disjoint from `validation_cal`.
- **Retrieval (`P15`):** Recall@K, MRR, nDCG comparing random, lexical, dense, and hybrid.
- **Graph / Vision / Audio (`P18-v2`, `P20-v2`–`P24-v2`):** Inductive multi-graph (`relational-graphs-v2`), `fashion-mnist-v1`, `visual-objective-v2`, and speaker-disjoint `fsdd-v1` metrics evaluated on `VALIDATION` and frozen `TEST` against empirical linear-probe, unimodal, majority, and random baselines (`ADR-0007`, `passed`).
- **Orchestration (`P14`, `P25`):** Task accuracy (marginal and paired bootstrap 95% CIs across multiple seeds), cost-adjusted utility, coverage, selective accuracy, abstention rate, calls/request, active parameters/request, irrelevant expensive invocation rate, corrupt/OOD fault isolation rate, median and p95 latency, `ECE`, and `Brier`.
- **World Model Rollouts (`P26`, `ADR-0009`):** Layout-disjoint multi-horizon autoregressive evaluation (`H ∈ {1, 2, 5, 10}`) reporting `exact_state_acc@H`, `agent_pos_acc@H`, `agent_l1@H`, `object_acc@H`, `cell_error@H`, `reward_mae@H`, `done_acc@H`, `illegal_state_rate@H`, paired 95% bootstrap CIs against empirical `copy-state`, `naive-kinematics`, and `TRAIN`-fitted `linear-transition` baselines, held-out `ECE`/`Brier`, rollout latency, peak ROCm VRAM, and 100% `provenance == "simulation"` verification.
- **Planning & Counterfactual Reasoning (`P27`, `ADR-0010`):** Exact `BFS` / `A*` / `random-walk` baselines, batched `world-model-search` (`world-model-v1` + `world-jepa-v1` with `tau > 0` vs `tau = 0.0` on standard and `L >= 10` key-door stress suites) verified against exact `GridWorldEnv` execution (`real_goal_success_rate`, `selective_goal_success_rate`, `acted_goal_precision`, `coverage`, `path_optimality_ratio`, `model_induced_failure_rate`, `hazard_collision_rate`, `node_expansions`, median/p95 latency, peak VRAM), plus balanced action/intervention counterfactual branch-ranking accuracy against `random`, `majority-class`, and `copy-state` baselines with `100%` `provenance == "simulation"` and `verified == False`.
- **Compute-Aware RL Orchestration (`P28`, `ADR-0011`):** Live `multimodal-routing-v1` evaluation comparing constrained PPO (`rl-router-v1`) and fair `TRAIN`-fitted gradient-boosted baseline (`xgboost-router-v1`) against `router-v4`, `static`, `all-experts`, and empirical `majority`/`random` baselines (`mean_orchestration_reward`, `task_accuracy`, `selective_accuracy`, `cost_adjusted_utility`, `mean_expert_calls`, `irrelevant_expensive_call_rate`, `corrupt_isolation_rate`, `guard_violations`, `ECE`/`Brier`/`decision_ECE`, paired 95% bootstrap CIs, median/p95 latency, and peak ROCm VRAM), governed by the honest promotion-or-rejection gate (`rl_promoted: false`, `retained_default_router: xgboost-router-v1`).

## Always report

- Sample count (total & per-category), dataset/split version and SHA-256 hash;
- Checkpoint/model versions and SHA-256 hashes (strictly `require_real_checkpoints: true` on governed ablations);
- Random seed(s) and bootstrap CIs;
- Empirical baselines computed directly on the evaluated split (majority-class, seeded random, standalone experts) — never hardcoded constants;
- Latency, calls/request, active parameters, and peak VRAM alongside accuracy.

## Ablation & gate-honesty rules

- Every promoted component must survive component-removal ablation (`symbolic-only`, `wtable-lm`, `neuro-symbolic`, standalone `transformer-mla`, `mamba2-ssd`, `hybrid-8-1`, vs `heterogeneous-core` and `all-experts`).
- Report accuracy and coverage together (`selective_accuracy` + `coverage` + `task_accuracy`).
- If a complete model empirically loses to a baseline, record `passed-negative-result`. If plumbing works only on synthetic/stubbed inputs, record `passed-smoke-only`.

## Known Stage 3 (`P25` / `P33`) Evaluation Enhancements

1. **`exact_formalized` confidence assignment (implemented in `P25`, kept backward-compatible for `core-m2-v3`):** In legacy `src/hai/evaluation/ablation.py`, outputs verified as structurally/numerically grounded (`strength="exact_formalized"`) received `cal_conf = 1.0`, though neural formalizer operator-order mistakes occurred (`9/63` answered `TEST` `word_problems` in `M2-v3`). `P25` implemented `preserve_formalized_confidence=True` in `src/hai/verification/layer.py` and enabled it in `src/hai/evaluation/multimodal_system.py` so `exact_formalized` retains the calibrated formalization probability rather than forcing `1.0`.
2. **Legacy formal-category deduplication:** `core-objective-v3` guarantees `0` prompt overlap on all 3 natural-language/formalizer categories (`language_classification`, `story_comprehension`, `word_problems`), whereas the 6 formal categories reuse `v1`/`v2` generators (`graph_paths` `64/64` overlap, benefiting standalone neural SFT baselines). Future `core-objective-v4` / `P33` will enforce `seen_prompts` uniqueness across all categories.
