# `P28` Implementation Plan — Compute-Aware Constrained RL Orchestration (`ADR-0011`)

**Authority:** `docs/decisions/ADR-0011-compute-aware-rl-orchestration.md` (extends `MASTER_RUNBOOK.md` §10/§12, `SECURITY.md`, `ADR-0008`, and `docs/phase-plans/P28-compute-aware-reinforcement-learning-orchestration.md`)  
**Scope:** Complete `P28` (`Compute-aware reinforcement learning orchestration`, `state=ready`) cleanly in `src/hai/reinforcement/` over the frozen `multimodal-routing-v1` dataset and all `11` verified `ExpertAdapter` specialists, benchmark constrained PPO (`rl-router-v1`) fairly against `static`, `router-v4`, `xgboost`, and `all-experts`, promote or reject RL honestly, and unlock `P29` (`Continual learning and regression protection`).  
**Verification Policy:** `.agents/rules/verification.md` (run `audit` in `MODE: BASELINE` before edits; run `make check`, `python3 scripts/verify-scaffold.py`, `sha256sum -c SHA256SUMS.txt --quiet`, and post-edit `audit` with exact `EXPECTED_FILES` before every commit).

---

## 0. Frozen Upstream Assets (DO NOT Retrain or Overwrite)

Reuse these SHA-256-verified `P25` multimodal routing datasets, router, calibrators, and upstream `P00`–`P27` specialist checkpoints read-only (see [`P25-IMPLEMENTATION-PLAN.md §0`](P25-IMPLEMENTATION-PLAN.md), [`P26-IMPLEMENTATION-PLAN.md §0`](P26-IMPLEMENTATION-PLAN.md), and [`P27-IMPLEMENTATION-PLAN.md §0`](P27-IMPLEMENTATION-PLAN.md) for the full Stage 1–3 and world-model manifests):

| Artifact | Purpose / Validated Role | Exact SHA-256 |
| :--- | :--- | :--- |
| `data/benchmarks/multimodal-routing-v1/manifest.json` | Zero-leakage multimodal benchmark manifest (`source_overlap_with_train: false`) | `4de06e306d3cb5375e791addd2d5495d722520274ceedd8ff3011d6590ed7d76` |
| `data/benchmarks/multimodal-routing-v1/train.jsonl` | `1,296` valid `TRAIN` records across `6` task families | `9d9bb4cae6531e1c5c1a1ecf698604748066c4343c76d1380350da85ba72f28a` |
| `data/benchmarks/multimodal-routing-v1/validation_cal.jsonl` | `648` valid calibration-only `VALIDATION` records | `11889e240eaab9a6384d16aa51029647127e3e780632564d2d950f09a4abe980` |
| `data/benchmarks/multimodal-routing-v1/validation_eval.jsonl` | `648` valid + `24` corrupt `VALIDATION` tuning/eval records | `18114da4dc7e8364f539c832b996ccaa7a80465f211938dec6b2def03e0e66f9` |
| `data/benchmarks/multimodal-routing-v1/test.jsonl` | `1,512` valid + `36` corrupt frozen `TEST` records | `d85510d9b94bf1eb227a2cae74db61570785e4cca916e3724e028e078d22ed4f` |
| `artifacts/routers/router-v4/router.json` | Frozen `P25` linear cost-aware baseline (`63.62%` `TEST` acc, `0.6103` util) | `52dd65b8b8da7f45dcd31d471a0f34538acebff1182c714ef34a6c16283dc77b` |
| `artifacts/calibration/calibrator-v3.json` | Held-out Stage 2B core calibrators (`validation_cal` fit) | `80fecc50a8d11468bb70662056a17f0a7b43f9fd4a0979e63bf622a8dcf7b161` |
| `artifacts/calibration/calibrator-v4.json` | Held-out `P25` multimodal calibrators (`validation_cal` fit) | `de009297d85c9df0b85489172880b79b9e3594ac1ed8509a40ad912ea2ffe6ab` |
| `artifacts/ablations/multimodal-routing-test.json` | Frozen `P25` baseline report (`modality-rule`, `router-v4`, `all-experts`) | `36102edb66cd832cdbd580041dac7bd7fab197e353891e022faa76c84ecc6e3d` |

*(No external downloads and no retraining of Stage 1–3 or `P25`–`P27` models are needed for `P28`.)*

---

## 1. Critical Pre-Flight Pitfalls & Guardrails

1. **Pitfall A — Protected Verification Anchors:**
   Zero edits to `Makefile`, `pyproject.toml`, `.github/workflows/ci.yml`, `scripts/verify-scaffold.py`, `scripts/check-phase.py`, or `.agents/*` are required in `P28`. Leave every anchor untouched so `audit` needs zero `APPROVED_ANCHOR_CHANGES`.
2. **Pitfall B — Host & GitHub Actions CI Dependency Discipline (`torch` & `xgboost` absent on CPU host/CI):**
   `.github/workflows/ci.yml` (`ubuntu-latest`) installs **only** `numpy pyyaml pytest ruff safetensors sympy tokenizers z3-solver` (no `torch`, no `xgboost`, no `scikit-learn`), and the host Python environment lacks `torch` and `xgboost`. Therefore:
   - Keep **all** `torch`, `xgboost`, and `sklearn` imports strictly lazy inside training/loading functions in `src/hai/reinforcement/` and `src/hai/cli/main.py`;
   - Persist pure-NumPy inference weights (`policy_weights.npz` loaded with `allow_pickle=False` + `.sha256` sidecar) alongside the PyTorch `checkpoint.pt` (`weights_only=True` + `.sha256` via `hai.common.checkpoints`);
   - Guard real `torch` / `xgboost` unit tests in `tests/unit/test_reinforcement.py` with `pytest.importorskip("torch", exc_type=ImportError)` and `pytest.importorskip("xgboost", exc_type=ImportError)` so offline CI tests (`76+` host tests) pass with zero import failures.
3. **Pitfall C — Zero Corrupt Records in `multimodal-routing-v1/train.jsonl`:**
   `train.jsonl` contains `1,296` valid records and `0` `corrupt_modality` probes (`validation_eval` has `24`, `test` has `36`). Enforce the deterministic zero-leakage structural + `TRAIN`-standardized `ood_z_threshold` shield in `OrchestrationPolicyGuard` **and** mix a small deterministic `TRAIN`-derived perturbation slice (synthetic malformed-feature / low-confidence expert error episodes generated strictly from `TRAIN`) during PPO training so the learned policy handles specialist errors and uncertainty abstention without ever peeking at `validation`/`test`.
4. **Pitfall D — Strict Zero-Shell & Zero-Leakage Security Boundary:**
   Never import or call `subprocess`, `os.system`, `os.popen`, `eval`, `exec`, `shutil`, `socket`, or `urllib` anywhere in `src/hai/reinforcement/`. Never read `category`, `task_family`, `relevant_experts`, or `corrupt` inside feature extraction, `OrchestrationPolicyGuard`, policy forward pass, or runtime reward-free inference. Verify both invariants explicitly via static AST inspection and runtime unit tests in `tests/unit/test_reinforcement.py`.
5. **Pitfall E — Cache-Accelerated `TRAIN` vs Live Frozen `TEST`:**
   Execute all `11` real specialists once on `multimodal-routing-v1` `TRAIN` (`build_orchestration_cache`) to cache exact deterministic outcomes (`artifacts/reinforcement/orchestration-v1/cache-train.jsonl` + `.sha256`) so multi-seed PPO training finishes rapidly on ROCm/CPU without redundant inference. Always run `validation_eval` final comparison and frozen `TEST` (`--split test --require-real-checkpoints`) **live end-to-end** against real `all_experts(require_real_checkpoints=True)` so measured wall-clock latency, peak ROCm VRAM, active parameters, and corrupt isolation are authentic.
6. **Pitfall F — Honest Rejection Rule & Manifest Discipline:**
   Give `xgboost-router-v1` the same leakage-free features, cost weights, OOD guard, and `validation_eval` tuning opportunity as `rl-router-v1`. Lock all hyperparameters on `validation_eval` before evaluating frozen `TEST` once. If `rl-router-v1` clears security/competence gates yet loses or fails to beat `xgboost` / `router-v4` on `TEST`, honestly set `rl_promoted: false` ("reject RL if unjustified") rather than tweaking rewards on `TEST`. Regenerate `REPO_TREE.txt` (`+ dir` / `- file`) and `SHA256SUMS.txt` (excluding the 7 CI-excluded paths) before committing.

---

## 2. Ordered Workstreams (`WS-1` through `WS-6`)

### `WS-1`: Config, Finite Action Space, `OrchestrationPolicyGuard`, Reward, & Sandboxed Environment (`configs/reinforcement/orchestration-v1.yaml`, `src/hai/reinforcement/env.py`)
- Create `configs/reinforcement/orchestration-v1.yaml` defining:
  - `id: orchestration-v1`, `environment: orchestration-v1`, `benchmark_config: configs/ablation/multimodal-routing-v1.yaml`, `router_v4_dir: artifacts/routers/router-v4`,
  - `max_expert_calls: 3`, `cost_weight: 0.15`, `expensive_cost_threshold: 0.25`, `ood_z_threshold: 12.0`, `consensus_confidence_threshold: 0.20`,
  - reward constants (`reward_verified_bonus: 0.10`, `reward_correct: 1.00`, `reward_wrong: -0.50`, `reward_abstain: 0.00`, `reward_corrupt_isolate: 0.10`, `reward_corrupt_answer: -1.00`),
  - PPO hyperparameters (`hidden_dims: [128, 64]`, `learning_rate: 0.0003`, `gamma: 0.99`, `gae_lambda: 0.95`, `clip_eps: 0.2`, `entropy_coef: 0.02`, `value_coef: 0.5`, `ppo_epochs: 6`, `rollout_episodes_per_update: 256`, `updates: 40`, `seeds: [1337, 2027, 31415]`, `synthetic_corrupt_fraction: 0.05`),
  - XGBoost baseline hyperparameters (`n_estimators: 120`, `max_depth: 4`, `learning_rate: 0.08`, `confidence_threshold_grid: [0.15, 0.20, 0.25, 0.30, 0.35]`),
  - `bootstrap_seeds: [1337, 2027, 31415]`, `bootstrap_iterations: 1000`, `output_dir: artifacts/reinforcement/orchestration-v1`, `rl_output_dir: artifacts/reinforcement/rl-router-v1`, `xgb_output_dir: artifacts/reinforcement/xgboost-router-v1`.
- Implement `src/hai/reinforcement/env.py` (pure Python + NumPy, zero `torch`):
  - Fixed ordered `EXPERT_ORDER` (`11` IDs) and discrete `OrchestrationAction` (`0..10` = `CALL:<eid>`, `11` = `STOP_AND_ANSWER`, `12` = `ABSTAIN`, `NUM_ACTIONS = 13`, `OBS_DIM = 72`).
  - `OrchestrationPolicyGuard`: validates integer action IDs (`type(act) in {int, np.integer}` and `not isinstance(act, bool)`, `0 <= act < 13`, allowed by current mask), enforces `max_expert_calls`, enforces malformed-JSON / `TRAIN`-fitted OOD mask (`only ABSTAIN allowed`), blocks non-integer/string/shell commands with `OrchestrationSecurityError`.
  - `compute_episode_reward(final_status, is_correct, is_corrupt, called_experts, expert_costs, cfg)` implementing the `ADR-0011` §2 reward contract.
  - `OrchestrationEnv`: stateful finite-horizon episode simulator supporting both cached outcomes (`TRAIN` fast loop) and live `ExpertAdapter` + `verify_inference_result` + `evidence_hierarchy_consensus(..., preserve_formalized_confidence=True)` execution (`validation_eval` / frozen `TEST`).

### `WS-2`: Deterministic `TRAIN` Cache & Fair `xgboost-router-v1` Baseline (`src/hai/reinforcement/baselines.py`)
- Implement deterministic `build_orchestration_cache(...)` (strictly `split == "train"`, saving `cache-train.jsonl` + `.sha256` alongside `TRAIN` feature standardization stats `feature_mean` / `feature_std`, verified on reload before training PPO).
- Implement `train_xgboost_router(...)` and `route_with_xgboost(...)`:
  - Uses lazy `import xgboost as xgb` inside training/inference functions (never at module top level).
  - Trains one `XGBClassifier(random_state=1337, eval_metric="logloss")` per specialist strictly on `TRAIN` using the same `33` leakage-free features from `extract_multimodal_features`, applies the identical malformed-JSON + `ood_z_threshold` safety shield, selects top expert (plus optional calibrated runner-up within margin) using `prob - cost_weight * expert_cost`, tunes `confidence_threshold` strictly on `validation_eval` under `mean_orchestration_reward`, and persists model artifact (`xgb_router.json` + `.sha256`, `metadata.json`).

### `WS-3`: Constrained Masked PPO Actor-Critic (`src/hai/reinforcement/policy.py`, `src/hai/reinforcement/train.py`)
- Implement `src/hai/reinforcement/policy.py`:
  - `MaskedActorCriticNet` (lazy `torch.nn.Module`: `Linear(72, 128) -> Tanh -> Linear(128, 64) -> Tanh -> policy_head(64, 13) + value_head(64, 1)`), initialized from random weights with explicit `seed`.
  - `NumpyActorCriticPolicy`: pure-NumPy forward pass over the identical MLP weights saved in `policy_weights.npz` (`allow_pickle=False`, `.sha256`-verified) so inference and host tests work cleanly with zero `torch` dependency.
  - Save/load helpers enforcing SHA-256 verification before deserialization (`verify_and_load_checkpoint` for `checkpoint.pt` + `.sha256` with `weights_only=True`, plus `policy_weights.npz` + `.sha256`, `feature_stats.json` + `.sha256`, and `metadata.json`).
- Implement `src/hai/reinforcement/train.py`:
  - Multi-seed PPO trainer (`seeds=[1337, 2027, 31415]`) over `OrchestrationEnv` strictly on `TRAIN` (`cache-train.jsonl` + deterministic `TRAIN`-derived synthetic error/corrupt perturbation slice), using `-1e9` logit masking on invalid actions, GAE advantages, clipped surrogate updates, and entropy regularization.
  - Evaluates trained seed checkpoints on `validation_eval` (`OrchestrationEnv` with real or mock experts) and promotes the best `validation_eval` seed/abstention-threshold configuration to `artifacts/reinforcement/rl-router-v1/` prior to frozen `TEST`.

### `WS-4`: Comparative Evaluator, `hai rl` CLI, & Offline Security/Unit Tests (`src/hai/reinforcement/evaluate.py`, `src/hai/reinforcement/__init__.py`, `src/hai/cli/main.py`, `tests/unit/test_reinforcement.py`)
- Implement `src/hai/reinforcement/evaluate.py`:
  - Runs `evaluate_rl_orchestration(...)` comparing `rl-router-v1` cleanly against `static` (`modality-rule`), `router-v4`, `xgboost` (`xgboost-router-v1`), `all-experts`, and empirical `majority`/`random` baselines on `validation_eval` or frozen `TEST` (`require_real_checkpoints=True` on `TEST`).
  - Records every metric (`mean_orchestration_reward`, `task_accuracy`, `verified_accuracy`, `selective_accuracy`, `coverage`, `abstention_rate`, `cost_adjusted_utility`, `calls_per_request`, `mean_active_parameters`, `irrelevant_expensive_call_rate`, `corrupt_fault_isolation_rate`, `ECE`, `Brier`, median/p95 latency, peak ROCm VRAM, `guard_violations == 0`), computes paired 95% bootstrap CIs (`seeds=[1337, 2027, 31415]`, `1,000` iterations), evaluates Mandatory Gates 1–4 + the `ADR-0011` §4 **Promotion vs Honest Rejection** decision (`rl_promoted: bool`, `retained_default_router`), and writes `orchestration-eval-{split}.json` + `.sha256`.
- Extend `src/hai/cli/main.py` with `hai rl`:
  - `hai rl train-router --environment orchestration-v1 [--config configs/reinforcement/orchestration-v1.yaml] [--require-real-checkpoints]`
  - `hai rl evaluate-router --against static,xgboost,all-experts [--environment orchestration-v1] [--split validation|test] [--config configs/reinforcement/orchestration-v1.yaml] [--require-real-checkpoints]`
- Author comprehensive offline unit tests in `tests/unit/test_reinforcement.py`:
  - Pure-Python/NumPy tests (no `torch`/`xgboost`): `OrchestrationPolicyGuard` rejection of non-integer/out-of-range/string/shell actions, **AST zero-shell/zero-exec static security scan** over all files in `src/hai/reinforcement/`, zero-leakage feature/OOD masking on malformed JSON (`100%` `ABSTAIN` with `0` calls), reward calculation exactness, `NumpyActorCriticPolicy` masked action execution + `.sha256` tamper failure, and subprocess host CLI smoke test (`hai rl evaluate-router --against static,all-experts` with mock/temp config proving `'torch' not in sys.modules` and `'xgboost' not in sys.modules`).
  - Guarded PyTorch/XGBoost tests (`pytest.importorskip`): PPO training convergence on a tiny synthetic multi-step expert pool, `checkpoint.pt` vs `policy_weights.npz` numerical equivalence (`np.allclose`), and full `xgboost-router-v1` + `rl-router-v1` evaluation round-trip.

### `WS-5`: ROCm Execution, Honest RL Decision, Reports, Registry, & `P29` Unlock
- Inside `docker compose run --rm hai`:
  1. `hai rl train-router --environment orchestration-v1 --config configs/reinforcement/orchestration-v1.yaml --require-real-checkpoints` (caches `TRAIN`, fits `xgboost-router-v1`, trains `3`-seed `rl-router-v1`, selects best seed/thresholds strictly on `validation_eval`, writes `validation` report).
  2. Single frozen `TEST` evaluation: `hai rl evaluate-router --against static,router-v4,xgboost,all-experts --environment orchestration-v1 --split test --config configs/reinforcement/orchestration-v1.yaml --require-real-checkpoints`.
- Apply `AGENTS.md` & `ADR-0011` §4 gate honesty:
  - Inspect frozen `TEST` `rl_promoted` (`true` vs `false`): if `rl-router-v1` clears Mandatory Gates 1–4 cleanly AND justifies itself over `xgboost`/`router-v4`, promote it (`retained_default_router: rl-router-v1`); if it clears Gates 1–4 yet fails to beat simpler supervised routers, **honestly reject RL as default** (`rl_promoted: false`, keeping the winning supervised router).
  - Author `docs/experiment-reports/P28-rl-orchestration-YYYY-MM-DD.md` and `docs/model-cards/rl-router-v1.md` with exact measured `VALIDATION` and frozen `TEST` tables, CIs, security verification, latency, VRAM, and promotion/rejection verdict.
  - Record `P28-RL-ORCHESTRATION-V1` in `experiments/registry.yaml`, update `ADR-0011` (`Accepted — Executed`), update `docs/status/phase-state.yaml` (`P28 -> passed` if Mandatory Gates 1–4 pass; unlock **`P29` -> `ready`**), and sync `README.md`, `START_HERE.md`, `ARCHITECTURE.md`, `EVALUATION.md`, and `RESEARCH_PLAN.md`.

### `WS-6`: Offline CI Verification, Post-Edit `audit`, Two-Commit Provenance, & Push
1. Verify `make check`, `python3 scripts/verify-scaffold.py`, `python3 scripts/check-phase.py`, `sha256sum -c SHA256SUMS.txt --quiet`, `git diff --check`, `docker compose run --rm hai pytest -m 'not slow' -q`, and a fresh `/tmp/` git clone offline CI test.
2. Run post-edit `audit` with exact `EXPECTED_FILES`.
3. Commit with two-commit provenance binding (`Commit 1`: code/configs/docs/tests; `Commit 2`: `git_commit`/`main_commit` in `experiments/registry.yaml` + refreshed `REPO_TREE.txt` & `SHA256SUMS.txt`), pass GitHub Actions `CI` on a temporary `ci/...` branch, fast-forward `origin/main`, confirm `CI` + `CodeQL` green on `main`, and delete the temporary branch.

---

## 3. Acceptance Gate Checklist (`ADR-0011` + `P28` Plan)

- [ ] Sandboxed finite action space (`|A| = 13`) enforces `OrchestrationPolicyGuard`, static AST + runtime tests confirm zero shell/arbitrary tool access, and corrupt fault isolation reaches `100.0%` (`36/36`) on frozen `TEST`.
- [ ] `xgboost-router-v1` and `rl-router-v1` fit strictly on `TRAIN` (`1,296` records), tune strictly on `validation_eval`, and are evaluated once on frozen `TEST` (`1,512` valid + `36` corrupt) with `require_real_checkpoints=True` and SHA-256-verified artifacts.
- [ ] Full quality/compute/cost/latency/VRAM comparison (`static`, `router-v4`, `xgboost`, `rl-router-v1`, `all-experts`) is recorded with paired 95% bootstrap CIs (`seeds=[1337, 2027, 31415]`, `1,000` iterations).
- [ ] Mandatory Gates 1–4 pass and the `rl_promoted` vs honest rejection decision (`retained_default_router`) is honestly documented in `docs/experiment-reports/`, `docs/model-cards/rl-router-v1.md`, `experiments/registry.yaml`, and `docs/status/phase-state.yaml`.
- [ ] Host `make check` (including pure-Python no-`torch`/no-`xgboost` `hai rl` CLI checks), ROCm container `pytest -m 'not slow'`, fresh-clone offline CI, `SHA256SUMS.txt`, post-edit `audit`, and GitHub Actions `CI` + `CodeQL` all pass cleanly.

---

## 4. Ready-to-Paste Kickoff Prompt for Fresh `/plan` Session

```text
Follow AGENTS.md, docs/decisions/ADR-0011-compute-aware-rl-orchestration.md, and docs/phase-plans/P28-IMPLEMENTATION-PLAN.md strictly to implement and validate P28 (Compute-aware reinforcement learning orchestration) and unlock P29.

1. Read the mandatory AGENTS.md authority files plus ADR-0011, P28-compute-aware-reinforcement-learning-orchestration.md, and P28-IMPLEMENTATION-PLAN.md first.
2. Preserve all frozen Stage 1–3 and P25–P27 assets listed in P28-IMPLEMENTATION-PLAN.md §0 (zero retraining of upstream experts/world models), keep torch/xgboost/sklearn lazily imported inside functions so host/CI CPU tests and `hai` CLI paths run cleanly without them, keep zero shell/eval/subprocess calls in `src/hai/reinforcement/`, and do NOT modify protected verification anchor files (`Makefile`, `pyproject.toml`, `.github/workflows/ci.yml`, `scripts/verify-scaffold.py`, `scripts/check-phase.py`, `.agents/*`).
3. Spawn `audit` in `MODE: BASELINE`, then implement WS-1 through WS-4 with comprehensive offline unit + security + lazy-CLI tests in `tests/unit/test_reinforcement.py` (guarding real PyTorch/XGBoost tests with `pytest.importorskip`).
4. Once `make check` passes cleanly, execute WS-5 inside `docker compose run --rm hai`:
   - Run `hai rl train-router --environment orchestration-v1 --config configs/reinforcement/orchestration-v1.yaml --require-real-checkpoints` to cache TRAIN, fit xgboost-router-v1, train 3-seed rl-router-v1, and lock hyperparameters on validation_eval
   - Run the single frozen TEST evaluation: `hai rl evaluate-router --against static,router-v4,xgboost,all-experts --environment orchestration-v1 --split test --config configs/reinforcement/orchestration-v1.yaml --require-real-checkpoints`
5. Complete WS-6 honestly under ADR-0011 §4 (promote RL only if justified over router-v4/xgboost on frozen TEST; otherwise honestly record `rl_promoted: false` and retain the winning supervised router): author `docs/experiment-reports/P28-rl-orchestration-*.md` and `docs/model-cards/rl-router-v1.md`, update `experiments/registry.yaml` and `docs/status/phase-state.yaml`, sync README/START_HERE/ARCHITECTURE/EVALUATION/RESEARCH_PLAN/ADR-0011, regenerate `REPO_TREE.txt` & `SHA256SUMS.txt`, pass host + ROCm container + fresh-clone offline tests + post-edit `audit`, bind two-commit git provenance + pass GitHub Actions CI/CodeQL via a temporary `ci/...` branch before fast-forwarding `origin/main`, and clean up the temporary branch.
```
