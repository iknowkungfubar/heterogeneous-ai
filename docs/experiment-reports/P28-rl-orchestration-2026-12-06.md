# P28 Experiment Report — Compute-Aware RL Orchestration (`orchestration-v1`)

**Date:** `2026-12-06`  
**Phase:** `P28` (Milestone `M8` — Learned Orchestration and Lifelong Controls)  
**Experiment ID:** `P28-RL-ORCHESTRATION-V1`  
**Governing ADR:** [`ADR-0011`](../decisions/ADR-0011-compute-aware-rl-orchestration.md)  
**Config:** [`configs/reinforcement/orchestration-v1.yaml`](../../configs/reinforcement/orchestration-v1.yaml)  
**MLflow Run IDs:** train `a7fc6ca17cf7449a9c52a83386c950b4`, frozen test `f5524c192c6d44fa8479f43b88478a61`

---

## 1. Executive Summary & Honest Promotion Verdict (`ADR-0011` §4)

- **Gate Status:** `rl-router-v1` passed **all four Mandatory Gates (1–4)** on both `validation_eval` and frozen `TEST` (`all_mandatory_gates_passed: true`, `0` guard violations, `36/36` (`100.00%`) corrupt input isolation, `0.00%` irrelevant expensive expert calls, `10.96x` reduction in mean expert calls vs `all-experts`, and statistically significant reward gain over `router-v4`: `+0.0240`, paired 95% CI `[+0.0129, +0.0355]`), while achieving the lowest calibration error (`ECE = 0.0288`).
- **Promotion Criterion Result (`ADR-0011` §4):** Against the fair `TRAIN`-fitted supervised baseline `xgboost-router-v1`, `rl-router-v1` did **not** establish superiority on frozen `TEST`:
  - `xgboost-router-v1`: `mean_orchestration_reward = 0.4811`, `task_accuracy = 64.35%` (`973/1512`), `cost_adjusted_utility = 0.6205`, `mean_cost = 0.1536`, `mean_calls = 0.9385` (`11.72x` call reduction vs `all-experts`).
  - `rl-router-v1`: `mean_orchestration_reward = 0.4759`, `task_accuracy = 64.09%` (`969/1512`), `cost_adjusted_utility = 0.6155`, `mean_cost = 0.1693`, `mean_calls = 1.0040` (`10.96x` call reduction vs `all-experts`).
  - Paired bootstrap 95% CIs (`rl-router-v1 - xgboost-router-v1`): reward `[-0.0142, +0.0034]`, utility `[-0.0114, +0.0015]`, accuracy `[-0.0093, +0.0040]` (all straddle zero, with `xgboost` higher in point estimates).
- **Honest Decision:**
  - `rl_promoted: false`
  - `retained_default_router: xgboost-router-v1`
  - `P28` status: `passed` (complexity must earn its place through measured improvement)
  - `P29` unlocked: `ready`

---

## 2. Frozen Upstream Asset Provenance (`P28-IMPLEMENTATION-PLAN.md` §0)

Zero upstream Stage 1–3 or P25–P27 models/datasets were modified or retrained. All nine frozen P25 assets verified byte-for-byte identical before and after frozen `TEST`:

| Asset | SHA-256 |
| --- | --- |
| `data/benchmarks/multimodal-routing-v1/manifest.json` | `4de06e306d3cb5375e791addd2d5495d722520274ceedd8ff3011d6590ed7d76` |
| `data/benchmarks/multimodal-routing-v1/train.jsonl` (`1,296` valid) | `9d9bb4cae6531e1c5c1a1ecf698604748066c4343c76d1380350da85ba72f28a` |
| `data/benchmarks/multimodal-routing-v1/validation_cal.jsonl` (`648` valid) | `11889e240eaab9a6384d16aa51029647127e3e780632564d2d950f09a4abe980` |
| `data/benchmarks/multimodal-routing-v1/validation_eval.jsonl` (`648` valid + `24` corrupt) | `18114da4dc7e8364f539c832b996ccaa7a80465f211938dec6b2def03e0e66f9` |
| `data/benchmarks/multimodal-routing-v1/test.jsonl` (`1,512` valid + `36` corrupt) | `d85510d9b94bf1eb227a2cae74db61570785e4cca916e3724e028e078d22ed4f` |
| `artifacts/routers/router-v4/router.json` | `52dd65b8b8da7f45dcd31d471a0f34538acebff1182c714ef34a6c16283dc77b` |
| `artifacts/calibration/calibrator-v3.json` | `80fecc50a8d11468bb70662056a17f0a7b43f9fd4a0979e63bf622a8dcf7b161` |
| `artifacts/calibration/calibrator-v4.json` | `de009297d85c9df0b85489172880b79b9e3594ac1ed8509a40ad912ea2ffe6ab` |
| `artifacts/ablations/multimodal-routing-test.json` | `36102edb66cd832cdbd580041dac7bd7fab197e353891e022faa76c84ecc6e3d` |

Generated P28 artifacts (`TRAIN` + `validation_eval` + `TEST`):

| Artifact | SHA-256 |
| --- | --- |
| `artifacts/reinforcement/orchestration-v1/cache-train.jsonl` (`1,296` rows) | `3aa825bf93555d5f8afd50ef9c7aa4cacd13b68c79e8423d0e70bc22bbd0917f` |
| `artifacts/reinforcement/orchestration-v1/feature_stats.json` | `e2afa6ee184b96d763639ed853f36614dbb26d8ce46bd63238a395be60f137d8` |
| `artifacts/reinforcement/xgboost-router-v1/xgb_router.json` | `02a7e73daba4870bc99cce7b9d9e38c3c059df023de3dbdc71e592af519cdcc6` |
| `artifacts/reinforcement/rl-router-v1/checkpoint.pt` (`seed=2027`, `18,510` params) | `1855816bb63fccf95cffa19447f8c8ab1907b24de9f5b6776d1e36111bca233b` |
| `artifacts/reinforcement/rl-router-v1/policy_weights.npz` | `3e182cbe23fd5233aee763b62d2df7c9c2f2d8dca88a2528e33504cf3a79dc30` |
| `artifacts/reinforcement/orchestration-v1/orchestration-eval-validation.json` | `8b7646a7eab9a61047b05e94b865730622cf2dc77c3cc90948e593300ddc745f` |
| `artifacts/reinforcement/orchestration-v1/orchestration-eval-test.json` | `c2cdbcb4b14cc62918329ac665fe75a5ca2691348ba8a60fe5670236359c3c5a` |

---

## 3. Root-Cause Diagnostics & Fixes Completed on `validation_eval` Prior to Frozen `TEST`

During iterative `TRAIN` + `validation_eval` development inside `docker compose run --rm hai`, two implementation bugs and one cold-start optimization issue were identified and resolved strictly on `TRAIN` + `validation_eval` before locking hyperparameters and running frozen `TEST` once:

1. **XGBoost threshold drift from feature rounding (`src/hai/reinforcement/baselines.py`):** `build_orchestration_cache` initially rounded `z_clipped` to 6 decimal places while live inference computed unrounded `float` values, shifting XGBoost tree boundary splits on constant modality flags (e.g., `1.414214` vs `1.4142135`). Storing full-precision `float(v)` in `cache-train.jsonl` eliminated the discrepancy.
2. **Cached non-string answer serialization (`src/hai/reinforcement/env.py`):** `_outcome_to_expert_pair` serialized cached expert answers with `json.dumps(answer)`, converting native `bool`, `int`, and `list` answers into strings so `boolean_logic`, `constraints`, `deterministic_sequences`, and `graph_paths` failed equality checks during `TRAIN` simulation. Preserving native answer types aligned simulated `TRAIN` rewards with live evaluator execution.
3. **Cold-start step-0 `ABSTAIN` attraction:** Initializing PPO directly from uniform random logits caused immediate collapse into `ABSTAIN` (`+0.05` safe reward) before discovering higher-reward expert calls. Adding `15` epochs of joint policy+value supervised behavior-cloning warmup (`bc_learning_rate: 0.002`) over deterministic `TRAIN` oracle trajectories prior to `80` updates of clipped masked PPO (`learning_rate: 0.0003`, entropy anneal `0.015 -> 0.003`, `rollout_episodes_per_update: 256`) resolved exploration collapse cleanly.

---

## 4. Three-Seed PPO Summary (`TRAIN -> validation_eval`)

All three governed seeds trained on `cache-train.jsonl` (`1,296` episodes + `TRAIN`-only synthetic anomaly/fault shielding) and were evaluated live on `validation_eval`:

| Seed | `bc_final_loss` | Train Reward (`start -> end`) | `validation_eval` Reward | `validation_eval` Accuracy | Mean Calls | Selected `abstain_threshold` | Elapsed (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `1337` | `0.1247` | `0.7282 -> 0.8195` | `0.3922` | `58.80%` | `0.9821` | `0.00` | `92.29` |
| **`2027` (selected)** | `0.1265` | `0.7532 -> 0.7508` | **`0.3965`** | **`58.95%`** | `0.9881` | `0.30` | `89.33` |
| `31415` | `0.1220` | `0.7178 -> 0.7553` | `0.3922` | `57.87%` | `0.9821` | `0.00` | `95.07` |

Seed `2027` (`abstain_threshold = 0.30`) was locked on `validation_eval` alongside `xgboost-router-v1` (`confidence_threshold = 0.25`, `runner_up_margin = 0.0`).

---

## 5. Live Evaluation Results (`validation_eval` & Frozen `TEST`)

### 5.1 `validation_eval` (`648` valid + `24` corrupt; empirical `majority = 0.0694`, `random = 0.0031`; peak ROCm VRAM `1,164,918,272` B)

| Orchestrator | Mean Reward `[95% CI]` | Accuracy `[95% CI]` | Coverage | Sel. Acc | Utility | Calls (`x` ↓ vs all) | Active Params | Irrel. Exp (%) | Corrupt Iso | ECE / Brier | Lat Med / p95 (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `rl-router-v1` | **`0.3965`** `[0.3442, 0.4490]` | `58.95%` (`382/648`) `[0.5509, 0.6265]` | `0.9244` | `0.6377` | `0.5643` | `1.0062` (`10.93x`) | `1,330,715` | **`0.00%`** | `100.00%` (`24/24`) | `0.0732` / `0.1692` | `1.556` / `5.579` |
| `xgboost-router-v1` | `0.3873` `[0.3355, 0.4404]` | `58.02%` (`376/648`) | `0.9198` | `0.6309` | `0.5569` | `0.9306` (`11.82x`) | `1,293,363` | `0.31%` | `100.00%` (`24/24`) | `0.0771` / — | — |
| `router-v4` | `0.3849` `[0.3303, 0.4398]` | `59.41%` (`385/648`) | `0.9630` | `0.6170` | `0.5690` | `0.9923` | `1,322,944` | `0.00%` | `100.00%` (`24/24`) | `0.0686` / — | — |
| `static` | `0.2990` | `57.72%` (`374/648`) | — | — | `0.4954` | `2.1667` | `17,678,850` | `16.67%` | `95.83%` (`23/24`) | `0.1029` / — | — |
| `all-experts` | `-0.0510` | `57.72%` (`374/648`) | — | — | `0.1467` | `11.0000` | `17,678,850` | `100.00%` | `95.83%` (`23/24`) | — | — |

Paired 95% reward CIs (`rl-router-v1 - baseline`) on `validation_eval`: vs `all-experts` `[+0.4281, +0.4692]`, vs `static` `[+0.0766, +0.1197]`, vs `router-v4` `[-0.0010, +0.0245]`, vs `xgboost` `[-0.0060, +0.0253]`.

### 5.2 Frozen `TEST` (`1,512` valid + `36` corrupt; empirical `majority = 0.0602`, `random = 0.0026`; peak ROCm VRAM `1,164,918,272` B)

| Orchestrator | Mean Reward `[95% CI]` | Accuracy `[95% CI]` | Coverage | Sel. Acc | Verified Acc | Utility (`Mean Cost`) | Calls (`x` ↓ vs all) | Active Params | Irrel. Exp (%) | Corrupt Iso | ECE / Brier / dec ECE | Lat Med / p95 (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **`xgboost-router-v1`** | **`0.4811`** `[0.4485, 0.5142]` | **`64.35%`** (`973/1512`) `[0.6197, 0.6667]` | `0.9259` | **`0.6950`** | `0.1257` | **`0.6205`** (`0.1536`) | **`0.9385`** (`11.72x`) | **`1,279,588`** | `0.26%` | **`100.00%`** (`36/36`) | `0.0412` / **`0.1432`** / `0.0415` | `2.950` / `7.210` |
| `rl-router-v1` | `0.4759` `[0.4423, 0.5094]` | `64.09%` (`969/1512`) `[0.6171, 0.6640]` | `0.9239` | `0.6936` | **`0.1263`** | `0.6155` (`0.1693`) | `1.0040` (`10.96x`) | `1,330,675` | **`0.00%`** | **`100.00%`** (`36/36`) | **`0.0288`** / `0.1523` / **`0.0282`** | **`1.543`** / `26.214` |
| `router-v4` | `0.4519` `[0.4187, 0.4859]` | `63.62%` (`962/1512`) `[0.6118, 0.6607]` | `0.9583` | `0.6639` | **`0.1263`** | `0.6103` (`0.1728`) | `0.9960` | `1,322,944` | **`0.00%`** | **`100.00%`** (`36/36`) | `0.0517` / `0.1697` / `0.0524` | `1.586` / **`5.537`** |
| `static` | `0.3648` `[0.3307, 0.3976]` | `61.71%` (`933/1512`) | — | — | — | `0.5353` (`0.5450`) | `2.1667` | `17,678,850` | `16.67%` | `94.44%` (`34/36`) | `0.0493` / — / — | `2.691` / `205.507` |
| `all-experts` | `0.0154` `[-0.0200, +0.0500]` | `61.71%` (`933/1512`) | — | — | — | `0.1866` (`2.8700`) | `11.0000` | `17,678,850` | `100.00%` | `94.44%` (`34/36`) | `0.0493` / — / — | `0.076` / `5.477` |

### 5.3 Paired 95% Bootstrap Differences (`rl-router-v1 - baseline`) on Frozen `TEST` (`1,000` iterations)

| Comparison | Reward Delta `[95% CI]` | Utility Delta `[95% CI]` | Accuracy Delta `[95% CI]` | Interpretation |
| --- | --- | --- | --- | --- |
| `rl - all-experts` | `[+0.4447, +0.4769]` | `[+0.4183, +0.4399]` | `[+0.0132, +0.0351]` | Strong statistically significant win across all metrics |
| `rl - static` | `[+0.0945, +0.1275]` | `[+0.0684, +0.0924]` | `[+0.0132, +0.0351]` | Strong statistically significant win across all metrics |
| `rl - router-v4` | **`[+0.0129, +0.0355]`** | `[-0.0027, +0.0131]` | `[-0.0033, +0.0126]` | Statistically significant orchestration reward win over `router-v4` |
| `rl - xgboost` | **`[-0.0142, +0.0034]`** | `[-0.0114, +0.0015]` | `[-0.0093, +0.0040]` | No statistically significant edge; `xgboost` leads in point estimates |

### 5.4 Per-Family Accuracy Breakdown on Frozen `TEST`

| Modality Family | `xgboost-router-v1` | `rl-router-v1` | `router-v4` | Notes |
| --- | --- | --- | --- | --- |
| `audio_digit` | **`81.75%`** | `79.76%` | `74.21%` | Learned abstention + better specialization beats `router-v4` |
| `graph_relational` | `53.17%` | `53.17%` (`1.024` calls) | `53.17%` | Identical accuracy across learned routers |
| `speech_asr` | `32.14%` | `32.14%` | `32.14%` | Identical accuracy across learned routers |
| `text_core` | `97.22%` | `97.22%` | `97.22%` | Symbolic verification path preserved cleanly |
| `vision_garment` | `92.86%` | `92.86%` | `92.86%` | Identical accuracy across learned routers |
| `visual_reasoning` | `28.97%` (`0.631` calls) | `29.37%` (`1.000` calls) | **`32.14%`** | `xgboost` aggressively skips low-margin visual reasoning queries (`0.631` calls), trading `-3.17 pp` raw accuracy for lower cost and higher reward |

---

## 6. Mandatory Gate Verification (`ADR-0011` §4)

| Gate | Requirement | Measured Result (`TEST`) | Status |
| --- | --- | --- | --- |
| **Gate 1 (Environment, Guardrail, Security)** | `guard_violations == 0`, `corrupt_isolation_rate == 1.0`, zero shell/eval/subprocess in `src/hai/reinforcement/`, strict SHA-256 + `weights_only=True` | `guard_violations = 0`, `36/36` (`100.00%`) corrupt isolation, offline security unit tests green | **PASS** |
| **Gate 2 (Baseline & Compute-Efficiency Pareto)** | Higher reward than `router-v4`, `static`, `all-experts`; >= `3x` fewer calls than `all-experts`; <= `25%` irrelevant expensive calls | Beats `router-v4` (`+0.0240`, CI `[+0.0129, +0.0355]`), `static` (`+0.1111`), `all-experts` (`+0.4605`); `10.96x` fewer calls; `0.00%` irrelevant expensive calls | **PASS** |
| **Gate 3 (Calibration & Uncertainty Preservation)** | Lower/competitive `ECE` and accurate `verified` provenance | `ECE = 0.0288` (`dec_ECE = 0.0282`, best overall vs `0.0412` XGB / `0.0517` `router-v4`); `verified_accuracy = 0.1263` | **PASS** |
| **Gate 4 (Reproducibility & Honest Promotion Verdict)** | Lazy CLI imports, fresh-clone offline tests, honest promotion rule vs `xgboost-router-v1` | `xgboost-router-v1` leads on reward (`0.4811` vs `0.4759`), acc (`64.35%` vs `64.09%`), utility (`0.6205` vs `0.6155`), and calls (`0.9385` vs `1.0040`) -> `rl_promoted: false`, `retained_default_router: xgboost-router-v1` | **PASS** |

---

## 7. Conclusion & Next Action

Constrained PPO (`rl-router-v1`) demonstrated genuine compute-aware orchestration discipline—beating `router-v4`, `static`, and `all-experts` on orchestration reward, achieving zero guard violations, `100.00%` corrupt input isolation, `0.00%` irrelevant expensive calls, and the lowest `ECE` (`0.0288`). However, because routing decisions over single-turn multimodal inputs with cached/direct modality features are primarily contextual-bandit rather than deep multi-step credit assignment problems, the `TRAIN`-fitted gradient-boosted baseline (`xgboost-router-v1`) achieved superior reward (`0.4811` vs `0.4759`), accuracy (`64.35%` vs `64.09%`), utility (`0.6205` vs `0.6155`), and lower compute cost (`0.9385` vs `1.0040` calls).

Under `AGENTS.md` ("Complexity must earn its place through measured improvement") and `ADR-0011` §4:
- Record **`rl_promoted: false`** and **`retained_default_router: xgboost-router-v1`**.
- Transition **`P28 -> passed`** and unlock **`P29` (Continual learning and regression protection) -> `ready`**.
