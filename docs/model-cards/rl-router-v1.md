# Model Card — `rl-router-v1` (`orchestration-v1`)

## Overview

- **Model ID:** `rl-router-v1` (comparative evaluated alongside supervised baseline `xgboost-router-v1`)
- **Phase / ADR:** `P28` (`Milestone M8` — [`ADR-0011`](../decisions/ADR-0011-compute-aware-rl-orchestration.md))
- **Governance Status:** **Passed research gate; NOT promoted (`rl_promoted: false`, `retained_default_router: xgboost-router-v1`)**
- **Experiment Report:** [`P28-rl-orchestration-2026-12-06.md`](../experiment-reports/P28-rl-orchestration-2026-12-06.md)
- **Config:** [`configs/reinforcement/orchestration-v1.yaml`](../../configs/reinforcement/orchestration-v1.yaml)

---

## Architecture & Action Space

- **Policy / Critic Network (`NumpyActorCriticPolicy` / `TorchActorCritic`):**
  - Input: `OBS_DIM = 72` (`z_clipped` normalized query features, modality flags, step progress, active-call mask, cumulative normalized cost, best current answer confidence, conflict indicator)
  - Trunk: `72 -> 128 (Tanh) -> 64 (Tanh)`
  - Actor head: `64 -> 13` masked discrete action logits (`|A| = 13`)
  - Critic head: `64 -> 1` scalar value estimate
  - Total parameters: **`18,510`**
- **Action Space (`|A| = 13`):**
  - `0..10`: Call one of the `11` governed Stage 1–3 experts (`EXPERT_ORDER`) without replacement
  - `11`: `STOP_AND_ANSWER` (emit best current answer / calibration score)
  - `12`: `ABSTAIN` (when input is unsafe/unreliable or confidence `< abstain_threshold`, `0.30` for selected seed `2027`)
- **Hard Safety Guard (`OrchestrationPolicyGuard`):**
  - Strict integer action bounds & single-call-per-expert masking (`max_expert_calls = 3`)
  - Non-learned shield rejecting OOD (`z > 12`), malformed-JSON inputs, and adapter fault `status == "error"` to `ABSTAIN`
  - Zero shell, `eval`, or subprocess capabilities in `src/hai/reinforcement/`

---

## Training & Checkpoints

- **Training Split:** `cache-train.jsonl` (`1,296` `TRAIN` rows, SHA-256 `3aa825bf93555d5f8afd50ef9c7aa4cacd13b68c79e8423d0e70bc22bbd0917f`) + `TRAIN`-only synthetic fault/anomaly perturbations. Zero `validation_cal`, `validation_eval`, or `TEST` rows touched during training.
- **Warmup & PPO Schedule:**
  - `15` epochs joint policy+value supervised behavior-cloning warmup (`bc_learning_rate = 0.002`)
  - `80` updates clipped masked PPO (`learning_rate = 0.0003`, `rollout_episodes_per_update = 256`, entropy coefficient linear decay `0.015 -> 0.003`)
  - Multi-seed training across `[1337, 2027, 31415]`; **`seed=2027`** selected on `validation_eval` (`0.3965` reward, `58.95%` accuracy, `abstain_threshold = 0.30`).
- **Artifacts:**
  - `artifacts/reinforcement/rl-router-v1/checkpoint.pt` — SHA-256 `1855816bb63fccf95cffa19447f8c8ab1907b24de9f5b6776d1e36111bca233b` (verified & loaded with `weights_only=True`)
  - `artifacts/reinforcement/rl-router-v1/policy_weights.npz` — SHA-256 `3e182cbe23fd5233aee763b62d2df7c9c2f2d8dca88a2528e33504cf3a79dc30` (`allow_pickle=False`)
  - Companion retained baseline `artifacts/reinforcement/xgboost-router-v1/xgb_router.json` — SHA-256 `02a7e73daba4870bc99cce7b9d9e38c3c059df023de3dbdc71e592af519cdcc6`

---

## Frozen `TEST` Evaluation (`1,512` valid + `36` corrupt)

| Metric | `rl-router-v1` | `xgboost-router-v1` (Retained) | `router-v4` | `static` | `all-experts` |
| --- | --- | --- | --- | --- | --- |
| **Mean Reward** | `0.4759` `[0.4423, 0.5094]` | **`0.4811`** `[0.4485, 0.5142]` | `0.4519` | `0.3648` | `0.0154` |
| **Task Accuracy** | `64.09%` (`969/1512`) | **`64.35%`** (`973/1512`) | `63.62%` | `61.71%` | `61.71%` |
| **Cost-Adjusted Utility** | `0.6155` | **`0.6205`** | `0.6103` | `0.5353` | `0.1866` |
| **Mean Expert Calls** | `1.0040` (`10.96x` ↓) | **`0.9385`** (`11.72x` ↓) | `0.9960` | `2.1667` | `11.0000` |
| **Corrupt Isolation** | **`100.00%`** (`36/36`) | **`100.00%`** (`36/36`) | `100.00%` | `94.44%` | `94.44%` |
| **Irrelevant Exp Calls** | **`0.00%`** | `0.26%` | `0.00%` | `16.67%` | `100.00%` |
| **Guard Violations** | **`0`** | — | — | — | — |
| **ECE / Brier** | **`0.0288`** / `0.1523` | `0.0412` / **`0.1432`** | `0.0517` / `0.1697` | `0.0493` / — | `0.0493` / — |

---

## Known Limitations & Operational Recommendation

- **Why `rl_promoted: false`:** On single-turn multimodal benchmark episodes where tabular feature representations already predict the best specialist cleanly, RL credit assignment offers no net reward, accuracy, or cost improvement over fair supervised gradient-boosted routing (`xgboost-router-v1`, paired reward 95% CI `[-0.0142, +0.0034]`).
- **Strengths Observed:** `rl-router-v1` achieved statistically significant reward gains over `router-v4` (`+0.0240`, CI `[+0.0129, +0.0355]`), `static`, and `all-experts`, maintained `0.00%` irrelevant expensive calls and `0` guard violations, and produced the lowest `ECE` (`0.0288`).
- **Operational Status:** Retain `xgboost-router-v1` as the default `P28` benchmark orchestrator; keep `rl-router-v1` archived with full SHA-256 verification and offline NumPy weights for reproducibility and continual-learning regression baselines in `P29`.
