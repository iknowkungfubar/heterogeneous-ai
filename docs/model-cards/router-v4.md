# Model Card: `router-v4` (Unified Multimodal Cost-Aware Task Router)

## Purpose

Leakage-free multi-label linear task router dispatching untagged requests across all `11` governed heterogeneous experts (`6` `core_experts` + `5` `stage3_experts` via `all_experts`) in `src/hai/routing/router.py` without reading benchmark `"category"` or `"modality"` tags ([ADR-0008](../decisions/ADR-0008-unified-multimodal-routing-and-orchestration.md)).

## Architecture & Feature Contract

- **Model type:** `TRAIN`-standardized multi-label L2-regularized logistic router (`l2 = 0.25`, `steps = 800`, `lr = 0.1`, schema `router-v4`, `mode: multimodal`).
- **Feature dimensionality:** `33` strictly payload-derived features (`_MULTIMODAL_FEATURE_ORDER`):
  - `17` lexical/structural text features (`_FEATURE_ORDER`, computed from raw plain text or from `"question"` inside Visual QA JSON; zeroed on non-text payloads without a question);
  - `16` raw JSON & acoustic signal features: `is_json_payload`, `is_valid_json`, `has_graph_keys`, `has_image_key`, `has_question_key`, `has_waveform_key`, `graph_node_count_norm`, `image_height_norm`, `image_width_norm`, `question_length_norm`, `waveform_duration_sec`, `waveform_sample_count_norm`, `waveform_rms`, `waveform_zcr`, `waveform_silence_fraction`, and `waveform_active_segments_norm` (with finite `100.0` sentinel values for `NaN`/`Inf`/malformed arrays to isolate corrupt payloads cleanly).
- **Audio/ASR disambiguation:** Both `audio_digit` and `speech_asr` arrive as untagged `{"waveform": [...], "sample_rate": 8000}` JSON payloads so no task label leaks. `router-v4` scores `audio-v2` vs `speech-asr-v2` strictly via raw acoustic signal statistics (`waveform_duration_sec`, `waveform_sample_count_norm`, RMS, ZCR, 20 ms frame-energy silence fraction, and active speech-segment count): `audio-v2` learns strong short-duration weights (`waveform_duration_sec = -2.22`, `waveform_active_segments_norm = -1.54`), while `speech-asr-v2` achieves higher dual-family `TRAIN` accuracy (`0.3187` vs `0.1659`), dispatching `252/252` `speech_asr` and `245/252` `audio_digit` frozen `TEST` waveforms (`7` `audio-v2`) cleanly with `0` audio-confusion overrides.

## Inference Policy & Cost Priors

- **Validation-tuned routing thresholds (`configs/routing/router-v4.yaml`):**
  - `confidence_threshold: 0.20`
  - `cost_weight: 0.15`
  - `ood_z_threshold: 12.0`
  - `runner_up_margin: 0.0` (top-1 utility dispatch persisted in `router-v4` artifact only; `router-v1`..`router-v3` schemas unchanged)
- **Measured compute-cost priors (`_DEFAULT_EXPERT_COSTS`):**
  - Core & formal/symbolic: `symbolic: 0.05`, `wtable-lm: 0.10`, `neuro-symbolic: 0.25`, `mamba2-ssd: 0.40`, `hybrid-8-1: 0.50`, `transformer-mla: 0.65`
  - Stage 3 perception & graph: `gnn-v2: 0.12`, `vision-v2: 0.16`, `audio-v2: 0.18`, `speech-asr-v2: 0.22`, `visual-fusion-v2: 0.24`

## Training Data, Calibration & Artifact Provenance

- **Training split:** Strictly `multimodal-routing-v1` `TRAIN` (`1,296` records = `216 × 6` task families; `leakage_free: true`, `untagged_prompts: true`, `source_overlap_with_train: false`).
  - `configs/benchmarks/multimodal-routing-v1.yaml` / `data/benchmarks/multimodal-routing-v1/manifest.json` `sha256: 4de06e306d3cb5375e791addd2d5495d722520274ceedd8ff3011d6590ed7d76`
- **Router artifact:** `artifacts/routers/router-v4/router.json` (`sha256: 52dd65b8b8da7f45dcd31d471a0f34538acebff1182c714ef34a6c16283dc77b`).
- **Held-out calibrators (disjoint `validation_cal` split):**
  - Core & Stage 3 pre-calibrated adapters: `artifacts/calibration/calibrator-v3.json` (`sha256: 80fecc50a8d11468bb70662056a17f0a7b43f9fd4a0979e63bf622a8dcf7b161`) + individual `gnn-v2`, `vision-v2`, `visual-fusion-v2`, `audio-v2` calibrators.
  - Uncalibrated `speech-asr-v2` isotonic calibrator fit on `216` `validation_cal` audio/ASR rows: `artifacts/calibration/calibrator-v4.json` (`sha256: de009297d85c9df0b85489172880b79b9e3594ac1ed8509a40ad912ea2ffe6ab`, `calibration_ece = 0.1770`, `calibration_brier = 0.2284`).

## Evaluation Summary (`require_real_checkpoints: true` on `TEST`)

- **`validation_eval` (`648` valid + `24` corrupt):**
  - `multimodal-router` (`router-v4`): `task_accuracy = 0.5941` (`385/648`, marginal 95% CI `[0.5556, 0.6312]`, paired 95% CI vs `modality-rule`: `[+0.0031, +0.0324]`), `cost_adjusted_utility = 0.5690`, `calls_per_request = 0.9923` (`11.09x` fewer vs `all-experts`), `mean_active_parameters = 1,315,870` (`13.44x` fewer vs `all-experts`), `irrelevant_expensive_call_rate = 0.00%`, `corrupt_fault_isolation_rate = 1.0000` (`24/24`), `ECE = 0.0686`, `Brier = 0.1630`.
  - `modality-rule`: `task_accuracy = 0.5772` (`374/648`), `cost_adjusted_utility = 0.4954`, `calls_per_request = 2.1667`, `irrelevant_expensive_call_rate = 16.67%`, `corrupt_fault_isolation_rate = 0.9583` (`23/24`).
- **Frozen `TEST` (`1,512` valid + `36` corrupt, `seeds = [1337, 2027, 31415]`):**
  - Empirical baselines: `majority_class_accuracy = 0.0602`, `random_guess_accuracy = 0.0026`.
  - **`multimodal-router` (`router-v4`):** `task_accuracy = 0.6362` (`962/1512`, marginal 95% CI `[0.6118, 0.6607]`, **paired 95% CI vs `modality-rule`: `[+0.0079, +0.0311]`**), `coverage = 0.9583`, `selective_accuracy = 0.6639`, `cost_adjusted_utility = 0.6103` (`mean_cost = 0.1728`), `calls_per_request = 0.9960` (**`11.04x`** ↓ vs `all-experts`), `mean_active_parameters = 1,322,944` (**`13.36x`** ↓ vs `all-experts`), `irrelevant_expensive_call_rate = 0.00%`, `corrupt_fault_isolation_rate = 1.0000` (`36/36`), `ECE = 0.0517`, `Brier = 0.1697`, `decision_ECE = 0.0524`, `decision_Brier = 0.1716`, `median_latency = 1.469 ms`, `p95_latency = 22.425 ms`, peak ROCm VRAM `1,164,918,272` bytes (`1.08 GiB` on AMD RX 7900 GRE).
  - **`modality-rule`:** `task_accuracy = 0.6171` (`933/1512`, marginal 95% CI `[0.5933, 0.6409]`), `cost_adjusted_utility = 0.5353` (`mean_cost = 0.5450`), `calls_per_request = 2.1667`, `mean_active_parameters = 17,678,850`, `irrelevant_expensive_call_rate = 16.67%`, `corrupt_fault_isolation_rate = 0.9444` (`34/36`), `ECE = 0.0493`, `Brier = 0.1554`, `decision_ECE = 0.0766`.

## Limitations & Deferred Scope

1. **Linear waveform-head dominance (`audio_digit` vs `speech_asr`):** Because `CTCAudioASR` (`speech-asr-v2`) predicts both single-digit and multi-digit `TRAIN` clips (`expert_train_accuracy = 0.3187` across `432` waveform rows vs `0.1659` for single-digit `audio-v2`), `router-v4`'s linear log-odds favor `speech-asr-v2` on `245/252` `audio_digit` `TEST` clips (`7/252` routed to `audio-v2`), despite `audio-v2`'s negative duration weights (`-2.22`). That avoids `audio-v2` overriding `speech-asr-v2` on `speech_asr` (`32.14%` vs `12.70%` `+19.44 pp`), trading `-6.75 pp` on `audio_digit` (`74.21%` vs `80.95%` on `modality-rule`) for a net `+1.92 pp` paired gain (`[+0.79 pp, +3.11 pp]`) while leaving clear `+6.75 pp` `audio_digit` headroom for `P28` adaptive RL orchestration. (Note also that `irrelevant_expensive_call_rate = 0.00%` measures calls with `cost >= 0.25`; `speech-asr-v2` has `cost = 0.22`.)
2. **`visual_reasoning` ceiling:** `router-v4` (`32.14%` on `TEST`) is bounded by the frozen `P22-v2` `visual-fusion-v2` VQA specialist (`40.13%` on `visual-objective-v2` `TEST`) and a `2.38%` (`6/252`) confidence abstention rate at `confidence_threshold = 0.20`.
3. **Linear boundary & deferred retrieval:** `router-v4` is a fixed ridge-logistic policy (`P25`); adaptive RL compute orchestration belongs to `P28`, and split-isolated `TEST` integration of `dual-encoder-v1` retrieval (`P15`) is deferred to `P33`.
