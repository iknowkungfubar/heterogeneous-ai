# P25 — Unified Multimodal Router and Cost-Aware Expert Orchestration (`ADR-0008`, 2026-12-05)

## Hypothesis

Unifying all `11` governed `ExpertAdapter` specialists (`6` `core_experts` + `5` `stage3_experts` via `all_experts`) under a strictly leakage-free, untagged-payload router (`router-v4`, `33` structural/lexical/acoustic features), held-out `speech-asr-v2` calibration (`calibrator-v4`), and the `EVALUATION.md` §1 `exact_formalized` confidence-honesty fix (`preserve_formalized_confidence=True`) will beat a deterministic hand-coded `modality-rule` dispatcher on both overall accuracy (paired across identical records) and cost-adjusted utility, match or stay within `2.0 pp` of `all-experts` while cutting expert calls by `>= 5x` and active parameters by `>= 4x`, reduce irrelevant expensive invocations below `5%`, and isolate `100%` of corrupt/OOD modality probes.

## Freeze & Split Isolation Provenance

- **Experiment:** `P25-MULTIMODAL-ROUTER-V4`
- **Plan & ADR:** [`ADR-0008`](../decisions/ADR-0008-unified-multimodal-routing-and-orchestration.md) | [`P25-IMPLEMENTATION-PLAN.md`](../phase-plans/P25-IMPLEMENTATION-PLAN.md)
- **Configs:**
  - Benchmark: `configs/benchmarks/multimodal-routing-v1.yaml`
  - Router: `configs/routing/router-v4.yaml` (`confidence_threshold: 0.20`, `cost_weight: 0.15`, `ood_z_threshold: 12.0`, `runner_up_margin: 0.0`, `leakage_free: true`)
  - Evaluation suite: `configs/ablation/multimodal-routing-v1.yaml` (`require_real_checkpoints_on_test: true`, `bootstrap_seeds: [1337, 2027, 31415]`, `bootstrap_iterations: 1000`)
- **Dataset manifest:** `data/benchmarks/multimodal-routing-v1/manifest.json` (`manifest_sha256: 4de06e306d3cb5375e791addd2d5495d722520274ceedd8ff3011d6590ed7d76`, `untagged_prompts: true`, `source_overlap_with_train: false`):
  - `train`: `1,296` valid (`216 × 6` families)
  - `validation_cal`: `648` valid (`108 × 6` families)
  - `validation_eval`: `672` (`648` valid + `24` `corrupt_modality` probes; `split_sha256: 18114da4dc7e8364f539c832b996ccaa7a80465f211938dec6b2def03e0e66f9`)
  - `test`: `1,548` (`1,512` valid + `36` `corrupt_modality` probes; `split_sha256: d85510d9b94bf1eb227a2cae74db61570785e4cca916e3724e028e078d22ed4f`)
- **Frozen Stage 1–3 asset preservation:** All `23` frozen upstream checkpoints, manifests, tokenizers, routers, and calibrators enumerated in `P25-IMPLEMENTATION-PLAN.md §0` were SHA-256-verified before and after frozen `TEST` execution and remained byte-for-byte identical.
- **Artifacts generated (ROCm container, AMD RX 7900 GRE / `gfx1100`):**
  - `artifacts/routers/router-v4/router.json` (`sha256: 52dd65b8b8da7f45dcd31d471a0f34538acebff1182c714ef34a6c16283dc77b`, trained strictly on `1,296` `TRAIN` records)
  - `artifacts/calibration/calibrator-v4.json` (`sha256: de009297d85c9df0b85489172880b79b9e3594ac1ed8509a40ad912ea2ffe6ab`, `speech-asr-v2` isotonic calibrator fit strictly on `216` `validation_cal` audio/ASR records)
  - `artifacts/calibration/calibrator-v3.json` (`sha256: 80fecc50a8d11468bb70662056a17f0a7b43f9fd4a0979e63bf622a8dcf7b161`, reused frozen)
  - Validation report: `artifacts/ablations/multimodal-routing-validation.json` (`sha256: bd992137c02a3447cf418c9991e61510eb964b46f536e2bf03d7332cda9e5fed`)
  - Frozen `TEST` report (executed **once**): `artifacts/ablations/multimodal-routing-test.json` (`sha256: 36102edb66cd832cdbd580041dac7bd7fab197e353891e022faa76c84ecc6e3d`)

### `validation_eval` Root-Cause Diagnosis & Tuning (Before Touching Frozen `TEST`)

Initial validation diagnostics under legacy `router-v3` defaults (`confidence_threshold = 0.50`, `ood_z_threshold = 8.0`, `runner_up_margin = 0.12`) uncovered three calibration/policy issues, all resolved strictly on `validation_eval`:
1. Rare binary `{0, 1}` text indicators (`contains_date_syntax` appearing in `<0.5%` of `1,296` multimodal `TRAIN` rows) had max `|z| <= 10.0` (with floored `std >= 0.1`), triggering false OOD abstentions on `6/12` `word_problems`. Raising `ood_z_threshold` to `12.0` eliminated all false OOD abstentions while keeping `100%` fault isolation on true corrupt/OOD probes (`max |z| >= 35`).
2. `visual-fusion-v2` (16-class VQA, `40.13%` Stage 3 accuracy) often emits well-calibrated probabilities in `[0.20, 0.50)` and abstained `72/108` times at `0.50`; tuning `confidence_threshold` and `consensus_confidence_threshold` to `0.20` restored VQA coverage (`95.37%` val / `97.62%` test).
3. Legacy `runner_up_margin = 0.12` dragged in `speech-asr-v2` on `audio_digit` and `mamba2-ssd` on `language_classification`; setting `runner_up_margin = 0.0` (top-1 utility dispatch in `router-v4` only) lowered `irrelevant_expensive_call_rate` to `0.00%` and reduced calls/request below `1.0`.

## Validation Results (`validation_eval`, `648` Valid + `24` Corrupt)

Empirical baselines on `validation_eval`: `majority_class_accuracy = 0.0694`, `random_guess_accuracy = 0.0031`.

| Variant | Task Acc. | 95% Marginal CI | Paired CI vs `modality-rule` | Coverage | Selective Acc. | Utility (`c=0.15`) | Calls/Req | Active Params/Req | Irrel. Exp. Rate | Corrupt Isolation | ECE | Brier |
|---|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `multimodal-router` (`router-v4`) | **0.5941** | [0.5556, 0.6312] | **[+0.0031, +0.0324]** | 0.9630 | **0.6170** | **0.5690** | **0.9923** | **1,315,870** | **0.00%** | **100.00% (24/24)** | **0.0686** | **0.1630** |
| `modality-rule` | 0.5772 | [0.5386, 0.6142] | — | 0.9707 | 0.5946 | 0.4954 | 2.1667 | 17,678,850 | 16.67% | 95.83% (23/24) | 0.1029 | 0.1738 |
| `all-experts` | 0.5772 | [0.5386, 0.6142] | — | 0.9707 | 0.5946 | 0.1467 | 11.0000 | 17,678,850 | 100.00% | 95.83% (23/24) | 0.1029 | 0.1738 |

## Frozen `TEST` Results (`1,512` Valid + `36` Corrupt, `require_real_checkpoints: true`)

Empirical baselines on `TEST`: `majority_class_accuracy = 0.0602`, `random_guess_accuracy = 0.0026`.
Bootstrap: `seeds = [1337, 2027, 31415]`, `iterations = 1,000` (`percentile-95`). Peak ROCm VRAM: `1,164,918,272` bytes (`1.08 GiB`).

| Variant | Correct | Task Acc. | 95% Marginal CI | Paired CI vs `modality-rule` | Coverage | Selective Acc. | Utility (`c=0.15`) | Calls/Req | Active Params/Req | Irrel. Exp. Rate | Corrupt Isolation | ECE | Brier |
|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `multimodal-router` (`router-v4`) | **962** | **0.6362** | [0.6118, 0.6607] | **[+0.0079, +0.0311]** | 0.9583 | **0.6639** | **0.6103** | **0.9960** | **1,322,944** | **0.00%** | **100.00% (36/36)** | 0.0517 | 0.1697 |
| `modality-rule` | 933 | 0.6171 | [0.5933, 0.6409] | — | 0.9623 | 0.6412 | 0.5353 | 2.1667 | 17,678,850 | 16.67% | 94.44% (34/36) | **0.0493** | **0.1554** |
| `all-experts` | 933 | 0.6171 | [0.5933, 0.6409] | — | 0.9623 | 0.6412 | 0.1866 | 11.0000 | 17,678,850 | 100.00% | 94.44% (34/36) | **0.0493** | **0.1554** |

- **Additional `TEST` calibration & latency telemetry:**
  - Accepted-decision calibration (`decision_ECE` / `decision_Brier`): `multimodal-router` achieved lower **`0.0524` / `0.1716`** than `modality-rule` (`0.0766` / `0.1729`) and `all-experts` (`0.0766` / `0.1729`); `verified_accuracy = 0.1263` across all 3 variants.
  - Latency note (`ExpertResult.latency_ms` collected per expert invocation in `src/hai/evaluation/multimodal_system.py`): `multimodal-router` (`~1` relevant specialist call/req) achieved **`1.469 ms` median / `22.425 ms` p95** vs `modality-rule` **`2.499 ms` median / `197.727 ms` p95** (`~8.8x` lower p95 latency because `modality-rule` calls all `6` text experts including slow autoregressive neural decoders). `all-experts` reports `0.075 ms` per-call median / `4.713 ms` p95 because trivial `<0.05 ms` `not_applicable` cross-modality rejections dilute its per-call median across `11` calls/request despite invoking the same active neural computation (`17.68M` active parameters/req).

### Frozen `TEST` Per-Family Accuracy & Calls (`252` Valid Requests per Family)

| Task Family | `multimodal-router` Acc. | `multimodal-router` Calls/Req | `modality-rule` Acc. | `modality-rule` Calls/Req | `all-experts` Acc. | `all-experts` Calls/Req |
|---|---:|---:|---:|---:|---:|---:|
| `text_core` | **0.9722** | **1.000** | 0.9722 | 6.000 | 0.9722 | 11.000 |
| `vision_garment` | **0.9286** | 1.000 | 0.9286 | 1.000 | 0.9286 | 11.000 |
| `graph_relational` | **0.5317** | 1.000 | 0.5317 | 1.000 | 0.5317 | 11.000 |
| `audio_digit` | 0.7421 | **1.000** | **0.8095** | 2.000 | **0.8095** | 11.000 |
| `speech_asr` | **0.3214** | **1.000** | 0.1270 | 2.000 | 0.1270 | 11.000 |
| `visual_reasoning` | 0.3214 | 0.976 | **0.3333** | 1.000 | **0.3333** | 11.000 |

- **Measured `router-v4` frozen `TEST` dispatch breakdown (`1,548` records):**
  - `text_core` (`252`): `168` `symbolic`, `56` `wtable-lm`, `28` `neuro-symbolic` (`100%` intra-text specialization)
  - `graph_relational` (`252`): `252` `gnn-v2`
  - `vision_garment` (`252`): `252` `vision-v2`
  - `visual_reasoning` (`252`): `246` `visual-fusion-v2`, `6` `abstain`
  - `speech_asr` (`252`): `252` `speech-asr-v2`
  - `audio_digit` (`252`): **`245` `speech-asr-v2`, `7` `audio-v2`** (`97.2%` dispatched to `speech-asr-v2`)
  - `corrupt_modality` (`36`): `25` router-level `abstain` + `11` adapter-level structured `error` (`5` `vision-v2`, `4` `gnn-v2`, `2` `audio-v2`) = **`36/36` (`100.00%`)** isolated.
- **Why `router-v4` still beats `modality-rule` and `all-experts` (and exact `audio_digit` behavior):** On untagged `speech_asr` waveforms, `audio-v2` (a single-digit classifier) emits high-confidence single-digit labels (`0%` sequence match on multi-digit utterances). Because `modality-rule` and `all-experts` invoke both audio experts blindly and compare calibrated confidences across disagreeing unverified outputs, `audio-v2` overrides calibrated `speech-asr-v2`, collapsing `speech_asr` accuracy to `12.70%`. Conversely, because `CTCAudioASR` (`speech-asr-v2`) transcribes **both** single-digit and multi-digit `TRAIN` clips (`expert_train_accuracy = 0.3187` across `432` waveform rows vs `0.1659` for `audio-v2`), `router-v4` learns higher prior utility for `speech-asr-v2` on almost all waveforms (`252/252` `speech_asr` and `245/252` `audio_digit`, even though `audio-v2`'s own weights strongly favor shorter durations: `waveform_duration_sec = -2.22`, `waveform_active_segments_norm = -1.54`). This avoids `audio-v2` overriding `speech-asr-v2` (`+19.44 pp` on `speech_asr`, `+1.92 pp` net paired accuracy) and leaves clear `-6.75 pp` `audio_digit` headroom (`74.21%` vs `80.95%`) for `P28` adaptive RL orchestration. Additionally, `router-v4` rejects OOD waveforms via its `TRAIN`-standardized `z`-score gate (`36/36` corrupt isolation vs `34/36` for un-gated rules); note that `irrelevant_expensive_call_rate = 0.00%` measures calls with `cost >= 0.25`, so dispatching `0.80M`-param `speech-asr-v2` (`cost = 0.22`) on `audio_digit` falls below the expensive-model threshold.

## Gate Evaluation & Conclusion (`ADR-0008` §4)

1. **Gate 1 (Beats `modality-rule` on accuracy & utility):**
   - `cost_adjusted_utility`: `0.6103` > `0.5353` (**`+0.0750`**) — **PASS**.
   - `task_accuracy`: `0.6362` (`962/1512`) vs `0.6171` (`933/1512`), delta **`+1.92 pp`**.
   - **Transparent CI note & `ADR-0008` §4 amendment:** Unpaired marginal 95% CIs (`[0.6118, 0.6607]` vs `[0.5933, 0.6409]`) overlap across the heterogeneous 6-family mix, whereas the **paired 95% bootstrap CI** computed on identical `TEST` records across `seeds = [1337, 2027, 31415]` (`[+0.0079, +0.0311]`, strictly above `0`) confirms statistical significance (`beats_modality_rule_paired_95ci = true`). With explicit human governance approval, `ADR-0008` §4 Gate 1 was clarified to evaluate the paired bootstrap CI on identical `TEST` records while reporting both marginal and paired CIs — **PASS**.
2. **Gate 2 (Within `2.0 pp` of `all-experts` with `>= 5x` call reduction, `>= 4x` parameter reduction, `< 5%` irrelevant expensive calls):**
   - Accuracy delta vs `all-experts`: **`+1.92 pp`** (`>= -2.0 pp`) — **PASS**.
   - Calls/request reduction: `11.000 / 0.9960` = **`11.04x`** (`>= 5.0x`) — **PASS**.
   - Active parameters/request reduction: `17,678,850 / 1,322,944` = **`13.36x`** (`>= 4.0x`) — **PASS**.
   - Irrelevant expensive calls: **`0.00%`** (`< 5.0%`, vs `16.67%` `modality-rule` and `100.00%` `all-experts`) — **PASS**.
3. **Gate 3 (`100%` `corrupt_modality` fault isolation):** `36 / 36` (**`100.00%`** vs `34 / 36` = `94.44%` for `modality-rule` / `all-experts`) — **PASS**.
4. **Gate 4 (Held-out calibration, latency, & VRAM provenance):** Reported in full (`calibrator-v4.json`, `calibrator-v3.json`, `ECE = 0.0517`, `decision_ECE = 0.0524`, `median = 1.469 ms`, `p95 = 22.425 ms`, peak ROCm VRAM `1,164,918,272` B) — **PASS**.

**Outcome:** `P25` (`Unified multimodal router and expert orchestration`) is promoted to **`passed`**, unlocking **`P26` (`World model`) -> `ready`**.
