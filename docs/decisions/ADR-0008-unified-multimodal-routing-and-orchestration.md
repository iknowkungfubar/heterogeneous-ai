# ADR-0008: Unified Multimodal Routing and Cost-Aware Expert Orchestration (`P25`)

## Status

Accepted — Executed (`2026-12-05`). Extends [ADR-0003](ADR-0003-evaluation-before-multimodality.md), [ADR-0005](ADR-0005-core-remediation-and-hybrid-architecture.md), [ADR-0006](ADR-0006-stage-2b-neuro-symbolic-and-calibration-remediation.md), and [ADR-0007](ADR-0007-stage-3-graph-and-multimodal-remediation.md) to define the leakage-free routing contract, split-isolated benchmark, empirical baselines, calibration honesty fix (`EVALUATION.md` §1), and scientific acceptance gate for `P25` (`Unified multimodal router and expert orchestration`). `P25` passed all frozen `TEST` gates under the Gate 1 paired-CI clarification (`P25 -> passed`, `P26 -> ready`).

## Context

With Stages 1, 2A, 2B, and 3 complete (`P00`–`P24` all `passed`), the repository exposes `11` governed `ExpertAdapter` specialists backed by SHA-256-verified checkpoints and `TRAIN`-only compiled tables:

- **`core_experts` (`6` text/formal specialists in `src/hai/experts/protocol.py`):** `symbolic`, `wtable-lm`, `neuro-symbolic` (`HYBR-0001-FORMAL-SFT`), `transformer-mla` (`TMLA-0001`), `mamba2-ssd` (`MSSD-0001`), `hybrid-8-1` (`HYBR-0001`).
- **`stage3_experts` (`5` perception/graph specialists in `src/hai/experts/protocol.py`):** `gnn-v2` (`RelationalGNN`), `vision-v2` (`ConvStemViT`), `visual-fusion-v2` (`FusionModelV2` projection), `audio-v2` (`AudioConformerTiny`), `speech-asr-v2` (`CTCAudioASR`).

Currently these two groups operate in isolation: `router-v3` (`src/hai/routing/router.py`) inspects only the `17` text features of `core-objective-v3`, while `stage3_experts` require explicit `{"modality": "..."}` JSON headers inside `prompt` and are not yet scored inside a unified router, consensus, and cost-utility harness. Simply passing `"modality"` labels into the router would leak ground-truth task identity (especially between single-digit audio clips for `audio-v2` and variable-length spoken sequences for `speech-asr-v2`), violating `AGENTS.md` and `EVALUATION.md`.

## Decision

Implement `P25` as an end-to-end, zero-leakage multimodal routing and orchestration system over all `11` governed specialists, preserving backward compatibility for all `v1`–`v3` configs and explicit Stage 3 adapters:

### 1. Untagged Raw-Payload Dispatch Contract (Zero Modality/Category Leakage)
- Benchmark records in `multimodal-routing-v1` provide raw structural inputs without `"modality"` or `"category"` tags inside the router input or expert prompt:
  - Plain text strings (`text_core`),
  - Graph JSON (`{"features": ..., "adjacency": ..., "target_node": ...}`),
  - Single-image JSON (`{"image": 28x28}`),
  - Visual QA JSON (`{"image": 56x56, "question": "..."}`),
  - Raw waveform JSON (`{"waveform": [...], "sample_rate": 8000}`) for **both** isolated digit classification (`audio_digit`) and variable-length multi-digit transcription (`speech_asr`).
- Extend `_parse_modality_payload` in `src/hai/experts/protocol.py` and add `all_experts(train_records=..., root=..., require_real_checkpoints=...)`:
  - Explicit `"modality"` tags continue to work identically so all Stage 3 unit tests remain unchanged.
  - When `"modality"` is omitted, each Stage 3 adapter checks structural key compatibility safely (e.g., `features`+`adjacency` -> `gnn-v2`; `image` without `question` -> `vision-v2`; `image`+`question` -> `visual-fusion-v2`; `waveform` without `features`/`image` -> both `audio-v2` and `speech-asr-v2` return applicable predictions rather than rejecting untagged waveforms via ground-truth tags).
  - Text/core specialists return `not_applicable` cleanly on non-text JSON payloads rather than misinterpreting serialized numeric matrices as math text.

### 2. Split-Isolated `multimodal-routing-v1` Benchmark (Zero External Downloads)
- Construct deterministically from already-governed local datasets (`core-objective-v3`, `relational-graphs-v2`, `fashion-mnist-v1`, `visual-objective-v2`, `fsdd-v1`), keeping every source split strictly isolated across:
  - `TRAIN` (router fitting only),
  - `VALIDATION` partitioned deterministically into disjoint `validation_cal` (per-expert held-out calibrator fitting) and `validation_eval` (threshold/cost tuning & validation reporting),
  - Frozen `TEST` (evaluated once at acceptance gate with `require_real_checkpoints=True`).
- Cover `6` valid task families (`text_core`, `graph_relational`, `vision_garment`, `visual_reasoning`, `audio_digit`, `speech_asr`) plus a dedicated `corrupt_modality` fault-isolation slice (malformed arrays, `NaN`/`Inf`, empty waveforms/questions, truncated JSON, out-of-range `target_node`, and OOD inputs).
- **Audio/ASR disambiguation integrity:** Both `audio_digit` and `speech_asr` emit untagged `{"waveform": ..., "sample_rate": 8000}` payloads derived strictly from speaker-disjoint `fsdd-v1` partitions (`source_overlap_with_train == False`), forcing the router to distinguish isolated clips from `2–5` digit utterances strictly via raw acoustic signal properties.

### 3. Leakage-Free Cost-Aware Multimodal Router (`router-v4`, `configs/routing/router-v4.yaml`)
- Extend `src/hai/routing/router.py` (preserving `router-v1`/`v2`/`v3` compatibility) with purely structural/signal features extracted without reading `"category"` or `"modality"`:
  - Existing `17` text features (zeroed cleanly when payload is structured JSON unless `"question"` text is present, in which case text features are extracted from `"question"`),
  - Raw JSON structural indicators (`has_graph_keys`, `has_image_key`, `has_question_key`, `has_waveform_key`, `graph_node_count_norm`, `image_height_norm`, `image_width_norm`, `question_length_norm`),
  - Acoustic signal features computed from raw `waveform` samples (`waveform_duration_sec`, `waveform_rms`, `waveform_zcr`, `waveform_silence_fraction`, `waveform_active_segments_norm`).
- Standardize features strictly on `TRAIN`, fit per-expert ridge logistic predictors over all `11` specialists weighted by measured compute cost priors (`_DEFAULT_EXPERT_COSTS` extended for `gnn-v2`, `vision-v2`, `visual-fusion-v2`, `audio-v2`, `speech-asr-v2`), and enforce `ood_z_threshold` + `confidence_threshold` abstention.

### 4. Empirical Baselines, `EVALUATION.md` §1 Honesty Fix, & Acceptance Gate
- Implement `EVALUATION.md` §1 ("Known Stage 3 (`P25`/`P33`) Enhancements") in the unified `P25` orchestrator (`src/hai/evaluation/multimodal_system.py`):
  - Reserve `cal_conf = 1.0` strictly for `exact_deterministic` checks; keep the specialist's calibrated probability for `exact_formalized` results rather than forcing `1.0` unless semantically round-trip verified.
- Evaluate `router-v4` on `VALIDATION` (`validation_eval`) and frozen `TEST` (`require_real_checkpoints=True`) against empirical baselines measured on the exact same records:
  - `modality-rule`: deterministic rule-based modality dispatcher that calls all structurally compatible experts for the detected input type without learned intra-modality selection (notably invoking both `audio-v2` and `speech-asr-v2` on waveforms and all text specialists on text);
  - `all-experts`: invokes all `11` specialists per request;
  - Empirical `majority` and seeded `random` baselines.
- **Promote `P25 -> passed` (and `P26 -> ready`) only when ALL hold on frozen `TEST`:**
  1. `router-v4` beats `modality-rule` on overall `task_accuracy` with a strictly positive **paired 95% bootstrap CI** (`acc(router-v4) - acc(modality-rule) > 0` across `seeds=[1337, 2027, 31415]` on identical `TEST` records, reporting the unpaired marginal 95% CIs alongside it for full transparency; amended 2026-12-05 with explicit human approval because unpaired marginal CIs conflate cross-family difficulty variance with policy delta on identical records) **and** on cost-adjusted utility (`task_accuracy - cost_weight * mean_cost`);
  2. `router-v4` stays within `<= 2.0 pp` of `all-experts` `task_accuracy` while achieving `>= 5x` fewer calls/request, `>= 4x` fewer active parameters/request, and `< 5%` irrelevant expensive expert invocation rate;
  3. `100%` of `corrupt_modality` probes return structured `"error"` / `"abstain"` decisions with zero unhandled exceptions;
  4. Held-out `ECE` / `Brier` (fit on `validation_cal`), median/p95 latency, and peak ROCm VRAM are reported in `docs/experiment-reports/` and `experiments/registry.yaml`.

*Executed frozen `TEST` outcome (`P25-MULTIMODAL-ROUTER-V4`, `1,512` valid + `36` corrupt):* `router-v4` achieved `63.62%` (`962/1512`, marginal 95% CI `[61.18%, 66.07%]`, paired 95% CI vs `modality-rule` `[+0.79 pp, +3.11 pp]`) vs `modality-rule` `61.71%` (`[59.33%, 64.09%]`), utility `0.6103` vs `0.5353`, `0.9960` calls/request (`11.04x` ↓ vs `all-experts`), `1.32M` active params (`13.36x` ↓ vs `all-experts`), `0.00%` irrelevant expensive calls, `100.00%` (`36/36`) corrupt isolation, `ECE = 0.0517`, `median = 1.469 ms` (`p95 = 22.425 ms`), and `1.08 GiB` peak ROCm VRAM.

### 5. Stable `P25` CLI Contract
- Expose the `P25` operators in `src/hai/cli/main.py` (keeping `hai.models.*` lazy-imported so pure-Python host CLI invocations remain clean without ROCm `torch`):
  - `hai router build-multimodal-dataset`
  - `hai router train --mode multimodal`
  - `hai system evaluate --suite multimodal-routing-validation` (plus `multimodal-routing-test` for frozen evaluation).

## Alternatives Considered

1. **Tagging `"modality"` in prompts before routing:** Rejected; leaks ground-truth sub-task identity (especially distinguishing single-digit audio vs multi-digit ASR), turning routing into trivial dictionary lookup.
2. **Including `P15` retrieval (`dual-encoder-v1`) directly in `P25` frozen `TEST`:** Deferred; the current `artifacts/retrieval/dual-encoder-v1/index.bin` was indexed on `validation`, so evaluating it on `multimodal-routing-v1` `TEST` without re-indexing would blur split boundaries. Full retrieval-expert integration belongs in a clean `TEST`-isolated retrieval update (`P33`).
3. **Training an RL router in `P25`:** Deferred to `P28` (`Compute-aware reinforcement learning orchestration`), which requires `P25`–`P27` baselines first.

## Consequences

- **Positive:** Unifies all `11` verified text, formal, graph, vision, VQA, audio, and CTC-ASR experts under one zero-leakage router, tests whether learned signal/text routing beats hand-coded modality rules and run-all baselines, and verifies fault isolation across corrupt modalities cleanly on local consumer ROCm hardware.
- **Negative / Cost:** Adds structural audio/image/graph feature extraction, a `P25` dataset/system harness, unit tests with synthetic fixtures, and short ROCm validation + frozen `TEST` runs.

## Evidence & References

- [ADR-0003: Evaluation Before Multimodality](ADR-0003-evaluation-before-multimodality.md)
- [ADR-0005: Core Remediation & Hybrid Architecture](ADR-0005-core-remediation-and-hybrid-architecture.md)
- [ADR-0006: Stage 2B Neuro-Symbolic & Calibration Remediation](ADR-0006-stage-2b-neuro-symbolic-and-calibration-remediation.md)
- [ADR-0007: Stage 3 Graph & Multimodal Remediation](ADR-0007-stage-3-graph-and-multimodal-remediation.md)
- [P25 Phase Plan](../phase-plans/P25-unified-multimodal-router-and-expert-orchestration.md)
- [P25 Implementation Plan](../phase-plans/P25-IMPLEMENTATION-PLAN.md)
- [P25 Experiment Report](../experiment-reports/P25-multimodal-routing-2026-12-05.md)
- [Model Card: router-v4](../model-cards/router-v4.md)
