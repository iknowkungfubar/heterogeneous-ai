# ADR-0007: Stage 3 Remediation — Non-Trivial Relational Graph, Vision, Audio, and Sequence ASR Milestones Before Unified Multimodal Routing (`P25`)

## Status

Proposed — Ready for Maintainer Authorization at Stage 3 Kickoff. Extends [ADR-0003](ADR-0003-evaluation-before-multimodality.md) and [ADR-0005](ADR-0005-core-remediation-and-hybrid-architecture.md) to define the exact scientific, dataset, baseline, and `ExpertAdapter` acceptance criteria required to promote the six remaining `passed-smoke-only` milestones (`P18`, `P20`, `P21`, `P22`, `P23`, `P24`) prior to unlocking `P25` (`Unified multimodal router and expert orchestration`).

## Context

Stages 1, 2A, and 2B (`ADR-0005`, `ADR-0006`) resolved core sequence modeling (`TMLA-0001` `ppl=33.26`, `MSSD-0001` `ppl=21.04`, `HYBR-0001` `ppl=19.60`), genuine `HYBR-0001-FORMAL-SFT` BPE PDA formalization, real `WTableBank` scoring, per-specialist held-out calibration (`calibrator-v3`), and frozen `core-m2-v3` ablation (`96.88%` accuracy at `1.222` calls/req and `11.30M` active parameters), promoting `P06`–`P14` and `P19` cleanly to `passed`.

However, audit of the remaining active `passed-smoke-only` phases (`P18` and `P20`–`P24`) shows that all six still fail `MASTER_RUNBOOK.md` and `AGENTS.md` gate standards:

1. **`P18` — Uncorrelated Gaussian Features & Transductive Validation Leak (`src/hai/models/gnn.py:46-47, 148-181, 250`):**
   - `_graph()` assigns `labels = torch.arange(nodes) % classes` independently of `features = torch.randn(nodes, feature_dim)` across a single `90`-node graph. `FeatureOnlyMLP` is restricted to chance accuracy, `graph_baseline` reads transductive `TRAIN` neighbor labels directly, and `_fit_baseline_mlp` evaluates `graph["validation"]` unconditionally even when `evaluate_gnn(..., split="test")` is called.
2. **`P20` — 4-Class Geometric Bar/Square Toy (`src/hai/models/vision.py:45-109`):**
   - Trains a tiny 1-layer ViT on `480` synthetic `16x16` single-channel horizontal/vertical/diagonal/square masks (`procedural-shapes-v1`), using `norm_first=False` and lacking pixel-linear-probe baselines, held-out confidence calibration, and GPU throughput/VRAM comparisons on real object images.
3. **`P21` — 4-Caption Class-Collision Retrieval (`src/hai/models/multimodal.py:21-26, 60-66, 185`):**
   - Maps all `480` images to 4 identical class captions (`"a horizontal bar"`, `"a vertical bar"`, `"a diagonal line"`, `"a square"`) with a 9-word whitespace dictionary, scoring any image matching the label (`hits = labels[ranks].eq(...)`) rather than **instance/scene-level** cross-modal retrieval over project `bpe-8192-v1` descriptions.
4. **`P22` — Majority-Class Imbalance & Hardcoded Unimodal Constant (`src/hai/models/fusion.py:58-67, 292`):**
   - Generates 4 yes/no questions per image (`label = image_label == query_class`), giving `75%` `False` labels so constant `False` guessing reaches `75.0%` accuracy, while hardcoding `"unimodal_baseline_accuracy": 0.5` instead of training empirical `image-only` and `text-only` baselines on the same splits.
5. **`P23` — Synthetic Pure Sine-Tone Classifier (`src/hai/models/audio.py:43-89`):**
   - Classifies `480` `512`-sample pure sine tones (`[220, 440, 660, 880] Hz`) using a `32`-channel raw-waveform CNN rather than natural human recordings with a spectrogram/log-Mel frontend and spectral linear probe baseline.
6. **`P24` — Single-Word 4-Class Tone Classification Reported as ASR WER (`src/hai/models/speech.py:22, 186-222, 270-301`):**
   - `train_asr` trains the same 4-class `TinyAudioCNN` classifier over sine-tone class IDs and maps predicted IDs to `("low", "midlow", "midhigh", "high")`, reporting single-token class accuracy as `"wer"` instead of variable-length spoken sequence recognition (`CTCLoss` / seq2seq) on unseen human speakers.

Furthermore, none of `P18` or `P20`–`P24` expose a governed `ExpertAdapter` in `src/hai/experts/protocol.py`, preventing `P25` from routing across them.

## Decision

Execute a governed **Stage 3 remediation** before unlocking `P25`, preserving all existing v1 configs, code paths, tests, and historical registry records (`passed-smoke-only`) intact while introducing explicit `-v2` implementations, governed datasets, empirical baselines, model cards, and `ExpertAdapter` wrappers:

### 1. `P18-v2` — Inductive Multi-Graph Relational GNN (`relational-graphs-v2`, Zero External Downloads)
- Construct an inductive multi-graph dataset (`768` disjoint graphs: `512` `TRAIN` / `128` `VALIDATION` / `128` `TEST`, `16–24` nodes/graph, `config: configs/models/gnn-v2.yaml`) where 4-class node labels depend jointly on each node's own attributes and a noisy 1–2 hop neighbor attribute-interaction rule so neither attribute-blind graph heuristics nor featureless MLPs solve the task alone.
- Evaluate a scratch multi-layer residual `RelationalGNN` across `seeds=[1337, 2027, 31415]` (`1,000`-iteration percentile-95% bootstrap intervals) against **empirical** `random`, `majority-class`, `topology-only GNN` (constant node features), and `feature-only MLP` baselines evaluated on the **requested** `validation` or `test` split.
- Apply `AGENTS.md` gate honesty strictly: transition `P18` to `passed` only if `RelationalGNN` beats `max(baselines)` with non-overlapping 95% CIs on frozen `TEST` (or transition to `passed-negative-result` and retire from routing if empirical baselines match or beat it).

### 2. Governed Compact Open-License Perception Datasets (`~44.5 MiB` Total Download)
Acquire only compact, permissively licensed, commit-pinned public datasets via explicit maintainer authorization prior to Stage 3 execution, documenting both under `docs/dataset-cards/` and `data/manifests/`:
- **Vision (`configs/datasets/fashion-mnist-v1.yaml` -> `fashion-mnist-v1`):**
  - **Upstream:** `zalandoresearch/fashion-mnist` pinned to immutable commit `b2617bb6d3ffa2e429640350f613e3291e10b141` (`MIT` license, `4` gzipped IDX files totaling `30,878,645` bytes / `29.45 MiB` via HTTPS `raw.githubusercontent.com`, gzip decompression + IDX magic/shape + SHA-256 verification).
  - **Splits:** Canonical `10,000` `TEST` held frozen; `60,000` official train images deterministically split (`seed=1337`, stratified) into `54,000` `TRAIN` and `6,000` `VALIDATION` (`3,000` `validation_cal` / `3,000` `validation_eval`).
- **Audio & Speech (`configs/datasets/fsdd-v1.yaml` -> `fsdd-v1`):**
  - **Upstream:** `Jakobovski/free-spoken-digit-dataset` tag `v1.0.10` pinned to immutable commit `d6938f9bf1545aa66d8489fc9f1385a7abd64282` (`CC-BY-SA-4.0` license, `~15 MiB` tarball via HTTPS `codeload.github.com`, verified through `validate_archive` in `src/hai/data/pipeline.py` prior to extraction).
  - **Speaker-Disjoint Splits (`3,000` 8 kHz PCM WAVs, digits `0–9`, `6` speakers):** `TRAIN` (`george`, `jackson`, `lucas`, `theo` — `2,000` WAVs), `VALIDATION` (`nicolas` — `500` WAVs), `TEST` (`yweweler` — `500` WAVs), enforcing `source_overlap_with_train == False`.

*(Note on Docker network behavior: this host's default bridge network cannot reach `raw.githubusercontent.com` / `codeload.github.com`; downloads must execute from host Python or `--network=host` before running all training/evaluation offline inside `docker compose run --rm hai`.)*

### 3. `P20-v2`–`P22-v2` — Scratch Vision, Instance-Level Scene Alignment, & Empirical Visual VQA
- **`P20-v2` (`configs/models/vision-v2.yaml`):** Train a scratch `ConvStemViT` (`< 2M` params, random init, Pre-LN, train-only random-crop + horizontal-flip augmentation) on `fashion-mnist-v1` `TRAIN`, evaluate against **empirical** `random`, `majority-class`, and `LinearPixelProbe` (`nn.Linear(784, 10)`) on `VALIDATION` and frozen `TEST`, fit held-out confidence calibration on `validation_cal` / `validation_eval`, and record throughput (`images/s`) and peak ROCm VRAM.
- **`P21-v2` (`configs/models/multimodal-v2.yaml`):** Construct deterministic `2x2` (`56x56`) multi-item scene grids strictly within each source split (`TRAIN`/`VALIDATION`/`TEST`, zero shared component images across splits) paired with varied natural-language spatial captions tokenized via project `bpe-8192-v1`. Train a scratch InfoNCE dual encoder (`ConvStemViT` image encoder + masked BPE text encoder) and evaluate bidirectional **exact scene-instance** `Recall@1/5/10` and `MRR` over `>= 1,000` held-out scenes against empirical random ranking.
- **`P22-v2` (`configs/models/fusion-v2.yaml`):** Construct a balanced multi-class visual-question benchmark (`visual-objective-v2`) over split-isolated `2x2` scenes (quadrant garment identification, spatial target localization, and balanced `50/50` cross-quadrant attribute comparisons). Compare `projection` vs `cross-attention` fusion against **empirically trained** `image-only` (text zero-masked), `text-only` (image zero-masked), `majority-class`, and `random` baselines—retaining cross-modal fusion only if it beats the stronger empirical unimodal baseline cleanly.

### 4. `P23-v2`–`P24-v2` — Log-Mel Audio Specialist, Utterance Alignment, & Variable-Length CTC ASR
- **`P23-v2` (`configs/models/audio-v2.yaml`):** Implement a pure-PyTorch `LogMelFrontend` (`torch.stft` + `40`-bin Mel filterbank, `16 ms`/`8 ms` hop at `8 kHz`) and train a scratch `AudioConformerTiny` (2D conv subsampling + Transformer/Conformer blocks, `< 2M` params, train-only SpecAugment masking) on speaker-disjoint `fsdd-v1`, beating empirical `random`, `majority-class`, and spectral-mean `LinearAudioProbe` baselines on unseen speakers (`VALIDATION` and frozen `TEST`).
- **`P24-v2` (`configs/models/audio-v2.yaml` / `speech-v2`):** Synthesize deterministic variable-length (`2–5` digit) continuous waveforms with randomized `40–120 ms` silence gaps strictly from single-split WAVs (`train_speakers`, `validation_speaker`, `test_speaker`; zero speaker leakage):
  - **Genuine Sequence ASR:** Train a scratch `nn.CTCLoss` model over character tokens `{"0".."9", " ", "<blank>"}` with greedy CTC collapsing, evaluated by sequence `WER`, `CER`, and exact full-sequence match on unseen speakers vs empirical majority/blank baselines (replacing single-class sine lookup).
  - **Sequence-Level Audio-Text Alignment:** Train dual encoders over multi-word spoken digit transcripts tokenized with `bpe-8192-v1`, evaluated by exact **utterance-instance** `Recall@1/5/10` and `MRR` on unseen speakers.

### 5. `ExpertAdapter` Contracts & Path to Unlocking `P25`
- Implement governed adapters (`GraphNeuralExpert`, `VisionExpert`, `VisualReasoningExpert`, `AudioExpert`, `SpeechASRExpert`) in `src/hai/experts/protocol.py` using `verify_and_load_checkpoint`, explicit resource/VRAM metadata, calibrated confidence support, and structured failure handling for missing/corrupt modalities.
- Once `P18` and `P20`–`P24` reach verified `passed` (or documented `passed-negative-result`) states and complete two-commit provenance binding, update `docs/status/phase-state.yaml` to set `P25` to `ready` (`current_phase: P25`, `status: active` or Phase-25 milestone scope).

## Alternatives Considered

1. **Skip straight to `P25` on top of existing `passed-smoke-only` v1 toys:** Rejected; violates `ADR-0003` and `ADR-0005` because `P25` would route synthetic shape/sine/Gaussian placeholders and hardcoded baselines.
2. **Download multi-GB perception corpora (`SpeechCommands v0.02` `2.43 GB`, `ImageNet`, `LibriSpeech`):** Rejected for Stage 3 remediation because `~44.5 MiB` of immutable MIT Fashion-MNIST + CC-BY-SA-4.0 FSDD establishes real-image generalization, unseen-speaker generalization, and genuine variable-length CTC transcription rapidly (~2–5 minutes per phase on RX 7900 GRE) while minimizing disk footprint and external bandwidth. Larger corpora remain optional in later scaling (`P34`).
3. **Import external pretrained vision/audio backbones (CLIP, Whisper, HuBERT):** Rejected; violates `MASTER_RUNBOOK.md` §3 scratch-training guarantee for primary-track specialists.

## Consequences

- **Positive:** Resolves every structural scientific flaw identified in `P18` and `P20`–`P24` (uncorrelated features, synthetic toys, class-collision retrieval, `75%` majority-class bias + hardcoded `0.5`, single-word fake WER), exercises genuine GPU vision/audio/GNN/CTC workloads on AMD ROCm, and produces real `ExpertAdapter` components ready for `P25` multimodal orchestration.
- **Negative / Cost:** Adds bounded (`~44.5 MiB`) external downloads requiring explicit human approval, short ROCm training runs (`P18-v2` + `P20-v2`–`P24-v2`), new dataset/model cards, and offline unit tests generating tiny in-memory/temp fixtures.

## Evidence & References

- [docs/decisions/ADR-0003-evaluation-before-multimodality.md](ADR-0003-evaluation-before-multimodality.md)
- [docs/decisions/ADR-0005-core-remediation-and-hybrid-architecture.md](ADR-0005-core-remediation-and-hybrid-architecture.md)
- [docs/phase-plans/STAGE-3-REMEDIATION-PLAN.md](../phase-plans/STAGE-3-REMEDIATION-PLAN.md)
- Affected phase plans: [P18](../phase-plans/P18-graph-neural-network-specialist.md), [P20](../phase-plans/P20-vision-specialist-from-scratch.md), [P21](../phase-plans/P21-image-text-representation-alignment.md), [P22](../phase-plans/P22-multimodal-fusion-and-visual-reasoning.md), [P23](../phase-plans/P23-audio-specialist-from-scratch.md), [P24](../phase-plans/P24-audio-text-alignment-and-speech.md), [P25](../phase-plans/P25-unified-multimodal-router-and-expert-orchestration.md)
