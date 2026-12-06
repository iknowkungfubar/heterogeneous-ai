# Model Card: speech-ctc-v2

## Purpose

Scratch-trained variable-length spoken-digit CTC ASR (`CTCAudioASR`) and utterance-level audio-text alignment (`SpeechTextAlignmentV2`) specialists (`P24-v2`, `ADR-0007`) evaluated strictly on unseen speakers (`nicolas`, `yweweler`).

## Architecture and exact parameter count

- Implementation: `CTCAudioASR` & `SpeechTextAlignmentV2` (`src/hai/models/speech.py`), adapter `SpeechASRExpert` (`expert_id="speech-asr-v2"`)
- Config: `configs/models/audio-v2.yaml`
- `CTCAudioASR`: `LogMelFrontend` (`40` Mel bins at `8 kHz`) + `2x` time-subsampled 2D Conv stem + `3` `ConformerBlock` layers (`d_model=128`, `4` heads) + `12`-way CTC linear head (`{"<blank>", "0".."9", " "}`) — **802,924** parameters.
- `SpeechTextAlignmentV2`: `Conformer` audio encoder + `2`-layer `bpe-8192-v1` Transformer text encoder (`alignment_dim=128`) — **1,934,177** parameters.

## Initialization

- Random initialization (`initialization: random`, `seed=1337`), zero external pretrained speech models.

## Training data

- Variable-length `2–5` digit utterances concatenated from same-split `fsdd-v1` recordings with randomized `40–120 ms` low-noise silence gaps (`data_hash`: `4d075b72a2dc49477206a2da15d58c0675656745b015ba601b4de0a3986e2f93`):
  - `TRAIN`: `1,200` utterances (`george`, `jackson`, `lucas`, `theo`)
  - `VALIDATION`: `256` unique digit sequences (`nicolas`)
  - `TEST` (frozen): `256` unique digit sequences (`yweweler`)
  - `source_overlap_with_train: false`.

## Tokenizer / input representation

- ASR target vocabulary: `12` character/CTC tokens (`<blank>`, `0`–`9`, space `' '`).
- Alignment text encoder: project-trained `bpe-8192-v1` over multi-word spoken digit transcripts (e.g., `"zero five two"`).

## Training configuration

- Experiment ID: `P24-SPEECH-CTC-V2`
- Optimizer: `AdamW` (`lr = 0.0015`, `weight_decay = 0.01`), `CosineAnnealingLR`, train-only `SpecAugment`
- CTC ASR: `40` epochs, `nn.CTCLoss(blank=0, zero_infinity=True)`, gradient clipping `max_norm = 2.0`, greedy CTC collapsing
- Alignment: `30` epochs, symmetric InfoNCE over `bpe-8192-v1` transcripts

## Hardware/software

- AMD Radeon RX 7900 GRE (`PyTorch 2.12.0+rocm10.0.0`)
- CTC ASR training: `76.32 s` (`1,241,772,544` bytes peak VRAM); `TEST` inference `206.96 utterances/s` (`206,390,272` bytes peak VRAM).

## Evaluation

### Variable-Length CTC ASR (`256` Unseen-Speaker Utterances per Split)

| Split (Speaker) | `CTCAudioASR` WER | `CTCAudioASR` CER | Exact Sequence Acc | Majority Baseline WER / Exact | Blank Baseline WER |
| --- | ---: | ---: | ---: | ---: | ---: |
| `VALIDATION` (`nicolas`) | **29.42%** | **17.75%** | **29.30%** | 90.05% / 0.00% | 100.00% |
| `TEST` (`yweweler`) | **23.80%** | **14.65%** | **40.63%** | 88.26% / 0.00% | 100.00% |

### Utterance-Instance Alignment (`256` Unique Utterances per Split)

| Split (Speaker) | `audio_to_text` R@1 / R@5 / R@10 / MRR | `text_to_audio` R@1 / R@5 / R@10 / MRR | Empirical Random R@1 / R@5 / MRR |
| --- | --- | --- | --- |
| `VALIDATION` (`nicolas`) | `15.23%` / `44.14%` / `58.20%` / `0.2930` | `26.56%` / `62.50%` / `79.30%` / `0.4404` | `0.00%` / `1.56%` / `0.0201` |
| `TEST` (`yweweler`) | `31.25%` / `62.89%` / `72.66%` / `0.4550` | `44.14%` / `83.98%` / `90.23%` / `0.6077` | `0.00%` / `1.56%` / `0.0201` |

## Strengths

- Replaces fake single-word class lookup with genuine variable-length sequence decoding (`CTCLoss` + greedy collapsing) and collision-free utterance-instance alignment on unseen speakers.

## Known limitations/failure modes

- Greedy CTC decoding without a language model occasionally confuses acoustically close digits on unseen speakers (e.g. `1` vs `5`, `6` vs `8`, `0` vs `8`); vocabulary is currently restricted to spoken digits `0–9`.

## Safety/data considerations

- Zero speaker overlap across splits; `SpeechASRExpert` validates waveform shape/finiteness before running `CTCAudioASR`.

## Checkpoint artifact and SHA-256

- CTC ASR: `artifacts/audio/audio-v2/asr/checkpoint.pt` (`586ca31fdef259b61a46fe75bcdf2d7839a7afb8ffb07773d5ed6690d480e6e6`)
- Utterance Alignment: `artifacts/audio/audio-v2/alignment/checkpoint.pt` (`8d1cd19d37519b880bb3f29dbcdf2e5d0ac7f2b128871e580ef6eff918ac5b57`)
