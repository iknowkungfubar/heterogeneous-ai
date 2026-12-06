# Model Card: visual-fusion-v2

## Purpose

Scratch-trained spatial multimodal visual reasoning model (`P22-v2`, `ADR-0007`) comparing `projection` and `cross-attention` fusion against **empirically trained** `image-only`, `text-only`, `majority`, and `random` baselines on balanced `2x2` Fashion-MNIST spatial VQA (`visual-objective-v2`).

## Architecture and exact parameter count

- Implementation: `FusionModelV2` (`src/hai/models/fusion.py`), adapter `VisualReasoningExpert` (`expert_id="visual-fusion-v2"`)
- Config: `configs/models/fusion-v2.yaml`
- Retained architecture (`projection`): `ConvStemViT` (`56x56` spatial stem, `3` layers, `d=128`) + `2`-layer BPE Transformer text encoder (`d=128`, `bpe-8192-v1`) + `[img, txt, img * txt]` fusion MLP (`384 -> 256 -> 16`)
- Exact parameter counts:
  - `projection` (**retained**): **1,916,752**
  - `image-only` & `text-only` baselines: **1,916,752**
  - `cross-attention` (ablated / not retained): **2,182,224**

## Initialization

- Random initialization (`initialization: random`, `seed=1337`) for both visual and text encoders.

## Training data

- Split-isolated `visual-objective-v2` constructed from `data/manifests/fashion-mnist-v1.yaml` (`data_hash`: `b7a1c9dd127bd7cf3534d7738fb945258bc1ade9b811f25d8dd3ae34f0ebc291`)
- Counts: `18,000` `TRAIN`, `2,400` `VALIDATION` (`1,200` `validation_cal` / `1,200` `validation_eval`), `2,400` frozen `TEST`; zero shared component images across splits and exact `50/50` `yes`/`no` balance on `comparison`.

## Tokenizer / input representation

- Visual input: `56x56` `2x2` normalized Fashion-MNIST grids; text input: project-trained `bpe-8192-v1` (`artifacts/tokenizers/bpe-8192-v1/tokenizer.json`, `vocab_size=8192`, `max_text_tokens=32`).

## Training configuration

- Experiment ID: `P22-VISUAL-FUSION-V2`
- Optimizer: `AdamW` (`lr = 0.0012`, `weight_decay = 0.01`), `CosineAnnealingLR`, `20` epochs, `batch_size = 128`
- Calibration: temperature scaling fitted on `validation_cal` and evaluated on `validation_eval`.

## Hardware/software

- AMD Radeon RX 7900 GRE (`PyTorch 2.12.0+rocm10.0.0`)
- Projection train throughput: `3,286.82 records/s` (`637,864,960` bytes peak VRAM); eval peak VRAM: `218,976,256` bytes.

## Evaluation (`2,400` Frozen `TEST` Records)

| Variant / Baseline | Accuracy | 95% Bootstrap CI | `comparison` | `localization` | `quadrant_id` |
| --- | ---: | --- | ---: | ---: | ---: |
| **`projection` (retained)** | **40.13%** | `[0.3813, 0.4204]` | **61.38%** | **37.50%** | **21.50%** |
| `text-only` (empirical) | 29.00% | `[0.2725, 0.3075]` | 50.75% | 25.25% | 11.00% |
| `cross-attention` (ablated) | 28.67% | `[0.2708, 0.3046]` | 50.38% | 25.00% | 10.63% |
| `image-only` (empirical) | 19.54% | `[0.1808, 0.2121]` | 58.63% | 0.00% | 0.00% |
| `majority` (empirical) | 16.67% | — | — | — | — |
| `random` (empirical) | 6.83% | — | — | — | — |

- Retained `projection` beats the strongest empirical unimodal baseline (`text-only`) by **`+11.13 pp`** on frozen `TEST` (`+13.08 pp` on `VALIDATION`) with strictly non-overlapping 95% bootstrap CIs and `ECE = 0.0239`.
- `cross-attention` underperformed `projection` (`28.67%` vs `40.13%`), justifying retention of the simpler `projection` design.

## Strengths

- Proves genuine multimodal gain over empirically trained `image-only` and `text-only` models across all three VQA families (`comparison`, `localization`, `quadrant_id`).

## Known limitations/failure modes

- Joint scratch optimization of a `56x56` spatial ViT and an `8,192`-vocab BPE Transformer from `18,000` scenes leaves `quadrant_id` at `21.50%` and caused the deeper `cross-attention` variant to stall near the text-only prior; pre-initializing from `P20-v2`/`P21-v2` project checkpoints is an informative `P25`/`P34` ablation.

## Safety/data considerations

- Zero label leakage or hardcoded baselines; `VisualReasoningExpert` rejects wrong spatial dimensions or empty questions with `status="error"`.

## Checkpoint artifact and SHA-256

- Retained `projection`: `artifacts/multimodal/fusion-v2/projection/checkpoint.pt` (`c9adc970262cf94480a2642ef081b87e4757a31e765c9e85955c02169a3fdc62`)
- Calibrator: `artifacts/multimodal/fusion-v2/projection/calibrator.json` (`bceba4cb4a42a7fa4470a674d0c31848bc7f2d20efced2166273f046872153a5`)
- Ablated `cross-attention`: `d0255b02be558bcd06d82419c5c156d75621898a3d4dea61c37d542eae211230`
- Empirical `image-only`: `ce235a49c6874372f43982c8f79102526d402641f6210ef669aae890c2a918b0`
- Empirical `text-only`: `c888f46efe3ad493167c3e3e6cf4bf1b967fb5a8089d96e11c831c48a6e11598`
