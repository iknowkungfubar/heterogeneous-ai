# Model Card: transformer-mla-v2

## Purpose

Remediated scratch-trained Transformer baseline (`P06-v2` under `ADR-0005`) using
Multi-Head Latent Attention (MLA) with compressed KV latents and Decoupled RoPE,
plus SwiGLU and RMSNorm. Replaces the broken `TFRM-0001` config/evaluation path
(which ignored mixed precision, gradient accumulation, warmup, and cosine LR,
and evaluated only validation batch 0).

## Architecture and exact parameter count

- Config: `configs/models/transformer-mla.yaml`
- Architecture: `transformer_mla` (`8` layers, `d_model = 512`, `d_ff = 1408` SwiGLU,
  `8` heads, `d_head = 64`, `d_kv_latent = 128`, `d_rope = 32`, `context_length = 512`,
  tied input/output embeddings)
- Exact parameter count: **28,452,352**

## Initialization

All neural weights were randomly initialized (`seed = 1337`, `initialization: random`)
with `normal_(mean=0.0, std=0.02)` on weight-tied embeddings. No external pretrained
weights or vocabularies were loaded.

## Training data

- Pretraining corpus: `data/manifests/tinystories-smoke.yaml` (`TRAIN` split only;
  `80,000` stories; raw JSONL SHA-256
  `5ea77ac3c9fadc57e1db0c82fbb6709bef209dd9213eb8fe9423c13cca96ac1c`; processed
  `TRAIN` SHA-256 `1613a0868eda0f1ba05ed6bb3680165566515f643e430f98abf62d106dd16785`).
- Structured-output adaptation (`TMLA-0001-SFT`): strictly `core-objective-v2` `TRAIN`
  (`144` records; `train.jsonl` SHA-256
  `9d98c2ff12e2a2e74eaf57889f4114f766ab51f4e6d430c02e436067d34de0d3`).
- `VALIDATION` and `TEST` splits were never used during weight optimization.

## Tokenizer / input representation

Project-owned BPE tokenizer `bpe-8192-v1` (`artifacts/tokenizers/bpe-8192-v1/tokenizer.json`,
SHA-256 `5186f3747fbd6f944ad4e62b09a624c6f2019734260057e348dcdf096da9d4d2`).

## Training & hardware/software

- Hardware: AMD Radeon RX 7900 GRE (`16 GB` VRAM) inside pinned ROCm Compose
  (`PyTorch 2.12.0+rocm10.0.0`, `HIP 7.15.26333`).
- Pretraining (`TMLA-0001`): `bf16` AMP, cosine LR (`3e-4`, `3%` warmup), `micro_batch_size = 16`,
  `gradient_accumulation_steps = 2` (`16,384` tokens/step), `300` optimizer steps
  (`4,915,200` tokens in `92.06 s`, `53,388.87 tok/s`), peak allocated VRAM `5,352,974,336` bytes.

## Evaluation

- **Full-split `tinystories-smoke-v1` `VALIDATION` (`4,245` blocks, `2,173,440` tokens):**
  loss = `3.5045`, perplexity = **`33.26`** (`157,292 tok/s`, peak VRAM `1.27 GB`).
- **Frozen `core-objective-v2` `TEST` (`144` samples, `TMLA-0001-SFT` + PDA):**
  task accuracy = `11.81%` (`17/144`), selective accuracy = `100.0%` (`17/17`),
  abstention = `88.19%` (`100%` on `boolean_logic`, `6.25%` on `deterministic_sequences`).
- **Frozen `core-objective-v3` `TEST` (`576` samples, `TMLA-0001-SFT-V3` + live BPE PDA, `ADR-0006`):**
  task accuracy = **`15.97%`** (`92/576`, `95%` CI `[0.1319, 0.1892]`), selective accuracy = **`100.0%`**,
  coverage = `15.97%`, `ECE = 0.0739`, `Brier = 0.1060`, median latency `68.42 ms`.

## Known limitations

As a pure sequence model without symbolic/formalizer tools, `transformer-mla` abstains
when unverified exact arithmetic, multi-step word problems, or graph traversals are not
supported by independent verification.

## Checkpoints and SHA-256

- `artifacts/checkpoints/TMLA-0001/checkpoint.pt`:
  `2ed2e69f8c5e210c33feeecdd5527ebc5055b909446844aca4824c76be84bcfa`
- `artifacts/checkpoints/TMLA-0001-SFT/checkpoint.pt`:
  `4f0ea64bfe9253102722f38511a4674f0331ad11ff00329ce38e48f3efa724b1`
- `artifacts/checkpoints/TMLA-0001-SFT-V3/checkpoint.pt`:
  `940d0e8c622818ce68aa2a8c09491ad859c30ab2ee1233b0bcad29a681bc06eb`
