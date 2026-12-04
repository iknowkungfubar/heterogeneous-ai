# Model Card: mamba2-ssd-v2

## Purpose

ROCm-native pure-PyTorch Mamba-2 State-Space Duality (SSD) sequence specialist
(`P19-v2` under `ADR-0005`). Uses block-decomposed causal 1-SS structured matmul
for ROCm training without CUDA-only `causal-conv1d` / `mamba-ssm` extensions, and
$\mathcal{O}(1)$-memory recurrent step decoding.

## Architecture and exact parameter count

- Config: `configs/models/mamba2-ssd.yaml`
- Architecture: `mamba2_ssd` (`8` layers, `d_model = 512`, `d_ff = 1280` SwiGLU,
  `ssm_num_heads = 8`, `ssm_d_state = 16`, `ssm_expand = 2`, `ssm_conv_kernel = 4`,
  `ssm_chunk_size = 32`, `context_length = 512`, tied embeddings)
- Exact parameter count: **33,655,488**

## Initialization and training data

- Strictly random initialization (`seed = 1337`, `initialization: random`), zero
  external weights.
- Pretrained strictly on `tinystories-smoke-v1` `TRAIN` (`80,000` stories,
  `4,915,200` tokens, matched token budget with `TMLA-0001` and `HYBR-0001`).
- SFT-adapted (`MSSD-0001-SFT`) strictly on `core-objective-v2` `TRAIN` (`144` records).

## Hardware/software & throughput

- AMD Radeon RX 7900 GRE (`PyTorch 2.12.0+rocm10.0.0`, `HIP 7.15.26333`, `bf16`).
- `MSSD-0001` pretraining (`300` steps): `205.38 s`, `23,932.55 tok/s`, peak allocated
  VRAM `7,737,579,520` bytes (`7.74 GB`).
- Full-split validation eval: `100,436.37 tok/s`, peak VRAM `1,381,892,096` bytes (`1.38 GB`).

## Evaluation

- **Full-split `tinystories-smoke-v1` `VALIDATION` (`4,245` blocks, `2,173,440` tokens):**
  loss = `3.0466`, perplexity = **`21.04`** (vs `GRU-0001` `412.45`, `TMLA-0001` `33.26`).
- **Paired error complementarity vs `GRU-0001` (`256` blocks, `131,072` tokens):**
  `36.85%` (`mssd_only = 46,794`, `gru_only = 1,506`).
- **Paired complementarity vs `TMLA-0001` (`256` blocks):**
  `12.36%` (`mssd_only = 11,993`, `tmla_only = 4,202`).
- **Frozen `core-objective-v2` `TEST` (`MSSD-0001-SFT` + PDA):**
  task accuracy = `13.89%` (`20/144`), selective accuracy = `95.24%` (`20/21`),
  abstention = `85.42%`.
- **Frozen `core-objective-v3` `TEST` (`576` samples, `MSSD-0001-SFT-V3` + live BPE PDA, `ADR-0006`):**
  task accuracy = **`29.86%`** (`172/576`, `95%` CI `[0.2622, 0.3351]`), selective accuracy = **`100.0%`**,
  coverage = `29.86%`, `ECE = 0.0135`, `Brier = 0.0407`, median latency `80.50 ms` (`100%` on `language_classification` and `boolean_logic`).

## Checkpoints and SHA-256

- `artifacts/checkpoints/MSSD-0001/checkpoint.pt`:
  `eaab17617e3181eee14701d87e197f6f3cb3056aabb1931c7415e0e78ec7729a`
- `artifacts/checkpoints/MSSD-0001-SFT/checkpoint.pt`:
  `933c770d28e64f5379b1421428e9b46d4ff5420901c0011fc25452dde6d07686`
- `artifacts/checkpoints/MSSD-0001-SFT-V3/checkpoint.pt`:
  `3407d01f78ab8c2b4e7acaef13e9f3ec0dc48ed818a8f13f3b80ea81c20c4782`
