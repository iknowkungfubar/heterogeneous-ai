# Model Card: hybrid-8-1-v2

## Purpose

Hybrid 8:1 Mamba-2 SSD : Decoupled-RoPE MLA neural sequence core augmented with
basis-level gated `FactorEngram` N-gram memory and frozen `TRAIN`-compiled 18-channel
`wtable-lm` sparse probability fusion (`ADR-0005`, `HYBR-0001`).

## Architecture and exact parameter count

- Config: `configs/models/hybrid-8-1.yaml`
- Schedule: `9` layers (`8` `mamba2_ssd` + `1` `mla` at layer index 8), `d_model = 512`,
  `d_ff = 1088` SwiGLU, `FactorEngram` at layers `[1, 5]` (`d_mem = 64`, orders `[2, 3, 4]`,
  `4,096` buckets, `slice_dim = 16`), plus `WTableLogitFusion` over `artifacts/wtable/tinystories-v2`
- Exact neural parameter count: **34,374,099**
- Compiled `wtable-lm` bank: `1,323,262` bytes (`tables.npz` SHA-256
  `67305db570b1f947ef5ca7550a7247deb62ec245d72c4fba983c6ce127af6600`), compiled strictly
  from `tinystories-smoke-v1` `TRAIN` (`17,203,648` tokens across `80,000` sequences).

## Initialization, training, and hardware/software

- Strictly random neural initialization (`seed = 1337`), zero external weights/tables.
- Hardware: AMD Radeon RX 7900 GRE (`PyTorch 2.12.0+rocm10.0.0`, `bf16`).
- `HYBR-0001` pretraining (`300` steps, `4,915,200` tokens): `233.50 s`,
  `21,049.84 tok/s`, peak allocated VRAM `9,592,361,984` bytes (`9.59 GB`).
- Full validation eval: `79,145.46 tok/s`, peak VRAM `2,444,730,880` bytes (`2.44 GB`).

## Evaluation

- **Full-split `tinystories-smoke-v1` `VALIDATION` (`4,245` blocks, `2,173,440` tokens):**
  loss = `2.9757`, perplexity = **`19.60`** (best perplexity across all 5 architectures
  tested: `TFRM-0001` `1243.84`, `GRU-0001` `412.45`, `TMLA-0001` `33.26`, `MSSD-0001`
  `21.04`, `HYBR-0001` **`19.60`**).
- **Frozen `core-objective-v2` `TEST` (`HYBR-0001-SFT` + PDA):**
  task accuracy = `14.58%` (`21/144`), selective accuracy = `100.0%` (`21/21`),
  highest standalone accuracy among all three neural-only specialists.
- **Frozen `core-objective-v3` `TEST` (`576` samples, `HYBR-0001-SFT-V3` + live BPE PDA, `ADR-0006`):**
  task accuracy = **`31.77%`** (`183/576`, `95%` CI `[0.2795, 0.3559]`), selective accuracy = **`100.0%`**,
  coverage = `31.77%`, `ECE = 0.0358`, `Brier = 0.0429`, median latency `115.05 ms` (highest standalone neural accuracy).

## Checkpoints and SHA-256

- `artifacts/checkpoints/HYBR-0001/checkpoint.pt`:
  `48df15140b4e411ee7bad8cbf606ed33f13ebd8f457b1d18a42e1b5717777f5d`
- `artifacts/checkpoints/HYBR-0001-SFT/checkpoint.pt`:
  `1be8a4d749f8f61907851ac616a1aca9edd30610785aef46b3f1c2d530d892b4`
- `artifacts/checkpoints/HYBR-0001-SFT-V3/checkpoint.pt`:
  `10b94ba929380947e5ca9f9bba89cf560a10b39dea0222d9f02bec5e9d1cd524`
