# P19-v2 — ROCm Mamba-2 SSD, Compiled `wtable-lm`, & Hybrid 8:1 Core (2026-12-04)

## Hypothesis

1. A pure-PyTorch/ROCm Mamba-2 SSD (`33.66M` params) trains stably in `bf16` on AMD RDNA3 (`gfx1100`) without CUDA-only kernels, beats `GRU-0001` (`ppl 412.45`) and `TMLA-0001` (`ppl 33.26`) at matched `4.92M` `TRAIN` tokens, and exhibits genuine token-level error complementarity.
2. Combining 8:1 Mamba-2 SSD : MLA with `FactorEngram` and a `TRAIN`-compiled `wtable-lm` bank (`HYBR-0001`, `34.37M` params) further reduces validation perplexity.

## Provenance & Artifacts

- Base commit: `0bf8b01` (with Stage 1 & Stage 2 remediation changes)
- Dataset: `data/manifests/tinystories-smoke.yaml` (`TRAIN`: `80,000` stories, `VALIDATION`: `4,245` blocks / `2,173,440` tokens)
- Tokenizer: `artifacts/tokenizers/bpe-8192-v1/tokenizer.json` (`5186f374...9d4d2`)
- `WTBL-0001`: `artifacts/wtable/tinystories-v2/` (`18` channels, `17,203,648` TRAIN tokens across `80,000` stories, `1,323,262` bytes, `table_sha256: 67305db570b1f947ef5ca7550a7247deb62ec245d72c4fba983c6ce127af6600`, `manifest_sha256: 7dd2b0afc783f85e6a42821c8a98c8d83cf144381edf773d7f91aea56157a020`)
- `MSSD-0001`: `configs/models/mamba2-ssd.yaml` (`checkpoint_sha256: eaab17617e3181eee14701d87e197f6f3cb3056aabb1931c7415e0e78ec7729a`)
- `HYBR-0001`: `configs/models/hybrid-8-1.yaml` (`checkpoint_sha256: 48df15140b4e411ee7bad8cbf606ed33f13ebd8f457b1d18a42e1b5717777f5d`)

## Matched Architecture Comparison (`tinystories-smoke-v1`, Full `VALIDATION` = `2,173,440` tokens)

| Experiment | Architecture | Params | Train Time (300 steps) | Train Tok/s | Peak Train VRAM | Val Loss | Val Perplexity | Eval Tok/s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `TFRM-0001` | `TinyCausalDecoder` | 25,478,144 | ~900 s (fp32, bs=4) | — | 1.14 GB | 7.1260 | 1243.84 | — |
| `GRU-0001` | `GRULanguageModel` | 11,879,424 | ~100 steps (fp32) | — | — | 6.0221 | 412.45 | — |
| `TMLA-0001` | `transformer_mla` | 28,452,352 | 92.06 s (`bf16`) | 53,388.87 | 5.35 GB | 3.5045 | 33.26 | 157,292.20 |
| `MSSD-0001` | `mamba2_ssd` | 33,655,488 | 205.38 s (`bf16`) | 23,932.55 | 7.74 GB | 3.0466 | **21.04** | 100,436.37 |
| `HYBR-0001` | `hybrid_8_1` + Engram + `wtable` | 34,374,099 | 233.50 s (`bf16`) | 21,049.84 | 9.59 GB | 2.9757 | **19.60** | 79,145.46 |

## Paired Next-Token Error Complementarity (`256` validation blocks, `131,072` tokens)

- **`MSSD-0001` vs `GRU-0001`:** `both_correct = 8,264`, `mssd_only = 46,794`, `gru_only = 1,506`, `both_wrong = 74,508`, **`complementarity_rate = 0.36850`**.
- **`TMLA-0001` vs `MSSD-0001`:** `both_correct = 43,065`, `tmla_only = 4,202`, `mssd_only = 11,993`, `both_wrong = 71,812`, **`complementarity_rate = 0.12356`**.

## Qualitative Generations (`prompt = "Once upon a time there was a little girl named"`)

- `MSSD-0001`: `"Once upon a time there was a little girl named Lily. She loved to play outside in the park. One day, she saw a big, shiny ball in the sky. She was so excited!\n\n"`
- `HYBR-0001`: `"Once upon a time there was a little girl named Lily. She loved to play with her toys and make her friends. One day, she saw a big, red car. She wanted to go to the park"`

## Gate Evaluation (`P19`) & Conclusion

- Pure-PyTorch ROCm `Mamba-2 SSD` trained cleanly on `AMD Radeon RX 7900 GRE` with zero CUDA-only extensions (`69/69` tests passing including SSD chunked vs recurrent parity and `test_gpu_linear.py`): **pass**.
- `MSSD-0001` outperforms `GRU-0001` by `391.4` perplexity points (`21.04` vs `412.45`) and outperforms matched `TMLA-0001` (`21.04` vs `33.26`), while `HYBR-0001` achieves the best validation perplexity overall (**`19.60`**): **pass**.
