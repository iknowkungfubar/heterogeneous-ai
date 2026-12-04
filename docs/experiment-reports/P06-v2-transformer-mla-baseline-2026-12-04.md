# P06-v2 — Scratch-Trained Transformer-MLA Baseline & Full-Split Remediation (2026-12-04)

## Hypothesis

Fixing full-split validation evaluation (`transformer_smoke.py` / `gru.py`) and
training a 28.45M-parameter Multi-Head Latent Attention (MLA) causal Transformer
from random initialization (`bf16` AMP, cosine LR + warmup, `16,384` tokens/step)
yields a genuine, reproducible baseline dramatically stronger than the `batch 0`
`TFRM-0001` smoke checkpoint (`ppl 1243.84` on full validation).

## Environment & Provenance

- Governance authorization: `ADR-0005` (`docs/decisions/ADR-0005-core-remediation-and-hybrid-architecture.md`)
- Base commit: `0bf8b01` (with Stage 1 & Stage 2 remediation changes)
- Container: `heterogeneous-ai-hai:latest` (`PyTorch 2.12.0+rocm10.0.0`, `HIP 7.15.26333`, `AMD Radeon RX 7900 GRE`)
- Dataset: `data/manifests/tinystories-smoke.yaml` (raw SHA-256 `5ea77ac3...96ac1c`, processed `TRAIN` SHA-256 `1613a086...d16785`, `VALIDATION` SHA-256 `9d87a6a7...a9b21`)
- Tokenizer: `artifacts/tokenizers/bpe-8192-v1/tokenizer.json` (SHA-256 `5186f374...9d4d2`)
- Model config: `configs/models/transformer-mla.yaml` (`initialization: random`, `seed: 1337`)

## Commands Executed & Results

### 1. Legacy `TFRM-0001` & `GRU-0001` Full-Split Re-Evaluation (`4,245` blocks, `2,173,440` tokens)

- `hai evaluate` (`TFRM-0001`, `25,478,144` params, `sha256: f0a245bf...6fca03`):
  full-split validation loss = `7.125955`, perplexity = `1243.84` (vs prior `batch 0` `1541.61`).
- `hai evaluate` (`GRU-0001`, `11,879,424` params, `sha256: 1ff7c916...8839eb`):
  full-split validation loss = `6.022127`, perplexity = `412.45` (vs prior `batch 0` `407.18`).
- `hai compare-errors` (`TFRM-0001` vs `GRU-0001`, `256` blocks / `131,072` tokens):
  `both_correct = 1,811`, `transformer_only = 19,893`, `gru_only = 7,959`, `both_wrong = 101,409`, `complementarity_rate = 0.21249`.

### 2. `TMLA-0001` Preflight & Training (`300` steps, `4,915,200` tokens)

- 5-step preflight (`bf16`, `micro_batch_size=16`, `grad_accum=2`): peak VRAM `5,352,974,336` bytes (`5.35 GB`).
  Preflight identified unscaled `N(0, 1)` weight-tied embedding variance causing initial CE > `400`; standardized random init `normal_(std=0.02)` on weight-tied embeddings so initial CE matches `~ln(8192) = 9.01`.
- `hai train --model configs/models/transformer-mla.yaml ... --max-steps 300 --experiment TMLA-0001`:
  - Parameters: **`28,452,352`**
  - Loss: `9.1163` -> `3.4390`
  - Throughput: `53,388.87 tok/s` (`92.06 s`, `3.26 steps/s`), peak VRAM `5,352,974,336` bytes
  - Checkpoint SHA-256: `2ed2e69f8c5e210c33feeecdd5527ebc5055b909446844aca4824c76be84bcfa`
- `hai evaluate` (`TMLA-0001`, full validation split `4,245` blocks / `2,173,440` tokens):
  - Validation loss = **`3.5045`**, perplexity = **`33.26`** (`157,292.20 tok/s`, peak eval VRAM `1,274,105,856` bytes)
- `hai generate` sample:
  `"Once upon a time there was a little girl named Lily. She was very happy and she was very happy. She was so happy that she had to play with her. She was so happy that she had to"`
- `hai compare-errors` (`TMLA-0001` vs `GRU-0001`, `256` blocks / `131,072` tokens):
  `both_correct = 8,119`, `tmla_only = 39,148`, `gru_only = 1,651`, `both_wrong = 82,154`, `complementarity_rate = 0.31127`.

## Gate Evaluation (`P06` & `P07`)

- Meaningful scratch-trained Transformer checkpoint (`25M–35M`): **pass** (`28.45M` params, ppl `33.26`).
- Config/data/tokenizer/environment reproducible with SHA-256 sidecars and model card: **pass**.
- Full-split held-out metrics & resources recorded for both `P06` (`TFRM-0001`, `TMLA-0001`) and `P07` (`GRU-0001`) with paired error complementarity: **pass**.
