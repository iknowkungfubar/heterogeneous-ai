# Model Card: hybrid-formalizer-v3 (`HYBR-0001-FORMAL-SFT`)

## Purpose

Scratch-trained neuro-symbolic formalizer translating natural-language math, linear-equation, unit-conversion, and date-arithmetic word problems into validated JSON specifications `{"op": ..., "formal_expr": ...}` via live `bpe-8192-v1` Pushdown Automaton (PDA) decoding (`max_tokens=64`, live grounded-number grammar constraint) followed by exact SymPy/Z3 execution and verification (`ADR-0006`).

## Architecture & Parameter Count

- Base architecture: `configs/models/hybrid-8-1.yaml` (`HybridSequenceModel`, `hybrid_8_1`: 8 `Mamba2SSD` layers + 1 `MultiHeadLatentAttention` layer with Decoupled RoPE, `FactorEngram` at layers `[1, 5]`, and `WTableLogitFusion` over frozen `WTBL-0001`).
- Exact neural parameter count: **34,374,099**
- Parent checkpoint: `artifacts/checkpoints/HYBR-0001/checkpoint.pt` (`sha256: 48df15140b4e411ee7bad8cbf606ed33f13ebd8f457b1d18a42e1b5717777f5d`), pretrained strictly from random initialization (`seed=1337`) on governed `tinystories-smoke-v1` `TRAIN` (`4.92M` tokens).

## Supervised Fine-Tuning (`HYBR-0001-FORMAL-SFT`)

- Hardware/Runtime: AMD Radeon RX 7900 GRE (`PyTorch 2.12.0+rocm10.0.0`, `bf16`).
- Training data: Strictly `core-objective-v3` `TRAIN` `word_problems` (`256` original `TRAIN` records + `4` deterministic `TRAIN`-only number-consistent augmentations per record = `1,280` `TRAIN`-derived prompt-to-JSON samples; zero `VALIDATION` or `TEST` access; `benchmark_train_sha256: f0024d10ca7c61b875ad044fe5ed0f539b5910e188c4285cba6c11e9c6ddd251`).
- Hyperparameters: `target_schema = "formalizer"`, `600` steps, `batch_size = 16`, `lr = 1.5e-4`, cosine schedule, `weight_decay = 0.05`.
- Training telemetry: loss `7.8461 -> 0.0211` in `56.08 s`, peak allocated VRAM `2,579,103,232` bytes (`2.58 GB`).

## Decoding & Verification Pipeline

1. `NeuroSymbolicFormalizerExpert` (`model_version = "neuro-symbolic-v3"`) runs live token-by-token decoding through `PDAConstrainedDecoder` (`schema = "formalizer"`, `max_tokens = 64`) over `artifacts/tokenizers/bpe-8192-v1/tokenizer.json`.
2. At inference, `grounded_numbers = frozenset(re.findall(r"\d+(?:\.\d+)?", prompt))` constrains numeric spans inside `formal_expr` to prompt-grounded numbers without any regex slot/unit/operator templates.
3. Parsed `{"op": ..., "formal_expr": ...}` executes deterministically in `execute_formal_spec` and is independently verified by `verify_inference_result` (`strength = "exact_formalized"`).

## Evaluation (`core-objective-v3`, Held-Out Splits)

- `VALIDATION` (`64` `word_problems`): **`54 / 64` (`84.38%`)**, `0` false positives among accepted verified outputs.
- Frozen `TEST` (`64` `word_problems`, `core-m2-v3`): **`54 / 64` (`84.38%`)**, selective accuracy `85.71%` (`54 / 63` answered; `1` ungrounded/invalid abstention), overall 9-category task accuracy `0.0938` (`9.38%`), Brier `0.1429`, ECE `0.1429`, median request latency across all 576 prompts `0.002 ms` (`p95 = 820.495 ms`).

## Limitations

- Trained on 16 word-problem templates across 4 formal operations (`arithmetic`, `linear_equations`, `unit_conversion`, `date_arithmetic`); unsupported phrasing families or multi-step word problems outside those 4 operations require additional `TRAIN` supervision.
- Live `PDAConstrainedDecoder` grounded-number masking prevents hallucinating numbers absent from the prompt, but does not prevent mis-ordering operands on complex unseen templates (accountable for the `10/64` errors on `VALIDATION`/`TEST`).
- In `src/hai/evaluation/ablation.py`, outputs tagged `strength = "exact_formalized"` are currently scored with confidence `1.0`; Stage 3 (`P25`/`P33`) will preserve calibrated `neuro-symbolic` probabilities (`calibrator-v3` `T = 3.40`) on translation outputs so unverified operator choices reflect uncertainty accurately.

## Checkpoint Provenance

- `artifacts/checkpoints/HYBR-0001-FORMAL-SFT/checkpoint.pt`:
  `bfe5098365773eedaeed94cfe8ebf01e9603195a55951f2c1d728aafe44e3a1a`
