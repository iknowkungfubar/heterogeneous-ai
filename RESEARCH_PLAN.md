# Research Plan

## Primary hypothesis

A heterogeneous specialist system combining diverse scratch-trained neural architectures, external compiled memory tables, grammar-constrained decoding, deterministic symbolic solvers, held-out per-specialist calibration, and leakage-free routing can improve **verified correctness, calibration, and efficiency** relative to homogeneous standalone baselines under consumer-compute constraints.

## Milestone Evidence Summary

### M1 & M4 Core Sequence Comparison (TinyStories full-split `VALIDATION`, `2,173,440` tokens)
- `TMLA-0001` (`28.45M` Decoupled-RoPE MLA): `ppl = 33.26` vs legacy `TFRM-0001` (`ppl = 1243.84`).
- `MSSD-0001` (`33.66M` pure-PyTorch/ROCm Mamba-2 SSD): `ppl = 21.04` vs `GRU-0001` (`ppl = 412.45`), achieving `36.85%` token-error complementarity over `GRU-0001` and `12.36%` over `TMLA-0001`.
- `HYBR-0001` (`34.37M` `8:1` Mamba-2 + MLA + `FactorEngram` + `wtable-lm`): **`ppl = 19.60`** (best perplexity across all 5 architectures at matched `4.92M` `TRAIN` tokens).

### M2 Core Heterogeneous Ablation (`P14-CORE-M2-V3`, `576` frozen `core-objective-v3` `TEST` tasks)
- **Empirical Baselines:** Majority class `8.85%`, seeded random `0.00%`.
- **Standalone Specialists:** `neuro-symbolic` `9.38%` (`84.38%` on `word_problems`), `transformer-mla` `15.97%`, `wtable-lm` `20.83%` (`87.50%` `story_comprehension`, `100%` `language_classification`), `mamba2-ssd` `29.86%`, `hybrid-8-1` `31.77%`, `symbolic-only` `66.67%`.
- **`heterogeneous-core`:** **`96.88%`** (`558/576`, `95%` CI `[0.9549, 0.9826]`, `99.83%` coverage, `97.04%` selective accuracy, `ECE = 0.0233`, `Brier = 0.0239`), matching `all-experts` (`96.88%`) with **`4.91x` fewer expert calls** (`1.222` vs `6.000`), **`8.88x` fewer active parameters** (`11.30M` vs `100.30M`), and **`252x` lower median latency**.

## Active Stage 3 & Future Research Questions (`P18`, `P20`–`P35`)

Before unlocking `P25` (unified multimodal router), `ADR-0005` requires remediating all remaining `passed-smoke-only` milestones:
- **Graph (`P18`):** Does a scratch GNN add measurable accuracy on correlated/non-trivial graph benchmarks beyond deterministic graph algorithms and simple MLP baselines?
- **Perception & Multimodality (`P20`–`P24`):** Do scratch vision, image-text alignment, multimodal fusion, audio, and speech specialists beat strong unimodal/empirical baselines on real non-trivial held-out tasks?
- **Unified Orchestration, World Model, Planning, RL, & Lifecycle (`P25`–`P35`):** Does multimodal routing scale cost savings across perception + text + symbolic tasks? How do world-model rollout horizon error, constrained RL routing, continual-learning regression guards, and `v4` full-deduplication reliability benchmarks perform end-to-end?

## Scientific rules

- Fix evaluation and freeze thresholds on `VALIDATION` before touching `TEST`.
- Always report empirical baselines computed directly on the evaluated split.
- Record all negative results and `passed-smoke-only` outcomes in [`experiments/registry.yaml`](experiments/registry.yaml).
- Retain components only when component-removal ablations justify their complexity.
