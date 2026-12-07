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

## Stage 3 Remediation Summary (`P18-v2`, `P20-v2`–`P24-v2`, `ADR-0007`)

All six previously `passed-smoke-only` Stage 3 phases cleared their held-out `TEST` gates against empirical baselines, unlocking `P25`:
- **Graph (`P18-v2`):** Scratch 3-layer `RelationalGNN` (`51,524` params) reached `56.01%` (`95%` CI `[0.5458, 0.5733]`) on `128` inductive `TEST` graphs, beating `FeatureOnlyMLPV2` (`43.13%` `[0.4165, 0.4436]`), `TopologyOnlyGNN` (`26.20%`), `majority` (`26.20%`), and `random` (`24.39%`) with non-overlapping 95% CIs (`ECE = 0.0314`).
- **Vision (`P20-v2`):** Scratch `ConvStemViT` (`589,802` params) reached `90.20%` on `10,000` frozen `fashion-mnist-v1` `TEST` images (`ECE = 0.0099`), beating `LinearPixelProbe` (`83.97%`) by `+6.23 pp`.
- **Image-Text Alignment (`P21-v2`):** Scratch dual encoder (`1,831,105` params) reached `I2T R@1 = 32.62%` (`MRR = 0.4937`) and `T2I R@1 = 33.20%` (`MRR = 0.4961`) vs random `R@1 = 0.10%` (`MRR = 0.0079`) on `1,024` unique frozen `TEST` scenes.
- **Visual Fusion (`P22-v2`):** Retained `projection` fusion (`40.13%` `[0.3813, 0.4204]`) beat empirically trained `text-only` (`29.00%` `[0.2725, 0.3075]`), `cross-attention` (`28.67%`), `image-only` (`19.54%`), `majority` (`16.67%`), and `random` (`6.83%`) on `2,400` balanced `visual-objective-v2` `TEST` tasks.
- **Audio & Speech (`P23-v2`–`P24-v2`):** Scratch `AudioConformerTiny` (`803,946` params) reached `84.00%` on unseen speaker `yweweler` (`+15.80 pp` over `LinearAudioProbe` `68.20%`, `ECE = 0.0716`); scratch `CTCAudioASR` (`802,924` params) reached `23.80%` `WER` (`14.65%` `CER`, `40.63%` exact sequence match vs `88.26%` majority `WER`), and `SpeechTextAlignmentV2` beat random `MRR` by `22x–30x` across `256` unique utterances.

## Unified Multimodal Routing (`P25-MULTIMODAL-ROUTER-V4`, `ADR-0008`, `passed`)

On frozen `multimodal-routing-v1` `TEST` (`1,512` valid + `36` `corrupt_modality` untagged requests across `all_experts`, `require_real_checkpoints=true`; empirical `majority = 6.02%`, `random = 0.26%`):
- **`multimodal-router` (`router-v4`, `33` structural/lexical/acoustic features):** **`63.62%`** (`962/1512`, marginal 95% CI `[0.6118, 0.6607]`, **paired 95% CI vs `modality-rule`: `[+0.79 pp, +3.11 pp]`**), `cost_adjusted_utility = 0.6103`, **`0.9960`** calls/request (**`11.04x` ↓** vs `all-experts`), **`1.32M`** active parameters/request (**`13.36x` ↓** vs `all-experts`), **`0.00%`** irrelevant expensive calls, **`100.00%` (`36/36`)** corrupt/OOD isolation, `ECE = 0.0517`, `median = 1.469 ms` (`p95 = 22.425 ms`), `1.08 GiB` peak ROCm VRAM.
- **`modality-rule`:** `61.71%` (`933/1512`, marginal 95% CI `[0.5933, 0.6409]`), utility `0.5353`, `2.167` calls/request, `17.68M` active parameters, `16.67%` irrelevant expensive calls, `94.44%` (`34/36`) corrupt isolation (`197.727 ms` p95).
- **`all-experts`:** `61.71%` (`933/1512`), utility `0.1866`, `11.0` calls/request, `17.68M` active parameters, `100.0%` irrelevant expensive calls, `94.44%` corrupt isolation.

## World Model & Multi-Horizon Rollouts (`P26-WORLD-MODEL-V1`, `ADR-0009`, `passed`)

On frozen layout-disjoint `gridworld-v1` `TEST` (`128` unseen BFS-solvable layouts, `768` trajectories, `require_real_checkpoints=true`; empirical `copy-state` `H=10: 8.98%`, `naive-kinematics` `H=1: 69.40%` / `H=10: 8.20%`, `linear-transition` `H=10: 8.98%`):
- **Retained `world-model-v1` (`GridWorldTransitionNet`, `1,037,194` params, `STE` rollout training):** **`100.00%`** (`H=1`), **`100.00%`** (`H=2`), **`99.74%`** (`H=5`), and **`99.61%`** (`H=10`, `95%` CI `[0.9909, 1.0000]`) exact state accuracy, `0.00%` illegal states across all horizons, calibrated `ECE = 0.0019` (`Brier = 0.0018`), `0.105 ms` steady-state median rollout latency (`16.442 ms` p95), `111.95 MB` peak eval VRAM (`754.62 MB` train), and `100%` `provenance: "simulation"`, beating all three empirical baselines at every horizon (`min_paired_ci_low = +0.2721`).
- **Controlled `world-jepa-v1` (`LatentJEPAWorldModel`, `723,850` trainable / `962,250` total params):** `100.00%` (`H=1`), `99.61%` (`H=2`), `98.05%` (`H=5`), and `89.06%` (`H=10`, `0.070 ms` median latent rollout latency). Cleared all `ADR-0009` gates, but drifted `-10.55 pp` below `world-model-v1` at `H=10`; `world-model-v1` is retained.

## Planning & Counterfactual Reasoning (`P27-PLANNING-V1`, `ADR-0010`, `passed`)

On frozen layout-disjoint `gridworld-v1` `TEST` (`128` unseen layouts, `require_real_checkpoints=true`), `64` unseen `L >= 10` key-door stress layouts (`seed=20002`), and `256` balanced counterfactual pairs (`128` action + `128` intervention):
- **Exact baselines:** `BFS` and `A*` both achieved **`100.00%`** (`128/128`, `path_optimality_ratio = 1.000`), with `A*` cutting mean node expansions **`3.61x`** (`6.44` vs `23.26`); `random-walk` reached `24.22%` with `32.81%` hazard collisions.
- **Batched world-model planning (`world-model-v1`, `tau = 0.70`, `beam_width = 12`):** **`99.22%`** (`127/128`, 95% CI `[0.9766, 1.0000]`) real goal success (**`+75.00 pp`**, paired 95% CI `[+67.19 pp, +82.81 pp]` vs `random-walk`), `path_optimality_ratio = 1.000`, `0.78%` (`1/128`) model-induced failures, `0.00%` hazard collisions, `18.62 ms` median latency, `92.79 MB` peak VRAM; and **`100.00%`** (`64/64`, `0.00%` model-induced failures) on `L >= 10` key-door stress layouts.
- **Uncertainty respect (`world-jepa-v1`, `tau = 0.70` vs `0.00`):** On standard `TEST`, `tau = 0.70` raised selective accuracy from `99.22%` to **`100.00%`** (`126/126`); on `64` `L >= 10` key-door stress layouts, `tau = 0.70` raised selective accuracy from `26.56%` to **`85.71%`** (**`+59.15 pp`**) and cut model-induced failures **`2.5x`** (`7.81% -> 3.13%`).
- **Counterfactual reasoning:** Both `world-model-v1` and `world-jepa-v1` reached **`100.00%`** (`256/256`, 95% CI `[1.000, 1.000]`) branch-ranking accuracy vs `48.44%` `random` (`+51.56 pp`, paired CI `[+45.31, +57.42]`), `50.00%` `majority-class`, and `0.39%` `copy-state`, with `100%` `provenance: "simulation"` and `verified: False`.

## Active Stage 4+ Research Questions (`P29`–`P35`)

- **RL Orchestration (`P28`, `passed`) & Lifecycle (`P29`–`P35`):** `P28` established that constrained PPO (`rl-router-v1`) clears all `ADR-0011` safety/efficiency gates and beats `router-v4` (`+0.0240` reward, 95% CI `[+0.0129, +0.0355]`), while fair `TRAIN`-fitted `xgboost-router-v1` achieves higher reward (`0.4811` vs `0.4759`) and accuracy (`64.35%` vs `64.09%`) and is honestly retained (`rl_promoted: false`). Next (`P29`–`P35`): how do continual-learning regression guards (`P29`, now `ready`) and `v4` full-deduplication reliability benchmarks (`P33`) perform end-to-end?

## Scientific rules

- Fix evaluation and freeze thresholds on `VALIDATION` before touching `TEST`.
- Always report empirical baselines computed directly on the evaluated split.
- Record all negative results and `passed-smoke-only` outcomes in [`experiments/registry.yaml`](experiments/registry.yaml).
- Retain components only when component-removal ablations justify their complexity.
