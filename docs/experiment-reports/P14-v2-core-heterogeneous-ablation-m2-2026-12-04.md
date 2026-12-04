# P14-v2 — Core Heterogeneous Ablation Study and M2-v2 Freeze (2026-12-04)

## Hypothesis

Replacing the `NotApplicableExpert` stubs and leaky single-class router (`P14` smoke) with real PDA-constrained neural adapters (`TMLA-0001-SFT`, `MSSD-0001-SFT`, `HYBR-0001-SFT`), full-coverage deterministic `SymbolicExpert`, `NeuroSymbolicFormalizerExpert`, `WTableLanguageExpert`, a leakage-free cost-aware multi-label router (`router-v2`), and a disjoint `validation_cal`/`validation_eval` isotonic calibrator (`calibrator-v2`) will enable `heterogeneous-core` to outperform both `symbolic-only` and all standalone neural baselines while using fewer specialist calls and lower active parameter compute than `all-experts`.

## Freeze & Split Isolation Provenance

- Experiment: `P14-CORE-M2-V2`
- Suite: `configs/ablation/core-m2-v2.yaml` (`frozen_validation_threshold: 0.55`)
- Benchmark: `data/manifests/core-objective-v2.yaml` (`manifest_sha256: b76c723938017022c4961135e88c073ffa62861c5c1ff772970ba26628faf797`; `144` records per split across 9 categories, strict prompt disjointness verified).
- **TRAIN-only fit:**
  - `TMLA-0001-SFT` (`sha256: 4f0ea64bfe9253102722f38511a4674f0331ad11ff00329ce38e48f3efa724b1`, `150` steps, loss `9.2186 -> 0.2130`)
  - `MSSD-0001-SFT` (`sha256: 933c770d28e64f5379b1421428e9b46d4ff5420901c0011fc25452dde6d07686`, `150` steps, loss `8.5742 -> 0.0908`)
  - `HYBR-0001-SFT` (`sha256: 1be8a4d749f8f61907851ac616a1aca9edd30610785aef46b3f1c2d530d892b4`, `150` steps, loss `8.5734 -> 0.1102`)
  - `WTableLanguageExpert`, `NeuroSymbolicFormalizerExpert`, and `router-v2` (`artifacts/routers/router-v2/router.json`, `sha256: af50aa1982c79f93bf3eadea266f55fd89875743f0f49250c1967701f332b43a`, zero `record["category"]` input leakage).
- **VALIDATION-only calibration & freeze:**
  - `validation_cal` (`267` expert outputs) -> `validation_eval` (`268` held-out outputs): isotonic calibration reduced Brier `0.3475 -> 0.1409` and ECE `0.3459 -> 0.0191` (`artifacts/calibration/calibrator-v2.json`, `sha256: 1609b513f28d62b02a6d7aedc6f2987432739913129d0a60f16b8e5f3c99dedc`).
  - `VALIDATION` ablation confirmed all 6 variants scored (`heterogeneous-core` = `81.25%`, `all-experts` = `78.47%`, `symbolic-only` = `66.67%`).
- **Frozen `TEST` run:** executed once after `VALIDATION` freeze (`TEST` SHA-256 `0be8859f27fb7f45ed21636c899326e2a5dd845b72e340cbaa935d03cd3190c8`, output `artifacts/ablations/core-m2-v2.json` SHA-256 `27824ef90082df10e66a5e19c59e5b20100e7af2bd005850cc7b1bcff6414228`).

## Frozen `TEST` Ablation Results (`144` samples, `bootstrap_seeds = [1337, 2027, 31415]`, `1,000` iterations)

Empirical baselines on `TEST`: `majority_class_accuracy = 0.0903`, `random_guess_accuracy = 0.0069`.

| Variant | Status | Correct | Task Acc. | 95% Bootstrap CI | Coverage | Selective Acc. | Calls/Req | Active Params/Req | Median Latency | ECE | Brier |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `transformer-mla` | scored | 17 | 0.1181 | [0.0694, 0.1736] | 0.1181 | 1.0000 | 1.000 | 28,452,352 | 59.06 ms | 0.1273 | 0.1164 |
| `mamba2-ssd` | scored | 20 | 0.1389 | [0.0833, 0.1944] | 0.1458 | 0.9524 | 1.000 | 33,655,488 | 64.85 ms | 0.0718 | 0.1437 |
| `hybrid-8-1-wtable` | scored | 21 | 0.1458 | [0.0903, 0.2083] | 0.1458 | 1.0000 | 1.000 | 34,374,099 | 87.40 ms | 0.0996 | 0.1387 |
| `symbolic-only` | scored | 96 | 0.6667 | [0.5903, 0.7431] | 0.6667 | 1.0000 | 1.000 | 0 | 0.005 ms | 0.0000 | 0.0000 |
| `heterogeneous-core` | **scored** | **123** | **0.8542** | **[0.7917, 0.9097]** | **0.8611** | **0.9919** | **1.361** | **12,153,371** | **0.499 ms** | **0.0920** | **0.0975** |
| `all-experts` | scored | 120 | 0.8333 | [0.7708, 0.8889] | 0.8333 | 1.0000 | 6.000 | 96,481,939 | 6.457 ms | 0.0667 | 0.1071 |

### Per-Category Accuracy (`TEST`, `16` items/category)

- `arithmetic`, `boolean_logic`, `constraints`, `deterministic_sequences`, `graph_paths`, `linear_equations`: `1.0000` (`heterogeneous-core`, `symbolic-only`, `all-experts`).
- `word_problems` (natural language requiring formalization): `symbolic-only = 0.0000`, `transformer-mla = 0.0000`, `mamba2-ssd = 0.0000`, `hybrid-8-1-wtable = 0.0000`, `heterogeneous-core = 1.0000`, `all-experts = 1.0000`.
- `story_comprehension`: `heterogeneous-core = 0.5625` vs `all-experts = 0.5000`, `symbolic-only = 0.0000`.
- `language_classification`: `heterogeneous-core = 0.1250` vs `all-experts = 0.0000` (out-of-vocabulary split partitioning limits generalization).

## Gate Evaluation & Conclusion

- Core `TEST` stayed isolated until freeze and was run once: **pass**.
- All 6 variants scored honestly without stubs or category leakage: **pass**.
- **`heterogeneous-core` beats `symbolic-only` (`85.42%` vs `66.67%`, non-overlapping 95% CIs `[0.7917, 0.9097]` vs `[0.5903, 0.7431]`), beats all standalone neural baselines (`11.81%–14.58%`), beats empirical majority/random baselines (`9.03%` / `0.69%`), and matches/exceeds `all-experts` (`83.33%`) with 4.41x fewer calls/request (`1.361` vs `6.000`), 7.94x fewer active parameters/request (`12.15M` vs `96.48M`), and 12.9x lower median latency (`0.499 ms` vs `6.457 ms`)**: **pass**.

M2-v2 (`P14`) is frozen as a **verified positive result**. Remaining multimodal/graph smoke phases (`P18`, `P20`–`P24`) remain `passed-smoke-only` under `ADR-0003`/`ADR-0005` until remediated before unlocking `P25`.
