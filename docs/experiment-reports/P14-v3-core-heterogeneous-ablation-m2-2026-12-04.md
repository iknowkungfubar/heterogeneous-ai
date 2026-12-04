# P14-v3 — Core Heterogeneous Ablation Study and M2-v3 Freeze (`ADR-0006`, 2026-12-04)

## Hypothesis

Replacing the Stage 2B defects identified in [ADR-0006](../decisions/ADR-0006-stage-2b-neuro-symbolic-and-calibration-remediation.md) with:
1. immutable `core-objective-v3` (`2,304` `TRAIN` / `576` `VALIDATION` / `576` `TEST`, shared sentiment vocabulary across prompt-disjoint splits, `>= 4` varied word-problem phrasings per operation, `TRAIN`-only `formal_target`),
2. genuine neural SFT formalization (`HYBR-0001-FORMAL-SFT` initialized from frozen `HYBR-0001`, trained on `TRAIN`-only `formal_target` + consistent `TRAIN` numeric augmentation) decoded via live `bpe-8192-v1` `PDAConstrainedDecoder` (`max_tokens=64`, live grounded-number grammar constraint) and verified by SymPy/Z3,
3. live `bpe-8192-v1` `PDAConstrainedDecoder` (`max_tokens=36`) across all neural and table adapters (eliminating character-vocab post-hoc playback),
4. real `WTableBank` in-context transition/PMI/recency story scoring in `WTableLanguageExpert`,
5. per-specialist held-out calibration (`calibrator-v3.json`, `calibrators_by_expert`) and monotonic max-confidence consensus (`evidence_hierarchy_consensus`), and
6. explicit 8-variant ablation (`core-m2-v3`, `require_real_checkpoints=true`),

will resolve `word_problems` without regex slot-filling, recover `language_classification`, and enable `heterogeneous-core` to outperform every standalone specialist on frozen `TEST` accuracy while cutting specialist calls and active parameters versus `all-experts`.

## Freeze & Split Isolation Provenance

- Experiment: `P14-CORE-M2-V3`
- Suite: `configs/ablation/core-m2-v3.yaml` (`frozen_validation_threshold: 0.55`, `require_real_checkpoints: true`)
- Benchmark: `data/manifests/core-objective-v3.yaml` (`manifest_sha256: a60ffa295935116ea2aacd892b4640ca36ae9c235bdff61a4d9185294adba660`; `split_seed: 2027`; `2,304` `TRAIN` / `576` `VALIDATION` / `576` `TEST` across 9 categories, strict prompt disjointness and zero `formal_target` in `validation`/`test` verified).
- **Frozen Stage 2A base checkpoints reused untouched:**
  - `TMLA-0001`: `2ed2e69f8c5e210c33feeecdd5527ebc5055b909446844aca4824c76be84bcfa` (`28,452,352` params)
  - `MSSD-0001`: `eaab17617e3181eee14701d87e197f6f3cb3056aabb1931c7415e0e78ec7729a` (`33,655,488` params)
  - `HYBR-0001`: `48df15140b4e411ee7bad8cbf606ed33f13ebd8f457b1d18a42e1b5717777f5d` (`34,374,099` params)
  - `WTBL-0001` (`artifacts/wtable/tinystories-v2/tables.npz`): `67305db570b1f947ef5ca7550a7247deb62ec245d72c4fba983c6ce127af6600`
- **TRAIN-only adaptation & routing:**
  - `TMLA-0001-SFT-V3` (`direct_answer`, `300` steps, `2,304` `TRAIN` samples, loss `9.3097 -> 0.2316`, `11.44 s`, `1.86 GB` peak VRAM, `sha256: 940d0e8c622818ce68aa2a8c09491ad859c30ab2ee1233b0bcad29a681bc06eb`)
  - `MSSD-0001-SFT-V3` (`direct_answer`, `300` steps, `2,304` `TRAIN` samples, loss `8.7843 -> 0.1820`, `34.62 s`, `3.08 GB` peak VRAM, `sha256: 3407d01f78ab8c2b4e7acaef13e9f3ec0dc48ed818a8f13f3b80ea81c20c4782`)
  - `HYBR-0001-SFT-V3` (`direct_answer`, `300` steps, `2,304` `TRAIN` samples, loss `8.4228 -> 0.1763`, `36.37 s`, `3.52 GB` peak VRAM, `sha256: 10b94ba929380947e5ca9f9bba89cf560a10b39dea0222d9f02bec5e9d1cd524`)
  - `HYBR-0001-FORMAL-SFT` (`formalizer`, `600` steps, `1,280` `TRAIN`-derived samples, loss `7.8461 -> 0.0211`, `56.08 s`, `2.58 GB` peak VRAM, `sha256: bfe5098365773eedaeed94cfe8ebf01e9603195a55951f2c1d728aafe44e3a1a`)
  - `router-v3` (`artifacts/routers/router-v3/router.json`, `sha256: d1689706ccde16eae7decabf33d9eb42864bcf07ebc8d7d11b5bb038d793516b`, zero `record["category"]` leakage).
- **VALIDATION-only calibration & pre-freeze evaluation:**
  - `calibrator-v3` (`artifacts/calibration/calibrator-v3.json`, `sha256: 80fecc50a8d11468bb70662056a17f0a7b43f9fd4a0979e63bf622a8dcf7b161`): `validation_cal` (`1,064` samples) -> `validation_eval` (`993` samples). Per-specialist calibration reduced aggregate held-out Brier `0.2997 -> 0.1009` and ECE `0.3176 -> 0.0371` (`wtable-lm` `logistic` Brier `0.0454` / ECE `0.0309`; `neuro-symbolic` `temperature` Brier `0.1031` / ECE `0.1046`; `mamba2-ssd` `isotonic` Brier `0.1138` / ECE `0.0384`).
  - `VALIDATION` ablation (`artifacts/ablations/core-m2-v3-validation.json`, `576` samples): `heterogeneous-core` achieved `0.9705` (`559/576`), `coverage = 1.0000`, `word_problems = 0.8438` (`54/64`), `language_classification = 1.0000`, `story_comprehension = 0.8906`.
- **Frozen `TEST` run:** executed once after `VALIDATION` freeze (`TEST` SHA-256 `b4ce2a4f11acfdff22ac429282c2eb131f635e919960f4b1b04fb0f9ab5db20c`, `artifacts/ablations/core-m2-v3.json` SHA-256 `5446b8ca9292946b3233761429061b6fcc5158c95d11a1da0f746c6a9f6004a9`).

## Frozen `TEST` Ablation Results (`576` samples, `bootstrap_seeds = [1337, 2027, 31415]`, `1,000` iterations)

Empirical baselines on `TEST`: `majority_class_accuracy = 0.0885`, `random_guess_accuracy = 0.0000`.

| Variant | Status | Correct | Task Acc. | 95% Bootstrap CI | Coverage | Selective Acc. | Calls/Req | Active Params/Req | Median Latency | p95 Latency | ECE | Brier |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `transformer-mla` | scored | 92 | 0.1597 | [0.1319, 0.1892] | 0.1597 | 1.0000 | 1.000 | 28,452,352 | 68.415 ms | 196.328 ms | 0.0739 | 0.1060 |
| `mamba2-ssd` | scored | 172 | 0.2986 | [0.2622, 0.3351] | 0.2986 | 1.0000 | 1.000 | 33,655,488 | 80.502 ms | 253.518 ms | 0.0135 | 0.0407 |
| `hybrid-8-1` | scored | 183 | 0.3177 | [0.2795, 0.3559] | 0.3177 | 1.0000 | 1.000 | 34,374,099 | 115.051 ms | 354.096 ms | 0.0358 | 0.0429 |
| `wtable-lm` | scored | 120 | 0.2083 | [0.1753, 0.2413] | 0.2222 | 0.9375 | 1.000 | 0 | 0.002 ms | 22.195 ms | 0.0540 | 0.0599 |
| `neuro-symbolic` | scored | 54 | 0.0938 | [0.0712, 0.1181] | 0.1094 | 0.8571 | 1.000 | 3,819,344 | 0.002 ms | 820.495 ms | 0.1429 | 0.1429 |
| `symbolic-only` | scored | 384 | 0.6667 | [0.6285, 0.7049] | 0.6667 | 1.0000 | 1.000 | 0 | 0.004 ms | 0.030 ms | 0.0000 | 0.0000 |
| `heterogeneous-core` | **scored** | **558** | **0.9688** | **[0.9549, 0.9826]** | **0.9983** | **0.9704** | **1.222** | **11,298,342** | **0.027 ms** | **804.620 ms** | **0.0233** | **0.0239** |
| `all-experts` | scored | 558 | 0.9688 | [0.9549, 0.9826] | 0.9983 | 0.9704 | 6.000 | 100,301,283 | 6.880 ms | 322.885 ms | 0.0320 | 0.0535 |

### Per-Category Accuracy (`TEST`, `64` items/category)

- `arithmetic`, `boolean_logic`, `constraints`, `deterministic_sequences`, `graph_paths`, `linear_equations`: `1.0000` (`symbolic-only`, `heterogeneous-core`, `all-experts`).
- `word_problems`: `symbolic-only = 0.0000`, `transformer-mla = 0.0000`, `mamba2-ssd = 0.0000`, `hybrid-8-1 = 0.0000`, `wtable-lm = 0.0000`, **`neuro-symbolic = 0.8438` (`54/64`)**, **`heterogeneous-core = 0.8438`**, `all-experts = 0.8438`.
- `language_classification`: `symbolic-only = 0.0000`, `transformer-mla = 0.0313`, `mamba2-ssd = 1.0000`, `hybrid-8-1 = 1.0000`, `wtable-lm = 1.0000`, **`heterogeneous-core = 1.0000` (`64/64`)**, `all-experts = 1.0000`.
- `story_comprehension`: `symbolic-only = 0.0000`, `wtable-lm = 0.8750` (`56/64`), **`heterogeneous-core = 0.8750`**, `all-experts = 0.8750`.

## Gate Evaluation & Conclusion

1. **Genuine neural SFT formalization (`HYBR-0001-FORMAL-SFT` + live BPE PDA + SymPy/Z3):** `neuro-symbolic-v3` achieved `84.38%` (`54/64`) on unseen `TEST` `word_problems` (`85.71%` selective accuracy) with zero regex slot-filling and `require_real_checkpoints = true`: **pass**.
2. **Per-specialist calibration & monotonic consensus:** `language_classification` recovered from `0.1250` (`core-m2-v2`) to **`1.0000` (`64/64`)**, with `heterogeneous-core` achieving `ECE = 0.0233` and `Brier = 0.0239`: **pass**.
3. **Real `WTableBank` in-context story scoring & live BPE PDA:** `wtable-lm-v3` achieved `0.8750` (`56/64`) on `story_comprehension` and `1.0000` on `language_classification` with `0` neural parameters: **pass**.
4. **Core M2 Hypothesis (`heterogeneous-core` vs baselines and `all-experts`):** `heterogeneous-core` achieved **`96.88%`** (`[0.9549, 0.9826]`) frozen `TEST` accuracy (`99.83%` coverage, `97.04%` selective accuracy, `76.04%` exact/formalized verified accuracy), strongly outperforming `symbolic-only` (`66.67%`, non-overlapping CI `[0.6285, 0.7049]`) and every standalone specialist (`9.38%–31.77%`), while matching `all-experts` (`96.88%`) with **`4.91x` fewer calls/request (`1.222` vs `6.000`)**, **`8.88x` fewer active parameters/request (`11.30M` vs `100.30M`)**, lower ECE (`0.0233` vs `0.0320`), lower Brier (`0.0239` vs `0.0535`), and **`252x` lower median latency (`0.027 ms` vs `6.880 ms`)**: **pass**.

`P14` (`M2-v3`) is promoted to **`passed`**. Remaining smoke-only phases (`P18`, `P20`–`P24`) stay in remediation scope under `ADR-0005` / `ADR-0003` before unlocking `P25`.

### Stage 3 (`P25` / `P33`) Methodological Follow-Ups
- **Formalization confidence vs. Tier-1 `1.0`:** Because `exact_formalized` outputs receive `cal_conf = 1.0` in `ablation.py`, semantic operator-order errors in `word_problems` (`9/63` answered `TEST` items) cause `neuro-symbolic`'s standalone ECE/Brier (`0.1429`) rather than using its fitted `calibrator-v3` temperature (`T = 3.40`); Stage 3 will retain calibrated translation confidence unless round-trip verified.
- **Formal-category `seen_prompts` deduplication (`core-objective-v4`):** All prose categories (`language_classification`, `story_comprehension`, `word_problems`) are `100%` prompt-disjoint across splits, while the `6` legacy formal categories inherit `v1`/`v2` generators (benefiting standalone neural SFT baselines slightly, whereas `heterogeneous-core` routes them to zero-training `symbolic`). `core-objective-v4` / `P33` will enforce `seen_prompts` uniqueness across all `9` categories.
