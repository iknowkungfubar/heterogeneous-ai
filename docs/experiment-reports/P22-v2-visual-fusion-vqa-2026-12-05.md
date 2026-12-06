# P22-v2 — Balanced Spatial VQA & Empirical Fusion Ablation (`ADR-0007`, 2026-12-05)

## Hypothesis

On a balanced 16-class `2x2` spatial VQA suite (`visual-objective-v2`: `quadrant_id`, `localization`, and exact `50/50` `comparison`), cross-modal fusion beats **empirically trained** `image-only` (masked text), `text-only` (masked image), `majority`, and `random` baselines on frozen `TEST` with non-overlapping 95% bootstrap CIs, retaining the simpler `projection` variant unless `cross-attention` outperforms it.

## Provenance & Artifacts

- Config: `configs/models/fusion-v2.yaml` (`seed=1337`, `20` epochs, `bootstrap_iterations=1000`)
- Dataset: `visual-objective-v2` (`18,000` `TRAIN`, `2,400` `VALIDATION`, `2,400` `TEST`; `data_hash: b7a1c9dd127bd7cf3534d7738fb945258bc1ade9b811f25d8dd3ae34f0ebc291`, `comparison_yes_ratio = 0.5`)
- Model card: `docs/model-cards/visual-fusion-v2.md`
- Retained `projection` checkpoint: `artifacts/multimodal/fusion-v2/projection/checkpoint.pt` (`sha256: c9adc970262cf94480a2642ef081b87e4757a31e765c9e85955c02169a3fdc62`)
- Calibrator (`temperature`): `artifacts/multimodal/fusion-v2/projection/calibrator.json` (`sha256: bceba4cb4a42a7fa4470a674d0c31848bc7f2d20efced2166273f046872153a5`)

## Commands Executed (`docker compose run --rm hai`)

```bash
hai multimodal fusion-data-verify --config configs/models/fusion-v2.yaml
hai multimodal train-fusion --config configs/models/fusion-v2.yaml --variant projection
hai multimodal train-fusion --config configs/models/fusion-v2.yaml --variant cross-attention
hai multimodal evaluate --suite visual-objective-v2 --config configs/models/fusion-v2.yaml --split validation
hai multimodal evaluate --suite visual-objective-v2 --config configs/models/fusion-v2.yaml --split test
```

## Results (`2,400` Samples per Split, `1,000`-Iteration 95% Bootstrap CIs)

| Variant / Empirical Baseline | Params | `VALIDATION` Acc (95% CI) | `TEST` Acc (95% CI) | `TEST` `comparison` / `localization` / `quadrant_id` |
| --- | ---: | --- | --- | --- |
| **`projection` (retained)** | 1,916,752 | **40.92%** `[0.3896, 0.4292]` | **40.13%** `[0.3813, 0.4204]` | `61.38%` / `37.50%` / `21.50%` |
| `cross-attention` (ablated) | 2,182,224 | 27.71% `[0.2596, 0.2946]` | 28.67% `[0.2708, 0.3046]` | `50.38%` / `25.00%` / `10.63%` |
| `text-only` (empirical) | 1,916,752 | 27.83% `[0.2604, 0.2971]` | 29.00% `[0.2725, 0.3075]` | `50.75%` / `25.25%` / `11.00%` |
| `image-only` (empirical) | 1,916,752 | 19.75% `[0.1833, 0.2142]` | 19.54% `[0.1808, 0.2121]` | `58.63%` / `0.00%` / `0.00%` |
| `majority` (empirical) | — | 16.67% | 16.67% | — |
| `random` (empirical) | — | 5.54% | 6.83% | — |

- Retained `projection` calibration: `VALIDATION` `ECE = 0.0668` (`Brier = 0.2028`), frozen `TEST` `ECE = 0.0239` (`Brier = 0.2060`).
- `projection` beats `max(text-only, image-only)` by **`+13.08 pp`** (`VALIDATION`) and **`+11.13 pp`** (frozen `TEST`) with strictly non-overlapping 95% CIs (`non_overlapping_95ci_vs_unimodal: true`).
- `cross-attention` added `+265K` parameters and stalled near `text-only` accuracy (`28.67%`), validating retention of `projection`.

## Gate Evaluation (`P22`) & Conclusion

- Retained `projection` fusion beats all empirical unimodal, majority, and random baselines cleanly on frozen `TEST`: **`P22` -> `passed`**.
