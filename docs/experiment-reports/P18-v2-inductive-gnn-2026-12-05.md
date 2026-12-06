# P18-v2 — Inductive Multi-Graph Relational GNN (`ADR-0007`, 2026-12-05)

## Hypothesis

On inductive disjoint graphs (`relational-graphs-v2`, `512` `TRAIN` / `128` `VALIDATION` / `128` `TEST`) where 4-class node labels depend jointly on 1-hop and 2-hop cross-attribute interactions plus `5%` label noise, a scratch-trained 3-layer residual `RelationalGNN` (`51,524` params) outperforms empirical `FeatureOnlyMLPV2`, `TopologyOnlyGNN` (constant features), `majority`, and `random` baselines across `seeds=[1337, 2027, 31415]` with non-overlapping 95% bootstrap CIs.

## Provenance & Artifacts

- Config: `configs/models/gnn-v2.yaml`
- Dataset hash (`relational-graphs-v2`): `0ab1e618a8ad65c77b3c0c47f23007121ea34f53f48c9f4666bf6a9449f82913`
- Checkpoint: `artifacts/gnn/gnn-v2/model.pt` (`sha256: 426448bb81cb266c16425022a7a357076aa4f5407cec1bcc1a443307c15c7cd4`)
- Calibrator (`isotonic`, fitted on `validation_cal` 64 graphs): `artifacts/gnn/gnn-v2/calibrator.json` (`sha256: 94ade9aa170fd12eedec0aec1e7a7959f55541f315a6fa8e9dd7a32518eafd2d`)
- Model card: `docs/model-cards/gnn-v2.md`

## Commands Executed (`docker compose run --rm hai`)

```bash
hai gnn train --config configs/models/gnn-v2.yaml
hai compare graph-baseline gnn-v2 --config configs/models/gnn-v2.yaml --split validation
hai compare graph-baseline gnn-v2 --config configs/models/gnn-v2.yaml --split test
```

## Results (`1,000`-Iteration Graph-Level 95% Bootstrap CIs)

| Split | `RelationalGNN` (3-seed mean) | 95% CI | `FeatureOnlyMLPV2` (95% CI) | `TopologyOnlyGNN` (95% CI) | Majority | Random | Calibrated ECE / Brier |
| --- | ---: | --- | --- | --- | ---: | ---: | --- |
| `VALIDATION` (`128` graphs / `2,537` nodes) | **56.47%** | `[0.5494, 0.5798]` | 42.16% `[0.4056, 0.4380]` | 24.56% `[0.2265, 0.2641]` | 24.56% | 25.98% | `0.0315` / `0.2329` |
| `TEST` (`128` graphs / `2,546` nodes) | **56.01%** | `[0.5458, 0.5733]` | 43.13% `[0.4165, 0.4436]` | 26.20% `[0.2419, 0.2820]` | 26.20% | 24.39% | `0.0314` / `0.2347` |

- Per-seed `TEST` accuracies: `[0.5625, 0.5558, 0.5621]`.
- Training time (all 3 seeds + baselines): `7.31 s`, peak VRAM `166.49 MB` (`start_loss = 1.3579`, `final_loss = 0.0166`).

## Gate Evaluation (`P18`) & Conclusion

- `RelationalGNN` beats `max(random, majority, topology_only, feature_mlp)` by **`+12.88 pp`** on frozen `TEST` with strictly non-overlapping 95% bootstrap CIs (`non_overlapping_95ci: true`, `retained: true`): **`P18` -> `passed`**.
