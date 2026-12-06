# Model Card: gnn-v2

## Purpose

Scratch-trained inductive multi-graph `RelationalGNN` specialist (`P18-v2`) replacing the uncorrelated `gnn-v1` toy (`ADR-0007`), evaluated on disjoint graphs where node labels require combining node attributes across 1-hop and 2-hop neighborhoods.

## Architecture and exact parameter count

- Implementation: `RelationalGNN` (`src/hai/models/gnn.py`), adapter `GraphNeuralExpert` (`expert_id="gnn-v2"`)
- Config: `configs/models/gnn-v2.yaml`
- Layers: input projection (`16 -> 64`) + `3` residual bilinear message-passing blocks (`[h, A_norm @ h, h * (A_norm @ h)]`, `LayerNorm`, `GELU`) + linear classifier (`64 -> 4`)
- Exact parameter count: **51,524**

## Initialization

- Random initialization (`initialization: random`, zero external pretrained weights) across `seeds: [1337, 2027, 31415]`.

## Training data

- Procedural inductive dataset `relational-graphs-v2` (`graph_hash`: `0ab1e618a8ad65c77b3c0c47f23007121ea34f53f48c9f4666bf6a9449f82913`)
- Disjoint graph splits: `512` `TRAIN` graphs (`10,247` nodes), `128` `VALIDATION` graphs (`2,537` nodes -> `64` `validation_cal` / `64` `validation_eval`), `128` frozen `TEST` graphs (`2,546` nodes); `5%` label noise.

## Tokenizer / input representation

- Node feature matrices `X in R^{N x 16}` paired with row-normalized symmetric adjacency `A_norm = D^{-1} A in R^{N x N}`.

## Training configuration

- Experiment ID: `P18-GNN-V2` (`gnn-v2`)
- Seeds: `[1337, 2027, 31415]`
- Optimizer: `AdamW` (`lr = 0.003`, `weight_decay = 1e-4`), `CosineAnnealingLR`, `30` epochs, `batch_size = 32`
- Calibration: isotonic calibrator fitted on `validation_cal` (`64` graphs) and evaluated on `validation_eval` (`64` graphs)

## Hardware/software

- AMD Radeon RX 7900 GRE (`PyTorch 2.12.0+rocm10.0.0`, containerized ROCm)
- Multi-seed training elapsed time: `7.31 s` (`166,492,160` bytes peak VRAM)

## Evaluation

| Split | `RelationalGNN` (3-seed mean, 95% CI) | `FeatureOnlyMLPV2` (95% CI) | `TopologyOnlyGNN` | Majority | Random | Calibrated ECE / Brier |
| --- | --- | --- | --- | --- | --- | --- |
| `VALIDATION` (`128` graphs, `2,537` nodes) | **56.47%** `[0.5494, 0.5798]` | 42.16% `[0.4056, 0.4380]` | 24.56% | 24.56% | 25.98% | `0.0315` / `0.2329` |
| `TEST` (`128` graphs, `2,546` nodes) | **56.01%** `[0.5458, 0.5733]` | 43.13% `[0.4165, 0.4436]` | 26.20% | 26.20% | 24.39% | `0.0314` / `0.2347` |

- `RelationalGNN` beats the strongest empirical baseline (`FeatureOnlyMLPV2`) by **`+12.88 pp`** on frozen `TEST` with strictly non-overlapping 95% bootstrap CIs (`retained: true`).

## Strengths

- Strictly inductive across unseen graph topologies and node counts (`16–24` nodes).
- Cleanly separates relational message-passing signal from node-attribute-only (`FeatureOnlyMLPV2`) and structure-only (`TopologyOnlyGNN`) baselines.

## Known limitations/failure modes

- Synthetic Erdős–Rényi relational rules; strong train-split memorization (`final_loss = 0.0166` vs `56.01%` `TEST` accuracy) leaves substantial headroom for stronger regularization or edge-conditioned attention on larger graph corpora.

## Safety/data considerations

- Zero external downloads; `GraphNeuralExpert` rejects mismatched dimensions, non-finite inputs, and out-of-range `target_node` indices with structured `status="error"` `ExpertResult` responses.

## Checkpoint artifact and SHA-256

- `artifacts/gnn/gnn-v2/model.pt`: `426448bb81cb266c16425022a7a357076aa4f5407cec1bcc1a443307c15c7cd4`
- `artifacts/gnn/gnn-v2/calibrator.json`: `94ade9aa170fd12eedec0aec1e7a7959f55541f315a6fa8e9dd7a32518eafd2d`
