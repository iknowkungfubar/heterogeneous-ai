# Model Card: world-model-v1

## Purpose

Scratch-trained action-conditioned GridWorld transition/world model (`GridWorldTransitionNet`, `P26`, `ADR-0009`) trained from random initialization on layout-disjoint deterministic `gridworld-v1` trajectories to predict next states, rewards, and terminal flags across multi-step rollout horizons (`H = 1, 2, 5, 10`) while tagging 100% of outputs strictly as `provenance: "simulation"` for downstream `P27` planning and counterfactual search.

## Architecture and exact parameter count

- **Retained primary model:** `GridWorldTransitionNet` (`src/hai/world/model.py`, config `configs/models/world.yaml`, simulator API `WorldModelSimulator` and `WorldModelExpert` in `src/hai/world/simulator.py`)
  - Input: `8` binary grid planes (`8x8`) + `2` fixed normalized `(y, x)` coordinate channels + `5` broadcast one-hot action planes
  - Backbone: `3x3` `GroupNorm` + `GELU` stem (`15 -> 96` channels) + `6` `FiLMResBlock2d` action-conditioned residual blocks (`hidden_dim = 96`) + `StructuredGridHead` (`64`-way `agent` softmax, scalar `has_key` / `reward` / `done`, and `6` spatial binary plane logits)
  - Exact parameter count: **1,037,194** (`< 1.5M` cap)
- **Controlled comparison variant (not retained):** `LatentJEPAWorldModel` (`world-jepa-v1`, `configs/models/world-jepa.yaml`)
  - Online spatial encoder `E_theta` (`2` ResBlocks, `latent_dim = 80`), EMA stop-gradient target encoder `E_bar` (`decay = 0.99`), action-conditioned residual latent predictor `P_theta` (`3` FiLM ResBlocks), and decoder `D_theta` (`1` ResBlock + `StructuredGridHead`)
  - Exact parameter count: **723,850** trainable (**962,250** total including EMA target encoder)

## Initialization

- Random initialization (`initialization: random`, `seed: 1337`), zero external pretrained weights or external environment ROMs.

## Training data

- Dataset: `gridworld-v1` (`data/world/gridworld-v1/manifest.json`, `manifest_sha256: 486ffaa3c81d297576abb4f3904a9aa946d5b8c87f002809f6323424af001e95`, `external_download: false`, `source_overlap_with_train: false`)
- Layout-disjoint BFS-solvable partitions (`6` trajectories x `14` steps per layout):
  - `train`: `512` layouts (`3,072` trajectories, `43,008` transitions, `sha256: 7fdb68f099697f5dd2721cce29788be33b7c4fc18fe5eff754588b793d04065b`)
  - `validation_cal`: `64` layouts (`384` trajectories, `5,376` transitions, `sha256: 0aa42e131d97d2a9e3e073845b1a69452c29764076364e9d5df88cbfc0616946`)
  - `validation_eval`: `64` layouts (`384` trajectories, `5,376` transitions, `sha256: 80a15b788e3ceab7fe1c25abacd41701bf48ded12c3f66123422d968af538309`)
  - `test` (frozen): `128` layouts (`768` trajectories, `10,752` transitions, `sha256: ce64dbabd6175f46f4644abfda16831307c6d9a8bed6ec147a2ea4be2956257e`)

## Tokenizer / input representation

- No text tokenizer required. Discrete `8x8` GridWorld state encoded as `8` binary planes (`wall`, `agent`, `key`, `locked_door`, `box`, `hazard`, `goal`, `has_key`) and `5` discrete actions (`stay`, `up`, `down`, `left`, `right`).

## Training configuration

- Experiment IDs: `P26-WORLD-MODEL-V1` (`world-model-v1`, retained) and `P26-WORLD-JEPA-V1` (`world-jepa-v1`, controlled comparison)
- Seed: `1337` (evaluation bootstrap: `seeds = [1337, 2027, 31415]`, `1,000` iterations)
- Optimizer: `AdamW` (`lr = 0.0015`, `weight_decay = 0.0001`), `CosineAnnealingLR`, gradient norm clip `1.0`, `40` epochs, `batch_size = 128`, `rollout_train_horizon = 4` (`33,792` `TRAIN` windows) with Straight-Through Estimator (`STE`) binary rollout feedback
- Calibration: temperature scaling fitted strictly on `validation_cal` (`384` trajectories) for `world-model-v1` (`cal_ece = 0.0033`, `cal_brier = 0.0032`); isotonic scaling on `validation_cal` for `world-jepa-v1`

## Hardware/software

- AMD Radeon RX 7900 GRE (`gfx1100`), `PyTorch 2.12.0+rocm10.0.0`, `HIP 7.15.26333` inside pinned `docker compose` container (`configs/environments/rocm.yaml`)
- `world-model-v1`: `380.11 s` training, `754,615,808` bytes peak training VRAM; `111,948,288` bytes peak `TEST` rollout VRAM, `0.105 ms` median rollout latency (`16.442 ms` p95 including first-batch MIOpen warmup)
- `world-jepa-v1`: `345.72 s` training, `577,602,560` bytes peak training VRAM; `112,307,712` bytes peak `TEST` rollout VRAM, `0.070 ms` median rollout latency (`1.064 ms` p95)

## Evaluation

Frozen `TEST` (`128` unseen layouts, `768` trajectories, `require_real_checkpoints: true`):

| Model / Baseline | `Exact@1` | `Exact@2` | `Exact@5` | `Exact@10` | `CellErr@10` | `Illegal@1` | `Cal ECE / Brier` |
|---|---:|---:|---:|---:|---:|---:|---|
| **`world-model-v1` (retained)** | **100.00%** | **100.00%** | **99.74%** | **99.61%** | **0.000183** | **0.00%** | **`0.0019` / `0.0018`** |
| `world-jepa-v1` (ablation) | 100.00% | 99.61% | 98.05% | 89.06% | 0.001147 | 0.00% | `0.0108` / `0.0204` |
| `naive-kinematics` (baseline) | 69.40% | 50.52% | 22.92% | 8.20% | 0.024096 | 28.13% | `0.1224` / `0.2500` |
| `copy-state` (baseline) | 37.63% | 29.17% | 16.28% | 8.98% | 0.024157 | 0.00% | `0.2699` / `0.2500` |
| `linear-transition` (baseline) | 37.63% | 29.17% | 16.28% | 8.98% | 0.024157 | 0.00% | `0.7642` / `0.7611` |

- `world-model-v1` clears all `ADR-0009` §5 gates (`min_paired_ci_low = +0.2721` vs `naive-kinematics` at `H=1`; `+0.8854` vs `copy-state`/`linear-transition` at `H=10`), achieves `99.84%` mean horizon exact-state accuracy, `0.0009–0.0013` reward MAE, `99.87%–100.00%` done accuracy, and `100.00%` `provenance: "simulation"` compliance.
- `world-jepa-v1` also beats all baselines at every horizon (`0.070 ms` median latent rollout latency), but loses `-10.55 pp` to `world-model-v1` at `H=10` due to latent drift (`89.06%` vs `99.61%`); per `ADR-0009` complexity discipline, `world-model-v1` is retained.

## Strengths

- Near-exact multi-step autoregressive rollouts (`99.61%` exact full-board state at `H=10`) across unseen wall/key/locked-door/pushable-box/hazard/goal layouts using Straight-Through Estimator (`STE`) binary rollout feedback.
- Zero illegal predicted states across all horizons (`H = 1, 2, 5, 10`) on frozen `TEST`.
- Strongly calibrated step/rollout probabilities (`ECE = 0.0019`, `Brier = 0.0018`) and mandatory SHA-256 checkpoint verification (`WorldModelSimulator.load`).

## Known limitations/failure modes

- Scoped to deterministic `8x8` 8-plane `gridworld-v1` environments; occasional multi-step rare object errors occur at `H=5..10` (`3/768` trajectories at `H=10`, `agent_l1 = 0.0052`).
- First-batch GPU evaluation incurs kernel warmup (`p95 = 16.442 ms` vs `0.105 ms` steady-state median).
- Outputs are predictions (`provenance: "simulation"`), never ground-truth observations; `P27` planners must verify plans in the exact environment.

## Safety/data considerations

- Zero external downloads; deterministic offline generator uses `allow_pickle=False` `.npz` archives with SHA-256 verification and layout-hash split isolation.
- `WorldModelSimulator` verifies `.pt.sha256` and `.json.sha256` sidecars via `verify_and_load_checkpoint` (`weights_only=True`) before loading and sets `verified=False` and `provenance="simulation"` on every `SimulationStep`, `SimulationRollout`, and `WorldModelExpert` response.

## Checkpoint artifact and SHA-256

- Retained checkpoint (`world-model-v1`): `artifacts/world/world-model-v1/checkpoint.pt` (`sha256: c7dca7988bd2f140d619782bc063ba86bea118dfe7b3785b48e7a7f35e8e8385`)
- Retained calibrator (`world-model-v1`): `artifacts/world/world-model-v1/calibrator.json` (`sha256: dad9444c448c390864b43eaf17e1a5738de43ff77e608ff154a415ce694a06da`)
- Comparison checkpoint (`world-jepa-v1`, not retained): `artifacts/world/world-jepa-v1/checkpoint.pt` (`sha256: 3308277908fb23e269efed40cb9a0d267c92d9b5fdbbe61ceca4a1fc5516f7b8`)
- Comparison calibrator (`world-jepa-v1`, not retained): `artifacts/world/world-jepa-v1/calibrator.json` (`sha256: d6c75c06965795577e4410f4c09f5c6fb6344eb67de3804e9142fc1fd6f21ccd`)
