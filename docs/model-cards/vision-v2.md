# Model Card: vision-v2

## Purpose

Scratch-trained `ConvStemViT` vision specialist (`P20-v2`, `ADR-0007`) trained on real `fashion-mnist-v1` garment images, benchmarked against an empirical `LinearPixelProbe` and calibrated on disjoint validation partitions.

## Architecture and exact parameter count

- Implementation: `ConvStemViT` (`src/hai/models/vision.py`), adapter `VisionExpert` (`expert_id="vision-v2"`)
- Config: `configs/models/vision-v2.yaml`
- Backbone: 3-stage `GroupNorm` convolutional stem (`28x28 -> 7x7 = 49` tokens) + `4`-layer Pre-LN (`norm_first=True`) Transformer encoder (`d_model=128`, `4` heads, `d_ff=256`, `dropout=0.1`) + `LayerNorm` + `10`-way linear head
- Exact parameter count: **589,802** (empirical `LinearPixelProbe`: `7,850` parameters)

## Initialization

- Random initialization (`initialization: random`, `seed=1337`), zero external pretrained vision weights.

## Training data

- `data/manifests/fashion-mnist-v1.yaml` (`manifest_sha256: 2338fd57e26b3a7f74b6f33433368880ff836f216198c656667d1d2c391bcec5`)
- `54,000` `TRAIN`, `6,000` `VALIDATION` (`3,000` `validation_cal` / `3,000` `validation_eval`), `10,000` frozen `TEST`.

## Tokenizer / input representation

- Single-channel `28x28` grayscale images normalized to `[-1, 1]` via `(x / 255.0 - 0.5) / 0.5`; train-only seeded horizontal flip (`p=0.5`) and `2`-pixel padded random crop.

## Training configuration

- Experiment ID: `P20-VISION-V2` (`vision-v2`)
- Seed: `1337`
- Optimizer: `AdamW` (`lr = 0.0015`, `weight_decay = 0.01`), `CosineAnnealingLR`, `20` epochs, `batch_size = 256` (`probe_epochs = 15`)
- Calibration: temperature scaling fitted on `validation_cal` (`3,000`) and evaluated on `validation_eval` (`3,000`)

## Hardware/software

- AMD Radeon RX 7900 GRE (`PyTorch 2.12.0+rocm10.0.0`)
- Train throughput: `4,284.77 images/s` (`682,276,864` bytes peak VRAM); `TEST` eval throughput: `2,168.48 images/s` (`143,863,296` bytes peak VRAM).

## Evaluation

| Split | `ConvStemViT` Acc | `LinearPixelProbe` Acc | Majority Acc | Random Acc | Calibrated ECE / Brier |
| --- | ---: | ---: | ---: | ---: | ---: |
| `VALIDATION` (`6,000`) | **90.97%** | 85.48% | 10.00% | 9.98% | `0.0082` / `0.0586` |
| `TEST` (`10,000`) | **90.20%** | 83.97% | 10.00% | 9.99% | `0.0099` / `0.0639` |

- Beats `LinearPixelProbe` by **`+6.23 pp`** and clears the `>= 85%` `ADR-0007` acceptance gate cleanly (`90.20%` frozen `TEST`).

## Strengths

- Sub-600K parameter scratch visual backbone with low calibration error (`ECE = 0.0099` on frozen `TEST`) and fast GPU throughput.

## Known limitations/failure modes

- Top frozen `TEST` confusion pairs occur among visually similar upper-body garments: `shirt -> t-shirt/top` (`134`), `shirt -> coat` (`94`), `t-shirt/top -> shirt` (`87`), `coat -> pullover` (`68`), `pullover -> shirt` (`57`). Limited to `28x28` grayscale centered images.

## Safety/data considerations

- Trained on `MIT`-licensed Fashion-MNIST; `VisionExpert` validates exact `(28, 28)` shape and finiteness before inference.

## Checkpoint artifact and SHA-256

- `artifacts/vision/vision-v2/checkpoint.pt`: `eef117a99c4e37b6dd6f8e8503202be8bec88f57b892161febd94c246eb204c8`
- `artifacts/vision/vision-v2/probe.pt`: `70011cafcdb57642ef286aef46f3cc1a51bbbbba35b7a83302b70126ffb87b3c`
- `artifacts/vision/vision-v2/calibrator.json`: `256967f1450c331b0d8ed7798ab44de399d9be9638c0a9d4192cc87ac08d4987`
