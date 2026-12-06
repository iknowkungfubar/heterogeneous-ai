# P20-v2 — Scratch `ConvStemViT` on `fashion-mnist-v1` (`ADR-0007`, 2026-12-05)

## Hypothesis

A scratch-trained `ConvStemViT` (`589,802` params, Pre-LN, train-only crop/flip augmentation) beats an empirical `LinearPixelProbe` (`7,850` params), `majority`, and `random` baselines on real `fashion-mnist-v1` images (`>= 85%` frozen `TEST` accuracy) with held-out validation calibration.

## Provenance & Artifacts

- Config: `configs/models/vision-v2.yaml` (`seed=1337`, `20` epochs)
- Dataset manifest: `data/manifests/fashion-mnist-v1.yaml` (`manifest_sha256: 2338fd57e26b3a7f74b6f33433368880ff836f216198c656667d1d2c391bcec5`)
- Dataset card: `docs/dataset-cards/fashion-mnist-v1.md`
- Model card: `docs/model-cards/vision-v2.md`
- Checkpoint: `artifacts/vision/vision-v2/checkpoint.pt` (`sha256: eef117a99c4e37b6dd6f8e8503202be8bec88f57b892161febd94c246eb204c8`)
- Probe: `artifacts/vision/vision-v2/probe.pt` (`sha256: 70011cafcdb57642ef286aef46f3cc1a51bbbbba35b7a83302b70126ffb87b3c`)
- Calibrator (`temperature`): `artifacts/vision/vision-v2/calibrator.json` (`sha256: 256967f1450c331b0d8ed7798ab44de399d9be9638c0a9d4192cc87ac08d4987`)

## Commands Executed

```bash
PYTHONPATH=src python3 -c "from pathlib import Path; from hai.data.pipeline import fetch_dataset, prepare_dataset, verify_dataset; p=Path('configs/datasets/fashion-mnist-v1.yaml'); fetch_dataset(p, Path.cwd()); prepare_dataset(p, Path.cwd()); verify_dataset(p, Path.cwd())"
docker compose run --rm hai hai vision data-verify --config configs/models/vision-v2.yaml
docker compose run --rm hai hai vision train --config configs/models/vision-v2.yaml
docker compose run --rm hai hai vision evaluate --config configs/models/vision-v2.yaml --split validation
docker compose run --rm hai hai vision evaluate --config configs/models/vision-v2.yaml --split test
```

## Results

| Split | `ConvStemViT` Acc / Loss | `LinearPixelProbe` Acc | Majority | Random | Raw -> Calibrated ECE | Calibrated Brier | Throughput | Peak VRAM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `VALIDATION` (`6,000`) | **90.97%** / `0.2524` | 85.48% | 10.00% | 9.98% | `0.0094` -> **`0.0082`** | `0.0586` | `6,961.95 img/s` | `143.86 MB` |
| `TEST` (`10,000`) | **90.20%** / `0.2667` | 83.97% | 10.00% | 9.99% | `0.0156` -> **`0.0099`** | `0.0639` | `2,168.48 img/s` | `143.86 MB` |

- Training throughput: `4,284.77 img/s`, peak training VRAM `682.28 MB` (`start_loss = 1.0459`, `final_loss = 0.2517`).
- Top frozen `TEST` confusion pairs: `shirt -> t-shirt/top` (`134`), `shirt -> coat` (`94`), `t-shirt/top -> shirt` (`87`), `coat -> pullover` (`68`), `pullover -> shirt` (`57`).

## Gate Evaluation (`P20`) & Conclusion

- `ConvStemViT` beats `LinearPixelProbe` (`+6.23 pp`), `majority`, and `random`, and exceeds the `>= 85%` frozen `TEST` target (**`90.20%`**) with `ECE = 0.0099`: **`P20` -> `passed`**.
