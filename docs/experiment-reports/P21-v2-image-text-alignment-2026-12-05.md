# P21-v2 — Exact Scene-Instance Image-Text Alignment (`ADR-0007`, 2026-12-05)

## Hypothesis

A scratch `ConvStemViT` + `bpe-8192-v1` Transformer dual encoder (`1,831,105` params) trained with InfoNCE on split-isolated `2x2` (`56x56`) Fashion-MNIST scenes and varied natural-language spatial descriptions beats empirical random ranking on **collision-free exact scene-instance** bidirectional `Recall@1/5/10` and `MRR`.

## Provenance & Artifacts

- Config: `configs/models/multimodal-v2.yaml` (`seed=1337`, `25` epochs)
- Dataset: `fashion-mnist-scenes-v2` (`12,000` `TRAIN`, `1,024` unique `VALIDATION`, `1,024` unique `TEST`; `alignment_hash: 70be51d122bd581ceca6a6ebd289e06568c1bcfc03058672de103e36a7f0c281`)
- Tokenizer: `artifacts/tokenizers/bpe-8192-v1/tokenizer.json` (`5186f374...9d4d2`, `vocab_size = 8,192`)
- Checkpoint: `artifacts/multimodal/image-text-v2/checkpoint.pt` (`sha256: 22f004df2809ab1724a7ad66b1b1d787129c998870823de027889fc07071f0dc`)

## Commands Executed (`docker compose run --rm hai`)

```bash
hai multimodal data-verify --config configs/models/multimodal-v2.yaml
hai multimodal train-image-text-alignment --config configs/models/multimodal-v2.yaml
hai multimodal evaluate-retrieval --config configs/models/multimodal-v2.yaml --split validation
hai multimodal evaluate-retrieval --config configs/models/multimodal-v2.yaml --split test
```

## Results (`1,024` Unique Held-Out Scenes per Split, `unique_scenes_ratio = 1.0`)

| Split | Direction | Recall@1 | Recall@5 | Recall@10 | MRR |
| --- | --- | ---: | ---: | ---: | ---: |
| `VALIDATION` (`1,024`) | `image_to_text` | **33.59%** | **76.37%** | **87.21%** | **0.5187** |
| `VALIDATION` (`1,024`) | `text_to_image` | **34.38%** | **73.63%** | **85.55%** | **0.5169** |
| `VALIDATION` (`1,024`) | `random_baseline` | 0.10% | 0.68% | 1.27% | 0.0079 |
| `TEST` (`1,024`) | `image_to_text` | **32.62%** | **71.58%** | **80.86%** | **0.4937** |
| `TEST` (`1,024`) | `text_to_image` | **33.20%** | **69.63%** | **82.71%** | **0.4961** |
| `TEST` (`1,024`) | `random_baseline` | 0.10% | 0.68% | 1.27% | 0.0079 |

- Training throughput: `2,980.57 scenes/s`, peak VRAM `654.84 MB` (`start_loss = 4.8607`, `final_loss = 0.5333`); `TEST` eval `926.93 scenes/s`, peak VRAM `194.49 MB`.

## Gate Evaluation (`P21`) & Conclusion

- Scratch dual encoder achieves `> 330x` empirical random `R@1` (`32.62%` / `33.20%` vs `0.10%`) and `~63x` random `MRR` (`0.4937` / `0.4961` vs `0.0079`) on `1,024` collision-free frozen `TEST` scenes: **`P21` -> `passed`**.
