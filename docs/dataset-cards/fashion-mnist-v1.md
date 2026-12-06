# Dataset Card: fashion-mnist-v1

## Purpose

Governed real-image benchmark (`MIT` license) replacing the synthetic `procedural-shapes-v1` toy for standalone scratch vision (`P20-v2`), exact scene-instance image-text alignment (`P21-v2`), and balanced multi-class visual reasoning (`P22-v2`).

## Source/version/retrieval date

- Source: `zalandoresearch/fashion-mnist`
- Pinned upstream commit (`source_revision`): `b2617bb6d3ffa2e429640350f613e3291e10b141`
- Retrieved: `2026-12-06T01:12:03+00:00`
- Acquisition config: `configs/datasets/fashion-mnist-v1.yaml`
- Manifest: `data/manifests/fashion-mnist-v1.yaml`

## License/terms

- Declared license: `MIT`
- License source: `https://github.com/zalandoresearch/fashion-mnist/blob/b2617bb6d3ffa2e429640350f613e3291e10b141/LICENSE`

## Files and SHA-256

Raw gzipped IDX files (`data/raw/fashion-mnist-v1/`, mode `0444`, gitignored) and processed `.npz` splits (`data/processed/fashion-mnist-v1/`, `allow_pickle=False`, gitignored), tracked by SHA-256 in `data/manifests/fashion-mnist-v1.yaml`:

- `train-images-idx3-ubyte.gz` (`26,421,880` B): `3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84`
- `train-labels-idx1-ubyte.gz` (`29,515` B): `a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845`
- `t10k-images-idx3-ubyte.gz` (`4,422,102` B): `346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073`
- `t10k-labels-idx1-ubyte.gz` (`5,148` B): `67da17c76eaffca5446c3361aaab5c3cd6d1c2608764d35dfb1850b086bf8dd5`
- `train.npz` (`54,000` records): `620ca7c6e3084ea5f50417922c13382d0f1e6ef16d75fe2d8bcdbdcbe8883b50`
- `validation.npz` (`6,000` records): `92c49353027af8439d35d7ab13563dd35d81624a50f584044c6f3ed1972c8a4f`
- `validation_cal.npz` (`3,000` records): `9c21cf8a0b8e1ec06de37e71610d7814edc5c8adead9757d524ef3255d947694`
- `validation_eval.npz` (`3,000` records): `1efbb801bb4324ca9d84c0ac698f555e559e0a5899a8e5ad66dceb75769ab0cd`
- `test.npz` (`10,000` records): `a8eb11840bd51ec1f9a40b55721781110c7b3f799efedd2b40a571c39ee04525`

## Content description

`70,000` grayscale `28x28` uint8 garment images across `10` balanced classes (`t-shirt/top`, `trouser`, `pullover`, `dress`, `coat`, `sandal`, `shirt`, `sneaker`, `bag`, `ankle boot`).

## Processing pipeline/version

Implemented in `src/hai/data/pipeline.py`: verifies IDX3 (`magic=2051`) and IDX1 (`magic=2049`) headers, sets raw `.gz` files to `0444`, exports uncompressed `allow_pickle=False` `.npz` arrays with unique `ids`, and verifies SHA-256 checksums on every load (`load_fashion_mnist_split`).

## Split method/seed

- Official `10,000` test set is held frozen as `test`.
- Official `60,000` training set is stratified by class (`split_seed=1337`) into `54,000` `train` and `6,000` `validation`, then further stratified (`seed=1338`) into disjoint `3,000` `validation_cal` and `3,000` `validation_eval`.

## Counts and sizes

| Split | Records | Class Balance | Raw/Processed Format |
| --- | ---: | --- | --- |
| `train` | 54,000 | 5,400 / class | `.npz` (`uint8` `28x28`) |
| `validation` | 6,000 | 600 / class | `.npz` (`uint8` `28x28`) |
| `validation_cal` | 3,000 | 300 / class | `.npz` (`uint8` `28x28`) |
| `validation_eval` | 3,000 | 300 / class | `.npz` (`uint8` `28x28`) |
| `test` (frozen) | 10,000 | 1,000 / class | `.npz` (`uint8` `28x28`) |

## Known limitations/biases

Low-resolution (`28x28`) centered grayscale Zalando product thumbnails; lacks natural clutter, multi-scale perspective, and color cues. Visually similar upper-body classes (`shirt`, `t-shirt/top`, `coat`, `pullover`) remain the dominant confusion cluster.

## Privacy/safety review

Public MIT apparel catalog thumbnails with zero personal identifiers or executable archive code.
