# Data Governance

## Rules

- Every dataset and governed benchmark needs a manifest and/or card with origin, version/date, license/terms, checksums, split method, sizes, and known limitations before use.
- Raw downloaded data (`data/raw/`) is immutable (`0444` permissions). Processing creates separate `interim`, `processed`, or `benchmarks` files.
- Keep `TRAIN`, `VALIDATION` (`validation_cal` + `validation_eval`), and `TEST` strictly isolated:
  - Tokenizer (`bpe-8192-v1`) and `wtable-lm` sparse lookup banks (`artifacts/wtable/`) are trained/compiled strictly from governed `TRAIN` splits (`split == "train"`).
  - Benchmark SFT adapters (`HYBR-0001-FORMAL-SFT`, `*-SFT-V3`), `formal_target` supervision, and routers train strictly on `TRAIN` records (`validation` and `test` records never contain `formal_target` or label metadata).
- Never execute code embedded inside datasets.
- Reject unsafe archives (tar/zip symlinks, hardlinks, `NUL` bytes, absolute paths, `..` traversal) during `validate_archive` and manifest path resolution (`src/hai/data/pipeline.py`).
- Never place personal/private user data or host filesystem paths into datasets or manifests.

## Directory lifecycle

```text
data/raw        immutable source copies (gitignored)
data/interim    normalized/intermediate results (gitignored)
data/processed  model-ready datasets (gitignored)
data/benchmarks benchmark splits/generators (core-objective-v1..v3, gitignored JSONLs)
data/multimodal paired media metadata (gitignored)
data/manifests  tracked provenance + SHA-256 checksums (committed in Git)
```

Tracked manifests currently in Git:
- [`data/manifests/tinystories-smoke.yaml`](data/manifests/tinystories-smoke.yaml) (`roneneldan/TinyStories`, `80k`/`10k`/`10k` splits)
- [`data/manifests/core-objective-v1.yaml`](data/manifests/core-objective-v1.yaml) (legacy M2-v1, `84` records/split)
- [`data/manifests/core-objective-v2.yaml`](data/manifests/core-objective-v2.yaml) (M2-v2, `144` records/split)
- [`data/manifests/core-objective-v3.yaml`](data/manifests/core-objective-v3.yaml) (M2-v3, `2,304` `TRAIN` / `576` `VALIDATION` / `576` `TEST`, `TRAIN`-only `formal_target`)

## Manifest schema

```yaml
dataset_id: # or benchmark_id
version:
split_seed:
splits: # or processed: {train, validation, test} with path, sha256, records
```

## Test contamination response

If `TEST` data influences model weights, SFT targets, table compilers, calibration parameters, routing weights, or threshold selection, mark affected experiments `invalid`, retire that test partition, and create a fresh unseen replacement manifest before claiming results.
