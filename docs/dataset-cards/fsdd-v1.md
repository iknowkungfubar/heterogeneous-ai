# Dataset Card: fsdd-v1

## Purpose

Governed speaker-disjoint spoken-digit corpus (`CC-BY-SA-4.0`) replacing the synthetic 4-tone sine fixture (`procedural-tones-v1`) for scratch Log-Mel audio classification (`P23-v2`), utterance-level audio-text alignment, and variable-length CTC speech recognition (`P24-v2`).

## Source/version/retrieval date

- Source: `Jakobovski/free-spoken-digit-dataset` (`v1.0.10`)
- Pinned upstream commit (`source_revision`): `d6938f9bf1545aa66d8489fc9f1385a7abd64282`
- Retrieved: `2026-12-06T01:12:04+00:00`
- Source tarball: `https://codeload.github.com/Jakobovski/free-spoken-digit-dataset/tar.gz/d6938f9bf1545aa66d8489fc9f1385a7abd64282`
- Acquisition config: `configs/datasets/fsdd-v1.yaml`
- Manifest: `data/manifests/fsdd-v1.yaml`

## License/terms

- Declared license: `CC-BY-SA-4.0`
- License source: `https://github.com/Jakobovski/free-spoken-digit-dataset/blob/d6938f9bf1545aa66d8489fc9f1385a7abd64282/README.md`

## Files and SHA-256

Raw archive (`data/raw/fsdd-v1/`, mode `0444`, gitignored) and lossless `.npz` splits (`data/processed/fsdd-v1/`, `allow_pickle=False`, gitignored), tracked in `data/manifests/fsdd-v1.yaml`:

- `fsdd-d6938f9bf154.tar.gz` (`15,602,091` B): `426362f2cf804e6a82c3e0d7db3827d3ef8547be66f104bf152b73b35a9453be`
- `train.npz` (`2,000` clips; `george`, `jackson`, `lucas`, `theo`): `9b720110e76fadfcaf77eb3e42573562c0b56d92934595444c3156e3eb856384`
- `validation.npz` (`500` clips; `nicolas`): `8e5a4784154136a24db73b845468db8a4ef7e15497a230e0cc057b583d424612`
- `validation_cal.npz` (`250` clips; `nicolas`): `d5d6598d45a330b02320f613beb803083b74ba63b010b3965b4a43f79d8fa494`
- `validation_eval.npz` (`250` clips; `nicolas`): `b5c2f64874d2a9c9611d7545b494a7529bdbb778094fb602f9d4f98f296325fe`
- `test.npz` (`500` clips; `yweweler`): `f4b6ae8e025818f7a3b0a25d9e051e0dd9946e2fd990add51deddb5c0f78aa94`

## Content description

`3,000` mono `8 kHz` 16-bit PCM WAV recordings of spoken English digits `0–9` across `6` speakers (`50` recordings per digit per speaker).

## Processing pipeline/version

Implemented in `src/hai/data/pipeline.py`: validates the downloaded `.tar.gz` archive via `validate_archive` (blocking path traversal, absolute paths, NUL bytes, and symlinks/hardlinks) before reading `recordings/*.wav`, verifies `1` channel / `16`-bit PCM / `8,000 Hz`, packs lossless float32 waveforms into `allow_pickle=False` `.npz` files, and checks SHA-256 + speaker disjointness on every load (`load_fsdd_split`).

## Split method/seed

Strictly **speaker-disjoint** partitioning (`source_overlap_with_train == False`):
- `train`: `george`, `jackson`, `lucas`, `theo` (`2,000` clips)
- `validation`: `nicolas` (`500` clips; stratified with `split_seed=1337` into `250` `validation_cal` + `250` `validation_eval`)
- `test`: `yweweler` (`500` clips, held frozen)

## Counts and sizes

| Split | Clips | Speakers | Digit Balance |
| --- | ---: | --- | --- |
| `train` | 2,000 | `george`, `jackson`, `lucas`, `theo` | 200 / digit |
| `validation` | 500 | `nicolas` | 50 / digit |
| `validation_cal` | 250 | `nicolas` | 25 / digit |
| `validation_eval` | 250 | `nicolas` | 25 / digit |
| `test` (frozen) | 500 | `yweweler` | 50 / digit |

## Known limitations/biases

Small speaker count (`6` speakers), narrowband `8 kHz` audio, isolated digits (`P24-v2` concatenates `2–5` same-speaker digits with `40–120 ms` silence gaps rather than spontaneous continuous conversation).

## Privacy/safety review

Public `CC-BY-SA-4.0` spoken-digit dataset containing only single-digit recordings; tarball passes `validate_archive` traversal/link checks before inspection.
