# Model Card: audio-v2

## Purpose

Scratch-trained `AudioConformerTiny` spoken-digit classifier (`P23-v2`, `ADR-0007`) using a pure-PyTorch `LogMelFrontend`, evaluated strictly across unseen human speakers on `fsdd-v1` against an empirical spectral `LinearAudioProbe`.

## Architecture and exact parameter count

- Implementation: `AudioConformerTiny` (`src/hai/models/audio.py`), adapter `AudioExpert` (`expert_id="audio-v2"`)
- Config: `configs/models/audio-v2.yaml`
- Pipeline: `LogMelFrontend` (`8 kHz`, `n_fft=256`, `win=128`, `hop=64`, `40` Mel bins, per-utterance norm) + `2`-stage `2D` conv stem (`4x` subsampling) + `3` `ConformerBlock` layers (`d_model=128`, `4` heads, depthwise conv kernel `7`) + masked mean+std pooling + `10`-way linear head
- Exact parameter count: **803,946** (empirical `LinearAudioProbe`: `810` parameters)

## Initialization

- Random initialization (`initialization: random`, `seed=1337`), zero external pretrained audio models.

## Training data

- `data/manifests/fsdd-v1.yaml` (`manifest_sha256: f218522c5d45d14def4c40847b7f723cd95b3780bb0101aded713001abd52749`)
- Strictly speaker-disjoint (`source_overlap_with_train: false`):
  - `TRAIN`: `george`, `jackson`, `lucas`, `theo` (`2,000` clips)
  - `VALIDATION`: `nicolas` (`500` clips -> `250` `validation_cal` / `250` `validation_eval`)
  - `TEST` (frozen): `yweweler` (`500` clips)

## Tokenizer / input representation

- `40`-bin log-Mel spectrograms computed inside PyTorch via `torch.stft`; train-only `SpecAugment` (up to `2` time masks and `2` frequency masks).

## Training configuration

- Experiment ID: `P23-AUDIO-V2` (`audio-v2`)
- Seed: `1337`
- Optimizer: `AdamW` (`lr = 0.0015`, `weight_decay = 0.01`), `CosineAnnealingLR`, `35` epochs, `batch_size = 64` (`probe_epochs = 25`)
- Calibration: isotonic calibrator fitted on `validation_cal` (`250`) and evaluated on `validation_eval` (`250`)

## Hardware/software

- AMD Radeon RX 7900 GRE (`PyTorch 2.12.0+rocm10.0.0`)
- Train throughput: `1,547.58 clips/s` (`518,123,520` bytes peak VRAM); `TEST` eval throughput: `230.49 clips/s` (`102,784,512` bytes peak VRAM).

## Evaluation

| Split (Unseen Speaker) | `AudioConformerTiny` Acc | `LinearAudioProbe` Acc | Majority Acc | Random Acc | Calibrated ECE / Brier |
| --- | ---: | ---: | ---: | ---: | ---: |
| `VALIDATION` (`nicolas`, `500`) | **71.80%** | 55.20% | 10.00% | 13.40% | `0.0798` / `0.1792` |
| `TEST` (`yweweler`, `500`) | **84.00%** | 68.20% | 10.00% | 9.80% | `0.0716` / `0.1101` |

- Beats the empirical spectral `LinearAudioProbe` by **`+16.60 pp`** on `VALIDATION` and **`+15.80 pp`** on frozen `TEST`.

## Strengths

- Pure-PyTorch STFT + Mel frontend (zero `torchaudio` dependency) with strong cross-speaker generalization (`84.00%` on unseen speaker `yweweler`).

## Known limitations/failure modes

- Trained on only `4` training speakers at `8 kHz`; cross-speaker accuracy varies with speaker accent/pitch (`71.80%` on `nicolas` vs `84.00%` on `yweweler`).

## Safety/data considerations

- `CC-BY-SA-4.0` spoken-digit clips; `AudioExpert` rejects non-1D, short (`< 16` samples), or non-finite waveforms with `status="error"`.

## Checkpoint artifact and SHA-256

- `artifacts/audio/audio-v2/checkpoint.pt`: `b4f3392c9a4802d6b96ddfa45e019832ea7b28b9eba57f218ed9d2e6c707b978`
- `artifacts/audio/audio-v2/probe.pt`: `409a7bcfc79dfe947cb6837e4133ea32376c082883a3a136a95bede26419a673`
- `artifacts/audio/audio-v2/calibrator.json`: `8f7e197e7aee6f2e92c39f47057be8670a0749dcabb3eec1b842c4d605d06638`
