# P24-v2 — Variable-Length CTC ASR & Utterance Alignment (`ADR-0007`, 2026-12-05)

## Hypothesis

On speaker-disjoint variable-length (`2–5` digit) spoken sequences synthesized strictly within each `fsdd-v1` split (`TRAIN`: `1,200`, `VALIDATION`: `256` from `nicolas`, `TEST`: `256` from `yweweler`, `source_overlap_with_train = false`):
1. A scratch `CTCAudioASR` (`802,924` params) trained with `nn.CTCLoss` and greedy collapsing beats empirical `majority` and `blank` baselines in corpus `WER`, `CER`, and `exact_sequence_accuracy`.
2. A scratch `SpeechTextAlignmentV2` dual encoder (`1,934,177` params) over `bpe-8192-v1` digit transcripts beats empirical random ranking on **unique utterance-instance** bidirectional retrieval.

## Provenance & Artifacts

- Config: `configs/models/audio-v2.yaml` (`seed=1337`)
- Dataset hash: `4d075b72a2dc49477206a2da15d58c0675656745b015ba601b4de0a3986e2f93`
- Model card: `docs/model-cards/speech-ctc-v2.md`
- CTC ASR checkpoint: `artifacts/audio/audio-v2/asr/checkpoint.pt` (`sha256: 586ca31fdef259b61a46fe75bcdf2d7839a7afb8ffb07773d5ed6690d480e6e6`)
- Alignment checkpoint: `artifacts/audio/audio-v2/alignment/checkpoint.pt` (`sha256: 8d1cd19d37519b880bb3f29dbcdf2e5d0ac7f2b128871e580ef6eff918ac5b57`)

## Commands Executed (`docker compose run --rm hai`)

```bash
hai audio speech-data-verify --config configs/models/audio-v2.yaml
hai audio train-alignment --config configs/models/audio-v2.yaml
hai audio evaluate-alignment --config configs/models/audio-v2.yaml --split validation
hai audio evaluate-alignment --config configs/models/audio-v2.yaml --split test
hai audio train-asr --config configs/models/audio-v2.yaml
hai audio evaluate-asr --config configs/models/audio-v2.yaml --metric wer --split validation
hai audio evaluate-asr --config configs/models/audio-v2.yaml --metric wer --split test
```

## Results (`source_overlap_with_train = false`)

### 1. Variable-Length CTC ASR (`256` Unseen-Speaker Utterances per Split)

| Split (Speaker) | `CTCAudioASR` WER | `CTCAudioASR` CER | Exact Seq Acc | Majority WER / CER / Exact | Blank WER | Throughput / Peak VRAM |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `VALIDATION` (`nicolas`) | **29.42%** | **17.75%** | **29.30%** | 90.05% / 78.58% / 0.00% | 100.00% | `260.57 utt/s` / `198.29 MB` |
| `TEST` (`yweweler`) | **23.80%** | **14.65%** | **40.63%** | 88.26% / 77.38% / 0.00% | 100.00% | `206.96 utt/s` / `206.39 MB` |

- Sample frozen `TEST` decodes (`yweweler`): `"1 5 3 3 4" -> "1 1 3 3 4"`, `"7 8 6 8" -> "7 8 8 8"`, `"3 7 4 2 0" -> "3 7 4 2 8"`, `"9 2 1" -> "9 3 1"`, `"3 5 7 0" -> "3 5 7 3"`.

### 2. Exact Utterance-Instance Alignment (`256` Unique Transcripts per Split)

| Split (Speaker) | Direction | Recall@1 | Recall@5 | Recall@10 | MRR |
| --- | --- | ---: | ---: | ---: | ---: |
| `VALIDATION` (`nicolas`) | `audio_to_text` | **15.23%** | **44.14%** | **58.20%** | **0.2930** |
| `VALIDATION` (`nicolas`) | `text_to_audio` | **26.56%** | **62.50%** | **79.30%** | **0.4404** |
| `TEST` (`yweweler`) | `audio_to_text` | **31.25%** | **62.89%** | **72.66%** | **0.4550** |
| `TEST` (`yweweler`) | `text_to_audio` | **44.14%** | **83.98%** | **90.23%** | **0.6077** |
| `VALIDATION` / `TEST` | `random_baseline` | 0.00% | 1.56% | 4.69% | 0.0201 |

## Gate Evaluation (`P24`) & Conclusion

- Variable-length CTC ASR lowers frozen `TEST` `WER` from `88.26%` (majority) to **`23.80%`** (`40.63%` exact full-sequence match), and utterance-instance alignment beats random `MRR` by `22x–30x` (`0.4550` / `0.6077` vs `0.0201`) on unseen speaker `yweweler`: **`P24` -> `passed`**.
