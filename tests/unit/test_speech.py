from pathlib import Path

import pytest

torch = pytest.importorskip("torch", exc_type=ImportError)

from hai.models.speech import (  # noqa: E402
    _config,
    _speech_data,
    corpus_cer,
    corpus_wer,
    data_verify,
    evaluate_alignment,
    evaluate_asr,
    greedy_ctc_decode,
    train_alignment,
    train_asr,
)


def test_speech_data_has_source_safe_splits():
    config = _config(Path("configs/models/audio.yaml"))
    data = _speech_data(config)
    train_sources = set(data["source_ids"][data["splits"]["train"]].tolist())
    validation_sources = set(data["source_ids"][data["splits"]["validation"]].tolist())

    assert data["data_hash"] == _speech_data(config)["data_hash"]
    assert train_sources.isdisjoint(validation_sources)
    assert len(data["splits"]["train"]) == 288
    assert len(data["splits"]["validation"]) == 96


def test_asr_training_writes_hash_bound_checkpoint(tmp_path):
    import yaml

    config = _config(Path("configs/models/audio.yaml"))
    config.update({"samples": 40, "alignment_steps": 1, "asr_steps": 1, "batch_size": 8})
    config_path = tmp_path / "audio.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    result = train_asr(config_path, tmp_path)

    assert result["initialization"] == "random"
    assert result["data_hash"]
    assert result["checkpoint_sha256"]


def _make_synthetic_fsdd(root: Path) -> None:
    import numpy as np
    import yaml

    from hai.data.pipeline import sha256_file

    processed_dir = root / "data/processed/fsdd-v1"
    processed_dir.mkdir(parents=True, exist_ok=True)
    processed: dict[str, dict] = {}
    splits_cfg = {
        "train": ("george", 16),
        "validation": ("nicolas", 8),
        "test": ("yweweler", 8),
    }
    t = np.arange(800, dtype=np.float32) / 8000.0
    for split_name, (spk, n) in splits_cfg.items():
        chunks = []
        offsets = np.zeros(n, dtype=np.int64)
        lengths = np.full(n, 800, dtype=np.int64)
        labels = np.arange(n, dtype=np.int64) % 4
        speakers = np.array([spk] * n)
        ids = np.array([f"syn-{split_name}-{i}" for i in range(n)])
        for i in range(n):
            offsets[i] = i * 800
            freq = 220.0 + float(labels[i]) * 110.0
            chunks.append(np.sin(2.0 * np.pi * freq * t).astype(np.float32) * 0.5)
        npz_path = processed_dir / f"{split_name}.npz"
        with npz_path.open("wb") as stream:
            np.savez(
                stream,
                waveforms_concat=np.concatenate(chunks),
                offsets=offsets,
                lengths=lengths,
                labels=labels,
                speakers=speakers,
                ids=ids,
            )
        processed[split_name] = {
            "path": str(npz_path.relative_to(root)),
            "sha256": sha256_file(npz_path),
            "records": n,
        }
    manifest_path = root / "data/manifests/fsdd-v1.yaml"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        yaml.safe_dump({"sample_rate": 8000, "processed": processed}), encoding="utf-8"
    )


def test_greedy_ctc_decode_and_corpus_wer_cer():
    # Tokens: 0=<blank>, 1='0', 3='2', 11=' '
    probs = torch.zeros(1, 7, 12)
    seq = [1, 1, 0, 11, 0, 3, 3]
    for t_idx, tok in enumerate(seq):
        probs[0, t_idx, tok] = 10.0
    decoded = greedy_ctc_decode(probs, torch.tensor([7]))
    assert decoded == ["0 2"]
    assert corpus_wer(["0 2", "1 3"], ["0 2", "1 4"]) == pytest.approx(0.25)
    assert corpus_cer(["0 2"], ["0 3"]) == pytest.approx(1.0 / 3.0)


def test_speech_v2_ctc_asr_and_utterance_alignment_offline(tmp_path):
    import yaml

    _make_synthetic_fsdd(tmp_path)
    config = _config(Path("configs/models/audio-v2.yaml"))
    config.update(
        {
            "d_model": 32,
            "alignment_dim": 32,
            "layers": 1,
            "train_utterances": 12,
            "validation_utterances": 6,
            "test_utterances": 6,
            "min_digits": 2,
            "max_digits": 3,
            "alignment_epochs": 1,
            "asr_epochs": 1,
            "batch_size": 4,
            "output_dir": "artifacts/audio/audio-v2-test",
        }
    )
    cfg_path = tmp_path / "audio-v2.yaml"
    cfg_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    verified = data_verify(cfg_path, root=tmp_path)
    assert verified["source_overlap_with_train"] is False
    assert verified["validation_unique_transcripts"] == 6
    assert verified["test_unique_transcripts"] == 6

    align_meta = train_alignment(cfg_path, tmp_path)
    align_test = evaluate_alignment(cfg_path, tmp_path, split="test")
    assert align_meta["initialization"] == "random"
    assert align_test["unique_transcripts_ratio"] == 1.0
    assert "audio_to_text" in align_test["retrieval"]
    assert "text_to_audio" in align_test["retrieval"]

    asr_meta = train_asr(cfg_path, tmp_path)
    asr_test = evaluate_asr(cfg_path, tmp_path, split="test")
    assert asr_meta["initialization"] == "random"
    assert asr_test["split"] == "test"
    assert asr_test["speakers_evaluated"] == ["yweweler"]
    assert asr_test["source_overlap_with_train"] is False
    assert "wer" in asr_test and "cer" in asr_test
    assert "majority_baseline_wer" in asr_test
    assert "blank_baseline_wer" in asr_test
