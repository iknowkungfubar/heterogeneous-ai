from pathlib import Path

import pytest

pytest.importorskip("torch", exc_type=ImportError)

from hai.models.audio import (
    _dataset,
    data_verify,
    evaluate_audio,
    load_audio_config,
    train_audio,
)


def test_procedural_audio_data_is_deterministic():
    config = load_audio_config(Path("configs/models/audio.yaml"))
    first = _dataset(config)
    second = _dataset(config)

    assert first["data_hash"] == second["data_hash"]
    assert first["waveforms"].shape == (480, 1, 512)
    assert len(first["splits"]["train"]) == 288
    assert len(first["splits"]["validation"]) == 96
    assert len(first["splits"]["test"]) == 96


def test_audio_training_writes_hash_bound_checkpoint(tmp_path):
    import yaml

    config = load_audio_config(Path("configs/models/audio.yaml"))
    config.update({"samples": 40, "training_steps": 1, "batch_size": 8})
    config_path = tmp_path / "audio.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    result = train_audio(config_path, tmp_path)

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
        "validation_cal": ("nicolas", 4),
        "validation_eval": ("nicolas", 4),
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


def test_audio_v2_logmel_conformer_probe_and_calibration(tmp_path):
    import yaml

    _make_synthetic_fsdd(tmp_path)
    config = load_audio_config(Path("configs/models/audio-v2.yaml"))
    config.update(
        {
            "d_model": 32,
            "layers": 1,
            "epochs": 1,
            "probe_epochs": 1,
            "batch_size": 4,
            "output_dir": "artifacts/audio/audio-v2-test",
        }
    )
    cfg_path = tmp_path / "audio-v2.yaml"
    cfg_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    verified = data_verify(cfg_path, root=tmp_path)
    assert verified["source_overlap_with_train"] is False
    meta = train_audio(cfg_path, tmp_path)
    val_res = evaluate_audio(cfg_path, tmp_path, "validation")
    test_res = evaluate_audio(cfg_path, tmp_path, "test")

    assert meta["initialization"] == "random"
    assert meta["parameter_count"] < 2_000_000
    assert (tmp_path / "artifacts/audio/audio-v2-test/calibrator.json.sha256").is_file()
    assert val_res["source_overlap_with_train"] is False
    assert test_res["speakers"] == ["yweweler"]
    assert "linear_probe_accuracy" in test_res
    assert "calibrated_ece" in test_res
