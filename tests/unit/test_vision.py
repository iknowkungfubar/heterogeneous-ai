from pathlib import Path

import pytest

pytest.importorskip("torch", exc_type=ImportError)

from hai.models.vision import (
    _dataset,
    data_verify,
    evaluate_vision,
    load_vision_config,
    train_vision,
)


def test_procedural_vision_data_is_deterministic():
    config = load_vision_config(Path("configs/models/vision.yaml"))
    first = _dataset(config)
    second = _dataset(config)

    assert first["dataset_hash"] == second["dataset_hash"]
    assert len(first["train"]) == 288
    assert len(first["validation"]) == 96
    assert len(first["test"]) == 96
    assert data_verify(Path("configs/models/vision.yaml"))["external_download"] is False


def test_vision_smoke_writes_hash_bound_checkpoint(tmp_path):
    import yaml

    config = load_vision_config(Path("configs/models/vision.yaml"))
    config.update(
        {"samples": 40, "training_steps": 1, "batch_size": 8, "output_dir": "vision-test"}
    )
    config_path = tmp_path / "vision.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    result = train_vision(config_path, tmp_path)

    assert result["initialization"] == "random"
    assert result["checkpoint_sha256"]
    assert result["dataset_hash"]


def _make_synthetic_fashion_mnist(root: Path) -> None:
    import numpy as np
    import yaml

    from hai.data.pipeline import FASHION_MNIST_CLASSES, sha256_file

    rng = np.random.default_rng(42)
    processed_dir = root / "data/processed/fashion-mnist-v1"
    processed_dir.mkdir(parents=True, exist_ok=True)
    processed: dict[str, dict] = {}
    counts = {"train": 20, "validation": 10, "validation_cal": 5, "validation_eval": 5, "test": 10}
    for split_name, n in counts.items():
        imgs = rng.integers(0, 255, size=(n, 28, 28), dtype=np.uint8)
        lbls = np.arange(n, dtype=np.int64) % 10
        ids = np.array([f"syn-{split_name}-{i}" for i in range(n)])
        npz_path = processed_dir / f"{split_name}.npz"
        with npz_path.open("wb") as stream:
            np.savez(stream, images=imgs, labels=lbls, ids=ids)
        processed[split_name] = {
            "path": str(npz_path.relative_to(root)),
            "sha256": sha256_file(npz_path),
            "records": n,
        }
    manifest_path = root / "data/manifests/fashion-mnist-v1.yaml"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        yaml.safe_dump({"class_names": list(FASHION_MNIST_CLASSES), "processed": processed}),
        encoding="utf-8",
    )


def test_vision_v2_conv_stem_vit_probe_and_calibration_round_trip(tmp_path):
    import yaml

    _make_synthetic_fashion_mnist(tmp_path)
    config = load_vision_config(Path("configs/models/vision-v2.yaml"))
    config.update(
        {
            "embedding_dim": 32,
            "feedforward_dim": 64,
            "layers": 1,
            "epochs": 1,
            "probe_epochs": 1,
            "batch_size": 8,
            "output_dir": "artifacts/vision/vision-v2-test",
        }
    )
    cfg_path = tmp_path / "vision-v2.yaml"
    cfg_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    verified = data_verify(cfg_path, root=tmp_path)
    assert verified["dataset"] == "fashion-mnist-v1"
    meta = train_vision(cfg_path, tmp_path)
    val_res = evaluate_vision(cfg_path, tmp_path, "validation")
    test_res = evaluate_vision(cfg_path, tmp_path, "test")

    assert meta["initialization"] == "random"
    assert meta["parameter_count"] < 2_000_000
    assert (tmp_path / "artifacts/vision/vision-v2-test/calibrator.json.sha256").is_file()
    assert val_res["samples"] == 10
    assert test_res["samples"] == 10
    assert "linear_probe_accuracy" in test_res
    assert "calibrated_ece" in test_res
