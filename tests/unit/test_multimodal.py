from pathlib import Path

import pytest

pytest.importorskip("torch", exc_type=ImportError)

from hai.models.multimodal import (
    _paired_data,
    data_verify,
    evaluate_alignment,
    load_multimodal_config,
    train_alignment,
)


def test_paired_image_text_data_is_deterministic():
    config = load_multimodal_config(Path("configs/models/multimodal.yaml"))

    first = _paired_data(config)
    second = _paired_data(config)

    assert first["alignment_hash"] == second["alignment_hash"]
    assert len(first["vocabulary"]) == 8
    assert len(first["train"]) == 288
    assert len(first["validation"]) == 96
    assert len(first["test"]) == 96


def test_alignment_training_writes_hash_bound_checkpoint(tmp_path):
    import yaml

    config = load_multimodal_config(Path("configs/models/multimodal.yaml"))
    config.update({"samples": 40, "training_steps": 1, "batch_size": 8})
    config_path = tmp_path / "multimodal.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    result = train_alignment(config_path, tmp_path)

    assert result["initialization"] == "random"
    assert result["alignment_hash"]
    assert result["checkpoint_sha256"]


def _make_synthetic_fashion_mnist(root: Path) -> None:
    import numpy as np
    import yaml

    from hai.data.pipeline import FASHION_MNIST_CLASSES, sha256_file

    rng = np.random.default_rng(11)
    processed_dir = root / "data/processed/fashion-mnist-v1"
    processed_dir.mkdir(parents=True, exist_ok=True)
    processed: dict[str, dict] = {}
    for split_name, n in (("train", 20), ("validation", 20), ("test", 20)):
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


def test_multimodal_v2_unique_scene_instance_alignment_offline(tmp_path):
    import yaml

    _make_synthetic_fashion_mnist(tmp_path)
    config = load_multimodal_config(Path("configs/models/multimodal-v2.yaml"))
    config.update(
        {
            "train_scenes": 16,
            "validation_scenes": 8,
            "test_scenes": 8,
            "encoder_dim": 32,
            "shared_dim": 32,
            "vision_layers": 1,
            "text_layers": 1,
            "epochs": 1,
            "batch_size": 8,
            "output_dir": "artifacts/multimodal/image-text-v2-test",
        }
    )
    cfg_path = tmp_path / "multimodal-v2.yaml"
    cfg_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    verified = data_verify(cfg_path, root=tmp_path)
    assert verified["validation_unique_layouts"] == 8
    assert verified["test_unique_layouts"] == 8

    meta = train_alignment(cfg_path, tmp_path)
    test_res = evaluate_alignment(cfg_path, tmp_path, "image-to-text,text-to-image", split="test")

    assert meta["initialization"] == "random"
    assert test_res["split"] == "test"
    assert test_res["unique_scenes_ratio"] == 1.0
    assert "mrr" in test_res["retrieval"]["image_to_text"]
    assert "mrr" in test_res["random_baseline"]
