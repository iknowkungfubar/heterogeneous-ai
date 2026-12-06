from pathlib import Path

import pytest

pytest.importorskip("torch", exc_type=ImportError)

from hai.models.fusion import (
    _data,
    data_verify,
    evaluate_fusion,
    load_fusion_config,
    train_fusion,
)


def test_visual_objective_data_is_split_by_source_image():
    config = load_fusion_config(Path("configs/models/fusion.yaml"))
    data = _data(config)

    assert data["data_hash"] == _data(config)["data_hash"]
    train_images = set(data["image_indices"][data["splits"]["train"]].tolist())
    validation_images = set(data["image_indices"][data["splits"]["validation"]].tolist())
    assert train_images.isdisjoint(validation_images)
    assert len(data["splits"]["train"]) == 1152
    assert len(data["splits"]["validation"]) == 384


def test_projection_fusion_writes_hash_bound_checkpoint(tmp_path):
    import yaml

    config = load_fusion_config(Path("configs/models/fusion.yaml"))
    config.update({"samples": 40, "training_steps": 1, "batch_size": 8})
    config_path = tmp_path / "fusion.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    result = train_fusion(config_path, tmp_path, "projection")

    assert result["initialization"] == "random"
    assert result["data_hash"]
    assert result["checkpoint_sha256"]


def _make_synthetic_fashion_mnist(root: Path) -> None:
    import numpy as np
    import yaml

    from hai.data.pipeline import FASHION_MNIST_CLASSES, sha256_file

    rng = np.random.default_rng(17)
    processed_dir = root / "data/processed/fashion-mnist-v1"
    processed_dir.mkdir(parents=True, exist_ok=True)
    processed: dict[str, dict] = {}
    for split_name, n in (("train", 24), ("validation", 20), ("test", 20)):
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


def test_fusion_v2_balanced_vqa_and_empirical_unimodal_baselines(tmp_path):
    import yaml

    _make_synthetic_fashion_mnist(tmp_path)
    config = load_fusion_config(Path("configs/models/fusion-v2.yaml"))
    config.update(
        {
            "train_records": 24,
            "validation_records": 12,
            "test_records": 12,
            "fusion_dim": 32,
            "hidden_dim": 48,
            "vision_layers": 1,
            "text_layers": 1,
            "epochs": 1,
            "batch_size": 8,
            "bootstrap_iterations": 50,
            "output_dir": "artifacts/multimodal/fusion-v2-test",
        }
    )
    cfg_path = tmp_path / "fusion-v2.yaml"
    cfg_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    verified = data_verify(cfg_path, root=tmp_path)
    assert verified["comparison_yes_ratio"] == 0.5

    train_fusion(cfg_path, tmp_path, "projection")
    train_fusion(cfg_path, tmp_path, "cross-attention")
    test_res = evaluate_fusion(cfg_path, tmp_path, "visual-objective-v2", split="test")

    assert test_res["split"] == "test"
    assert test_res["samples"] == 12
    assert "image_only_baseline" in test_res
    assert "text_only_baseline" in test_res
    assert (tmp_path / "artifacts/multimodal/fusion-v2-test/image-only/checkpoint.pt").is_file()
    assert (tmp_path / "artifacts/multimodal/fusion-v2-test/text-only/checkpoint.pt").is_file()
    assert test_res["retained_variant"] in {"projection", "cross-attention"}
