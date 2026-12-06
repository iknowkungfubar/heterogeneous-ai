import gzip
import io
import os
import struct
import tarfile
import wave
from pathlib import Path

import numpy as np
import pytest
import yaml

from hai.data.pipeline import (
    FASHION_MNIST_FILES,
    FASHION_MNIST_REV,
    FSDD_REV,
    DataGovernanceError,
    deterministic_split,
    load_fashion_mnist_split,
    load_fsdd_split,
    prepare_dataset,
    sha256_file,
    validate_archive,
    verify_dataset,
    write_jsonl,
)


def test_deterministic_split_is_stable_and_disjoint() -> None:
    records = [{"id": f"record-{index}", "text": str(index)} for index in range(20)]
    first = deterministic_split(records, seed=1337)
    second = deterministic_split(list(reversed(records)), seed=1337)

    assert first == second
    assert sum(len(part) for part in first.values()) == len(records)
    assert not set(record["id"] for record in first["train"]) & {
        record["id"] for record in first["validation"]
    }
    assert not set(record["id"] for record in first["validation"]) & {
        record["id"] for record in first["test"]
    }


def test_archive_rejects_path_traversal(tmp_path: Path) -> None:
    archive = tmp_path / "unsafe.tar"
    import tarfile

    with tarfile.open(archive, "w") as stream:
        info = tarfile.TarInfo("../escape.txt")
        info.size = 0
        stream.addfile(info)

    with pytest.raises(DataGovernanceError, match="unsafe archive"):
        validate_archive(archive)


def test_zip_archive_rejects_symlink_entries(tmp_path: Path) -> None:
    import zipfile

    archive = tmp_path / "symlink.zip"
    with zipfile.ZipFile(archive, "w") as stream:
        info = zipfile.ZipInfo("link.txt")
        info.create_system = 3
        info.external_attr = 0o120777 << 16
        stream.writestr(info, "/etc/passwd")

    with pytest.raises(DataGovernanceError, match="archive links are not allowed"):
        validate_archive(archive)


def test_prepare_and_verify_dataset_manifest(tmp_path: Path) -> None:
    config = tmp_path / "config.yaml"
    config.write_text(
        """id: tinystories-smoke-v1
purpose: test
source: roneneldan/TinyStories
license: CDLA-Sharing-1.0
license_source: https://huggingface.co/datasets/roneneldan/TinyStories
source_revision: main
max_train_examples: 100
split_seed: 1337
tokenizer_training_uses_test_data: false
manifest: data/manifests/test.yaml
""",
        encoding="utf-8",
    )
    raw = tmp_path / "data/raw/tinystories-smoke-v1/records.jsonl"
    write_jsonl(({"id": f"r-{i}", "text": "story"} for i in range(20)), raw)
    os.chmod(raw, 0o444)
    manifest = {
        "raw": {
            "path": "data/raw/tinystories-smoke-v1/records.jsonl",
            "sha256": sha256_file(raw),
            "records": 20,
        }
    }
    manifest_path = tmp_path / "data/manifests/test.yaml"
    manifest_path.parent.mkdir(parents=True)
    manifest_path.write_text(yaml.safe_dump(manifest), encoding="utf-8")
    prepared = prepare_dataset(config, tmp_path)
    assert prepared["split_counts"] == {"train": 16, "validation": 2, "test": 2}
    assert verify_dataset(config, tmp_path)["ok"]


def test_verify_rejects_manifest_path_escape(tmp_path: Path) -> None:
    config = tmp_path / "config.yaml"
    config.write_text(
        """id: tinystories-smoke-v1
purpose: test
source: roneneldan/TinyStories
license: CDLA-Sharing-1.0
license_source: https://huggingface.co/datasets/roneneldan/TinyStories
source_revision: main
max_train_examples: 100
split_seed: 1337
tokenizer_training_uses_test_data: false
manifest: data/manifests/test.yaml
""",
        encoding="utf-8",
    )
    manifest_path = tmp_path / "data/manifests/test.yaml"
    manifest_path.parent.mkdir(parents=True)
    manifest_path.write_text(yaml.safe_dump({"raw": {"path": "/etc/passwd"}}), encoding="utf-8")
    with pytest.raises(DataGovernanceError, match="escapes"):
        verify_dataset(config, tmp_path)


def _write_idx3_gz(path: Path, images: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = struct.pack(">IIII", 2051, images.shape[0], images.shape[1], images.shape[2])
    with gzip.open(path, "wb") as stream:
        stream.write(header)
        stream.write(images.astype(np.uint8).tobytes())


def _write_idx1_gz(path: Path, labels: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = struct.pack(">II", 2049, len(labels))
    with gzip.open(path, "wb") as stream:
        stream.write(header)
        stream.write(labels.astype(np.uint8).tobytes())


def test_fashion_mnist_prepare_verify_and_tamper_rejection(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    train_imgs = rng.integers(0, 256, size=(20, 28, 28), dtype=np.uint8)
    train_lbls = np.arange(20, dtype=np.uint8) % 10
    test_imgs = rng.integers(0, 256, size=(10, 28, 28), dtype=np.uint8)
    test_lbls = np.arange(10, dtype=np.uint8) % 10

    raw_dir = tmp_path / "data/raw/fashion-mnist-v1"
    raw_meta = {}
    payloads = {
        "train_images": (train_imgs, _write_idx3_gz),
        "train_labels": (train_lbls, _write_idx1_gz),
        "test_images": (test_imgs, _write_idx3_gz),
        "test_labels": (test_lbls, _write_idx1_gz),
    }
    for key, fname in FASHION_MNIST_FILES:
        arr, writer = payloads[key]
        dest = raw_dir / fname
        writer(dest, arr)
        os.chmod(dest, 0o444)
        raw_meta[key] = {"path": str(dest.relative_to(tmp_path)), "sha256": sha256_file(dest)}

    cfg_path = tmp_path / "fashion-mnist-v1.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "id": "fashion-mnist-v1",
                "purpose": "test",
                "source": "zalandoresearch/fashion-mnist",
                "source_revision": FASHION_MNIST_REV,
                "license": "MIT",
                "license_source": "https://example.org",
                "split_seed": 1337,
                "validation_size": 8,
                "manifest": "data/manifests/fashion-mnist-v1.yaml",
            }
        ),
        encoding="utf-8",
    )
    manifest_path = tmp_path / "data/manifests/fashion-mnist-v1.yaml"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(yaml.safe_dump({"raw": raw_meta, "processed": {}}), encoding="utf-8")

    manifest = prepare_dataset(cfg_path, tmp_path)
    assert manifest["split_counts"] == {
        "train": 12,
        "validation": 8,
        "validation_cal": 4,
        "validation_eval": 4,
        "test": 10,
    }
    verified = verify_dataset(cfg_path, tmp_path)
    assert verified["ok"]

    loaded_cal = load_fashion_mnist_split(manifest_path, tmp_path, "validation_cal")
    loaded_eval = load_fashion_mnist_split(manifest_path, tmp_path, "validation_eval")
    assert loaded_cal["images"].shape == (4, 28, 28)
    assert set(loaded_cal["ids"]).isdisjoint(set(loaded_eval["ids"]))

    # Tamper processed split and ensure checksum check fails closed
    cal_npz = tmp_path / manifest["processed"]["validation_cal"]["path"]
    cal_npz.write_bytes(b"tampered")
    with pytest.raises(DataGovernanceError, match="checksum"):
        load_fashion_mnist_split(manifest_path, tmp_path, "validation_cal")


def _make_wav_bytes(freq: float, sr: int = 8000, samples: int = 400) -> bytes:
    t = np.arange(samples, dtype=np.float32) / sr
    pcm = (np.sin(2.0 * np.pi * freq * t) * 16000.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def test_fsdd_speaker_disjoint_prepare_verify_and_overlap_guard(tmp_path: Path) -> None:
    raw_tar = tmp_path / "data/raw/fsdd-v1/fsdd.tar.gz"
    raw_tar.parent.mkdir(parents=True, exist_ok=True)
    speakers = {"george": 8, "nicolas": 4, "yweweler": 4}
    with tarfile.open(raw_tar, "w:gz") as archive:
        for spk, count in speakers.items():
            for idx in range(count):
                digit = idx % 4
                wav = _make_wav_bytes(220.0 + digit * 110.0)
                info = tarfile.TarInfo(f"fsdd-root/recordings/{digit}_{spk}_{idx}.wav")
                info.size = len(wav)
                archive.addfile(info, io.BytesIO(wav))
    os.chmod(raw_tar, 0o444)

    cfg_path = tmp_path / "fsdd-v1.yaml"
    cfg = {
        "id": "fsdd-v1",
        "purpose": "test",
        "source": "Jakobovski/free-spoken-digit-dataset",
        "source_revision": FSDD_REV,
        "license": "CC-BY-SA-4.0",
        "license_source": "https://example.org",
        "split_seed": 1337,
        "sample_rate": 8000,
        "speakers": {"train": ["george"], "validation": ["nicolas"], "test": ["yweweler"]},
        "manifest": "data/manifests/fsdd-v1.yaml",
    }
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    manifest_path = tmp_path / "data/manifests/fsdd-v1.yaml"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        yaml.safe_dump(
            {
                "sample_rate": 8000,
                "raw": {"path": "data/raw/fsdd-v1/fsdd.tar.gz", "sha256": sha256_file(raw_tar)},
                "processed": {},
            }
        ),
        encoding="utf-8",
    )

    manifest = prepare_dataset(cfg_path, tmp_path)
    assert manifest["source_overlap_with_train"] is False
    verified = verify_dataset(cfg_path, tmp_path)
    assert verified["source_overlap_with_train"] is False
    assert verified["split_counts"] == {
        "train": 8,
        "validation": 4,
        "validation_cal": 2,
        "validation_eval": 2,
        "test": 4,
    }
    loaded_test = load_fsdd_split(manifest_path, tmp_path, "test")
    assert loaded_test["speakers"] == ["yweweler"] * 4
    assert len(loaded_test["waveforms"]) == 4

    # Overlapping speaker in config must be rejected
    bad_cfg = dict(cfg)
    bad_cfg["speakers"] = {"train": ["george"], "validation": ["george"], "test": ["yweweler"]}
    bad_cfg_path = tmp_path / "bad-fsdd.yaml"
    bad_cfg_path.write_text(yaml.safe_dump(bad_cfg), encoding="utf-8")
    with pytest.raises(DataGovernanceError, match="speaker overlap"):
        verify_dataset(bad_cfg_path, tmp_path)


def test_cli_data_inspect_config_without_torch(capsys: pytest.CaptureFixture[str]) -> None:
    import json

    from hai.cli.main import main as cli_main

    code = cli_main(
        ["data", "inspect-config", "--config", "configs/datasets/fashion-mnist-v1.yaml"]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["id"] == "fashion-mnist-v1"
