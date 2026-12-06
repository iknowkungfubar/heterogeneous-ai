from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
import re
import shutil
import struct
import tarfile
import tempfile
import urllib.request
import wave
import zipfile
from collections import defaultdict
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
import yaml

FASHION_MNIST_SOURCE = "zalandoresearch/fashion-mnist"
FASHION_MNIST_REV = "b2617bb6d3ffa2e429640350f613e3291e10b141"
FASHION_MNIST_FILES: tuple[tuple[str, str], ...] = (
    ("train_images", "train-images-idx3-ubyte.gz"),
    ("train_labels", "train-labels-idx1-ubyte.gz"),
    ("test_images", "t10k-images-idx3-ubyte.gz"),
    ("test_labels", "t10k-labels-idx1-ubyte.gz"),
)
FASHION_MNIST_CLASSES: tuple[str, ...] = (
    "t-shirt/top",
    "trouser",
    "pullover",
    "dress",
    "coat",
    "sandal",
    "shirt",
    "sneaker",
    "bag",
    "ankle boot",
)

FSDD_SOURCE = "Jakobovski/free-spoken-digit-dataset"
FSDD_REV = "d6938f9bf1545aa66d8489fc9f1385a7abd64282"
_ALLOWED_SOURCES = frozenset({"roneneldan/TinyStories", FASHION_MNIST_SOURCE, FSDD_SOURCE})


class DataGovernanceError(ValueError):
    """Raised when a dataset violates the repository data contract."""


def load_config(path: Path) -> dict:
    data = yaml.safe_load(path.read_text())
    if not isinstance(data, dict):
        raise DataGovernanceError("dataset config must be a YAML mapping")
    return data


def inspect_config(path: Path) -> dict:
    config = load_config(path)
    required = ("id", "purpose", "manifest")
    missing = [key for key in required if not config.get(key)]
    if missing:
        raise DataGovernanceError(f"dataset config missing required fields: {', '.join(missing)}")
    if config.get("license"):
        config["license_status"] = "declared"
    elif config.get("license_must_be_recorded_at_execution"):
        config["license_status"] = "required-before-fetch"
    elif config.get("license_must_be_recorded_before_download"):
        config["license_status"] = "required-before-fetch"
    else:
        config["license_status"] = "not-declared"
    return config


def _validated_config(path: Path) -> dict:
    config = inspect_config(path)
    source = config.get("source")
    if source not in _ALLOWED_SOURCES:
        raise DataGovernanceError(
            "only approved sources (TinyStories, fashion-mnist, fsdd) are enabled"
        )
    if not config.get("source_revision"):
        raise DataGovernanceError("dataset config must pin source_revision")
    if not config.get("license") or not config.get("license_source"):
        raise DataGovernanceError("dataset config must record license and license_source")
    if source == "roneneldan/TinyStories":
        max_examples = config.get("max_train_examples")
        if not isinstance(max_examples, int) or not 0 < max_examples <= 100_000:
            raise DataGovernanceError(
                "max_train_examples must be an integer from 1 through 100000"
            )
    elif source == FASHION_MNIST_SOURCE:
        if config.get("source_revision") != FASHION_MNIST_REV:
            raise DataGovernanceError(
                f"fashion-mnist must pin source_revision={FASHION_MNIST_REV}"
            )
        val_size = config.get("validation_size", 6000)
        if not isinstance(val_size, int) or val_size < 2:
            raise DataGovernanceError("validation_size must be an integer >= 2")
    elif source == FSDD_SOURCE:
        if config.get("source_revision") != FSDD_REV:
            raise DataGovernanceError(f"fsdd must pin source_revision={FSDD_REV}")
        speakers = config.get("speakers")
        if not isinstance(speakers, dict) or set(speakers) != {"train", "validation", "test"}:
            raise DataGovernanceError("fsdd config must define train/validation/test speakers")
        seen: set[str] = set()
        for split_name in ("train", "validation", "test"):
            group = speakers.get(split_name)
            if not isinstance(group, list) or not group:
                raise DataGovernanceError(f"fsdd {split_name} speakers must be non-empty")
            for spk in group:
                if spk in seen:
                    raise DataGovernanceError(f"fsdd speaker overlap across splits: {spk}")
                seen.add(spk)
    return config


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_member_name(name: str) -> PurePosixPath:
    if "\x00" in name:
        raise DataGovernanceError("archive member contains NUL")
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts:
        raise DataGovernanceError(f"unsafe archive member path: {name}")
    return path


def validate_archive(path: Path) -> list[str]:
    names: list[str] = []
    if tarfile.is_tarfile(path):
        with tarfile.open(path) as archive:
            for member in archive.getmembers():
                _safe_member_name(member.name)
                if member.issym() or member.islnk():
                    raise DataGovernanceError(f"archive links are not allowed: {member.name}")
                names.append(member.name)
        return names
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            for member in archive.infolist():
                _safe_member_name(member.filename)
                if ((member.external_attr >> 16) & 0o170000) == 0o120000:
                    raise DataGovernanceError(f"archive links are not allowed: {member.filename}")
                names.append(member.filename)
        return names
    raise DataGovernanceError(f"unsupported archive format: {path}")


def deterministic_split(
    records: Iterable[dict],
    seed: int,
    train_fraction: float = 0.8,
    validation_fraction: float = 0.1,
) -> dict[str, list[dict]]:
    ordered = []
    for index, record in enumerate(records):
        if not isinstance(record, dict) or "id" not in record:
            raise DataGovernanceError(f"record {index} must be a mapping with an id")
        key = f"{seed}:{record['id']}".encode()
        ordered.append((hashlib.sha256(key).hexdigest(), record))
    ordered.sort(key=lambda item: item[0])
    total = len(ordered)
    train_count = int(total * train_fraction)
    validation_count = int(total * validation_fraction)
    return {
        "train": [record for _, record in ordered[:train_count]],
        "validation": [
            record for _, record in ordered[train_count : train_count + validation_count]
        ],
        "test": [record for _, record in ordered[train_count + validation_count :]],
    }


def write_jsonl(records: Iterable[dict], path: Path) -> str:
    if path.exists():
        raise DataGovernanceError(f"refusing to overwrite existing dataset file: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for record in records:
            stream.write(json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n")
    return sha256_file(path)


def _read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        raise DataGovernanceError(f"dataset file does not exist: {path}")
    records: list[dict] = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise DataGovernanceError(f"invalid JSONL at {path}:{line_number}") from exc
            if not isinstance(record, dict) or not isinstance(record.get("id"), str):
                raise DataGovernanceError(f"record at {path}:{line_number} lacks a string id")
            records.append(record)
    return records


def _manifest_path(config: dict, root: Path) -> Path:
    manifest = Path(config["manifest"])
    if manifest.is_absolute() or ".." in manifest.parts:
        raise DataGovernanceError("manifest path must be relative to the repository")
    return root / manifest


def _repo_path(root: Path, value: object, field: str) -> Path:
    if not isinstance(value, str):
        raise DataGovernanceError(f"manifest {field} path must be a string")
    path = Path(value)
    if path.is_absolute() or ".." in path.parts:
        raise DataGovernanceError(f"manifest {field} path escapes the repository")
    return root / path


def _read_idx_images(gz_path: Path) -> np.ndarray:
    with gzip.open(gz_path, "rb") as stream:
        header = stream.read(16)
        if len(header) != 16:
            raise DataGovernanceError(f"truncated IDX3 header in {gz_path}")
        magic, count, rows, cols = struct.unpack(">IIII", header)
        if magic != 2051 or rows <= 0 or cols <= 0:
            raise DataGovernanceError(f"invalid IDX3 header in {gz_path}: magic={magic}")
        data = stream.read()
    expected = count * rows * cols
    if len(data) != expected:
        raise DataGovernanceError(f"IDX3 payload size mismatch in {gz_path}")
    return np.frombuffer(data, dtype=np.uint8).reshape(count, rows, cols).copy()


def _read_idx_labels(gz_path: Path) -> np.ndarray:
    with gzip.open(gz_path, "rb") as stream:
        header = stream.read(8)
        if len(header) != 8:
            raise DataGovernanceError(f"truncated IDX1 header in {gz_path}")
        magic, count = struct.unpack(">II", header)
        if magic != 2049:
            raise DataGovernanceError(f"invalid IDX1 header in {gz_path}: magic={magic}")
        data = stream.read()
    if len(data) != count:
        raise DataGovernanceError(f"IDX1 payload size mismatch in {gz_path}")
    return np.frombuffer(data, dtype=np.uint8).astype(np.int64)


def _stratified_split_indices(
    labels: np.ndarray, first_count: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    total = int(len(labels))
    if not 0 < first_count < total:
        raise DataGovernanceError(f"invalid stratified split size {first_count} for {total}")
    rng = np.random.default_rng(seed)
    by_class: dict[int, list[int]] = defaultdict(list)
    for idx, lbl in enumerate(labels.tolist()):
        by_class[int(lbl)].append(idx)
    classes = sorted(by_class)
    for cls in classes:
        arr = np.asarray(by_class[cls], dtype=np.int64)
        rng.shuffle(arr)
        by_class[cls] = arr.tolist()

    # Exact proportional allocation with remainder distributed cleanly
    quotas: dict[int, int] = {}
    remainders: list[tuple[float, int]] = []
    allocated = 0
    for cls in classes:
        exact = (len(by_class[cls]) * first_count) / float(total)
        take = min(len(by_class[cls]), int(exact))
        quotas[cls] = take
        allocated += take
        remainders.append((exact - take, cls))
    remainders.sort(key=lambda item: (-item[0], item[1]))
    for _, cls in remainders:
        if allocated >= first_count:
            break
        if quotas[cls] < len(by_class[cls]):
            quotas[cls] += 1
            allocated += 1

    first: list[int] = []
    second: list[int] = []
    for cls in classes:
        take = quotas[cls]
        first.extend(by_class[cls][:take])
        second.extend(by_class[cls][take:])
    first_arr = np.asarray(first, dtype=np.int64)
    second_arr = np.asarray(second, dtype=np.int64)
    rng.shuffle(first_arr)
    rng.shuffle(second_arr)
    return first_arr, second_arr


def _save_npz(path: Path, **arrays: np.ndarray) -> str:
    if path.exists():
        raise DataGovernanceError(f"refusing to overwrite existing dataset file: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        np.savez(stream, **arrays)
    return sha256_file(path)


def _fetch_fashion_mnist(config: dict, root: Path) -> dict:
    raw_dir = root / "data" / "raw" / config["id"]
    raw_dir.mkdir(parents=True, exist_ok=True)
    rev = config["source_revision"]
    base_url = f"https://raw.githubusercontent.com/{FASHION_MNIST_SOURCE}/{rev}/data/fashion"
    raw_meta: dict[str, dict[str, Any]] = {}
    for key, fname in FASHION_MNIST_FILES:
        dest = raw_dir / fname
        if dest.exists():
            raise DataGovernanceError(f"refusing to overwrite existing raw file: {dest}")
        url = f"{base_url}/{fname}"
        with tempfile.NamedTemporaryFile(prefix=f"{key}-", suffix=".gz") as tmp:
            try:
                with urllib.request.urlopen(url, timeout=120) as response:
                    shutil.copyfileobj(response, tmp)
                tmp.flush()
            except Exception as exc:
                raise DataGovernanceError(
                    f"fashion-mnist download failed ({fname}): {exc}"
                ) from exc
            shutil.copyfile(tmp.name, dest)
        os.chmod(dest, 0o444)
        raw_meta[key] = {
            "path": str(dest.relative_to(root)),
            "sha256": sha256_file(dest),
            "bytes": dest.stat().st_size,
            "source_url": url,
        }

    train_images = _read_idx_images(root / raw_meta["train_images"]["path"])
    train_labels = _read_idx_labels(root / raw_meta["train_labels"]["path"])
    test_images = _read_idx_images(root / raw_meta["test_images"]["path"])
    test_labels = _read_idx_labels(root / raw_meta["test_labels"]["path"])
    if len(train_images) != len(train_labels) or len(test_images) != len(test_labels):
        raise DataGovernanceError("fashion-mnist image/label count mismatch")

    manifest = {
        "dataset_id": config["id"],
        "purpose": config["purpose"],
        "source": config["source"],
        "source_revision": rev,
        "license": config["license"],
        "license_source": config["license_source"],
        "retrieved_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "split_seed": config["split_seed"],
        "class_names": list(FASHION_MNIST_CLASSES),
        "raw": raw_meta,
        "processed": {},
    }
    manifest_path = _manifest_path(config, root)
    if manifest_path.exists():
        raise DataGovernanceError(f"refusing to overwrite existing manifest: {manifest_path}")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    return manifest


def _fetch_fsdd(config: dict, root: Path) -> dict:
    raw_dir = root / "data" / "raw" / config["id"]
    raw_dir.mkdir(parents=True, exist_ok=True)
    rev = config["source_revision"]
    dest = raw_dir / f"fsdd-{rev[:12]}.tar.gz"
    if dest.exists():
        raise DataGovernanceError(f"refusing to overwrite existing raw file: {dest}")
    url = f"https://codeload.github.com/{FSDD_SOURCE}/tar.gz/{rev}"
    with tempfile.NamedTemporaryFile(prefix="fsdd-", suffix=".tar.gz") as tmp:
        try:
            with urllib.request.urlopen(url, timeout=120) as response:
                shutil.copyfileobj(response, tmp)
            tmp.flush()
        except Exception as exc:
            raise DataGovernanceError(f"fsdd download failed: {exc}") from exc
        validate_archive(Path(tmp.name))
        shutil.copyfile(tmp.name, dest)
    os.chmod(dest, 0o444)
    manifest = {
        "dataset_id": config["id"],
        "purpose": config["purpose"],
        "source": config["source"],
        "source_revision": rev,
        "source_artifact": url,
        "license": config["license"],
        "license_source": config["license_source"],
        "retrieved_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "split_seed": config["split_seed"],
        "sample_rate": int(config.get("sample_rate", 8000)),
        "speakers": config["speakers"],
        "raw": {
            "path": str(dest.relative_to(root)),
            "sha256": sha256_file(dest),
            "bytes": dest.stat().st_size,
        },
        "processed": {},
    }
    manifest_path = _manifest_path(config, root)
    if manifest_path.exists():
        raise DataGovernanceError(f"refusing to overwrite existing manifest: {manifest_path}")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    return manifest


def _prepare_fashion_mnist(config: dict, root: Path) -> dict:
    manifest_path = _manifest_path(config, root)
    if not manifest_path.is_file():
        raise DataGovernanceError(f"manifest does not exist: {manifest_path}; fetch first")
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    raw = manifest.get("raw", {})
    for key, _ in FASHION_MNIST_FILES:
        entry = raw.get(key, {})
        raw_path = _repo_path(root, entry.get("path"), key)
        if not raw_path.is_file() or sha256_file(raw_path) != entry.get("sha256"):
            raise DataGovernanceError(f"raw checksum verification failed: {key}")

    train_images = _read_idx_images(_repo_path(root, raw["train_images"]["path"], "train_images"))
    train_labels = _read_idx_labels(_repo_path(root, raw["train_labels"]["path"], "train_labels"))
    test_images = _read_idx_images(_repo_path(root, raw["test_images"]["path"], "test_images"))
    test_labels = _read_idx_labels(_repo_path(root, raw["test_labels"]["path"], "test_labels"))

    val_size = int(config.get("validation_size", 6000))
    seed = int(config["split_seed"])
    val_idx, train_idx = _stratified_split_indices(train_labels, val_size, seed)
    val_cal_rel, val_eval_rel = _stratified_split_indices(
        train_labels[val_idx], len(val_idx) // 2, seed + 1
    )
    val_cal_idx = val_idx[val_cal_rel]
    val_eval_idx = val_idx[val_eval_rel]

    all_train_ids = np.array([f"fmnist-train-{i:05d}" for i in range(len(train_images))])
    all_test_ids = np.array([f"fmnist-test-{i:05d}" for i in range(len(test_images))])

    splits_data = {
        "train": (train_images[train_idx], train_labels[train_idx], all_train_ids[train_idx]),
        "validation": (train_images[val_idx], train_labels[val_idx], all_train_ids[val_idx]),
        "validation_cal": (
            train_images[val_cal_idx],
            train_labels[val_cal_idx],
            all_train_ids[val_cal_idx],
        ),
        "validation_eval": (
            train_images[val_eval_idx],
            train_labels[val_eval_idx],
            all_train_ids[val_eval_idx],
        ),
        "test": (test_images, test_labels, all_test_ids),
    }

    processed_dir = root / "data" / "processed" / config["id"]
    processed: dict[str, dict[str, Any]] = {}
    for split_name, (imgs, lbls, ids) in splits_data.items():
        split_path = processed_dir / f"{split_name}.npz"
        digest = _save_npz(split_path, images=imgs, labels=lbls, ids=ids)
        processed[split_name] = {
            "path": str(split_path.relative_to(root)),
            "sha256": digest,
            "records": int(len(lbls)),
        }
    manifest["class_names"] = list(FASHION_MNIST_CLASSES)
    manifest["processed"] = processed
    manifest["split_counts"] = {name: info["records"] for name, info in processed.items()}
    manifest_path.write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    return manifest


_FSDD_WAV_RE = re.compile(r"(?:^|/)recordings/(\d)_([A-Za-z0-9_-]+)_(\d+)\.wav$")


def _pack_fsdd_split(items: list[tuple[str, int, str, np.ndarray]], path: Path) -> str:
    if not items:
        raise DataGovernanceError(f"empty FSDD split cannot be written: {path}")
    offsets = np.zeros(len(items), dtype=np.int64)
    lengths = np.zeros(len(items), dtype=np.int64)
    labels = np.zeros(len(items), dtype=np.int64)
    speakers: list[str] = []
    ids: list[str] = []
    chunks: list[np.ndarray] = []
    cursor = 0
    for idx, (rec_id, label, speaker, wav) in enumerate(items):
        offsets[idx] = cursor
        lengths[idx] = len(wav)
        labels[idx] = label
        speakers.append(speaker)
        ids.append(rec_id)
        chunks.append(wav)
        cursor += len(wav)
    concat = np.concatenate(chunks).astype(np.float32)
    return _save_npz(
        path,
        waveforms_concat=concat,
        offsets=offsets,
        lengths=lengths,
        labels=labels,
        speakers=np.array(speakers),
        ids=np.array(ids),
    )


def _prepare_fsdd(config: dict, root: Path) -> dict:
    manifest_path = _manifest_path(config, root)
    if not manifest_path.is_file():
        raise DataGovernanceError(f"manifest does not exist: {manifest_path}; fetch first")
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    raw = manifest.get("raw", {})
    raw_path = _repo_path(root, raw.get("path"), "raw")
    if not raw_path.is_file() or sha256_file(raw_path) != raw.get("sha256"):
        raise DataGovernanceError("fsdd raw checksum verification failed")
    validate_archive(raw_path)

    expected_sr = int(config.get("sample_rate", 8000))
    speaker_to_split: dict[str, str] = {}
    for split_name, spk_list in config["speakers"].items():
        for spk in spk_list:
            speaker_to_split[str(spk)] = split_name

    by_split: dict[str, list[tuple[str, int, str, np.ndarray]]] = {
        "train": [],
        "validation": [],
        "test": [],
    }
    with tarfile.open(raw_path) as archive:
        members = sorted(archive.getmembers(), key=lambda m: m.name)
        for member in members:
            if not member.isfile():
                continue
            match = _FSDD_WAV_RE.search(member.name)
            if not match:
                continue
            digit = int(match.group(1))
            speaker = match.group(2)
            utt_idx = int(match.group(3))
            split_name = speaker_to_split.get(speaker)
            if split_name is None:
                continue
            extracted = archive.extractfile(member)
            if extracted is None:
                continue
            raw_wav = extracted.read()
            with wave.open(io.BytesIO(raw_wav), "rb") as wf:
                if (
                    wf.getnchannels() != 1
                    or wf.getsampwidth() != 2
                    or wf.getframerate() != expected_sr
                ):
                    raise DataGovernanceError(
                        f"unexpected WAV format in {member.name}: "
                        f"ch={wf.getnchannels()} sw={wf.getsampwidth()} sr={wf.getframerate()}"
                    )
                pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").astype(np.float32)
                waveform = pcm / 32768.0
            rec_id = f"fsdd-{digit}_{speaker}_{utt_idx:03d}"
            by_split[split_name].append((rec_id, digit, speaker, waveform))

    for split_name in ("train", "validation", "test"):
        if not by_split[split_name]:
            raise DataGovernanceError(f"no FSDD recordings matched split={split_name}")

    seed = int(config["split_seed"])
    val_items = by_split["validation"]
    val_labels = np.array([item[1] for item in val_items], dtype=np.int64)
    val_cal_idx, val_eval_idx = _stratified_split_indices(val_labels, len(val_items) // 2, seed)
    val_cal_items = [val_items[int(i)] for i in val_cal_idx]
    val_eval_items = [val_items[int(i)] for i in val_eval_idx]

    processed_dir = root / "data" / "processed" / config["id"]
    processed: dict[str, dict[str, Any]] = {}
    for split_name, items in (
        ("train", by_split["train"]),
        ("validation", val_items),
        ("validation_cal", val_cal_items),
        ("validation_eval", val_eval_items),
        ("test", by_split["test"]),
    ):
        split_path = processed_dir / f"{split_name}.npz"
        digest = _pack_fsdd_split(items, split_path)
        processed[split_name] = {
            "path": str(split_path.relative_to(root)),
            "sha256": digest,
            "records": len(items),
            "speakers": sorted({item[2] for item in items}),
        }

    manifest["source_overlap_with_train"] = False
    manifest["processed"] = processed
    manifest["split_counts"] = {name: info["records"] for name, info in processed.items()}
    manifest_path.write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    return manifest


def _verify_fashion_mnist(config: dict, root: Path) -> dict:
    manifest_path = _manifest_path(config, root)
    if not manifest_path.is_file():
        raise DataGovernanceError(f"manifest does not exist: {manifest_path}")
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    raw = manifest.get("raw", {})
    for key, _ in FASHION_MNIST_FILES:
        entry = raw.get(key, {})
        raw_path = _repo_path(root, entry.get("path"), key)
        if not raw_path.is_file() or sha256_file(raw_path) != entry.get("sha256"):
            raise DataGovernanceError(f"raw checksum verification failed: {key}")
        if raw_path.stat().st_mode & 0o222:
            raise DataGovernanceError(f"raw dataset must be read-only: {key}")

    processed = manifest.get("processed", {})
    expected_splits = {"train", "validation", "validation_cal", "validation_eval", "test"}
    if set(processed) != expected_splits:
        raise DataGovernanceError("fashion-mnist manifest missing processed splits")
    split_ids: dict[str, set[str]] = {}
    counts: dict[str, int] = {}
    for split_name, details in processed.items():
        split_path = _repo_path(root, details.get("path"), split_name)
        if not split_path.is_file() or sha256_file(split_path) != details["sha256"]:
            raise DataGovernanceError(f"processed checksum verification failed: {split_name}")
        with np.load(split_path, allow_pickle=False) as data:
            ids = {str(v) for v in data["ids"].tolist()}
            if len(ids) != int(len(data["labels"])):
                raise DataGovernanceError(f"duplicate IDs inside split: {split_name}")
        split_ids[split_name] = ids
        counts[split_name] = len(ids)

    if split_ids["train"] & split_ids["validation"]:
        raise DataGovernanceError("split overlap detected between train and validation")
    if split_ids["train"] & split_ids["test"] or split_ids["validation"] & split_ids["test"]:
        raise DataGovernanceError("split overlap detected with test")
    if split_ids["validation_cal"] & split_ids["validation_eval"]:
        raise DataGovernanceError("validation_cal and validation_eval overlap")
    if (split_ids["validation_cal"] | split_ids["validation_eval"]) != split_ids["validation"]:
        raise DataGovernanceError("validation_cal + validation_eval do not partition validation")
    return {
        "ok": True,
        "dataset_id": config["id"],
        "split_counts": counts,
        "manifest": str(manifest_path.relative_to(root)),
    }


def _verify_fsdd(config: dict, root: Path) -> dict:
    manifest_path = _manifest_path(config, root)
    if not manifest_path.is_file():
        raise DataGovernanceError(f"manifest does not exist: {manifest_path}")
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    raw = manifest.get("raw", {})
    raw_path = _repo_path(root, raw.get("path"), "raw")
    if not raw_path.is_file() or sha256_file(raw_path) != raw.get("sha256"):
        raise DataGovernanceError("raw dataset checksum verification failed")
    if raw_path.stat().st_mode & 0o222:
        raise DataGovernanceError("raw dataset must be read-only")
    validate_archive(raw_path)

    processed = manifest.get("processed", {})
    expected_splits = {"train", "validation", "validation_cal", "validation_eval", "test"}
    if set(processed) != expected_splits:
        raise DataGovernanceError("fsdd manifest missing processed splits")

    split_ids: dict[str, set[str]] = {}
    split_speakers: dict[str, set[str]] = {}
    counts: dict[str, int] = {}
    for split_name, details in processed.items():
        split_path = _repo_path(root, details.get("path"), split_name)
        if not split_path.is_file() or sha256_file(split_path) != details["sha256"]:
            raise DataGovernanceError(f"processed checksum verification failed: {split_name}")
        with np.load(split_path, allow_pickle=False) as data:
            ids = {str(v) for v in data["ids"].tolist()}
            speakers = {str(v) for v in data["speakers"].tolist()}
            if len(ids) != int(len(data["labels"])):
                raise DataGovernanceError(f"duplicate IDs inside split: {split_name}")
        split_ids[split_name] = ids
        split_speakers[split_name] = speakers
        counts[split_name] = len(ids)

    if split_ids["train"] & split_ids["validation"] or split_ids["train"] & split_ids["test"]:
        raise DataGovernanceError("split ID overlap detected with train")
    if split_ids["validation"] & split_ids["test"]:
        raise DataGovernanceError("split ID overlap detected between validation and test")
    if split_ids["validation_cal"] & split_ids["validation_eval"]:
        raise DataGovernanceError("validation_cal and validation_eval overlap")
    if (split_ids["validation_cal"] | split_ids["validation_eval"]) != split_ids["validation"]:
        raise DataGovernanceError("validation_cal + validation_eval do not partition validation")
    if (
        split_speakers["train"] & split_speakers["validation"]
        or split_speakers["train"] & split_speakers["test"]
        or split_speakers["validation"] & split_speakers["test"]
    ):
        raise DataGovernanceError("speaker overlap detected across FSDD splits")

    return {
        "ok": True,
        "dataset_id": config["id"],
        "split_counts": counts,
        "speakers": {k: sorted(v) for k, v in split_speakers.items()},
        "source_overlap_with_train": False,
        "manifest": str(manifest_path.relative_to(root)),
    }


def load_fashion_mnist_split(manifest_path: Path, root: Path, split: str) -> dict[str, Any]:
    """Load a SHA-256-verified Fashion-MNIST processed split (.npz, allow_pickle=False)."""
    if not manifest_path.is_file():
        raise DataGovernanceError(f"fashion-mnist manifest missing: {manifest_path}")
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    processed = manifest.get("processed", {})
    if split not in processed:
        raise DataGovernanceError(f"split {split!r} missing from fashion-mnist manifest")
    details = processed[split]
    split_path = _repo_path(root, details.get("path"), split)
    if not split_path.is_file() or sha256_file(split_path) != details["sha256"]:
        raise DataGovernanceError(f"fashion-mnist split checksum failed: {split}")
    with np.load(split_path, allow_pickle=False) as data:
        images = np.asarray(data["images"], dtype=np.uint8)
        labels = np.asarray(data["labels"], dtype=np.int64)
        ids = [str(v) for v in data["ids"].tolist()]
    return {
        "images": images,
        "labels": labels,
        "ids": ids,
        "class_names": list(manifest.get("class_names", FASHION_MNIST_CLASSES)),
        "manifest_sha256": sha256_file(manifest_path),
        "split_sha256": details["sha256"],
    }


def load_fsdd_split(manifest_path: Path, root: Path, split: str) -> dict[str, Any]:
    """Load a SHA-256-verified FSDD speaker-disjoint processed split (.npz, allow_pickle=False)."""
    if not manifest_path.is_file():
        raise DataGovernanceError(f"fsdd manifest missing: {manifest_path}")
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    processed = manifest.get("processed", {})
    if split not in processed:
        raise DataGovernanceError(f"split {split!r} missing from fsdd manifest")
    details = processed[split]
    split_path = _repo_path(root, details.get("path"), split)
    if not split_path.is_file() or sha256_file(split_path) != details["sha256"]:
        raise DataGovernanceError(f"fsdd split checksum failed: {split}")
    with np.load(split_path, allow_pickle=False) as data:
        concat = np.asarray(data["waveforms_concat"], dtype=np.float32)
        offsets = np.asarray(data["offsets"], dtype=np.int64)
        lengths = np.asarray(data["lengths"], dtype=np.int64)
        labels = np.asarray(data["labels"], dtype=np.int64)
        speakers = [str(v) for v in data["speakers"].tolist()]
        ids = [str(v) for v in data["ids"].tolist()]
    waveforms = [
        concat[int(off) : int(off) + int(ln)].copy()
        for off, ln in zip(offsets.tolist(), lengths.tolist(), strict=True)
    ]
    return {
        "waveforms": waveforms,
        "labels": labels,
        "speakers": speakers,
        "ids": ids,
        "sample_rate": int(manifest.get("sample_rate", 8000)),
        "manifest_sha256": sha256_file(manifest_path),
        "split_sha256": details["sha256"],
    }


def fetch_dataset(config_path: Path, root: Path) -> dict:
    config = _validated_config(config_path)
    if config.get("source") == FASHION_MNIST_SOURCE:
        return _fetch_fashion_mnist(config, root)
    if config.get("source") == FSDD_SOURCE:
        return _fetch_fsdd(config, root)
    raw_path = root / "data" / "raw" / config["id"] / "records.jsonl"
    if raw_path.exists():
        raise DataGovernanceError(f"refusing to overwrite existing raw file: {raw_path}")
    parquet_api = (
        "https://huggingface.co/api/datasets/"
        f"{config['source']}/parquet/default/train"
    )
    try:
        with urllib.request.urlopen(parquet_api, timeout=30) as response:
            parquet_urls = json.load(response)
    except Exception as exc:  # network/library errors need a governance-level message
        raise DataGovernanceError(f"approved dataset metadata fetch failed: {exc}") from exc
    if not isinstance(parquet_urls, list) or not parquet_urls:
        raise DataGovernanceError("approved dataset returned no Parquet shards")
    parquet_url = parquet_urls[0]
    if not isinstance(parquet_url, str) or not parquet_url.startswith(
        "https://huggingface.co/api/datasets/roneneldan/TinyStories/parquet/"
    ):
        raise DataGovernanceError("dataset API returned an unexpected shard URL")

    def normalized_records(parquet_path: Path) -> Iterable[dict]:
        try:
            import pyarrow.parquet as parquet
            table = parquet.read_table(parquet_path, columns=["text"])
        except Exception as exc:
            raise DataGovernanceError(f"approved Parquet shard could not be read: {exc}") from exc
        accepted = 0
        for example in table.to_pylist():
            text = example.get("text") if isinstance(example, dict) else None
            if not isinstance(text, str) or not text.strip():
                continue
            if accepted >= config["max_train_examples"]:
                break
            yield {"id": f"{config['id']}-train-{accepted:06d}", "text": text}
            accepted += 1

    with tempfile.NamedTemporaryFile(prefix="tinystories-", suffix=".parquet") as download:
        try:
            with urllib.request.urlopen(parquet_url, timeout=120) as response:
                shutil.copyfileobj(response, download)
            download.flush()
        except Exception as exc:
            raise DataGovernanceError(f"approved dataset shard download failed: {exc}") from exc
        records = list(normalized_records(Path(download.name)))
    if not records:
        raise DataGovernanceError("approved dataset returned no usable text records")
    raw_hash = write_jsonl(records, raw_path)
    os.chmod(raw_path, 0o444)
    manifest = {
        "dataset_id": config["id"],
        "purpose": config["purpose"],
        "source": config["source"],
        "source_revision": config["source_revision"],
        "source_artifact": parquet_url,
        "license": config["license"],
        "license_source": config["license_source"],
        "retrieved_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "split_seed": config["split_seed"],
        "raw": {
            "path": str(raw_path.relative_to(root)),
            "sha256": raw_hash,
            "records": len(records),
        },
        "processed": {},
        "tokenizer_training_uses_test_data": bool(config["tokenizer_training_uses_test_data"]),
    }
    manifest_path = _manifest_path(config, root)
    if manifest_path.exists():
        raise DataGovernanceError(f"refusing to overwrite existing manifest: {manifest_path}")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    return manifest


def prepare_dataset(config_path: Path, root: Path) -> dict:
    config = _validated_config(config_path)
    if config.get("source") == FASHION_MNIST_SOURCE:
        return _prepare_fashion_mnist(config, root)
    if config.get("source") == FSDD_SOURCE:
        return _prepare_fsdd(config, root)
    raw_path = root / "data" / "raw" / config["id"] / "records.jsonl"
    records = _read_jsonl(raw_path)
    splits = deterministic_split(records, seed=config["split_seed"])
    processed_dir = root / "data" / "processed" / config["id"]
    processed: dict[str, dict] = {}
    for split_name, split_records in splits.items():
        split_path = processed_dir / f"{split_name}.jsonl"
        split_hash = write_jsonl(split_records, split_path)
        processed[split_name] = {
            "path": str(split_path.relative_to(root)),
            "sha256": split_hash,
            "records": len(split_records),
        }
    manifest_path = _manifest_path(config, root)
    if not manifest_path.is_file():
        raise DataGovernanceError(f"manifest does not exist: {manifest_path}; fetch first")
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("raw", {}).get("sha256") != sha256_file(
        raw_path
    ):
        raise DataGovernanceError("raw checksum does not match acquisition manifest")
    manifest["processed"] = processed
    manifest["split_counts"] = {name: len(values) for name, values in splits.items()}
    manifest_path.write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    return manifest


def verify_dataset(config_path: Path, root: Path) -> dict:
    config = _validated_config(config_path)
    if config.get("source") == FASHION_MNIST_SOURCE:
        return _verify_fashion_mnist(config, root)
    if config.get("source") == FSDD_SOURCE:
        return _verify_fsdd(config, root)
    manifest_path = _manifest_path(config, root)
    if not manifest_path.is_file():
        raise DataGovernanceError(f"manifest does not exist: {manifest_path}")
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise DataGovernanceError("dataset manifest must be a YAML mapping")
    raw = manifest.get("raw", {})
    raw_path = _repo_path(root, raw.get("path"), "raw")
    if not raw_path.is_file() or sha256_file(raw_path) != raw.get("sha256"):
        raise DataGovernanceError("raw dataset checksum verification failed")
    if raw_path.stat().st_mode & 0o222:
        raise DataGovernanceError("raw dataset must be read-only")
    processed = manifest.get("processed", {})
    if set(processed) != {"train", "validation", "test"}:
        raise DataGovernanceError("manifest must contain all processed splits")
    ids: set[str] = set()
    counts: dict[str, int] = {}
    for split_name, details in processed.items():
        split_path = _repo_path(root, details.get("path"), split_name)
        if sha256_file(split_path) != details["sha256"]:
            raise DataGovernanceError(f"processed checksum verification failed: {split_name}")
        split_records = _read_jsonl(split_path)
        split_ids = {record["id"] for record in split_records}
        if ids & split_ids:
            raise DataGovernanceError(f"split overlap detected: {split_name}")
        ids.update(split_ids)
        counts[split_name] = len(split_records)
    return {
        "ok": True,
        "raw_records": raw.get("records"),
        "split_counts": counts,
        "manifest": str(manifest_path.relative_to(root)),
    }


def copy_local_source(source: Path, destination: Path) -> str:
    if not source.is_file():
        raise DataGovernanceError(f"local source does not exist: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise DataGovernanceError(f"refusing to overwrite existing raw file: {destination}")
    shutil.copyfile(source, destination)
    os.chmod(destination, 0o444)
    return sha256_file(destination)
