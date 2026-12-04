from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from hai.common.checkpoints import (
    CheckpointSecurityError,
    resolve_expected_sha256,
    save_checkpoint,
    sidecar_sha256_path,
    verify_and_load_checkpoint,
    write_sha256_sidecar,
)
from hai.data.pipeline import sha256_file


def test_checkpoint_missing_file_rejected(tmp_path: Path) -> None:
    with pytest.raises(CheckpointSecurityError, match="does not exist"):
        verify_and_load_checkpoint(tmp_path / "missing.pt")


def test_checkpoint_sha256_mismatch_rejected_before_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "tampered.pt"
    path.write_bytes(b"not-a-valid-pickle-payload")
    wrong_hash = "0" * 64

    called = False

    def fail_if_called(*args, **kwargs):  # pragma: no cover - must never execute
        nonlocal called
        called = True
        raise AssertionError("torch.load must not be called when SHA-256 fails")

    import builtins

    real_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name == "torch":
            raise AssertionError("torch must not even be imported on SHA-256 mismatch")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    with pytest.raises(CheckpointSecurityError, match="SHA-256 mismatch"):
        verify_and_load_checkpoint(path, expected_sha256=wrong_hash)
    assert called is False


def test_checkpoint_sidecar_and_metadata_hash_resolution(tmp_path: Path) -> None:
    path = tmp_path / "checkpoint.pt"
    path.write_bytes(b"payload")
    digest = sha256_file(path)

    metadata = tmp_path / "metadata.json"
    metadata.write_text(json.dumps({"checkpoint_sha256": digest}), encoding="utf-8")
    assert resolve_expected_sha256(path) == digest

    sidecar_sha256_path(path).write_text(f"{digest}  checkpoint.pt\n", encoding="utf-8")
    assert resolve_expected_sha256(path) == digest


def test_safetensors_numpy_round_trip_with_sha256_verification(tmp_path: Path) -> None:
    from safetensors.numpy import save_file

    path = tmp_path / "weights.safetensors"
    save_file({"w": np.array([1.0, 2.0], dtype=np.float32)}, str(path))
    digest = sha256_file(path)
    sidecar_sha256_path(path).write_text(f"{digest}  weights.safetensors\n", encoding="utf-8")

    loaded = verify_and_load_checkpoint(path, map_location="numpy")
    assert np.allclose(loaded["w"], np.array([1.0, 2.0], dtype=np.float32))

    with pytest.raises(CheckpointSecurityError, match="SHA-256 mismatch"):
        verify_and_load_checkpoint(path, expected_sha256="a" * 64, map_location="numpy")


class _CustomUnsafeObject:
    pass


def test_torch_save_and_weights_only_load_round_trip(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch", exc_type=ImportError)
    import pickle

    path = tmp_path / "model.pt"
    payload = {"weight": torch.tensor([3.0, 4.0]), "step": 5}
    digest = save_checkpoint(payload, path)
    assert sidecar_sha256_path(path).is_file()

    loaded = verify_and_load_checkpoint(path, expected_sha256=digest)
    assert torch.equal(loaded["weight"], payload["weight"])
    assert loaded["step"] == 5

    # Arbitrary pickled Python objects must be rejected even with a valid SHA-256 sidecar.
    unsafe_path = tmp_path / "unsafe.pt"
    unsafe_path.write_bytes(pickle.dumps({"evil": _CustomUnsafeObject()}))
    write_sha256_sidecar(unsafe_path)
    with pytest.raises(CheckpointSecurityError, match="safe checkpoint load failed"):
        verify_and_load_checkpoint(unsafe_path)


def test_checkpoint_missing_checksum_and_allow_unsafe_legacy_rejected(tmp_path: Path) -> None:
    path = tmp_path / "no-sidecar.pt"
    path.write_bytes(b"payload")

    with pytest.raises(CheckpointSecurityError, match="missing expected SHA-256"):
        verify_and_load_checkpoint(path)

    with pytest.raises(CheckpointSecurityError, match="prohibited"):
        verify_and_load_checkpoint(path, allow_unsafe_legacy=True)
