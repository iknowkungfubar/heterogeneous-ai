from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

from hai.data.pipeline import sha256_file


class CheckpointSecurityError(ValueError):
    """Raised when checkpoint integrity verification or safe loading fails."""


def sidecar_sha256_path(path: Path) -> Path:
    return path.with_suffix(f"{path.suffix}.sha256")


def write_sha256_sidecar(path: Path) -> str:
    if not path.is_file():
        raise CheckpointSecurityError(f"checkpoint does not exist: {path}")
    digest = sha256_file(path)
    sidecar_sha256_path(path).write_text(f"{digest}  {path.name}\n", encoding="utf-8")
    return digest


def resolve_expected_sha256(path: Path, expected_sha256: str | None = None) -> str | None:
    if expected_sha256 is not None:
        normalized = expected_sha256.strip().lower()
        if len(normalized) != 64 or any(ch not in "0123456789abcdef" for ch in normalized):
            raise CheckpointSecurityError(f"invalid expected SHA-256 digest: {expected_sha256!r}")
        return normalized

    sidecar = sidecar_sha256_path(path)
    if sidecar.is_file():
        tokens = sidecar.read_text(encoding="utf-8").strip().split()
        if tokens:
            return tokens[0].lower()

    metadata_path = path.parent / "metadata.json"
    if metadata_path.is_file():
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            metadata = {}
        if isinstance(metadata, dict):
            for key in ("checkpoint_sha256", "model_sha256"):
                value = metadata.get(key)
                if isinstance(value, str) and value.strip():
                    return value.strip().lower()
    return None


def save_checkpoint(
    payload: dict[str, Any],
    path: Path,
    *,
    metadata: dict[str, Any] | None = None,
) -> str:
    """Persist a checkpoint safely and record its SHA-256 sidecar."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".safetensors":
        from safetensors.torch import save_file

        tensors = {
            str(key): value
            for key, value in payload.items()
            if hasattr(value, "shape") and hasattr(value, "dtype")
        }
        save_file(tensors, str(path))
        non_tensor_meta = dict(metadata or {})
        for key, value in payload.items():
            if key not in tensors:
                non_tensor_meta[str(key)] = value
        if non_tensor_meta:
            path.with_suffix(".safetensors.meta.json").write_text(
                json.dumps(non_tensor_meta, indent=2, sort_keys=True),
                encoding="utf-8",
            )
    else:
        import torch

        torch.save(payload, path)
    return write_sha256_sidecar(path)


def verify_and_load_checkpoint(
    path: Path,
    expected_sha256: str | None = None,
    *,
    map_location: Any = "cpu",
    allow_unsafe_legacy: bool = False,
    require_checksum: bool = True,
) -> dict[str, Any]:
    """Verify SHA-256 before loading via safetensors or torch.load(weights_only=True)."""
    if allow_unsafe_legacy:
        raise CheckpointSecurityError(
            "unsafe weights_only=False checkpoint loading is prohibited on the governed track"
        )
    if not path.is_file():
        raise CheckpointSecurityError(f"checkpoint does not exist: {path}")

    actual = sha256_file(path)
    expected = resolve_expected_sha256(path, expected_sha256)
    if expected is None and require_checksum:
        raise CheckpointSecurityError(
            f"missing expected SHA-256 sidecar or metadata for checkpoint: {path}"
        )
    if expected is not None and actual != expected:
        raise CheckpointSecurityError(
            f"checkpoint SHA-256 mismatch for {path}: expected {expected}, got {actual}"
        )

    if path.suffix == ".safetensors":
        if map_location == "numpy":
            from safetensors.numpy import load_file as load_numpy_file

            loaded: dict[str, Any] = dict(load_numpy_file(str(path)))
        else:
            from safetensors.torch import load_file as load_torch_file

            device_arg = str(map_location) if map_location is not None else "cpu"
            loaded = dict(load_torch_file(str(path), device=device_arg))
        meta_path = path.with_suffix(".safetensors.meta.json")
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(meta, dict):
                loaded.setdefault("_metadata", meta)
        return loaded

    try:
        import torch
    except ImportError as exc:
        raise CheckpointSecurityError("PyTorch is required to load .pt checkpoints") from exc

    try:
        loaded_obj = torch.load(
            path,
            map_location=map_location,
            weights_only=True,
        )
    except (pickle.UnpicklingError, RuntimeError, EOFError, ValueError) as exc:
        raise CheckpointSecurityError(
            f"safe checkpoint load failed for {path} (weights_only=True): {exc}"
        ) from exc

    if not isinstance(loaded_obj, dict):
        raise CheckpointSecurityError(f"checkpoint {path} must deserialize to a mapping")
    return loaded_obj
