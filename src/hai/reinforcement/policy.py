from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from hai.common.checkpoints import (
    save_checkpoint,
    verify_and_load_checkpoint,
    write_sha256_sidecar,
)
from hai.reinforcement.baselines import (
    load_feature_stats,
    save_feature_stats,
    verify_sha256_sidecar,
)
from hai.reinforcement.env import (
    ACTION_STOP_AND_ANSWER,
    NUM_ACTIONS,
    OBS_DIM,
    ReinforcementError,
)

WEIGHT_KEYS: tuple[str, ...] = ("w1", "b1", "w2", "b2", "wp", "bp", "wv", "bv")


class NumpyActorCriticPolicy:
    """Pure-NumPy inference policy matching MaskedActorCriticNet weights bit-for-bit."""

    def __init__(
        self,
        weights: dict[str, np.ndarray],
        feature_mean: np.ndarray,
        feature_std: np.ndarray,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        missing = [k for k in WEIGHT_KEYS if k not in weights]
        if missing:
            raise ReinforcementError(f"NumpyActorCriticPolicy missing weight arrays: {missing}")
        self.w1 = np.asarray(weights["w1"], dtype=np.float32)
        self.b1 = np.asarray(weights["b1"], dtype=np.float32)
        self.w2 = np.asarray(weights["w2"], dtype=np.float32)
        self.b2 = np.asarray(weights["b2"], dtype=np.float32)
        self.wp = np.asarray(weights["wp"], dtype=np.float32)
        self.bp = np.asarray(weights["bp"], dtype=np.float32)
        self.wv = np.asarray(weights["wv"], dtype=np.float32)
        self.bv = np.asarray(weights["bv"], dtype=np.float32)
        self.feature_mean = np.asarray(feature_mean, dtype=np.float64)
        self.feature_std = np.maximum(np.asarray(feature_std, dtype=np.float64), 0.1)
        self.metadata = dict(metadata or {})

    def forward(
        self, obs: np.ndarray, mask: np.ndarray | None = None
    ) -> tuple[np.ndarray, float | np.ndarray]:
        x = np.asarray(obs, dtype=np.float32)
        is_single = x.ndim == 1
        if is_single:
            x = x.reshape(1, -1)
        h1 = np.tanh(x @ self.w1.T + self.b1)
        h2 = np.tanh(h1 @ self.w2.T + self.b2)
        logits = h2 @ self.wp.T + self.bp
        values = (h2 @ self.wv.T + self.bv).squeeze(-1)
        if mask is not None:
            m = np.asarray(mask, dtype=bool)
            if m.ndim == 1:
                m = m.reshape(1, -1)
            logits = np.where(m, logits, np.float32(-1e9))
        if is_single:
            return logits[0], float(values[0])
        return logits, values

    def act(
        self,
        obs: np.ndarray,
        mask: np.ndarray,
        *,
        abstain_threshold: float | None = None,
    ) -> int:
        effective_mask = np.asarray(mask, dtype=bool).copy()
        thresh = (
            float(self.metadata.get("abstain_threshold", 0.0))
            if abstain_threshold is None
            else float(abstain_threshold)
        )
        if (
            thresh > 0.0
            and bool(effective_mask[ACTION_STOP_AND_ANSWER])
            and float(obs[68]) < 0.5
            and float(obs[69]) < thresh
        ):
            effective_mask[ACTION_STOP_AND_ANSWER] = False
        logits, _ = self.forward(obs, effective_mask)
        return int(np.argmax(logits))


def save_numpy_weights(weights: dict[str, np.ndarray], path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {k: np.asarray(weights[k], dtype=np.float32) for k in WEIGHT_KEYS}
    np.savez(path, **arrays)
    return write_sha256_sidecar(path)


def load_numpy_policy(model_dir: Path) -> NumpyActorCriticPolicy:
    """Verify SHA-256 sidecars and load pure-NumPy policy weights without importing torch."""
    weights_path = model_dir / "policy_weights.npz"
    stats_path = model_dir / "feature_stats.json"
    ckpt_path = model_dir / "checkpoint.pt"
    verify_sha256_sidecar(weights_path)
    feat_mean, feat_std, _ = load_feature_stats(stats_path)
    if ckpt_path.is_file():
        verify_sha256_sidecar(ckpt_path)

    with np.load(weights_path, allow_pickle=False) as data:
        weights = {key: np.asarray(data[key], dtype=np.float32) for key in WEIGHT_KEYS}

    meta_path = model_dir / "metadata.json"
    metadata = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    return NumpyActorCriticPolicy(weights, feat_mean, feat_std, metadata=metadata)


def build_torch_actor_critic(
    obs_dim: int = OBS_DIM,
    hidden_dims: tuple[int, int] | list[int] = (128, 64),
    num_actions: int = NUM_ACTIONS,
    seed: int = 1337,
) -> Any:
    """Lazily construct the PyTorch MaskedActorCriticNet from random orthogonal init."""
    import torch
    import torch.nn as nn

    if len(hidden_dims) != 2:
        raise ReinforcementError(f"hidden_dims must have length 2, got {hidden_dims!r}")
    h1_dim, h2_dim = int(hidden_dims[0]), int(hidden_dims[1])
    torch.manual_seed(int(seed))

    class MaskedActorCriticNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.obs_dim = int(obs_dim)
            self.hidden_dims = (h1_dim, h2_dim)
            self.num_actions = int(num_actions)
            self.fc1 = nn.Linear(self.obs_dim, h1_dim)
            self.fc2 = nn.Linear(h1_dim, h2_dim)
            self.policy_head = nn.Linear(h2_dim, self.num_actions)
            self.value_head = nn.Linear(h2_dim, 1)

            for layer, gain in (
                (self.fc1, math.sqrt(2.0)),
                (self.fc2, math.sqrt(2.0)),
                (self.policy_head, 0.01),
                (self.value_head, 1.0),
            ):
                nn.init.orthogonal_(layer.weight, gain=gain)
                nn.init.zeros_(layer.bias)

        def forward(
            self, obs: torch.Tensor, mask: torch.Tensor | None = None
        ) -> tuple[torch.Tensor, torch.Tensor]:
            h1 = torch.tanh(self.fc1(obs))
            h2 = torch.tanh(self.fc2(h1))
            logits = self.policy_head(h2)
            value = self.value_head(h2).squeeze(-1)
            if mask is not None:
                logits = logits.masked_fill(~mask, -1e9)
            return logits, value

        def export_numpy_weights(self) -> dict[str, np.ndarray]:
            return {
                "w1": self.fc1.weight.detach().cpu().numpy().astype(np.float32),
                "b1": self.fc1.bias.detach().cpu().numpy().astype(np.float32),
                "w2": self.fc2.weight.detach().cpu().numpy().astype(np.float32),
                "b2": self.fc2.bias.detach().cpu().numpy().astype(np.float32),
                "wp": self.policy_head.weight.detach().cpu().numpy().astype(np.float32),
                "bp": self.policy_head.bias.detach().cpu().numpy().astype(np.float32),
                "wv": self.value_head.weight.detach().cpu().numpy().astype(np.float32),
                "bv": self.value_head.bias.detach().cpu().numpy().astype(np.float32),
            }

        def parameter_count(self) -> int:
            return sum(int(p.numel()) for p in self.parameters())

    return MaskedActorCriticNet()


def save_rl_policy_artifacts(
    net: Any,
    feature_mean: np.ndarray,
    feature_std: np.ndarray,
    metadata: dict[str, Any],
    output_dir: Path,
) -> dict[str, str]:
    """Persist SHA-256-verified PyTorch checkpoint, NumPy weights, feature stats, and metadata."""
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = output_dir / "checkpoint.pt"
    ckpt_sha = save_checkpoint(
        {
            "state_dict": net.state_dict(),
            "obs_dim": int(net.obs_dim),
            "hidden_dims": list(net.hidden_dims),
            "num_actions": int(net.num_actions),
        },
        ckpt_path,
    )
    npz_path = output_dir / "policy_weights.npz"
    npz_sha = save_numpy_weights(net.export_numpy_weights(), npz_path)

    stats_path = output_dir / "feature_stats.json"
    stats_sha = save_feature_stats(
        feature_mean,
        feature_std,
        stats_path,
        train_split_sha256=metadata.get("train_split_sha256"),
    )

    full_meta = {
        **metadata,
        "obs_dim": int(net.obs_dim),
        "hidden_dims": list(net.hidden_dims),
        "num_actions": int(net.num_actions),
        "parameter_count": int(net.parameter_count()),
        "checkpoint_sha256": ckpt_sha,
        "numpy_weights_sha256": npz_sha,
        "feature_stats_sha256": stats_sha,
    }
    (output_dir / "metadata.json").write_text(
        json.dumps(full_meta, indent=2, sort_keys=True), encoding="utf-8"
    )
    return {
        "checkpoint_sha256": ckpt_sha,
        "numpy_weights_sha256": npz_sha,
        "feature_stats_sha256": stats_sha,
    }


def load_torch_policy(model_dir: Path, *, device: str = "cpu") -> Any:
    """Verify SHA-256 and load MaskedActorCriticNet with weights_only=True."""
    ckpt_path = model_dir / "checkpoint.pt"
    payload = verify_and_load_checkpoint(ckpt_path, map_location=device)
    net = build_torch_actor_critic(
        obs_dim=int(payload.get("obs_dim", OBS_DIM)),
        hidden_dims=tuple(int(v) for v in payload.get("hidden_dims", (128, 64))),
        num_actions=int(payload.get("num_actions", NUM_ACTIONS)),
    )
    net.load_state_dict(payload["state_dict"])
    net.to(device)
    net.eval()
    return net
