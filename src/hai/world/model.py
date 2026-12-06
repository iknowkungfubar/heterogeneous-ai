from __future__ import annotations

import copy
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from hai.calibration.engine import _fit_and_eval_methods, save_calibrator_artifact
from hai.common.checkpoints import save_checkpoint
from hai.world.gridworld import (
    ACTIONS,
    AGENT,
    BOX,
    GOAL,
    HAS_KEY,
    HAZARD,
    KEY,
    LOCKED_DOOR,
    PLANES,
    WALL,
    load_gridworld_split,
    load_world_config,
    verify_gridworld_dataset,
)

SPATIAL_PLANES: tuple[int, ...] = (WALL, KEY, LOCKED_DOOR, BOX, HAZARD, GOAL)
SPATIAL_PLANE_WEIGHTS: tuple[float, ...] = (1.0, 3.0, 3.0, 3.0, 1.0, 1.0)


class WorldModelError(ValueError):
    """Raised when world-model configuration, training, or artifacts violate contracts."""


def _make_coord_grid(grid_size: int) -> Tensor:
    coords = torch.linspace(-1.0, 1.0, steps=grid_size, dtype=torch.float32)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    return torch.stack([yy, xx], dim=0).unsqueeze(0)


def _norm_groups(channels: int) -> int:
    for g in (8, 4, 2, 1):
        if channels % g == 0:
            return g
    return 1


class ResBlock2d(nn.Module):
    """2D residual block with GroupNorm and GELU."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        groups = _norm_groups(channels)
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(groups, channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(groups, channels)

    def forward(self, x: Tensor) -> Tensor:
        h = F.gelu(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))
        return F.gelu(x + h)


class FiLMResBlock2d(nn.Module):
    """Action-conditioned 2D residual block using FiLM scale/shift modulation."""

    def __init__(self, channels: int, num_actions: int) -> None:
        super().__init__()
        groups = _norm_groups(channels)
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(groups, channels)
        self.film = nn.Linear(num_actions, channels * 2)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(groups, channels)

    def forward(self, x: Tensor, action_onehot: Tensor) -> Tensor:
        h = self.norm1(self.conv1(x))
        gamma, beta = self.film(action_onehot).chunk(2, dim=-1)
        h = h * (1.0 + gamma.unsqueeze(-1).unsqueeze(-1)) + beta.unsqueeze(-1).unsqueeze(-1)
        h = F.gelu(h)
        h = self.norm2(self.conv2(h))
        return F.gelu(x + h)


class StructuredGridHead(nn.Module):
    """Structured prediction head for discrete 8-plane GridWorld states, reward, and done."""

    def __init__(self, channels: int, grid_size: int) -> None:
        super().__init__()
        self.grid_size = int(grid_size)
        self.spatial_proj = nn.Conv2d(channels, len(SPATIAL_PLANES), kernel_size=1)
        self.agent_proj = nn.Conv2d(channels, 1, kernel_size=1)
        self.global_mlp = nn.Sequential(
            nn.Linear(channels * 2, channels),
            nn.GELU(),
            nn.Linear(channels, 3),
        )

    def forward(self, feat: Tensor) -> dict[str, Tensor]:
        spatial_logits = self.spatial_proj(feat)
        agent_logits = self.agent_proj(feat).flatten(start_dim=1)
        mean_pool = feat.mean(dim=(-2, -1))
        max_pool = feat.amax(dim=(-2, -1))
        global_out = self.global_mlp(torch.cat([mean_pool, max_pool], dim=-1))
        return {
            "spatial_logits": spatial_logits,
            "agent_logits": agent_logits,
            "has_key_logit": global_out[:, 0],
            "reward": global_out[:, 1],
            "done_logit": global_out[:, 2],
        }


def decode_predictions(pred: dict[str, Tensor], grid_size: int) -> dict[str, Tensor]:
    """Decode structured logits into hard binary states, reward, done, and raw step confidence."""
    batch = pred["spatial_logits"].shape[0]
    dtype = pred["spatial_logits"].dtype
    device = pred["spatial_logits"].device

    spatial_probs = torch.sigmoid(pred["spatial_logits"])
    hard_spatial = (spatial_probs >= 0.5).to(dtype)

    agent_probs = F.softmax(pred["agent_logits"], dim=1)
    agent_idx = agent_probs.argmax(dim=1)
    hard_agent = F.one_hot(agent_idx, num_classes=grid_size * grid_size).to(dtype)
    hard_agent = hard_agent.view(batch, 1, grid_size, grid_size)

    hk_prob = torch.sigmoid(pred["has_key_logit"])
    hard_hk = (hk_prob >= 0.5).to(dtype).view(batch, 1, 1, 1).expand(batch, 1, grid_size, grid_size)

    state = torch.zeros((batch, len(PLANES), grid_size, grid_size), dtype=dtype, device=device)
    for local_idx, plane_idx in enumerate(SPATIAL_PLANES):
        state[:, plane_idx] = hard_spatial[:, local_idx]
    state[:, AGENT : AGENT + 1] = hard_agent
    state[:, HAS_KEY : HAS_KEY + 1] = hard_hk

    p_agent = agent_probs.amax(dim=1).clamp_min(1e-7)
    p_hk = torch.where(hk_prob >= 0.5, hk_prob, 1.0 - hk_prob).clamp_min(1e-7)
    p_sp = torch.where(spatial_probs >= 0.5, spatial_probs, 1.0 - spatial_probs).clamp_min(1e-7)
    log_conf = (
        torch.log(p_agent) + torch.log(p_hk) + torch.log(p_sp).sum(dim=(1, 2, 3))
    )
    raw_step_conf = torch.exp(log_conf).clamp(0.0, 1.0)

    done_prob = torch.sigmoid(pred["done_logit"])
    hard_done = (done_prob >= 0.5).to(torch.uint8)
    return {
        "state": state,
        "reward": pred["reward"],
        "done": hard_done,
        "done_prob": done_prob,
        "raw_step_conf": raw_step_conf,
    }


def ste_state_tensor(pred: dict[str, Tensor], grid_size: int) -> Tensor:
    """Straight-through binary state tensor preserving exact {0,1} forward values and gradients."""
    batch = pred["spatial_logits"].shape[0]
    dtype = pred["spatial_logits"].dtype
    device = pred["spatial_logits"].device

    spatial_probs = torch.sigmoid(pred["spatial_logits"])
    hard_spatial = (spatial_probs >= 0.5).to(dtype)
    ste_spatial = hard_spatial + (spatial_probs - spatial_probs.detach())

    agent_probs = F.softmax(pred["agent_logits"], dim=1)
    agent_idx = agent_probs.argmax(dim=1)
    hard_agent = F.one_hot(agent_idx, num_classes=grid_size * grid_size).to(dtype)
    ste_agent = (hard_agent + (agent_probs - agent_probs.detach())).view(
        batch, 1, grid_size, grid_size
    )

    hk_prob = torch.sigmoid(pred["has_key_logit"]).view(batch, 1, 1, 1).expand(
        batch, 1, grid_size, grid_size
    )
    hard_hk = (hk_prob >= 0.5).to(dtype)
    ste_hk = hard_hk + (hk_prob - hk_prob.detach())

    out = torch.zeros((batch, len(PLANES), grid_size, grid_size), dtype=dtype, device=device)
    for local_idx, plane_idx in enumerate(SPATIAL_PLANES):
        out[:, plane_idx] = ste_spatial[:, local_idx]
    out[:, AGENT : AGENT + 1] = ste_agent
    out[:, HAS_KEY : HAS_KEY + 1] = ste_hk
    return out


def compute_transition_loss(
    pred: dict[str, Tensor],
    target_state: Tensor,
    target_reward: Tensor,
    target_done: Tensor,
) -> Tensor:
    """Compute structured multi-plane state, reward, and terminal transition loss."""
    spatial_targets = target_state[:, list(SPATIAL_PLANES)].float()
    bce_map = F.binary_cross_entropy_with_logits(
        pred["spatial_logits"], spatial_targets, reduction="none"
    )
    weights = torch.tensor(
        SPATIAL_PLANE_WEIGHTS, dtype=bce_map.dtype, device=bce_map.device
    ).view(1, len(SPATIAL_PLANES), 1, 1)
    spatial_loss = (bce_map * weights).mean()

    agent_target = target_state[:, AGENT].flatten(start_dim=1).argmax(dim=1)
    agent_loss = F.cross_entropy(pred["agent_logits"], agent_target)

    hk_target = target_state[:, HAS_KEY, 0, 0].float()
    hk_loss = F.binary_cross_entropy_with_logits(pred["has_key_logit"], hk_target)

    reward_loss = F.smooth_l1_loss(pred["reward"], target_reward.float(), beta=0.05)
    done_loss = F.binary_cross_entropy_with_logits(pred["done_logit"], target_done.float())
    return spatial_loss * 2.0 + agent_loss + hk_loss + reward_loss * 2.0 + done_loss


class GridWorldTransitionNet(nn.Module):
    """Scratch action-conditioned 2D FiLM residual CNN transition model (< 1.5M params)."""

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        self.grid_size = int(config.get("grid_size", 8))
        self.num_planes = int(config.get("num_planes", len(PLANES)))
        self.num_actions = int(config.get("num_actions", len(ACTIONS)))
        hidden_dim = int(config.get("hidden_dim", 96))
        num_blocks = int(config.get("num_blocks", 6))

        self.register_buffer("coord_grid", _make_coord_grid(self.grid_size), persistent=False)
        in_channels = self.num_planes + 2 + self.num_actions
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_norm_groups(hidden_dim), hidden_dim),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList(
            [FiLMResBlock2d(hidden_dim, self.num_actions) for _ in range(num_blocks)]
        )
        self.head = StructuredGridHead(hidden_dim, self.grid_size)

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward_step(self, state: Tensor, action: Tensor) -> dict[str, Tensor]:
        batch = state.shape[0]
        act_onehot = F.one_hot(action.long(), num_classes=self.num_actions).to(state.dtype)
        act_planes = act_onehot.view(batch, self.num_actions, 1, 1).expand(
            batch, self.num_actions, self.grid_size, self.grid_size
        )
        coords = self.coord_grid.expand(batch, -1, -1, -1).to(dtype=state.dtype)
        x = torch.cat([state, coords, act_planes], dim=1)
        h = self.stem(x)
        for block in self.blocks:
            h = block(h, act_onehot)
        return self.head(h)


class _LatentEncoder(nn.Module):
    def __init__(self, num_planes: int, grid_size: int, latent_dim: int, num_blocks: int) -> None:
        super().__init__()
        self.register_buffer("coord_grid", _make_coord_grid(grid_size), persistent=False)
        self.stem = nn.Sequential(
            nn.Conv2d(num_planes + 2, latent_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_norm_groups(latent_dim), latent_dim),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList([ResBlock2d(latent_dim) for _ in range(num_blocks)])

    def forward(self, state: Tensor) -> Tensor:
        coords = self.coord_grid.expand(state.shape[0], -1, -1, -1).to(dtype=state.dtype)
        h = self.stem(torch.cat([state, coords], dim=1))
        for block in self.blocks:
            h = block(h)
        return h


class LatentJEPAWorldModel(nn.Module):
    """Controlled latent/JEPA world model: E_theta, EMA E_bar, P_theta, and D_theta."""

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        self.grid_size = int(config.get("grid_size", 8))
        self.num_planes = int(config.get("num_planes", len(PLANES)))
        self.num_actions = int(config.get("num_actions", len(ACTIONS)))
        latent_dim = int(config.get("latent_dim", 80))
        enc_blocks = int(config.get("encoder_blocks", 2))
        pred_blocks = int(config.get("predictor_blocks", 3))
        dec_blocks = int(config.get("decoder_blocks", 1))

        self.online_encoder = _LatentEncoder(
            self.num_planes, self.grid_size, latent_dim, enc_blocks
        )
        self.target_encoder = copy.deepcopy(self.online_encoder)
        for param in self.target_encoder.parameters():
            param.requires_grad_(False)

        self.pred_stem = nn.Conv2d(
            latent_dim + self.num_actions, latent_dim, kernel_size=1, bias=False
        )
        self.pred_blocks = nn.ModuleList(
            [FiLMResBlock2d(latent_dim, self.num_actions) for _ in range(pred_blocks)]
        )
        self.decoder_blocks = nn.ModuleList([ResBlock2d(latent_dim) for _ in range(dec_blocks)])
        self.head = StructuredGridHead(latent_dim, self.grid_size)

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def total_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @torch.no_grad()
    def update_ema(self, decay: float) -> None:
        for p_on, p_tgt in zip(
            self.online_encoder.parameters(),
            self.target_encoder.parameters(),
            strict=True,
        ):
            p_tgt.data.mul_(decay).add_(p_on.data, alpha=1.0 - decay)

    def encode(self, state: Tensor) -> Tensor:
        return self.online_encoder(state)

    @torch.no_grad()
    def encode_target(self, state: Tensor) -> Tensor:
        return self.target_encoder(state)

    def predict_latent(self, z: Tensor, action: Tensor) -> Tensor:
        batch = z.shape[0]
        act_onehot = F.one_hot(action.long(), num_classes=self.num_actions).to(z.dtype)
        act_planes = act_onehot.view(batch, self.num_actions, 1, 1).expand(
            batch, self.num_actions, self.grid_size, self.grid_size
        )
        h = F.gelu(self.pred_stem(torch.cat([z, act_planes], dim=1)))
        for block in self.pred_blocks:
            h = block(h, act_onehot)
        return z + h

    def decode(self, z: Tensor) -> dict[str, Tensor]:
        h = z
        for block in self.decoder_blocks:
            h = block(h)
        return self.head(h)

    def forward_step(self, state: Tensor, action: Tensor) -> dict[str, Tensor]:
        return self.decode(self.predict_latent(self.encode(state), action))


def build_world_model(config: dict[str, Any]) -> GridWorldTransitionNet | LatentJEPAWorldModel:
    """Instantiate a random-initialized P26 world model from YAML config."""
    if config.get("initialization") != "random":
        raise WorldModelError("primary track world models require initialization='random'")
    arch = str(config.get("architecture", "gridworld_transition_cnn"))
    if arch == "gridworld_transition_cnn":
        model: GridWorldTransitionNet | LatentJEPAWorldModel = GridWorldTransitionNet(config)
    elif arch == "latent_jepa_world_model":
        model = LatentJEPAWorldModel(config)
    else:
        raise WorldModelError(f"unsupported world model architecture: {arch!r}")
    if model.parameter_count() >= 1_500_000:
        raise WorldModelError(
            f"world model exceeds <1.5M parameter budget: {model.parameter_count()}"
        )
    return model


def _build_training_windows(
    split_data: dict[str, Any], window_horizon: int
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Slice trajectories [N, T+1, ...] into overlapping windows of length window_horizon."""
    states_np = split_data["states"]
    actions_np = split_data["actions"]
    rewards_np = split_data["rewards"]
    dones_np = split_data["dones"]
    total_steps = int(actions_np.shape[1])
    k = min(int(window_horizon), total_steps)
    num_starts = total_steps - k + 1

    s_windows: list[np.ndarray] = []
    a_windows: list[np.ndarray] = []
    r_windows: list[np.ndarray] = []
    d_windows: list[np.ndarray] = []
    for start in range(num_starts):
        s_windows.append(states_np[:, start : start + k + 1])
        a_windows.append(actions_np[:, start : start + k])
        r_windows.append(rewards_np[:, start : start + k])
        d_windows.append(dones_np[:, start : start + k])

    return (
        torch.from_numpy(np.concatenate(s_windows, axis=0)),
        torch.from_numpy(np.concatenate(a_windows, axis=0)),
        torch.from_numpy(np.concatenate(r_windows, axis=0)),
        torch.from_numpy(np.concatenate(d_windows, axis=0)),
    )


@torch.no_grad()
def rollout_torch_model(
    model: GridWorldTransitionNet | LatentJEPAWorldModel,
    initial_states: np.ndarray,
    actions: np.ndarray,
    device: torch.device,
    *,
    batch_size: int = 256,
) -> dict[str, Any]:
    """Autoregressively roll out a PyTorch world model from observed s_0."""
    model.eval()
    n, horizon = actions.shape
    grid_size = int(initial_states.shape[2])
    pred_states = np.zeros((n, horizon, len(PLANES), grid_size, grid_size), dtype=np.uint8)
    pred_rewards = np.zeros((n, horizon), dtype=np.float32)
    pred_dones = np.zeros((n, horizon), dtype=np.uint8)
    raw_conf = np.zeros((n, horizon), dtype=np.float32)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    per_item_latencies: list[float] = []
    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        b_states = torch.from_numpy(initial_states[start:end].astype(np.float32)).to(device)
        b_actions = torch.from_numpy(actions[start:end].astype(np.int64)).to(device)

        t0 = time.perf_counter()
        if isinstance(model, LatentJEPAWorldModel):
            z = model.encode(b_states)
            cum_conf = torch.ones((end - start,), dtype=torch.float32, device=device)
            for step in range(horizon):
                z = model.predict_latent(z, b_actions[:, step])
                pred = model.decode(z)
                dec = decode_predictions(pred, grid_size)
                cum_conf = cum_conf * dec["raw_step_conf"]
                pred_states[start:end, step] = dec["state"].detach().cpu().numpy().astype(np.uint8)
                pred_rewards[start:end, step] = (
                    dec["reward"].detach().cpu().numpy().astype(np.float32)
                )
                pred_dones[start:end, step] = dec["done"].detach().cpu().numpy().astype(np.uint8)
                raw_conf[start:end, step] = cum_conf.detach().cpu().numpy().astype(np.float32)
        else:
            cur_s = b_states
            cum_conf = torch.ones((end - start,), dtype=torch.float32, device=device)
            for step in range(horizon):
                pred = model.forward_step(cur_s, b_actions[:, step])
                dec = decode_predictions(pred, grid_size)
                cur_s = dec["state"]
                cum_conf = cum_conf * dec["raw_step_conf"]
                pred_states[start:end, step] = cur_s.detach().cpu().numpy().astype(np.uint8)
                pred_rewards[start:end, step] = (
                    dec["reward"].detach().cpu().numpy().astype(np.float32)
                )
                pred_dones[start:end, step] = dec["done"].detach().cpu().numpy().astype(np.uint8)
                raw_conf[start:end, step] = cum_conf.detach().cpu().numpy().astype(np.float32)

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        batch_ms = (time.perf_counter() - t0) * 1000.0
        per_item_latencies.extend([batch_ms / max(1, end - start)] * (end - start))

    peak_mem = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
    return {
        "states": pred_states,
        "rewards": pred_rewards,
        "dones": pred_dones,
        "raw_confidences": raw_conf,
        "latency_ms_per_rollout": per_item_latencies,
        "peak_memory_bytes": peak_mem,
        "device": str(device),
    }


def _fit_validation_calibrator(
    model: GridWorldTransitionNet | LatentJEPAWorldModel,
    val_cal_split: dict[str, Any],
    device: torch.device,
    *,
    expert_id: str,
    horizons: tuple[int, ...] = (1, 2, 5, 10),
    output_path: Path,
) -> tuple[dict[str, Any], str]:
    """Fit held-out rollout calibrator strictly on validation_cal (never validation_eval/test)."""
    max_h = min(max(horizons), int(val_cal_split["actions"].shape[1]))
    used_h = tuple(h for h in horizons if h <= max_h) or (max_h,)
    out = rollout_torch_model(
        model,
        val_cal_split["states"][:, 0],
        val_cal_split["actions"][:, :max_h],
        device,
    )
    pred_states = out["states"]
    true_states = val_cal_split["states"]
    raw_conf = out["raw_confidences"]

    scores_even: list[float] = []
    labels_even: list[int] = []
    scores_odd: list[float] = []
    labels_odd: list[int] = []
    n_traj = int(pred_states.shape[0])
    for traj_idx in range(n_traj):
        for h in used_h:
            score = float(raw_conf[traj_idx, h - 1])
            label = int(np.array_equal(pred_states[traj_idx, h - 1], true_states[traj_idx, h]))
            if traj_idx % 2 == 0:
                scores_even.append(score)
                labels_even.append(label)
            else:
                scores_odd.append(score)
                labels_odd.append(label)

    best_method, fitted_params, method_metrics = _fit_and_eval_methods(
        scores_even,
        labels_even,
        scores_odd,
        labels_odd,
        ("temperature", "logistic", "isotonic"),
    )
    artifact = {
        "schema_version": "3.0",
        "expert_id": expert_id,
        "split": "validation_cal",
        "horizons": list(used_h),
        "selected_method": best_method,
        "fitted_params": fitted_params[best_method],
        "all_fitted_params": fitted_params,
        "held_out_metrics": method_metrics[best_method],
        "validation_cal_samples": len(scores_even) + len(scores_odd),
    }
    digest = save_calibrator_artifact(artifact, output_path)
    return artifact, digest


def train_world_model(config_path: Path, root: Path) -> dict[str, Any]:
    """Train a scratch GridWorld world model strictly on TRAIN and calibrate on validation_cal."""
    config = load_world_config(config_path)
    dataset_status = verify_gridworld_dataset(config_path, root)
    data_dir = root / str(config.get("data_dir", "data/world/gridworld-v1"))

    train_split = load_gridworld_split(data_dir, "train")
    val_cal_split = load_gridworld_split(data_dir, "validation_cal")

    seed = int(config.get("seed", 1337))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_world_model(config).to(device)
    grid_size = int(config.get("grid_size", 8))
    rollout_k = int(config.get("rollout_train_horizon", 4))
    epochs = int(config.get("epochs", 40))
    batch_size = int(config.get("batch_size", 128))
    ema_decay = float(config.get("ema_decay", 0.99))
    latent_w = float(config.get("latent_loss_weight", 1.0))
    var_w = float(config.get("var_reg_weight", 0.05))

    win_s, win_a, win_r, win_d = _build_training_windows(train_split, rollout_k)
    num_windows = int(win_a.shape[0])

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(config.get("learning_rate", 0.0015)),
        weight_decay=float(config.get("weight_decay", 0.0001)),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    perm_gen = torch.Generator().manual_seed(seed + 19)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()

    epoch_losses: list[float] = []
    warmup_epochs = max(1, epochs // 4)
    actual_k = int(win_a.shape[1])

    for epoch_idx in range(epochs):
        model.train()
        cur_k = min(actual_k, 2) if epoch_idx < warmup_epochs else actual_k
        order = torch.randperm(num_windows, generator=perm_gen)
        running_loss = 0.0
        batches = 0

        for start in range(0, num_windows, batch_size):
            idx = order[start : start + batch_size]
            bs = win_s[idx].to(device=device, dtype=torch.float32)
            ba = win_a[idx].to(device=device, dtype=torch.long)
            br = win_r[idx].to(device=device, dtype=torch.float32)
            bd = win_d[idx].to(device=device, dtype=torch.float32)

            optimizer.zero_grad(set_to_none=True)
            total_loss = torch.zeros((), dtype=torch.float32, device=device)

            if isinstance(model, LatentJEPAWorldModel):
                z = model.encode(bs[:, 0])
                recon_loss = compute_transition_loss(
                    model.decode(z),
                    bs[:, 0],
                    torch.zeros_like(br[:, 0]),
                    torch.zeros_like(bd[:, 0]),
                )
                total_loss = total_loss + 0.5 * recon_loss

                for step in range(cur_k):
                    z = model.predict_latent(z, ba[:, step])
                    z_tgt = model.encode_target(bs[:, step + 1])
                    z_norm = F.normalize(z, dim=1)
                    z_tgt_norm = F.normalize(z_tgt.detach(), dim=1)
                    lat_loss = F.mse_loss(z_norm, z_tgt_norm)
                    std_hinge = F.relu(1.0 - z.std(dim=0, unbiased=False)).mean()
                    dec_pred = model.decode(z)
                    dec_loss = compute_transition_loss(
                        dec_pred, bs[:, step + 1], br[:, step], bd[:, step]
                    )
                    total_loss = (
                        total_loss
                        + (dec_loss + latent_w * lat_loss + var_w * std_hinge) / cur_k
                    )
            else:
                cur_state = bs[:, 0]
                for step in range(cur_k):
                    pred = model.forward_step(cur_state, ba[:, step])
                    step_loss = compute_transition_loss(
                        pred, bs[:, step + 1], br[:, step], bd[:, step]
                    )
                    total_loss = total_loss + step_loss / cur_k
                    if step + 1 < cur_k:
                        cur_state = ste_state_tensor(pred, grid_size)

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], max_norm=1.0
            )
            optimizer.step()
            if isinstance(model, LatentJEPAWorldModel):
                model.update_ema(ema_decay)

            running_loss += float(total_loss.detach().cpu())
            batches += 1

        scheduler.step()
        epoch_losses.append(running_loss / max(1, batches))

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    peak_mem = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0

    output_dir = root / str(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "checkpoint.pt"
    ckpt_sha = save_checkpoint(
        {
            "config": config,
            "architecture": str(config["architecture"]),
            "dataset_manifest_sha256": dataset_status["manifest_sha256"],
            "state_dict": model.state_dict(),
        },
        checkpoint_path,
    )

    cal_artifact, cal_sha = _fit_validation_calibrator(
        model,
        val_cal_split,
        device,
        expert_id=str(config["id"]),
        output_path=output_dir / "calibrator.json",
    )

    metadata: dict[str, Any] = {
        "experiment": str(config["id"]),
        "architecture": str(config["architecture"]),
        "initialization": str(config["initialization"]),
        "device": str(device),
        "seed": seed,
        "dataset_id": dataset_status["dataset_id"],
        "dataset_manifest_sha256": dataset_status["manifest_sha256"],
        "train_trajectories": int(train_split["states"].shape[0]),
        "train_windows": num_windows,
        "validation_cal_trajectories": int(val_cal_split["states"].shape[0]),
        "parameter_count": model.parameter_count(),
        "total_parameter_count": (
            model.total_parameter_count()
            if isinstance(model, LatentJEPAWorldModel)
            else model.parameter_count()
        ),
        "epochs": epochs,
        "batch_size": batch_size,
        "rollout_train_horizon": rollout_k,
        "start_loss": float(epoch_losses[0]),
        "final_loss": float(epoch_losses[-1]),
        "elapsed_seconds": float(elapsed),
        "peak_memory_bytes": peak_mem,
        "calibration_method": str(cal_artifact["selected_method"]),
        "validation_cal_ece": float(cal_artifact["held_out_metrics"]["ece"]),
        "validation_cal_brier": float(cal_artifact["held_out_metrics"]["brier"]),
        "calibrator_sha256": cal_sha,
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": ckpt_sha,
    }
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8"
    )
    return metadata
