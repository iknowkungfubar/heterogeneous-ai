from __future__ import annotations

import hashlib
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch import Tensor, nn

from hai.calibration.engine import (
    _fit_and_eval_methods,
    apply_calibrator_score,
    calibration_metrics,
    load_calibrator_artifact,
    save_calibrator_artifact,
)
from hai.common.checkpoints import save_checkpoint, verify_and_load_checkpoint
from hai.data.pipeline import load_fsdd_split, sha256_file


class AudioError(ValueError):
    """Raised when the procedural audio experiment contract is invalid."""


def load_audio_config(path: Path) -> dict:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or config.get("id") not in {"audio-v1", "audio-v2"}:
        raise AudioError("audio config must declare audio-v1 or audio-v2")
    if config.get("initialization") != "random":
        raise AudioError("audio model must explicitly request random initialization")
    if config["id"] == "audio-v1":
        required = (
            "seed", "samples", "sample_length", "sample_rate", "classes", "training_steps",
            "batch_size", "learning_rate", "train_fraction", "validation_fraction", "output_dir",
        )
    else:
        required = (
            "seed", "dataset_manifest", "sample_rate", "n_fft", "win_length", "hop_length",
            "n_mels", "classes", "d_model", "attention_heads", "layers", "epochs", "batch_size",
            "learning_rate", "output_dir",
        )
    missing = [key for key in required if key not in config]
    if missing:
        raise AudioError(f"audio config missing: {', '.join(missing)}")
    return config


def _seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _dataset(config: dict) -> dict:
    generator = torch.Generator().manual_seed(config["seed"])
    labels = torch.arange(config["samples"], dtype=torch.long) % config["classes"]
    time = torch.arange(config["sample_length"], dtype=torch.float32) / config["sample_rate"]
    base_frequencies = torch.tensor(config["base_frequencies"], dtype=torch.float32)
    phases = torch.rand(config["samples"], generator=generator) * 6.283185307
    amplitudes = 0.75 + torch.rand(config["samples"], generator=generator) * 0.2
    waves = []
    for index in range(config["samples"]):
        frequency = base_frequencies[labels[index]]
        wave = amplitudes[index] * torch.sin(2 * torch.pi * frequency * time + phases[index])
        noise = torch.randn(config["sample_length"], generator=generator) * config["noise_level"]
        waves.append((wave + noise).clamp(-1.0, 1.0))
    waveforms = torch.stack(waves).unsqueeze(1)
    permutation = torch.randperm(config["samples"], generator=generator)
    train_count = int(config["samples"] * config["train_fraction"])
    validation_count = int(config["samples"] * config["validation_fraction"])
    splits = {
        "train": permutation[:train_count],
        "validation": permutation[train_count : train_count + validation_count],
        "test": permutation[train_count + validation_count :],
    }
    payload = {
        "waveforms": waveforms.tolist(),
        "labels": labels.tolist(),
        "splits": {key: value.tolist() for key, value in splits.items()},
    }
    data_hash = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return {"waveforms": waveforms, "labels": labels, "splits": splits, "data_hash": data_hash}


class TinyAudioCNN(nn.Module):
    def __init__(self, config: dict) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=9, stride=2, padding=4),
            nn.ReLU(),
            nn.Conv1d(16, 32, kernel_size=7, stride=2, padding=3),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Linear(32, config["classes"])

    def forward(self, waveforms: Tensor) -> Tensor:
        return self.classifier(self.features(waveforms).squeeze(-1))

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())


def data_verify(config_path: Path, root: Path | None = None) -> dict:
    config = load_audio_config(config_path)
    if config["id"] == "audio-v2":
        return data_verify_v2(config, config_path, root or Path.cwd())
    data = _dataset(config)
    return {
        "dataset": "procedural-tones-v1",
        "external_download": False,
        "license": "original procedural waveforms; no third-party audio artifacts",
        "data_hash": data["data_hash"],
        "sample_rate": config["sample_rate"],
        "sample_length": config["sample_length"],
        "train_samples": len(data["splits"]["train"]),
        "validation_samples": len(data["splits"]["validation"]),
        "test_samples": len(data["splits"]["test"]),
        "config_sha256": sha256_file(config_path),
    }


def _evaluate(model: TinyAudioCNN, data: dict, indices: Tensor, device: torch.device) -> dict:
    model.eval()
    waveforms = data["waveforms"][indices].to(device)
    labels = data["labels"][indices].to(device)
    with torch.no_grad():
        logits = model(waveforms)
        loss = nn.functional.cross_entropy(logits, labels)
    return {
        "loss": float(loss.cpu()),
        "accuracy": float(logits.argmax(dim=1).eq(labels).float().mean().cpu()),
    }


def train_audio(config_path: Path, root: Path) -> dict:
    config = load_audio_config(config_path)
    if config["id"] == "audio-v2":
        return train_audio_v2(config, root)
    _seed(config["seed"])
    data = _dataset(config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TinyAudioCNN(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])
    train_indices = data["splits"]["train"]
    losses = []
    for step in range(config["training_steps"]):
        start = (step * config["batch_size"]) % len(train_indices)
        indices = train_indices[start : start + config["batch_size"]]
        if len(indices) < config["batch_size"]:
            indices = torch.cat((indices, train_indices[: config["batch_size"] - len(indices)]))
        waveforms = data["waveforms"][indices].to(device)
        labels = data["labels"][indices].to(device)
        loss = nn.functional.cross_entropy(model(waveforms), labels)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    output = root / config["output_dir"]
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output / "checkpoint.pt"
    save_checkpoint(
        {"config": config, "data_hash": data["data_hash"], "state_dict": model.state_dict()},
        checkpoint_path,
    )
    validation = _evaluate(model, data, data["splits"]["validation"], device)
    return {
        "experiment": config["id"],
        "device": str(device),
        "initialization": config["initialization"],
        "data_hash": data["data_hash"],
        "parameter_count": model.parameter_count(),
        "training_steps": config["training_steps"],
        "start_loss": losses[0],
        "final_loss": losses[-1],
        "validation_loss": validation["loss"],
        "validation_accuracy": validation["accuracy"],
        "checkpoint_sha256": sha256_file(checkpoint_path),
    }


def evaluate_audio(config_path: Path, root: Path, split: str = "validation") -> dict:
    if split not in {"validation", "test"}:
        raise AudioError("audio evaluation split must be validation or test")
    config = load_audio_config(config_path)
    if config["id"] == "audio-v2":
        return evaluate_audio_v2(config, root, split)
    data = _dataset(config)
    checkpoint_path = root / config["output_dir"] / "checkpoint.pt"
    if not checkpoint_path.is_file():
        raise AudioError(f"audio checkpoint does not exist: {checkpoint_path}")
    checkpoint = verify_and_load_checkpoint(checkpoint_path, map_location="cpu")
    if checkpoint["data_hash"] != data["data_hash"]:
        raise AudioError("audio checkpoint data hash does not match config")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TinyAudioCNN(config).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    metrics = _evaluate(model, data, data["splits"][split], device)
    majority = int(torch.bincount(data["labels"][data["splits"][split]]).argmax())
    majority_accuracy = float(
        data["labels"][data["splits"][split]].eq(majority).float().mean()
    )
    generator = torch.Generator().manual_seed(config["seed"])
    random_predictions = torch.randint(
        config["classes"], (len(data["splits"][split]),), generator=generator
    )
    return {
        "split": split,
        "data_hash": data["data_hash"],
        "parameter_count": model.parameter_count(),
        "loss": metrics["loss"],
        "accuracy": metrics["accuracy"],
        "majority_baseline_accuracy": majority_accuracy,
        "random_baseline_accuracy": float(
            random_predictions.eq(data["labels"][data["splits"][split]]).float().mean()
        ),
        "checkpoint_sha256": sha256_file(checkpoint_path),
    }


# ---------------------------------------------------------------------------
# Stage 3 Remediation (P23-v2): Pure-PyTorch Log-Mel + AudioConformerTiny
# ---------------------------------------------------------------------------


def _build_mel_filterbank(
    sample_rate: int, n_fft: int, n_mels: int, f_min: float = 20.0
) -> Tensor:
    f_max = sample_rate / 2.0
    mel_min = 2595.0 * math.log10(1.0 + f_min / 700.0)
    mel_max = 2595.0 * math.log10(1.0 + f_max / 700.0)
    mels = torch.linspace(mel_min, mel_max, n_mels + 2)
    hz = 700.0 * (torch.pow(10.0, mels / 2595.0) - 1.0)
    n_freqs = n_fft // 2 + 1
    bins = torch.floor((n_fft + 1) * hz / sample_rate).long().clamp(0, n_freqs - 1)
    fb = torch.zeros(n_mels, n_freqs, dtype=torch.float32)
    for m in range(1, n_mels + 1):
        left = int(bins[m - 1].item())
        center = int(bins[m].item())
        right = int(bins[m + 1].item())
        if center == left:
            center = min(n_freqs - 1, left + 1)
        if right <= center:
            right = min(n_freqs - 1, center + 1)
        for k in range(left, center):
            fb[m - 1, k] = (k - left) / max(1, center - left)
        for k in range(center, right + 1):
            fb[m - 1, k] = max(0.0, (right - k) / max(1, right - center))
    enorm = 2.0 / (hz[2 : n_mels + 2] - hz[:n_mels]).clamp_min(1.0)
    return fb * enorm.unsqueeze(1)


class LogMelFrontend(nn.Module):
    """Pure-PyTorch STFT + Mel filterbank + per-utterance log normalization."""

    def __init__(
        self,
        sample_rate: int = 8000,
        n_fft: int = 256,
        win_length: int = 128,
        hop_length: int = 64,
        n_mels: int = 40,
    ) -> None:
        super().__init__()
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.win_length = win_length
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.register_buffer("window", torch.hann_window(win_length))
        self.register_buffer("mel_fb", _build_mel_filterbank(sample_rate, n_fft, n_mels))

    def forward(self, waveforms: Tensor, lengths: Tensor) -> tuple[Tensor, Tensor]:
        x = waveforms.float()
        if x.shape[1] < self.n_fft:
            x = nn.functional.pad(x, (0, self.n_fft - x.shape[1]))
        stft = torch.stft(
            x,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window,
            center=True,
            return_complex=True,
        )
        power = stft.abs().pow(2).transpose(1, 2)  # (B, T, n_freqs)
        mel = torch.matmul(power, self.mel_fb.T)
        log_mel = torch.log(mel.clamp_min(1e-6))

        t_frames = log_mel.shape[1]
        frame_lengths = ((lengths // self.hop_length) + 1).clamp(min=1, max=t_frames)
        t_idx = torch.arange(t_frames, device=log_mel.device).unsqueeze(0)
        valid = (t_idx < frame_lengths.unsqueeze(1)).unsqueeze(-1)  # (B, T, 1)
        count = valid.sum(dim=(1, 2), keepdim=True).clamp_min(1) * self.n_mels
        mean = (log_mel * valid).sum(dim=(1, 2), keepdim=True) / count
        sq_diff = ((log_mel - mean) * valid).pow(2)
        std = torch.sqrt(sq_diff.sum(dim=(1, 2), keepdim=True) / count + 1e-5)
        normed = ((log_mel - mean) / std) * valid.float()
        return normed, frame_lengths


def spec_augment_batch(
    log_mel: Tensor,
    frame_lengths: Tensor,
    generator: torch.Generator,
    *,
    max_time_mask: int = 8,
    max_freq_mask: int = 6,
) -> Tensor:
    """Train-only SpecAugment (time & frequency masking) respecting valid frame bounds."""
    out = log_mel.clone()
    b, _, n_mels = out.shape
    for idx in range(b):
        valid_t = int(frame_lengths[idx].item())
        if valid_t > 4:
            max_w = min(max_time_mask, valid_t // 2) + 1
            for _ in range(2):
                width = int(torch.randint(0, max_w, (1,), generator=generator).item())
                if width > 0 and valid_t - width > 0:
                    start = int(
                        torch.randint(0, valid_t - width + 1, (1,), generator=generator).item()
                    )
                    out[idx, start : start + width, :] = 0.0
        max_fw = min(max_freq_mask, n_mels // 2) + 1
        for _ in range(2):
            f_width = int(torch.randint(0, max_fw, (1,), generator=generator).item())
            if f_width > 0 and n_mels - f_width > 0:
                f_start = int(
                    torch.randint(0, n_mels - f_width + 1, (1,), generator=generator).item()
                )
                out[idx, :, f_start : f_start + f_width] = 0.0
    return out


class ConformerBlock(nn.Module):
    """Pure-PyTorch Conformer block (FFN -> MHSA -> Depthwise Conv -> FFN)."""

    def __init__(
        self, d_model: int, nhead: int, dropout: float = 0.1, conv_kernel: int = 7
    ) -> None:
        super().__init__()
        self.ff1_norm = nn.LayerNorm(d_model)
        self.ff1 = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )
        self.attn_norm = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.conv_norm = nn.LayerNorm(d_model)
        self.pw1 = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.dw = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=conv_kernel,
            padding=conv_kernel // 2,
            groups=d_model,
        )
        self.gn = nn.GroupNorm(min(8, d_model), d_model)
        self.pw2 = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.conv_drop = nn.Dropout(dropout)
        self.ff2_norm = nn.LayerNorm(d_model)
        self.ff2 = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )
        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, x: Tensor, valid_mask: Tensor) -> Tensor:
        x = x + 0.5 * self.ff1(self.ff1_norm(x))
        attn_in = self.attn_norm(x)
        attn_out, _ = self.attn(
            attn_in,
            attn_in,
            attn_in,
            key_padding_mask=~valid_mask,
            need_weights=False,
        )
        x = x + attn_out
        c_in = self.conv_norm(x).transpose(1, 2)
        c_out = nn.functional.silu(self.gn(self.dw(nn.functional.silu(self.pw1(c_in)))))
        c_out = self.conv_drop(self.pw2(c_out)).transpose(1, 2)
        x = x + c_out * valid_mask.unsqueeze(-1).float()
        x = x + 0.5 * self.ff2(self.ff2_norm(x))
        return self.final_norm(x)


class AudioConformerTiny(nn.Module):
    """Scratch log-Mel + 2D Conv subsampling + Conformer digit classifier (P23-v2)."""

    def __init__(self, config: dict) -> None:
        super().__init__()
        self.frontend = LogMelFrontend(
            sample_rate=int(config.get("sample_rate", 8000)),
            n_fft=int(config.get("n_fft", 256)),
            win_length=int(config.get("win_length", 128)),
            hop_length=int(config.get("hop_length", 64)),
            n_mels=int(config.get("n_mels", 40)),
        )
        n_mels = int(config.get("n_mels", 40))
        d_model = int(config["d_model"])
        dropout = float(config.get("dropout", 0.1))
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.GELU(),
        )
        sub_mels = ((n_mels + 1) // 2 + 1) // 2
        self.in_proj = nn.Linear(64 * sub_mels, d_model)
        self.blocks = nn.ModuleList(
            [
                ConformerBlock(d_model, int(config["attention_heads"]), dropout=dropout)
                for _ in range(int(config["layers"]))
            ]
        )
        self.classifier = nn.Linear(d_model * 2, int(config["classes"]))

    def forward(
        self,
        waveforms: Tensor,
        lengths: Tensor,
        *,
        spec_aug_gen: torch.Generator | None = None,
    ) -> Tensor:
        mel, frame_lengths = self.frontend(waveforms, lengths)
        if spec_aug_gen is not None and self.training:
            mel = spec_augment_batch(mel, frame_lengths, spec_aug_gen)
        feat = self.conv(mel.unsqueeze(1))  # (B, 64, T_sub, F_sub)
        b, c, t_sub, f_sub = feat.shape
        x = self.in_proj(feat.permute(0, 2, 1, 3).reshape(b, t_sub, c * f_sub))
        sub_lengths = (((frame_lengths + 1) // 2) + 1) // 2
        sub_lengths = sub_lengths.clamp(min=1, max=t_sub)
        t_idx = torch.arange(t_sub, device=x.device).unsqueeze(0)
        valid_mask = t_idx < sub_lengths.unsqueeze(1)
        for block in self.blocks:
            x = block(x, valid_mask)
        w = valid_mask.unsqueeze(-1).float()
        denom = w.sum(dim=1).clamp_min(1.0)
        mean = (x * w).sum(dim=1) / denom
        var = ((x - mean.unsqueeze(1)).pow(2) * w).sum(dim=1) / denom
        std = torch.sqrt(var + 1e-5)
        return self.classifier(torch.cat((mean, std), dim=-1))

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())


class LinearAudioProbe(nn.Module):
    """Empirical linear probe on mean+std pooled log-Mel spectral features."""

    def __init__(self, config: dict) -> None:
        super().__init__()
        self.frontend = LogMelFrontend(
            sample_rate=int(config.get("sample_rate", 8000)),
            n_fft=int(config.get("n_fft", 256)),
            win_length=int(config.get("win_length", 128)),
            hop_length=int(config.get("hop_length", 64)),
            n_mels=int(config.get("n_mels", 40)),
        )
        n_mels = int(config.get("n_mels", 40))
        self.linear = nn.Linear(n_mels * 2, int(config["classes"]))

    def forward(self, waveforms: Tensor, lengths: Tensor) -> Tensor:
        mel, frame_lengths = self.frontend(waveforms, lengths)
        t_frames = mel.shape[1]
        t_idx = torch.arange(t_frames, device=mel.device).unsqueeze(0)
        w = (t_idx < frame_lengths.unsqueeze(1)).unsqueeze(-1).float()
        denom = w.sum(dim=1).clamp_min(1.0)
        mean = (mel * w).sum(dim=1) / denom
        std = torch.sqrt(((mel - mean.unsqueeze(1)).pow(2) * w).sum(dim=1) / denom + 1e-5)
        return self.linear(torch.cat((mean, std), dim=-1))

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())


def pad_waveforms(waveforms: list[np.ndarray]) -> tuple[Tensor, Tensor]:
    lengths = torch.tensor([len(w) for w in waveforms], dtype=torch.long)
    max_len = max(1, int(lengths.max().item()))
    padded = torch.zeros(len(waveforms), max_len, dtype=torch.float32)
    for idx, wav in enumerate(waveforms):
        padded[idx, : len(wav)] = torch.from_numpy(wav)
    return padded, lengths


def _eval_audio_v2_model(
    model: nn.Module,
    waveforms: Tensor,
    lengths: Tensor,
    labels: Tensor,
    device: torch.device,
    *,
    batch_size: int = 64,
) -> dict[str, Any]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_items = 0
    confs: list[float] = []
    hits_list: list[int] = []
    with torch.no_grad():
        for start in range(0, len(labels), batch_size):
            xb = waveforms[start : start + batch_size].to(device)
            lb = lengths[start : start + batch_size].to(device)
            yb = labels[start : start + batch_size].to(device)
            logits = model(xb, lb)
            loss = nn.functional.cross_entropy(logits, yb, reduction="sum")
            probs = torch.softmax(logits, dim=-1)
            max_p, preds = probs.max(dim=-1)
            hits = preds.eq(yb)
            total_loss += float(loss.cpu())
            total_correct += int(hits.sum().cpu())
            total_items += int(len(yb))
            confs.extend(max_p.cpu().tolist())
            hits_list.extend(hits.to(torch.int64).cpu().tolist())
    return {
        "loss": total_loss / max(1, total_items),
        "accuracy": total_correct / max(1, total_items),
        "confidences": confs,
        "correct_flags": hits_list,
    }


def data_verify_v2(config: dict, config_path: Path, root: Path) -> dict:
    manifest_path = root / config["dataset_manifest"]
    splits: dict[str, dict[str, Any]] = {}
    for split_name in ("train", "validation", "validation_cal", "validation_eval", "test"):
        splits[split_name] = load_fsdd_split(manifest_path, root, split_name)
    train_spk = set(splits["train"]["speakers"])
    val_spk = set(splits["validation"]["speakers"])
    test_spk = set(splits["test"]["speakers"])
    overlap = bool((train_spk & val_spk) or (train_spk & test_spk) or (val_spk & test_spk))
    if overlap:
        raise AudioError("speaker overlap detected in FSDD splits")
    return {
        "dataset": "fsdd-v1",
        "license": "CC-BY-SA-4.0",
        "manifest": config["dataset_manifest"],
        "manifest_sha256": splits["train"]["manifest_sha256"],
        "sample_rate": splits["train"]["sample_rate"],
        "split_counts": {k: len(v["labels"]) for k, v in splits.items()},
        "speakers": {
            "train": sorted(train_spk),
            "validation": sorted(val_spk),
            "test": sorted(test_spk),
        },
        "source_overlap_with_train": False,
        "config_sha256": sha256_file(config_path),
    }


def train_audio_v2(config: dict, root: Path) -> dict:
    seed = int(config["seed"])
    _seed(seed)
    manifest_path = root / config["dataset_manifest"]
    train_data = load_fsdd_split(manifest_path, root, "train")
    val_cal = load_fsdd_split(manifest_path, root, "validation_cal")
    val_eval = load_fsdd_split(manifest_path, root, "validation_eval")
    if set(train_data["speakers"]) & set(val_cal["speakers"]):
        raise AudioError("speaker overlap detected between train and validation")

    train_w, train_l = pad_waveforms(train_data["waveforms"])
    train_y = torch.from_numpy(train_data["labels"]).to(torch.long)
    cal_w, cal_l = pad_waveforms(val_cal["waveforms"])
    cal_y = torch.from_numpy(val_cal["labels"]).to(torch.long)
    eval_w, eval_l = pad_waveforms(val_eval["waveforms"])
    eval_y = torch.from_numpy(val_eval["labels"]).to(torch.long)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AudioConformerTiny(config).to(device)
    probe = LinearAudioProbe(config).to(device)
    epochs = int(config["epochs"])
    batch_size = min(int(config["batch_size"]), max(1, len(train_y)))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config.get("weight_decay", 0.01)),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    perm_gen = torch.Generator().manual_seed(seed + 17)
    aug_gen = torch.Generator().manual_seed(seed + 29)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    losses: list[float] = []
    clips_seen = 0
    for _ in range(epochs):
        model.train()
        order = torch.randperm(len(train_y), generator=perm_gen)
        epoch_loss = 0.0
        batches = 0
        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size]
            xb = train_w[idx].to(device)
            lb = train_l[idx].to(device)
            yb = train_y[idx].to(device)
            loss = nn.functional.cross_entropy(model(xb, lb, spec_aug_gen=aug_gen), yb)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.detach().cpu())
            batches += 1
            clips_seen += int(len(idx))
        scheduler.step()
        losses.append(epoch_loss / max(1, batches))

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    peak_mem = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0

    probe_epochs = int(config.get("probe_epochs", 25))
    probe_opt = torch.optim.AdamW(probe.parameters(), lr=5e-3, weight_decay=1e-4)
    for _ in range(probe_epochs):
        probe.train()
        order = torch.randperm(len(train_y), generator=perm_gen)
        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size]
            loss = nn.functional.cross_entropy(
                probe(train_w[idx].to(device), train_l[idx].to(device)),
                train_y[idx].to(device),
            )
            probe_opt.zero_grad(set_to_none=True)
            loss.backward()
            probe_opt.step()

    output = root / config["output_dir"]
    output.mkdir(parents=True, exist_ok=True)
    ckpt_path = output / "checkpoint.pt"
    probe_path = output / "probe.pt"
    ckpt_sha = save_checkpoint(
        {
            "config": config,
            "dataset_manifest_sha256": train_data["manifest_sha256"],
            "state_dict": model.state_dict(),
        },
        ckpt_path,
    )
    probe_sha = save_checkpoint(
        {
            "config": config,
            "dataset_manifest_sha256": train_data["manifest_sha256"],
            "state_dict": probe.state_dict(),
        },
        probe_path,
    )

    cal_out = _eval_audio_v2_model(model, cal_w, cal_l, cal_y, device, batch_size=batch_size)
    eval_out = _eval_audio_v2_model(model, eval_w, eval_l, eval_y, device, batch_size=batch_size)
    best_method, fitted_params, method_metrics = _fit_and_eval_methods(
        cal_out["confidences"],
        cal_out["correct_flags"],
        eval_out["confidences"],
        eval_out["correct_flags"],
        ("temperature", "logistic", "isotonic"),
    )
    cal_artifact = {
        "schema_version": "3.0",
        "expert_id": "audio-v2",
        "selected_method": best_method,
        "fitted_params": fitted_params[best_method],
        "all_fitted_params": fitted_params,
        "held_out_metrics": method_metrics[best_method],
        "validation_cal_samples": len(cal_y),
        "validation_eval_samples": len(eval_y),
    }
    cal_sha = save_calibrator_artifact(cal_artifact, output / "calibrator.json")

    val_summary = evaluate_audio_v2(config, root, "validation")
    metadata = {
        "experiment": config["id"],
        "architecture": config["architecture"],
        "initialization": config["initialization"],
        "device": str(device),
        "seed": seed,
        "dataset_manifest_sha256": train_data["manifest_sha256"],
        "parameter_count": model.parameter_count(),
        "probe_parameter_count": probe.parameter_count(),
        "epochs": epochs,
        "start_loss": losses[0],
        "final_loss": losses[-1],
        "clips_per_second": clips_seen / max(elapsed, 1e-9),
        "peak_memory_bytes": peak_mem,
        "validation_accuracy": val_summary["accuracy"],
        "validation_probe_accuracy": val_summary["linear_probe_accuracy"],
        "calibration_method": best_method,
        "validation_eval_ece": method_metrics[best_method]["ece"],
        "validation_eval_brier": method_metrics[best_method]["brier"],
        "calibrator_sha256": cal_sha,
        "probe_sha256": probe_sha,
        "checkpoint_sha256": ckpt_sha,
    }
    (output / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8"
    )
    return metadata


def evaluate_audio_v2(config: dict, root: Path, split: str = "validation") -> dict:
    if split not in {"validation", "test"}:
        raise AudioError("audio evaluation split must be validation or test")
    manifest_path = root / config["dataset_manifest"]
    train_data = load_fsdd_split(manifest_path, root, "train")
    eval_data = load_fsdd_split(manifest_path, root, split)
    if set(train_data["speakers"]) & set(eval_data["speakers"]):
        raise AudioError("speaker overlap detected between train and evaluation split")

    output = root / config["output_dir"]
    ckpt_path = output / "checkpoint.pt"
    probe_path = output / "probe.pt"
    if not ckpt_path.is_file() or not probe_path.is_file():
        raise AudioError(f"audio-v2 checkpoints missing under {output}")
    checkpoint = verify_and_load_checkpoint(ckpt_path, map_location="cpu")
    probe_ckpt = verify_and_load_checkpoint(probe_path, map_location="cpu")
    if checkpoint.get("dataset_manifest_sha256") != eval_data["manifest_sha256"]:
        raise AudioError("audio checkpoint dataset manifest hash does not match")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AudioConformerTiny(config).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    probe = LinearAudioProbe(config).to(device)
    probe.load_state_dict(probe_ckpt["state_dict"])

    eval_w, eval_l = pad_waveforms(eval_data["waveforms"])
    eval_y = torch.from_numpy(eval_data["labels"]).to(torch.long)
    batch_size = int(config.get("batch_size", 64))

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    conformer_out = _eval_audio_v2_model(
        model, eval_w, eval_l, eval_y, device, batch_size=batch_size
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    eval_elapsed = time.perf_counter() - started
    peak_mem = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0

    probe_out = _eval_audio_v2_model(probe, eval_w, eval_l, eval_y, device, batch_size=batch_size)
    train_y = torch.from_numpy(train_data["labels"]).to(torch.long)
    classes = int(config["classes"])
    majority_class = int(torch.bincount(train_y, minlength=classes).argmax().item())
    majority_acc = float(eval_y.eq(majority_class).float().mean().item())
    seed_off = 37 if split == "validation" else 53
    rand_gen = torch.Generator().manual_seed(int(config["seed"]) + seed_off)
    rand_preds = torch.randint(classes, (len(eval_y),), generator=rand_gen)
    random_acc = float(rand_preds.eq(eval_y).float().mean().item())

    cal_target = (
        load_fsdd_split(manifest_path, root, "validation_eval")
        if split == "validation"
        else eval_data
    )
    if split == "validation":
        cw, cl = pad_waveforms(cal_target["waveforms"])
        cy = torch.from_numpy(cal_target["labels"]).to(torch.long)
        cal_eval_out = _eval_audio_v2_model(model, cw, cl, cy, device, batch_size=batch_size)
    else:
        cal_eval_out = conformer_out

    raw_cal = calibration_metrics(cal_eval_out["confidences"], cal_eval_out["correct_flags"])
    cal_metrics_out = dict(raw_cal)
    cal_path = output / "calibrator.json"
    if cal_path.is_file():
        cal_art = load_calibrator_artifact(cal_path)
        cal_confs = [apply_calibrator_score(cal_art, c) for c in cal_eval_out["confidences"]]
        cal_metrics_out = calibration_metrics(cal_confs, cal_eval_out["correct_flags"])

    return {
        "experiment": config["id"],
        "split": split,
        "samples": int(len(eval_y)),
        "speakers": sorted(set(eval_data["speakers"])),
        "source_overlap_with_train": False,
        "dataset_manifest_sha256": eval_data["manifest_sha256"],
        "split_sha256": eval_data["split_sha256"],
        "parameter_count": model.parameter_count(),
        "probe_parameter_count": probe.parameter_count(),
        "loss": conformer_out["loss"],
        "accuracy": conformer_out["accuracy"],
        "linear_probe_loss": probe_out["loss"],
        "linear_probe_accuracy": probe_out["accuracy"],
        "majority_baseline_accuracy": majority_acc,
        "random_baseline_accuracy": random_acc,
        "delta_vs_linear_probe": conformer_out["accuracy"] - probe_out["accuracy"],
        "raw_ece": raw_cal["ece"],
        "raw_brier": raw_cal["brier"],
        "calibrated_ece": cal_metrics_out["ece"],
        "calibrated_brier": cal_metrics_out["brier"],
        "eval_clips_per_second": len(eval_y) / max(eval_elapsed, 1e-9),
        "peak_memory_bytes": peak_mem,
        "checkpoint_sha256": sha256_file(ckpt_path),
        "probe_sha256": sha256_file(probe_path),
    }
