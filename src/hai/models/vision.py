from __future__ import annotations

import hashlib
import json
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any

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
from hai.data.pipeline import FASHION_MNIST_CLASSES, load_fashion_mnist_split, sha256_file


class VisionError(ValueError):
    """Raised when the standalone vision experiment contract is invalid."""


def load_vision_config(path: Path) -> dict:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or config.get("id") not in {"vision-v1", "vision-v2"}:
        raise VisionError("vision config must declare vision-v1 or vision-v2")
    if config.get("initialization") != "random":
        raise VisionError("vision model must explicitly request random initialization")
    if config["id"] == "vision-v1":
        required = (
            "seed", "image_size", "classes", "samples", "patch_size", "embedding_dim",
            "training_steps", "batch_size", "learning_rate", "train_fraction",
            "validation_fraction", "output_dir",
        )
    else:
        required = (
            "seed", "dataset_manifest", "image_size", "classes", "embedding_dim",
            "attention_heads", "feedforward_dim", "layers", "epochs", "batch_size",
            "learning_rate", "output_dir",
        )
    missing = [key for key in required if key not in config]
    if missing:
        raise VisionError(f"vision config missing: {', '.join(missing)}")
    return config


def _seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _draw_shape(image: Tensor, label: int, offset: int) -> None:
    center = image.shape[-1] // 2 + offset
    if label == 0:
        image[0, max(0, center - 1) : min(image.shape[-1], center + 1), 2:-2] = 1.0
    elif label == 1:
        image[0, 2:-2, max(0, center - 1) : min(image.shape[-1], center + 1)] = 1.0
    elif label == 2:
        for diagonal in range(2, image.shape[-1] - 2):
            row = diagonal + offset
            if 0 <= row < image.shape[-1]:
                image[0, row, diagonal] = 1.0
                if diagonal + 1 < image.shape[-1]:
                    image[0, row, diagonal + 1] = 1.0
    else:
        image[0, max(1, center - 3) : min(image.shape[-1], center + 3), max(1, center - 3)] = 1.0
        image[
            0,
            max(1, center - 3) : min(image.shape[-1], center + 3),
            min(image.shape[-1] - 1, center + 3),
        ] = 1.0
        image[
            0,
            max(1, center - 3),
            max(1, center - 3) : min(image.shape[-1], center + 4),
        ] = 1.0
        image[
            0,
            min(image.shape[-1] - 1, center + 2),
            max(1, center - 3) : min(image.shape[-1], center + 4),
        ] = 1.0


def _dataset(config: dict) -> dict[str, Tensor | str]:
    generator = torch.Generator().manual_seed(config["seed"])
    images = torch.zeros(config["samples"], 1, config["image_size"], config["image_size"])
    labels = torch.arange(config["samples"], dtype=torch.long) % config["classes"]
    offsets = torch.randint(-1, 2, (config["samples"],), generator=generator)
    noise = torch.rand(images.shape, generator=generator) * 0.08
    for index in range(config["samples"]):
        _draw_shape(images[index], int(labels[index]), int(offsets[index]))
    images = (images + noise).clamp(0.0, 1.0)
    permutation = torch.randperm(config["samples"], generator=generator)
    train_count = int(config["samples"] * config["train_fraction"])
    validation_count = int(config["samples"] * config["validation_fraction"])
    train = permutation[:train_count]
    validation = permutation[train_count : train_count + validation_count]
    test = permutation[train_count + validation_count :]
    payload = {
        "images": images.tolist(),
        "labels": labels.tolist(),
        "train": train.tolist(),
        "validation": validation.tolist(),
        "test": test.tolist(),
    }
    dataset_hash = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return {
        "images": images,
        "labels": labels,
        "train": train,
        "validation": validation,
        "test": test,
        "dataset_hash": dataset_hash,
    }


class TinyVisionTransformer(nn.Module):
    def __init__(self, config: dict) -> None:
        super().__init__()
        patches_per_side = config["image_size"] // config["patch_size"]
        patch_count = patches_per_side * patches_per_side
        self.patch_embedding = nn.Conv2d(
            1, config["embedding_dim"], config["patch_size"], config["patch_size"]
        )
        self.class_token = nn.Parameter(torch.zeros(1, 1, config["embedding_dim"]))
        self.position_embedding = nn.Parameter(
            torch.zeros(1, patch_count + 1, config["embedding_dim"])
        )
        layer = nn.TransformerEncoderLayer(
            d_model=config["embedding_dim"],
            nhead=config["attention_heads"],
            dim_feedforward=config["feedforward_dim"],
            dropout=0.0,
            batch_first=True,
            norm_first=False,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=config["layers"])
        self.norm = nn.LayerNorm(config["embedding_dim"])
        self.classifier = nn.Linear(config["embedding_dim"], config["classes"])

    def forward(self, images: Tensor) -> Tensor:
        patches = self.patch_embedding(images).flatten(2).transpose(1, 2)
        class_tokens = self.class_token.expand(images.shape[0], -1, -1)
        hidden = torch.cat((class_tokens, patches), dim=1) + self.position_embedding
        return self.classifier(self.norm(self.encoder(hidden)[:, 0]))

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())


def data_verify(config_path: Path, root: Path | None = None) -> dict:
    config = load_vision_config(config_path)
    if config["id"] == "vision-v2":
        return data_verify_v2(config, config_path, root or Path.cwd())
    data = _dataset(config)
    return {
        "dataset": "procedural-shapes-v1",
        "external_download": False,
        "license": "original procedural data; no third-party image artifacts",
        "dataset_hash": data["dataset_hash"],
        "samples": config["samples"],
        "train_samples": len(data["train"]),
        "validation_samples": len(data["validation"]),
        "test_samples": len(data["test"]),
        "class_count": config["classes"],
        "image_shape": list(data["images"].shape[1:]),
        "config_sha256": sha256_file(config_path),
    }


def _evaluate(
    model: TinyVisionTransformer, data: dict, indices: Tensor, device: torch.device
) -> dict:
    model.eval()
    images = data["images"][indices].to(device)
    labels = data["labels"][indices].to(device)
    with torch.no_grad():
        logits = model(images)
        loss = nn.functional.cross_entropy(logits, labels)
    return {
        "loss": float(loss.cpu()),
        "accuracy": float(logits.argmax(dim=1).eq(labels).float().mean().cpu()),
    }


def train_vision(config_path: Path, root: Path) -> dict:
    config = load_vision_config(config_path)
    if config["id"] == "vision-v2":
        return train_vision_v2(config, root)
    _seed(config["seed"])
    data = _dataset(config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TinyVisionTransformer(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])
    losses = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    model.train()
    for step in range(config["training_steps"]):
        selection = data["train"][(step * config["batch_size"]) % len(data["train"]) :]
        if len(selection) < config["batch_size"]:
            selection = torch.cat(
                (selection, data["train"][: config["batch_size"] - len(selection)])
            )
        images = data["images"][selection].to(device)
        labels = data["labels"][selection].to(device)
        logits = model(images)
        loss = nn.functional.cross_entropy(logits, labels)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    validation = _evaluate(model, data, data["validation"], device)
    output = root / config["output_dir"]
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output / "checkpoint.pt"
    save_checkpoint(
        {"config": config, "dataset_hash": data["dataset_hash"], "state_dict": model.state_dict()},
        checkpoint_path,
    )
    return {
        "experiment": config["id"],
        "initialization": config["initialization"],
        "device": str(device),
        "dataset_hash": data["dataset_hash"],
        "train_samples": len(data["train"]),
        "validation_samples": len(data["validation"]),
        "test_samples": len(data["test"]),
        "parameter_count": model.parameter_count(),
        "start_loss": losses[0],
        "final_loss": losses[-1],
        "validation_loss": validation["loss"],
        "validation_accuracy": validation["accuracy"],
        "training_steps": config["training_steps"],
        "images_per_second": (
            config["training_steps"] * config["batch_size"] / max(elapsed, 1e-9)
        ),
        "peak_memory_bytes": (
            torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
        ),
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256_file(checkpoint_path),
    }


def evaluate_vision(config_path: Path, root: Path, split: str = "validation") -> dict:
    if split not in {"validation", "test"}:
        raise VisionError("vision evaluation split must be validation or test")
    config = load_vision_config(config_path)
    if config["id"] == "vision-v2":
        return evaluate_vision_v2(config, root, split)
    data = _dataset(config)
    checkpoint_path = root / config["output_dir"] / "checkpoint.pt"
    if not checkpoint_path.is_file():
        raise VisionError(f"vision checkpoint does not exist: {checkpoint_path}")
    checkpoint = verify_and_load_checkpoint(checkpoint_path, map_location="cpu")
    if checkpoint["dataset_hash"] != data["dataset_hash"]:
        raise VisionError("vision checkpoint dataset hash does not match config")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TinyVisionTransformer(config).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    metrics = _evaluate(model, data, data[split], device)
    return {
        "split": split,
        "dataset_hash": data["dataset_hash"],
        "parameter_count": model.parameter_count(),
        "loss": metrics["loss"],
        "accuracy": metrics["accuracy"],
        "checkpoint_sha256": sha256_file(checkpoint_path),
    }


# ---------------------------------------------------------------------------
# Stage 3 Remediation (P20-v2): Scratch ConvStemViT on Fashion-MNIST
# ---------------------------------------------------------------------------


class ConvStemViT(nn.Module):
    """Scratch Pre-LN Conv-Stem Vision Transformer supporting 28x28 and 56x56 inputs."""

    def __init__(self, config: dict) -> None:
        super().__init__()
        dim = int(config.get("embedding_dim", config.get("encoder_dim", 128)))
        image_size = int(config.get("image_size", config.get("scene_size", 28)))
        if image_size not in {28, 56}:
            raise VisionError(f"ConvStemViT expects image_size 28 or 56, got {image_size}")
        stem_layers: list[nn.Module] = [
            nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
        ]
        if image_size == 56:
            stem_layers.extend(
                [
                    nn.Conv2d(32, 48, kernel_size=3, stride=2, padding=1, bias=False),
                    nn.GroupNorm(8, 48),
                    nn.GELU(),
                    nn.Conv2d(48, 64, kernel_size=3, stride=2, padding=1, bias=False),
                ]
            )
        else:
            stem_layers.append(
                nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False)
            )
        stem_layers.extend(
            [
                nn.GroupNorm(8, 64),
                nn.GELU(),
                nn.Conv2d(64, dim, kernel_size=2, stride=2),
            ]
        )
        self.stem = nn.Sequential(*stem_layers)
        self.patch_count = 49  # 7x7 spatial grid for both 28x28 and 56x56
        self.class_token = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.position_embedding = nn.Parameter(torch.randn(1, self.patch_count + 1, dim) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=int(config.get("attention_heads", 4)),
            dim_feedforward=int(config.get("feedforward_dim", dim * 2)),
            dropout=float(config.get("dropout", 0.1)),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        num_layers = int(config.get("layers", config.get("vision_layers", 4)))
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=num_layers, enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(dim)
        out_classes = int(config.get("classes", config.get("shared_dim", 10)))
        self.classifier = nn.Linear(dim, out_classes)

    def encode_features(self, images: Tensor) -> tuple[Tensor, Tensor]:
        patches = self.stem(images).flatten(2).transpose(1, 2)
        cls = self.class_token.expand(images.shape[0], -1, -1)
        tokens = torch.cat((cls, patches), dim=1) + self.position_embedding
        encoded = self.norm(self.encoder(tokens))
        return encoded[:, 0], encoded[:, 1:]

    def forward(self, images: Tensor) -> Tensor:
        cls_feat, _ = self.encode_features(images)
        return self.classifier(cls_feat)

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())


class LinearPixelProbe(nn.Module):
    """Empirical linear pixel baseline on flattened normalized images."""

    def __init__(self, image_size: int = 28, classes: int = 10) -> None:
        super().__init__()
        self.linear = nn.Linear(image_size * image_size, classes)

    def forward(self, images: Tensor) -> Tensor:
        return self.linear(images.flatten(1))

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())


def _normalize_images(raw_uint8: Any) -> Tensor:
    tensor = torch.from_numpy(raw_uint8).to(torch.float32).unsqueeze(1)
    return (tensor / 255.0 - 0.5) / 0.5


def _augment_vision_batch(images: Tensor, generator: torch.Generator) -> Tensor:
    """Train-only seeded horizontal flip and 2-pixel padded random crop."""
    b, _, h, w = images.shape
    flip_mask = torch.rand(b, generator=generator) < 0.5
    out = images.clone()
    out[flip_mask] = torch.flip(out[flip_mask], dims=[3])
    padded = nn.functional.pad(out, (2, 2, 2, 2), mode="constant", value=-1.0)
    ys = torch.randint(0, 5, (b,), generator=generator)
    xs = torch.randint(0, 5, (b,), generator=generator)
    cropped = torch.empty_like(out)
    for idx in range(b):
        y = int(ys[idx].item())
        x = int(xs[idx].item())
        cropped[idx] = padded[idx, :, y : y + h, x : x + w]
    return cropped


def data_verify_v2(config: dict, config_path: Path, root: Path) -> dict:
    manifest_path = root / config["dataset_manifest"]
    split_counts: dict[str, int] = {}
    hashes: dict[str, str] = {}
    manifest_sha = ""
    for split_name in ("train", "validation", "validation_cal", "validation_eval", "test"):
        split = load_fashion_mnist_split(manifest_path, root, split_name)
        split_counts[split_name] = int(len(split["labels"]))
        hashes[split_name] = split["split_sha256"]
        manifest_sha = split["manifest_sha256"]
    return {
        "dataset": "fashion-mnist-v1",
        "license": "MIT",
        "manifest": config["dataset_manifest"],
        "manifest_sha256": manifest_sha,
        "split_counts": split_counts,
        "split_hashes": hashes,
        "config_sha256": sha256_file(config_path),
    }


def _evaluate_vision_v2_model(
    model: nn.Module,
    images: Tensor,
    labels: Tensor,
    device: torch.device,
    *,
    batch_size: int = 256,
) -> dict[str, Any]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_items = 0
    confs: list[float] = []
    correct_flags: list[int] = []
    preds_all: list[int] = []
    with torch.no_grad():
        for start in range(0, len(labels), batch_size):
            xb = images[start : start + batch_size].to(device)
            yb = labels[start : start + batch_size].to(device)
            logits = model(xb)
            loss = nn.functional.cross_entropy(logits, yb, reduction="sum")
            probs = torch.softmax(logits, dim=-1)
            max_probs, preds = probs.max(dim=-1)
            hits = preds.eq(yb)
            total_loss += float(loss.cpu())
            total_correct += int(hits.sum().cpu())
            total_items += int(len(yb))
            confs.extend(max_probs.cpu().tolist())
            correct_flags.extend(hits.to(torch.int64).cpu().tolist())
            preds_all.extend(preds.cpu().tolist())
    return {
        "loss": total_loss / max(1, total_items),
        "accuracy": total_correct / max(1, total_items),
        "confidences": confs,
        "correct_flags": correct_flags,
        "predictions": preds_all,
    }


def train_vision_v2(config: dict, root: Path) -> dict:
    seed = int(config["seed"])
    _seed(seed)
    manifest_path = root / config["dataset_manifest"]
    train_data = load_fashion_mnist_split(manifest_path, root, "train")
    val_cal = load_fashion_mnist_split(manifest_path, root, "validation_cal")
    val_eval = load_fashion_mnist_split(manifest_path, root, "validation_eval")

    train_x = _normalize_images(train_data["images"])
    train_y = torch.from_numpy(train_data["labels"]).to(torch.long)
    cal_x = _normalize_images(val_cal["images"])
    cal_y = torch.from_numpy(val_cal["labels"]).to(torch.long)
    eval_x = _normalize_images(val_eval["images"])
    eval_y = torch.from_numpy(val_eval["labels"]).to(torch.long)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ConvStemViT(config).to(device)
    probe = LinearPixelProbe(int(config["image_size"]), int(config["classes"])).to(device)

    epochs = int(config["epochs"])
    batch_size = min(int(config["batch_size"]), max(1, len(train_y)))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config.get("weight_decay", 0.01)),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    aug_gen = torch.Generator().manual_seed(seed + 11)
    perm_gen = torch.Generator().manual_seed(seed + 13)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    losses: list[float] = []
    images_seen = 0
    for _ in range(epochs):
        model.train()
        order = torch.randperm(len(train_y), generator=perm_gen)
        epoch_loss = 0.0
        batches = 0
        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size]
            xb = _augment_vision_batch(train_x[idx], aug_gen).to(device)
            yb = train_y[idx].to(device)
            logits = model(xb)
            loss = nn.functional.cross_entropy(logits, yb)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.detach().cpu())
            batches += 1
            images_seen += int(len(idx))
        scheduler.step()
        losses.append(epoch_loss / max(1, batches))

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    peak_mem = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0

    # Train empirical LinearPixelProbe baseline strictly on TRAIN
    probe_epochs = int(config.get("probe_epochs", 15))
    probe_opt = torch.optim.AdamW(probe.parameters(), lr=3e-3, weight_decay=1e-4)
    for _ in range(probe_epochs):
        probe.train()
        order = torch.randperm(len(train_y), generator=perm_gen)
        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size]
            xb = train_x[idx].to(device)
            yb = train_y[idx].to(device)
            loss = nn.functional.cross_entropy(probe(xb), yb)
            probe_opt.zero_grad(set_to_none=True)
            loss.backward()
            probe_opt.step()

    output = root / config["output_dir"]
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output / "checkpoint.pt"
    probe_path = output / "probe.pt"
    ckpt_sha = save_checkpoint(
        {
            "config": config,
            "dataset_manifest_sha256": train_data["manifest_sha256"],
            "state_dict": model.state_dict(),
        },
        checkpoint_path,
    )
    probe_sha = save_checkpoint(
        {
            "config": config,
            "dataset_manifest_sha256": train_data["manifest_sha256"],
            "state_dict": probe.state_dict(),
        },
        probe_path,
    )

    # Fit held-out calibrator strictly on validation_cal and evaluate on disjoint validation_eval
    cal_out = _evaluate_vision_v2_model(model, cal_x, cal_y, device, batch_size=batch_size)
    eval_out = _evaluate_vision_v2_model(model, eval_x, eval_y, device, batch_size=batch_size)
    best_method, fitted_params, method_metrics = _fit_and_eval_methods(
        cal_out["confidences"],
        cal_out["correct_flags"],
        eval_out["confidences"],
        eval_out["correct_flags"],
        ("temperature", "logistic", "isotonic"),
    )
    cal_artifact = {
        "schema_version": "3.0",
        "expert_id": "vision-v2",
        "selected_method": best_method,
        "fitted_params": fitted_params[best_method],
        "all_fitted_params": fitted_params,
        "held_out_metrics": method_metrics[best_method],
        "validation_cal_samples": len(cal_y),
        "validation_eval_samples": len(eval_y),
    }
    cal_sha = save_calibrator_artifact(cal_artifact, output / "calibrator.json")

    val_summary = evaluate_vision_v2(config, root, "validation")
    metadata = {
        "experiment": config["id"],
        "architecture": config["architecture"],
        "initialization": config["initialization"],
        "device": str(device),
        "seed": seed,
        "dataset_manifest": config["dataset_manifest"],
        "dataset_manifest_sha256": train_data["manifest_sha256"],
        "train_samples": int(len(train_y)),
        "validation_samples": int(val_summary["samples"]),
        "parameter_count": model.parameter_count(),
        "probe_parameter_count": probe.parameter_count(),
        "epochs": epochs,
        "start_loss": losses[0],
        "final_loss": losses[-1],
        "images_per_second": images_seen / max(elapsed, 1e-9),
        "peak_memory_bytes": peak_mem,
        "validation_accuracy": val_summary["accuracy"],
        "validation_probe_accuracy": val_summary["linear_probe_accuracy"],
        "calibration_method": best_method,
        "validation_eval_ece": method_metrics[best_method]["ece"],
        "validation_eval_brier": method_metrics[best_method]["brier"],
        "calibrator_sha256": cal_sha,
        "probe_sha256": probe_sha,
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": ckpt_sha,
    }
    (output / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8"
    )
    return metadata


def evaluate_vision_v2(config: dict, root: Path, split: str = "validation") -> dict:
    if split not in {"validation", "test"}:
        raise VisionError("vision evaluation split must be validation or test")
    manifest_path = root / config["dataset_manifest"]
    train_data = load_fashion_mnist_split(manifest_path, root, "train")
    eval_data = load_fashion_mnist_split(manifest_path, root, split)

    output = root / config["output_dir"]
    checkpoint_path = output / "checkpoint.pt"
    probe_path = output / "probe.pt"
    if not checkpoint_path.is_file() or not probe_path.is_file():
        raise VisionError(f"vision-v2 checkpoints missing under {output}")

    checkpoint = verify_and_load_checkpoint(checkpoint_path, map_location="cpu")
    probe_ckpt = verify_and_load_checkpoint(probe_path, map_location="cpu")
    if checkpoint.get("dataset_manifest_sha256") != eval_data["manifest_sha256"]:
        raise VisionError("vision checkpoint dataset manifest hash does not match")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ConvStemViT(config).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    probe = LinearPixelProbe(int(config["image_size"]), int(config["classes"])).to(device)
    probe.load_state_dict(probe_ckpt["state_dict"])

    eval_x = _normalize_images(eval_data["images"])
    eval_y = torch.from_numpy(eval_data["labels"]).to(torch.long)
    batch_size = int(config.get("batch_size", 256))

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    vit_out = _evaluate_vision_v2_model(model, eval_x, eval_y, device, batch_size=batch_size)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    eval_elapsed = time.perf_counter() - started
    eval_peak_mem = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0

    probe_out = _evaluate_vision_v2_model(probe, eval_x, eval_y, device, batch_size=batch_size)

    train_y = torch.from_numpy(train_data["labels"]).to(torch.long)
    classes = int(config["classes"])
    majority_class = int(torch.bincount(train_y, minlength=classes).argmax().item())
    majority_acc = float(eval_y.eq(majority_class).float().mean().item())
    seed_offset = 31 if split == "validation" else 41
    rand_gen = torch.Generator().manual_seed(int(config["seed"]) + seed_offset)
    rand_preds = torch.randint(classes, (len(eval_y),), generator=rand_gen)
    random_acc = float(rand_preds.eq(eval_y).float().mean().item())

    # Held-out calibration score reporting
    cal_target = (
        load_fashion_mnist_split(manifest_path, root, "validation_eval")
        if split == "validation"
        else eval_data
    )
    cal_target_out = (
        _evaluate_vision_v2_model(
            model,
            _normalize_images(cal_target["images"]),
            torch.from_numpy(cal_target["labels"]).to(torch.long),
            device,
            batch_size=batch_size,
        )
        if split == "validation"
        else vit_out
    )
    raw_cal = calibration_metrics(cal_target_out["confidences"], cal_target_out["correct_flags"])
    cal_metrics_out = dict(raw_cal)
    calibrator_path = output / "calibrator.json"
    if calibrator_path.is_file():
        cal_art = load_calibrator_artifact(calibrator_path)
        cal_confs = [apply_calibrator_score(cal_art, c) for c in cal_target_out["confidences"]]
        cal_metrics_out = calibration_metrics(cal_confs, cal_target_out["correct_flags"])

    # Top confusion pairs for failure analysis
    class_names = eval_data.get("class_names", list(FASHION_MNIST_CLASSES))
    confusions: Counter[tuple[str, str]] = Counter()
    for truth, pred in zip(eval_y.tolist(), vit_out["predictions"], strict=True):
        if truth != pred:
            confusions[(class_names[truth], class_names[pred])] += 1
    top_confusions = [
        {"true": t, "predicted": p, "count": cnt} for (t, p), cnt in confusions.most_common(5)
    ]

    return {
        "experiment": config["id"],
        "split": split,
        "samples": int(len(eval_y)),
        "dataset_manifest_sha256": eval_data["manifest_sha256"],
        "split_sha256": eval_data["split_sha256"],
        "parameter_count": model.parameter_count(),
        "probe_parameter_count": probe.parameter_count(),
        "loss": vit_out["loss"],
        "accuracy": vit_out["accuracy"],
        "linear_probe_loss": probe_out["loss"],
        "linear_probe_accuracy": probe_out["accuracy"],
        "majority_baseline_accuracy": majority_acc,
        "random_baseline_accuracy": random_acc,
        "delta_vs_linear_probe": vit_out["accuracy"] - probe_out["accuracy"],
        "raw_ece": raw_cal["ece"],
        "raw_brier": raw_cal["brier"],
        "calibrated_ece": cal_metrics_out["ece"],
        "calibrated_brier": cal_metrics_out["brier"],
        "eval_images_per_second": len(eval_y) / max(eval_elapsed, 1e-9),
        "peak_memory_bytes": eval_peak_mem,
        "top_confusions": top_confusions,
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "probe_sha256": sha256_file(probe_path),
    }
