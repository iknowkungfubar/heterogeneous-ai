from __future__ import annotations

import hashlib
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import torch
import yaml
from torch import Tensor, nn

from hai.common.checkpoints import save_checkpoint, verify_and_load_checkpoint
from hai.data.pipeline import load_fashion_mnist_split, sha256_file
from hai.decoding.pda import load_or_build_bpe_assets
from hai.models.vision import ConvStemViT
from hai.models.vision import _dataset as vision_dataset


class MultimodalError(ValueError):
    """Raised when image-text alignment provenance or evaluation is invalid."""


CAPTIONS = (
    "a horizontal bar",
    "a vertical bar",
    "a diagonal line",
    "a square",
)


def load_multimodal_config(path: Path) -> dict:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or config.get("id") not in {"image-text-v1", "image-text-v2"}:
        raise MultimodalError("multimodal config must declare image-text-v1 or image-text-v2")
    if config.get("initialization") != "random":
        raise MultimodalError("multimodal encoders must explicitly request random initialization")
    return config


def _seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _tokens(text: str) -> list[str]:
    return text.lower().split()


def _paired_data(config: dict) -> dict:
    vision_config = yaml.safe_load(
        (Path(__file__).resolve().parents[3] / "configs/models/vision.yaml").read_text(
            encoding="utf-8"
        )
    )
    vision_config.update(
        {"seed": config["seed"], "samples": config["samples"]}
    )
    data = vision_dataset(vision_config)
    labels = data["labels"]
    captions = [CAPTIONS[int(label)] for label in labels]
    train_text = [captions[int(index)] for index in data["train"]]
    vocabulary = {"<unk>": 0}
    for caption in train_text:
        for token in _tokens(caption):
            if token not in vocabulary:
                vocabulary[token] = len(vocabulary)
    token_rows = [
        [vocabulary.get(token, 0) for token in _tokens(caption)] for caption in captions
    ]
    text_width = max(len(row) for row in token_rows)
    text_ids = torch.tensor(
        [row + [0] * (text_width - len(row)) for row in token_rows], dtype=torch.long
    )
    payload = {
        "vision_hash": data["dataset_hash"],
        "captions": captions,
        "vocabulary": vocabulary,
        "train": data["train"].tolist(),
        "validation": data["validation"].tolist(),
        "test": data["test"].tolist(),
    }
    alignment_hash = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return {
        **data,
        "captions": captions,
        "text_ids": text_ids,
        "vocabulary": vocabulary,
        "alignment_hash": alignment_hash,
    }


class ImageEncoder(nn.Module):
    def __init__(self, config: dict) -> None:
        super().__init__()
        self.patch = nn.Conv2d(1, config["encoder_dim"], config["patch_size"], config["patch_size"])
        self.projection = nn.Linear(config["encoder_dim"], config["shared_dim"])

    def forward(self, images: Tensor) -> Tensor:
        features = self.patch(images).flatten(2).mean(dim=2)
        return nn.functional.normalize(self.projection(features), dim=1)


class TextEncoder(nn.Module):
    def __init__(self, config: dict, vocabulary_size: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocabulary_size, config["encoder_dim"])
        self.projection = nn.Linear(config["encoder_dim"], config["shared_dim"])

    def forward(self, tokens: Tensor) -> Tensor:
        features = self.embedding(tokens).mean(dim=1)
        return nn.functional.normalize(self.projection(features), dim=1)


class ImageTextModel(nn.Module):
    def __init__(self, config: dict, vocabulary_size: int) -> None:
        super().__init__()
        self.image = ImageEncoder(config)
        self.text = TextEncoder(config, vocabulary_size)
        self.logit_scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, images: Tensor, tokens: Tensor) -> tuple[Tensor, Tensor]:
        return self.image(images), self.text(tokens)

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())


def _class_aware_loss(image_embeddings: Tensor, text_embeddings: Tensor, labels: Tensor) -> Tensor:
    logits = image_embeddings @ text_embeddings.T * 10.0
    positive = labels[:, None].eq(labels[None, :])
    image_loss = -(
        torch.logsumexp(logits.masked_fill(~positive, float("-inf")), dim=1)
        - torch.logsumexp(logits, dim=1)
    ).mean()
    text_loss = -(
        torch.logsumexp(logits.T.masked_fill(~positive.T, float("-inf")), dim=1)
        - torch.logsumexp(logits.T, dim=1)
    ).mean()
    return (image_loss + text_loss) / 2


def _pad_text(text_ids: Tensor, indices: Tensor, device: torch.device) -> Tensor:
    values = [text_ids[int(index)] for index in indices]
    width = max(len(value) for value in values)
    return torch.stack(
        [torch.cat((value, torch.zeros(width - len(value), dtype=torch.long))) for value in values]
    ).to(device)


def data_verify(config_path: Path, root: Path | None = None) -> dict:
    config = load_multimodal_config(config_path)
    if config["id"] == "image-text-v2":
        return data_verify_v2(config, config_path, root or Path.cwd())
    data = _paired_data(config)
    return {
        "dataset": "procedural-shapes-v1-with-captions",
        "alignment_hash": data["alignment_hash"],
        "image_dataset_hash": data["dataset_hash"],
        "vocabulary_size": len(data["vocabulary"]),
        "train_pairs": len(data["train"]),
        "validation_pairs": len(data["validation"]),
        "test_pairs": len(data["test"]),
        "leakage_resistant_split": True,
        "external_download": False,
        "config_sha256": sha256_file(config_path),
    }


def _embeddings(
    model: ImageTextModel, data: dict, indices: Tensor, device: torch.device
) -> tuple[Tensor, Tensor]:
    with torch.no_grad():
        images = data["images"][indices].to(device)
        texts = _pad_text(data["text_ids"], indices, device)
        return model.image(images), model.text(texts)


def _retrieval(
    image_embeddings: Tensor, text_embeddings: Tensor, labels: Tensor, seed: int
) -> dict:
    similarity = image_embeddings @ text_embeddings.T
    metrics = {}
    for direction, scores in (("image_to_text", similarity), ("text_to_image", similarity.T)):
        ranks = scores.argsort(dim=1, descending=True)
        hits = labels[ranks].eq(labels[:, None])
        values = {}
        for k in (1, 5, 10):
            values[f"recall_at_{k}"] = float(hits[:, :k].any(dim=1).float().mean())
        first = hits.float().argmax(dim=1)
        values["mrr"] = float((1.0 / (first + 1)).mean())
        metrics[direction] = values
    generator = torch.Generator().manual_seed(seed)
    random_ranks = torch.argsort(
        torch.rand(similarity.shape, generator=generator), dim=1, descending=True
    )
    random_hits = labels[random_ranks].eq(labels[:, None])
    metrics["random"] = {
        f"recall_at_{k}": float(random_hits[:, :k].any(dim=1).float().mean())
        for k in (1, 5, 10)
    }
    return metrics


def train_alignment(config_path: Path, root: Path) -> dict:
    config = load_multimodal_config(config_path)
    if config["id"] == "image-text-v2":
        return train_alignment_v2(config, root)
    _seed(config["seed"])
    data = _paired_data(config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ImageTextModel(config, len(data["vocabulary"])).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])
    losses = []
    for step in range(config["training_steps"]):
        start = (step * config["batch_size"]) % len(data["train"])
        indices = data["train"][start : start + config["batch_size"]]
        if len(indices) < config["batch_size"]:
            indices = torch.cat((indices, data["train"][: config["batch_size"] - len(indices)]))
        images = data["images"][indices].to(device)
        texts = _pad_text(data["text_ids"], indices, device)
        labels = data["labels"][indices].to(device)
        image_embeddings, text_embeddings = model(images, texts)
        loss = _class_aware_loss(image_embeddings, text_embeddings, labels)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    output = root / config["output_dir"]
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output / "checkpoint.pt"
    save_checkpoint(
        {
            "config": config,
            "alignment_hash": data["alignment_hash"],
            "vocabulary": data["vocabulary"],
            "state_dict": model.state_dict(),
        },
        checkpoint_path,
    )
    image_embeddings, text_embeddings = _embeddings(model, data, data["validation"], device)
    metrics = _retrieval(
        image_embeddings,
        text_embeddings,
        data["labels"][data["validation"]].to(device),
        config["seed"],
    )
    return {
        "experiment": config["id"],
        "device": str(device),
        "initialization": config["initialization"],
        "alignment_hash": data["alignment_hash"],
        "training_steps": config["training_steps"],
        "parameter_count": model.parameter_count(),
        "start_loss": losses[0],
        "final_loss": losses[-1],
        "validation_pairs": len(data["validation"]),
        "validation_retrieval": metrics,
        "checkpoint_sha256": sha256_file(checkpoint_path),
    }


def evaluate_alignment(
    config_path: Path, root: Path, directions: str, split: str = "validation"
) -> dict:
    config = load_multimodal_config(config_path)
    if config["id"] == "image-text-v2":
        return evaluate_alignment_v2(config, root, directions, split)
    data = _paired_data(config)
    checkpoint_path = root / config["output_dir"] / "checkpoint.pt"
    if not checkpoint_path.is_file():
        raise MultimodalError(f"alignment checkpoint does not exist: {checkpoint_path}")
    checkpoint = verify_and_load_checkpoint(checkpoint_path, map_location="cpu")
    if checkpoint["alignment_hash"] != data["alignment_hash"]:
        raise MultimodalError("alignment checkpoint hash does not match paired data")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ImageTextModel(config, len(data["vocabulary"])).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    image_embeddings, text_embeddings = _embeddings(model, data, data["validation"], device)
    metrics = _retrieval(
        image_embeddings,
        text_embeddings,
        data["labels"][data["validation"]].to(device),
        config["seed"],
    )
    selected = [direction.strip() for direction in directions.split(",") if direction.strip()]
    if not set(selected).issubset({"image-to-text", "text-to-image"}):
        raise MultimodalError("directions must contain image-to-text and/or text-to-image")
    return {
        "directions": selected,
        "alignment_hash": data["alignment_hash"],
        "validation_pairs": len(data["validation"]),
        "retrieval": {
            direction.replace("-", "_"): metrics[direction.replace("-", "_")]
            for direction in selected
        },
        "random_baseline": metrics["random"],
        "checkpoint_sha256": sha256_file(checkpoint_path),
    }


# ---------------------------------------------------------------------------
# Stage 3 Remediation (P21-v2): Exact Scene-Instance Image-Text Alignment
# ---------------------------------------------------------------------------


_SCENE_TEMPLATES = (
    "top left shows {n0}, top right shows {n1}, bottom left shows {n2}, bottom right shows {n3}.",
    "upper left {n0} beside upper right {n1}; lower left {n2} next to lower right {n3}.",
    (
        "a 2x2 grid with {n0} at top-left, {n1} at top-right, "
        "{n2} at bottom-left, {n3} at bottom-right."
    ),
    "upper row: {n0} left and {n1} right; lower row: {n2} left and {n3} right.",
)


def _format_scene_caption(names: tuple[str, str, str, str], template_idx: int) -> str:
    n0, n1, n2, n3 = names
    return _SCENE_TEMPLATES[template_idx % len(_SCENE_TEMPLATES)].format(
        n0=n0, n1=n1, n2=n2, n3=n3
    )


def _build_scene_splits(config: dict, root: Path) -> dict[str, Any]:
    manifest_path = root / config["dataset_manifest"]
    tok_path = root / config["tokenizer_path"]
    tokenizer, _, used_canonical = load_or_build_bpe_assets(tok_path)
    vocab_size = int(tokenizer.get_vocab_size())
    pad_id = int(tokenizer.token_to_id("<pad>") or 0)
    max_len = int(config["max_text_tokens"])
    seed = int(config["seed"])

    counts = {
        "train": int(config["train_scenes"]),
        "validation": int(config["validation_scenes"]),
        "test": int(config["test_scenes"]),
    }

    digest = hashlib.sha256()
    splits: dict[str, dict[str, Any]] = {}
    manifest_sha = ""

    for split_offset, (split_name, scene_count) in enumerate(counts.items()):
        split_raw = load_fashion_mnist_split(manifest_path, root, split_name)
        manifest_sha = split_raw["manifest_sha256"]
        class_names = split_raw["class_names"]
        raw_imgs = split_raw["images"]
        raw_lbls = split_raw["labels"]

        by_class: dict[int, list[int]] = {}
        for idx, lbl in enumerate(raw_lbls.tolist()):
            by_class.setdefault(int(lbl), []).append(idx)
        avail = sorted(by_class)
        if len(avail) < 4:
            raise MultimodalError(f"need >= 4 classes in {split_name} to build 2x2 scenes")

        rng = random.Random(seed + split_offset * 97)
        unique_required = split_name in {"validation", "test"}
        max_unique = math.perm(len(avail), 4)
        if unique_required and scene_count > max_unique:
            raise MultimodalError(
                f"requested {scene_count} unique 4-class scenes exceeds {max_unique}"
            )

        used_tuples: set[tuple[int, int, int, int]] = set()
        scenes = torch.empty((scene_count, 1, 56, 56), dtype=torch.float32)
        token_ids = torch.full((scene_count, max_len), pad_id, dtype=torch.long)
        attn_masks = torch.zeros((scene_count, max_len), dtype=torch.bool)
        captions: list[str] = []
        tuples_list: list[tuple[int, int, int, int]] = []

        for s_idx in range(scene_count):
            while True:
                chosen = tuple(rng.sample(avail, 4))
                if not unique_required or chosen not in used_tuples:
                    used_tuples.add(chosen)
                    break
            tuples_list.append(chosen)
            q_imgs = [
                torch.from_numpy(raw_imgs[rng.choice(by_class[cls])]).to(torch.float32)
                for cls in chosen
            ]
            norm_q = [(img / 255.0 - 0.5) / 0.5 for img in q_imgs]
            scenes[s_idx, 0, :28, :28] = norm_q[0]
            scenes[s_idx, 0, :28, 28:] = norm_q[1]
            scenes[s_idx, 0, 28:, :28] = norm_q[2]
            scenes[s_idx, 0, 28:, 28:] = norm_q[3]

            names = tuple(class_names[c] for c in chosen)
            caption = _format_scene_caption(names, s_idx)  # type: ignore[arg-type]
            captions.append(caption)
            enc = tokenizer.encode(caption).ids[:max_len]
            if not enc:
                enc = [pad_id]
            token_ids[s_idx, : len(enc)] = torch.tensor(enc, dtype=torch.long)
            attn_masks[s_idx, : len(enc)] = True

        digest.update(split_raw["split_sha256"].encode("utf-8"))
        digest.update(json.dumps(captions).encode("utf-8"))
        splits[split_name] = {
            "images": scenes,
            "token_ids": token_ids,
            "attention_mask": attn_masks,
            "captions": captions,
            "layouts": tuples_list,
            "unique_layouts": len(set(tuples_list)),
            "split_sha256": split_raw["split_sha256"],
        }

    return {
        "splits": splits,
        "vocab_size": vocab_size,
        "pad_id": pad_id,
        "used_canonical_tokenizer": used_canonical,
        "manifest_sha256": manifest_sha,
        "alignment_hash": digest.hexdigest(),
    }


class SceneImageTextModel(nn.Module):
    """Scratch ConvStemViT + BPE Transformer dual encoder for exact scene retrieval."""

    def __init__(self, config: dict, vocab_size: int, pad_id: int = 0) -> None:
        super().__init__()
        enc_dim = int(config["encoder_dim"])
        shared_dim = int(config["shared_dim"])
        max_tokens = int(config["max_text_tokens"])
        heads = int(config["attention_heads"])
        self.image_encoder = ConvStemViT(
            {
                "image_size": int(config.get("scene_size", 56)),
                "embedding_dim": enc_dim,
                "attention_heads": heads,
                "feedforward_dim": enc_dim * 2,
                "layers": int(config["vision_layers"]),
                "dropout": 0.1,
                "classes": shared_dim,
            }
        )
        self.token_emb = nn.Embedding(vocab_size, enc_dim, padding_idx=pad_id)
        self.pos_emb = nn.Parameter(torch.randn(1, max_tokens, enc_dim) * 0.02)
        t_layer = nn.TransformerEncoderLayer(
            d_model=enc_dim,
            nhead=heads,
            dim_feedforward=enc_dim * 2,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.text_encoder = nn.TransformerEncoder(
            t_layer, num_layers=int(config["text_layers"]), enable_nested_tensor=False
        )
        self.text_norm = nn.LayerNorm(enc_dim)
        self.text_proj = nn.Linear(enc_dim, shared_dim)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(14.0)))

    def encode_image(self, images: Tensor) -> Tensor:
        return nn.functional.normalize(self.image_encoder(images), dim=-1)

    def encode_text(self, token_ids: Tensor, attention_mask: Tensor) -> Tensor:
        seq_len = token_ids.shape[1]
        x = self.token_emb(token_ids) + self.pos_emb[:, :seq_len]
        encoded = self.text_norm(self.text_encoder(x, src_key_padding_mask=~attention_mask))
        weights = attention_mask.unsqueeze(-1).float()
        pooled = (encoded * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
        return nn.functional.normalize(self.text_proj(pooled), dim=-1)

    def forward(
        self, images: Tensor, token_ids: Tensor, attention_mask: Tensor
    ) -> tuple[Tensor, Tensor]:
        return self.encode_image(images), self.encode_text(token_ids, attention_mask)

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())


def _instance_retrieval_metrics(
    img_emb: Tensor, txt_emb: Tensor, seed: int
) -> dict[str, dict[str, float]]:
    similarity = img_emb @ txt_emb.T
    n = int(similarity.shape[0])
    targets = torch.arange(n, device=similarity.device)[:, None]
    metrics: dict[str, dict[str, float]] = {}
    for direction, scores in (("image_to_text", similarity), ("text_to_image", similarity.T)):
        ranks = scores.argsort(dim=1, descending=True)
        hits = ranks.eq(targets)
        vals: dict[str, float] = {}
        for k in (1, 5, 10):
            eff_k = min(k, n)
            vals[f"recall_at_{k}"] = float(hits[:, :eff_k].any(dim=1).float().mean().cpu())
        first = hits.float().argmax(dim=1)
        vals["mrr"] = float((1.0 / (first + 1)).mean().cpu())
        metrics[direction] = vals

    gen = torch.Generator().manual_seed(seed + 77)
    rand_scores = torch.rand((n, n), generator=gen).to(similarity.device)
    rand_ranks = rand_scores.argsort(dim=1, descending=True)
    rand_hits = rand_ranks.eq(targets)
    rand_first = rand_hits.float().argmax(dim=1)
    metrics["random"] = {
        **{
            f"recall_at_{k}": float(rand_hits[:, : min(k, n)].any(dim=1).float().mean().cpu())
            for k in (1, 5, 10)
        },
        "mrr": float((1.0 / (rand_first + 1)).mean().cpu()),
    }
    return metrics


def _encode_scene_split(
    model: SceneImageTextModel, split_data: dict[str, Any], device: torch.device, batch_size: int
) -> tuple[Tensor, Tensor]:
    model.eval()
    imgs_list: list[Tensor] = []
    txts_list: list[Tensor] = []
    n = int(split_data["images"].shape[0])
    with torch.no_grad():
        for start in range(0, n, batch_size):
            xb = split_data["images"][start : start + batch_size].to(device)
            tb = split_data["token_ids"][start : start + batch_size].to(device)
            mb = split_data["attention_mask"][start : start + batch_size].to(device)
            ie, te = model(xb, tb, mb)
            imgs_list.append(ie)
            txts_list.append(te)
    return torch.cat(imgs_list, dim=0), torch.cat(txts_list, dim=0)


def data_verify_v2(config: dict, config_path: Path, root: Path) -> dict:
    data = _build_scene_splits(config, root)
    splits = data["splits"]
    return {
        "dataset": "fashion-mnist-scenes-v2",
        "alignment_hash": data["alignment_hash"],
        "manifest_sha256": data["manifest_sha256"],
        "vocab_size": data["vocab_size"],
        "used_canonical_tokenizer": data["used_canonical_tokenizer"],
        "train_pairs": len(splits["train"]["captions"]),
        "validation_pairs": len(splits["validation"]["captions"]),
        "test_pairs": len(splits["test"]["captions"]),
        "validation_unique_layouts": splits["validation"]["unique_layouts"],
        "test_unique_layouts": splits["test"]["unique_layouts"],
        "source_image_split_isolation": True,
        "config_sha256": sha256_file(config_path),
    }


def train_alignment_v2(config: dict, root: Path) -> dict:
    seed = int(config["seed"])
    _seed(seed)
    data = _build_scene_splits(config, root)
    train_split = data["splits"]["train"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SceneImageTextModel(config, data["vocab_size"], pad_id=data["pad_id"]).to(device)
    epochs = int(config["epochs"])
    batch_size = min(int(config["batch_size"]), max(1, len(train_split["captions"])))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config.get("weight_decay", 0.01)),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    perm_gen = torch.Generator().manual_seed(seed + 19)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    losses: list[float] = []
    n_train = len(train_split["captions"])
    scenes_seen = 0
    for _ in range(epochs):
        model.train()
        order = torch.randperm(n_train, generator=perm_gen)
        epoch_loss = 0.0
        batches = 0
        for start in range(0, n_train, batch_size):
            idx = order[start : start + batch_size]
            if len(idx) < 2:
                continue
            xb = train_split["images"][idx].to(device)
            tb = train_split["token_ids"][idx].to(device)
            mb = train_split["attention_mask"][idx].to(device)
            ie, te = model(xb, tb, mb)
            scale = model.logit_scale.exp().clamp(max=50.0)
            logits = scale * (ie @ te.T)
            targets = torch.arange(len(idx), device=device)
            loss = 0.5 * (
                nn.functional.cross_entropy(logits, targets)
                + nn.functional.cross_entropy(logits.T, targets)
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.detach().cpu())
            batches += 1
            scenes_seen += int(len(idx))
        scheduler.step()
        losses.append(epoch_loss / max(1, batches))

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    peak_mem = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0

    output = root / config["output_dir"]
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output / "checkpoint.pt"
    ckpt_sha = save_checkpoint(
        {
            "config": config,
            "alignment_hash": data["alignment_hash"],
            "vocab_size": data["vocab_size"],
            "pad_id": data["pad_id"],
            "state_dict": model.state_dict(),
        },
        checkpoint_path,
    )

    val_res = evaluate_alignment_v2(
        config, root, "image-to-text,text-to-image", split="validation"
    )
    metadata = {
        "experiment": config["id"],
        "architecture": config["architecture"],
        "initialization": config["initialization"],
        "device": str(device),
        "seed": seed,
        "alignment_hash": data["alignment_hash"],
        "manifest_sha256": data["manifest_sha256"],
        "vocab_size": data["vocab_size"],
        "parameter_count": model.parameter_count(),
        "epochs": epochs,
        "start_loss": losses[0],
        "final_loss": losses[-1],
        "scenes_per_second": scenes_seen / max(elapsed, 1e-9),
        "peak_memory_bytes": peak_mem,
        "validation_pairs": val_res["pairs"],
        "validation_retrieval": val_res["retrieval"],
        "validation_random_baseline": val_res["random_baseline"],
        "checkpoint_sha256": ckpt_sha,
    }
    (output / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8"
    )
    return metadata


def evaluate_alignment_v2(
    config: dict, root: Path, directions: str, split: str = "validation"
) -> dict:
    if split not in {"validation", "test"}:
        raise MultimodalError("alignment evaluation split must be validation or test")
    selected = [d.strip() for d in directions.split(",") if d.strip()]
    if not set(selected).issubset({"image-to-text", "text-to-image"}):
        raise MultimodalError("directions must contain image-to-text and/or text-to-image")

    data = _build_scene_splits(config, root)
    checkpoint_path = root / config["output_dir"] / "checkpoint.pt"
    if not checkpoint_path.is_file():
        raise MultimodalError(f"alignment checkpoint does not exist: {checkpoint_path}")
    checkpoint = verify_and_load_checkpoint(checkpoint_path, map_location="cpu")
    if checkpoint.get("alignment_hash") != data["alignment_hash"]:
        raise MultimodalError("alignment checkpoint hash does not match scene data")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SceneImageTextModel(
        config, int(checkpoint["vocab_size"]), pad_id=int(checkpoint["pad_id"])
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])

    eval_split = data["splits"][split]
    batch_size = int(config.get("batch_size", 128))
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    img_emb, txt_emb = _encode_scene_split(model, eval_split, device, batch_size)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    eval_elapsed = time.perf_counter() - started
    peak_mem = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0

    metrics = _instance_retrieval_metrics(img_emb, txt_emb, int(config["seed"]))
    n_pairs = len(eval_split["captions"])
    return {
        "experiment": config["id"],
        "split": split,
        "directions": selected,
        "pairs": n_pairs,
        "unique_scenes": eval_split["unique_layouts"],
        "unique_scenes_ratio": eval_split["unique_layouts"] / max(1, n_pairs),
        "alignment_hash": data["alignment_hash"],
        "parameter_count": model.parameter_count(),
        "eval_scenes_per_second": n_pairs / max(eval_elapsed, 1e-9),
        "peak_memory_bytes": peak_mem,
        "retrieval": {
            direction.replace("-", "_"): metrics[direction.replace("-", "_")]
            for direction in selected
        },
        "random_baseline": metrics["random"],
        "checkpoint_sha256": sha256_file(checkpoint_path),
    }
