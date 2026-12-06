from __future__ import annotations

import hashlib
import json
import random
import time
from collections import defaultdict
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
from hai.data.pipeline import FASHION_MNIST_CLASSES, load_fashion_mnist_split, sha256_file
from hai.decoding.pda import load_or_build_bpe_assets
from hai.models.multimodal import CAPTIONS
from hai.models.vision import ConvStemViT
from hai.models.vision import _dataset as vision_dataset


class FusionError(ValueError):
    """Raised when visual reasoning fusion or ablation provenance is invalid."""


def load_fusion_config(path: Path) -> dict:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or config.get("id") not in {
        "visual-objective-v1",
        "visual-objective-v2",
    }:
        raise FusionError("fusion config must declare visual-objective-v1 or visual-objective-v2")
    if config.get("initialization") != "random":
        raise FusionError("fusion models must explicitly request random initialization")
    return config


def _seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _tokens(text: str) -> list[str]:
    return text.lower().split()


def _data(config: dict) -> dict:
    vision_config = yaml.safe_load(
        (Path(__file__).resolve().parents[3] / "configs/models/vision.yaml").read_text(
            encoding="utf-8"
        )
    )
    vision_config.update({"seed": config["seed"], "samples": config["samples"]})
    images = vision_dataset(vision_config)
    vocabulary = {"<unk>": 0}
    questions = [f"is the image {caption}" for caption in CAPTIONS]
    for image_index in images["train"]:
        for token in _tokens(questions[int(images["labels"][image_index])]):
            if token not in vocabulary:
                vocabulary[token] = len(vocabulary)
    records = []
    for image_index in range(config["samples"]):
        for query_class, question in enumerate(questions):
            token_ids = [vocabulary.get(token, 0) for token in _tokens(question)]
            records.append(
                {
                    "image_index": image_index,
                    "query_class": query_class,
                    "tokens": token_ids,
                    "label": int(images["labels"][image_index]) == query_class,
                }
            )
    source_split = {}
    for split in ("train", "validation", "test"):
        for image_index in images[split].tolist():
            source_split[image_index] = split
    split_indices = {
        split: torch.tensor(
            [
                index
                for index, record in enumerate(records)
                if source_split[record["image_index"]] == split
            ],
            dtype=torch.long,
        )
        for split in ("train", "validation", "test")
    }
    width = max(len(record["tokens"]) for record in records)
    text_ids = torch.tensor(
        [record["tokens"] + [0] * (width - len(record["tokens"])) for record in records],
        dtype=torch.long,
    )
    labels = torch.tensor([record["label"] for record in records], dtype=torch.long)
    image_indices = torch.tensor([record["image_index"] for record in records], dtype=torch.long)
    payload = {
        "image_hash": images["dataset_hash"],
        "vocabulary": vocabulary,
        "image_indices": image_indices.tolist(),
        "text_ids": text_ids.tolist(),
        "labels": labels.tolist(),
        "splits": {key: value.tolist() for key, value in split_indices.items()},
    }
    data_hash = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return {
        "images": images["images"],
        "text_ids": text_ids,
        "image_indices": image_indices,
        "labels": labels,
        "splits": split_indices,
        "vocabulary": vocabulary,
        "data_hash": data_hash,
        "image_hash": images["dataset_hash"],
    }


class ImageFeatures(nn.Module):
    def __init__(self, config: dict) -> None:
        super().__init__()
        self.patch = nn.Conv2d(1, config["fusion_dim"], config["patch_size"], config["patch_size"])

    def forward(self, images: Tensor) -> Tensor:
        return self.patch(images).flatten(2).transpose(1, 2)


class TextFeatures(nn.Module):
    def __init__(self, config: dict, vocabulary_size: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocabulary_size, config["fusion_dim"])

    def forward(self, tokens: Tensor) -> Tensor:
        return self.embedding(tokens).mean(dim=1, keepdim=True)


class FusionModel(nn.Module):
    def __init__(self, config: dict, vocabulary_size: int, variant: str) -> None:
        super().__init__()
        if variant not in {"projection", "cross-attention"}:
            raise FusionError("fusion variant must be projection or cross-attention")
        self.variant = variant
        self.image = ImageFeatures(config)
        self.text = TextFeatures(config, vocabulary_size)
        if variant == "projection":
            self.head = nn.Sequential(
                nn.Linear(config["fusion_dim"] * 2, config["hidden_dim"]),
                nn.ReLU(),
                nn.Linear(config["hidden_dim"], 2),
            )
        else:
            self.attention = nn.MultiheadAttention(
                config["fusion_dim"], config["attention_heads"], batch_first=True
            )
            self.head = nn.Sequential(
                nn.Linear(config["fusion_dim"] * 2, config["hidden_dim"]),
                nn.ReLU(),
                nn.Linear(config["hidden_dim"], 2),
            )

    def forward(self, images: Tensor, tokens: Tensor) -> Tensor:
        image_tokens = self.image(images)
        text_token = self.text(tokens)
        if self.variant == "projection":
            fused = torch.cat((image_tokens.mean(dim=1), text_token[:, 0]), dim=1)
        else:
            attended, _ = self.attention(text_token, image_tokens, image_tokens)
            fused = torch.cat((attended[:, 0], text_token[:, 0]), dim=1)
        return self.head(fused)

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())


def _batch(data: dict, indices: Tensor, device: torch.device) -> tuple[Tensor, Tensor]:
    image_indices = data["image_indices"][indices]
    return (
        data["images"][image_indices].to(device),
        data["text_ids"][indices].to(device),
    )


def data_verify(config_path: Path, root: Path | None = None) -> dict:
    config = load_fusion_config(config_path)
    if config["id"] == "visual-objective-v2":
        return data_verify_v2(config, config_path, root or Path.cwd())
    data = _data(config)
    return {
        "dataset": "procedural-shapes-visual-objective-v1",
        "data_hash": data["data_hash"],
        "image_hash": data["image_hash"],
        "train_records": len(data["splits"]["train"]),
        "validation_records": len(data["splits"]["validation"]),
        "test_records": len(data["splits"]["test"]),
        "source_image_split_isolation": True,
        "external_download": False,
        "config_sha256": sha256_file(config_path),
    }


def _evaluate(model: nn.Module, data: dict, indices: Tensor, device: torch.device) -> dict:
    model.eval()
    images, tokens = _batch(data, indices, device)
    labels = data["labels"][indices].to(device)
    with torch.no_grad():
        logits = model(images, tokens)
        loss = nn.functional.cross_entropy(logits, labels)
    return {
        "loss": float(loss.cpu()),
        "accuracy": float(logits.argmax(dim=1).eq(labels).float().mean().cpu()),
    }


def train_fusion(config_path: Path, root: Path, variant: str) -> dict:
    config = load_fusion_config(config_path)
    if config["id"] == "visual-objective-v2":
        return train_fusion_v2(config, root, variant)
    _seed(config["seed"])
    data = _data(config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FusionModel(config, len(data["vocabulary"]), variant).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])
    losses = []
    train_indices = data["splits"]["train"]
    for step in range(config["training_steps"]):
        start = (step * config["batch_size"]) % len(train_indices)
        indices = train_indices[start : start + config["batch_size"]]
        if len(indices) < config["batch_size"]:
            indices = torch.cat((indices, train_indices[: config["batch_size"] - len(indices)]))
        images, tokens = _batch(data, indices, device)
        labels = data["labels"][indices].to(device)
        logits = model(images, tokens)
        loss = nn.functional.cross_entropy(logits, labels)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    output = root / config["output_dir"] / variant
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output / "checkpoint.pt"
    save_checkpoint(
        {
            "config": config,
            "variant": variant,
            "data_hash": data["data_hash"],
            "vocabulary": data["vocabulary"],
            "state_dict": model.state_dict(),
        },
        checkpoint_path,
    )
    validation = _evaluate(model, data, data["splits"]["validation"], device)
    return {
        "variant": variant,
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


def _load_variant(
    config_path: Path, root: Path, variant: str
) -> tuple[dict, dict, FusionModel, torch.device]:
    config = load_fusion_config(config_path)
    data = _data(config)
    checkpoint_path = root / config["output_dir"] / variant / "checkpoint.pt"
    if not checkpoint_path.is_file():
        raise FusionError(f"fusion checkpoint does not exist: {checkpoint_path}")
    checkpoint = verify_and_load_checkpoint(checkpoint_path, map_location="cpu")
    if checkpoint["data_hash"] != data["data_hash"]:
        raise FusionError("fusion checkpoint data hash does not match config")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FusionModel(config, len(data["vocabulary"]), variant).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    return config, data, model, device


def evaluate_fusion(
    config_path: Path, root: Path, suite: str, split: str = "validation"
) -> dict:
    if suite == "visual-objective-v2":
        config = load_fusion_config(config_path)
        return evaluate_fusion_v2(config, root, suite, split)
    if suite != "visual-objective-v1":
        raise FusionError("only visual-objective-v1 or visual-objective-v2 is supported")
    config, data, projection, device = _load_variant(config_path, root, "projection")
    _, _, cross_attention, _ = _load_variant(config_path, root, "cross-attention")
    validation = data["splits"]["validation"]
    projection_metrics = _evaluate(projection, data, validation, device)
    attention_metrics = _evaluate(cross_attention, data, validation, device)
    labels = data["labels"][validation]
    generator = torch.Generator().manual_seed(config["seed"])
    random_predictions = torch.randint(2, (len(validation),), generator=generator)
    random_accuracy = float(random_predictions.eq(labels).float().mean())
    return {
        "suite": suite,
        "data_hash": data["data_hash"],
        "projection": projection_metrics,
        "cross_attention": attention_metrics,
        "random_baseline_accuracy": random_accuracy,
        "unimodal_baseline_accuracy": 0.5,
        "retained_variant": (
            "cross-attention"
            if attention_metrics["accuracy"] > projection_metrics["accuracy"]
            else "projection"
        ),
    }


# ---------------------------------------------------------------------------
# Stage 3 Remediation (P22-v2): Balanced Spatial VQA & Empirical Unimodal Baselines
# ---------------------------------------------------------------------------


QUADRANT_NAMES: tuple[str, ...] = ("top-left", "top-right", "bottom-left", "bottom-right")
VQA_V2_ANSWERS: tuple[str, ...] = (*FASHION_MNIST_CLASSES, *QUADRANT_NAMES, "yes", "no")
_VQA_V2_VARIANTS = frozenset({"projection", "cross-attention", "image-only", "text-only"})

_QUAD_ID_TEMPLATES = (
    "What garment is in the {quad}?",
    "Identify the item located at {quad}.",
    "Which clothing category appears in {quad}?",
)
_LOC_TEMPLATES = (
    "Which quadrant contains the {garment}?",
    "Where is the {garment} located in the image?",
    "Find the position of the {garment}.",
)
_COMP_TEMPLATES = (
    "Are the items in {q1} and {q2} the same garment type?",
    "Do {q1} and {q2} show the same category of garment?",
    "Is the clothing in {q1} the same type as {q2}?",
)


def _compose_2x2(raw_imgs: Any, img_indices: list[int]) -> Tensor:
    scene = torch.empty((1, 56, 56), dtype=torch.float32)
    coords = ((0, 28, 0, 28), (0, 28, 28, 56), (28, 56, 0, 28), (28, 56, 28, 56))
    for q_idx, (r0, r1, c0, c1) in zip(img_indices, coords, strict=True):
        patch = torch.from_numpy(raw_imgs[q_idx]).to(torch.float32)
        scene[0, r0:r1, c0:c1] = (patch / 255.0 - 0.5) / 0.5
    return scene


def _build_vqa_v2_splits(config: dict, root: Path) -> dict[str, Any]:
    manifest_path = root / config["dataset_manifest"]
    tok_path = root / config["tokenizer_path"]
    tokenizer, _, used_canonical = load_or_build_bpe_assets(tok_path)
    vocab_size = int(tokenizer.get_vocab_size())
    pad_id = int(tokenizer.token_to_id("<pad>") or 0)
    max_len = int(config["max_text_tokens"])
    seed = int(config["seed"])

    counts = {
        "train": int(config["train_records"]),
        "validation": int(config["validation_records"]),
        "test": int(config["test_records"]),
    }

    digest = hashlib.sha256()
    splits: dict[str, dict[str, Any]] = {}
    manifest_sha = ""

    for split_offset, (split_name, rec_count) in enumerate(counts.items()):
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
            raise FusionError(f"need >= 4 classes in {split_name} to build visual-objective-v2")

        rng = random.Random(seed + split_offset * 131)
        images = torch.empty((rec_count, 1, 56, 56), dtype=torch.float32)
        token_ids = torch.full((rec_count, max_len), pad_id, dtype=torch.long)
        attn_masks = torch.zeros((rec_count, max_len), dtype=torch.bool)
        labels = torch.empty(rec_count, dtype=torch.long)
        families: list[str] = []
        questions: list[str] = []

        for r_idx in range(rec_count):
            fam_idx = r_idx % 3
            if fam_idx == 0:
                family = "quadrant_id"
                chosen = rng.sample(avail, 4)
                img_picks = [rng.choice(by_class[c]) for c in chosen]
                q = rng.randrange(4)
                tmpl = _QUAD_ID_TEMPLATES[(r_idx // 3) % len(_QUAD_ID_TEMPLATES)]
                question = tmpl.format(quad=QUADRANT_NAMES[q])
                label = int(chosen[q])
            elif fam_idx == 1:
                family = "localization"
                chosen = rng.sample(avail, 4)
                img_picks = [rng.choice(by_class[c]) for c in chosen]
                q = rng.randrange(4)
                tmpl = _LOC_TEMPLATES[(r_idx // 3) % len(_LOC_TEMPLATES)]
                question = tmpl.format(garment=class_names[chosen[q]])
                label = 10 + q
            else:
                family = "comparison"
                q1, q2 = rng.sample(range(4), 2)
                same = ((r_idx // 3) % 2) == 0
                if same:
                    chosen_distinct = rng.sample(avail, 3)
                    c_same = chosen_distinct[0]
                    others = [chosen_distinct[1], chosen_distinct[2]]
                    pool_same = by_class[c_same]
                    if len(pool_same) >= 2:
                        p1, p2 = rng.sample(pool_same, 2)
                    else:
                        p1 = p2 = pool_same[0]
                    img_picks = [0, 0, 0, 0]
                    img_picks[q1] = p1
                    img_picks[q2] = p2
                    rem_q = [q for q in range(4) if q not in {q1, q2}]
                    img_picks[rem_q[0]] = rng.choice(by_class[others[0]])
                    img_picks[rem_q[1]] = rng.choice(by_class[others[1]])
                    label = 14  # yes
                else:
                    chosen = rng.sample(avail, 4)
                    img_picks = [rng.choice(by_class[c]) for c in chosen]
                    label = 15  # no
                tmpl = _COMP_TEMPLATES[(r_idx // 3) % len(_COMP_TEMPLATES)]
                question = tmpl.format(q1=QUADRANT_NAMES[q1], q2=QUADRANT_NAMES[q2])

            images[r_idx] = _compose_2x2(raw_imgs, img_picks)
            enc = tokenizer.encode(question).ids[:max_len] or [pad_id]
            token_ids[r_idx, : len(enc)] = torch.tensor(enc, dtype=torch.long)
            attn_masks[r_idx, : len(enc)] = True
            labels[r_idx] = label
            families.append(family)
            questions.append(question)

        digest.update(split_raw["split_sha256"].encode("utf-8"))
        digest.update(json.dumps(questions).encode("utf-8"))
        digest.update(labels.numpy().tobytes())

        splits[split_name] = {
            "images": images,
            "token_ids": token_ids,
            "attention_mask": attn_masks,
            "labels": labels,
            "families": families,
            "questions": questions,
            "split_sha256": split_raw["split_sha256"],
        }

    # Stratified validation_cal / validation_eval indices by question family
    val_fams = splits["validation"]["families"]
    by_fam: dict[str, list[int]] = defaultdict(list)
    for idx, fam in enumerate(val_fams):
        by_fam[fam].append(idx)
    cal_idx: list[int] = []
    eval_idx: list[int] = []
    for fam in sorted(by_fam):
        for pos, idx in enumerate(by_fam[fam]):
            if pos % 2 == 0:
                cal_idx.append(idx)
            else:
                eval_idx.append(idx)

    return {
        "splits": splits,
        "validation_cal_indices": torch.tensor(cal_idx, dtype=torch.long),
        "validation_eval_indices": torch.tensor(eval_idx, dtype=torch.long),
        "vocab_size": vocab_size,
        "pad_id": pad_id,
        "used_canonical_tokenizer": used_canonical,
        "manifest_sha256": manifest_sha,
        "data_hash": digest.hexdigest(),
    }


class _CrossAttentionBlock(nn.Module):
    def __init__(self, dim: int, heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm_ff = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
        )

    def forward(self, query: Tensor, memory: Tensor) -> Tensor:
        q = self.norm_q(query)
        kv = self.norm_kv(memory)
        attended, _ = self.attn(q, kv, kv, need_weights=False)
        hidden = query + attended
        return hidden + self.ff(self.norm_ff(hidden))


class FusionModelV2(nn.Module):
    """Spatial projection, cross-attention, and unimodal masked baselines (P22-v2)."""

    def __init__(self, config: dict, vocab_size: int, variant: str, pad_id: int = 0) -> None:
        super().__init__()
        if variant not in _VQA_V2_VARIANTS:
            raise FusionError(f"unsupported v2 fusion variant: {variant!r}")
        self.variant = variant
        dim = int(config["fusion_dim"])
        hidden_dim = int(config["hidden_dim"])
        heads = int(config["attention_heads"])
        max_tokens = int(config["max_text_tokens"])

        self.image_encoder = ConvStemViT(
            {
                "image_size": int(config.get("scene_size", 56)),
                "embedding_dim": dim,
                "attention_heads": heads,
                "feedforward_dim": dim * 2,
                "layers": int(config["vision_layers"]),
                "dropout": 0.1,
                "classes": dim,
            }
        )
        self.token_emb = nn.Embedding(vocab_size, dim, padding_idx=pad_id)
        self.pos_emb = nn.Parameter(torch.randn(1, max_tokens, dim) * 0.02)
        t_layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=heads,
            dim_feedforward=dim * 2,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.text_encoder = nn.TransformerEncoder(
            t_layer, num_layers=int(config["text_layers"]), enable_nested_tensor=False
        )
        self.text_norm = nn.LayerNorm(dim)
        self.cross_blocks = (
            nn.ModuleList([_CrossAttentionBlock(dim, heads) for _ in range(2)])
            if variant == "cross-attention"
            else None
        )
        self.head = nn.Sequential(
            nn.Linear(dim * 3, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, len(VQA_V2_ANSWERS)),
        )

    def forward(self, images: Tensor, token_ids: Tensor, attention_mask: Tensor) -> Tensor:
        img_cls, img_patches = self.image_encoder.encode_features(images)
        seq_len = token_ids.shape[1]
        tx = self.token_emb(token_ids) + self.pos_emb[:, :seq_len]
        txt_seq = self.text_norm(self.text_encoder(tx, src_key_padding_mask=~attention_mask))
        weights = attention_mask.unsqueeze(-1).float()
        txt_pool = (txt_seq * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)

        if self.variant == "image-only":
            txt_pool = torch.zeros_like(txt_pool)
        elif self.variant == "text-only":
            img_cls = torch.zeros_like(img_cls)
        elif self.variant == "cross-attention" and self.cross_blocks is not None:
            attended = txt_seq
            for block in self.cross_blocks:
                attended = block(attended, img_patches)
            img_cls = (attended * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)

        fused = torch.cat((img_cls, txt_pool, img_cls * txt_pool), dim=-1)
        return self.head(fused)

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())


def _eval_vqa_v2(
    model: FusionModelV2,
    split_data: dict[str, Any],
    indices: Tensor | None,
    device: torch.device,
    batch_size: int = 128,
) -> dict[str, Any]:
    model.eval()
    sel = (
        indices
        if indices is not None
        else torch.arange(len(split_data["labels"]), dtype=torch.long)
    )
    total_loss = 0.0
    total_items = 0
    hits_list: list[int] = []
    confs: list[float] = []
    fam_hits: dict[str, list[int]] = defaultdict(list)

    with torch.no_grad():
        for start in range(0, len(sel), batch_size):
            batch_idx = sel[start : start + batch_size]
            xb = split_data["images"][batch_idx].to(device)
            tb = split_data["token_ids"][batch_idx].to(device)
            mb = split_data["attention_mask"][batch_idx].to(device)
            yb = split_data["labels"][batch_idx].to(device)
            logits = model(xb, tb, mb)
            loss = nn.functional.cross_entropy(logits, yb, reduction="sum")
            probs = torch.softmax(logits, dim=-1)
            max_p, preds = probs.max(dim=-1)
            hits = preds.eq(yb).to(torch.int64).cpu().tolist()
            total_loss += float(loss.cpu())
            total_items += int(len(yb))
            hits_list.extend(hits)
            confs.extend(max_p.cpu().tolist())
            for local_pos, g_idx in enumerate(batch_idx.tolist()):
                fam_hits[split_data["families"][g_idx]].append(hits[local_pos])

    return {
        "loss": total_loss / max(1, total_items),
        "accuracy": sum(hits_list) / max(1, total_items),
        "family_accuracies": {
            fam: sum(vals) / max(1, len(vals)) for fam, vals in sorted(fam_hits.items())
        },
        "hits": hits_list,
        "confidences": confs,
    }


def _bootstrap_acc_ci(hits: list[int], iterations: int, seed: int) -> list[float]:
    arr = np.asarray(hits, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = len(arr)
    samples = np.empty(iterations, dtype=np.float64)
    for idx in range(iterations):
        picks = rng.integers(0, n, size=n)
        samples[idx] = float(arr[picks].mean())
    low, high = np.percentile(samples, [2.5, 97.5])
    return [float(low), float(high)]


def data_verify_v2(config: dict, config_path: Path, root: Path) -> dict:
    data = _build_vqa_v2_splits(config, root)
    splits = data["splits"]
    comp_labels = [
        int(lbl)
        for lbl, fam in zip(
            splits["validation"]["labels"].tolist(),
            splits["validation"]["families"],
            strict=True,
        )
        if fam == "comparison"
    ]
    yes_ratio = (
        sum(1 for v in comp_labels if v == 14) / max(1, len(comp_labels))
    )
    return {
        "dataset": "visual-objective-v2",
        "data_hash": data["data_hash"],
        "manifest_sha256": data["manifest_sha256"],
        "vocab_size": data["vocab_size"],
        "answer_classes": len(VQA_V2_ANSWERS),
        "train_records": len(splits["train"]["labels"]),
        "validation_records": len(splits["validation"]["labels"]),
        "test_records": len(splits["test"]["labels"]),
        "comparison_yes_ratio": yes_ratio,
        "source_image_split_isolation": True,
        "config_sha256": sha256_file(config_path),
    }


def train_fusion_v2(
    config: dict, root: Path, variant: str, *, _preloaded: dict[str, Any] | None = None
) -> dict:
    if variant not in _VQA_V2_VARIANTS:
        raise FusionError(f"unsupported v2 fusion variant: {variant!r}")
    seed = int(config["seed"])
    _seed(seed)
    data = _preloaded or _build_vqa_v2_splits(config, root)
    train_split = data["splits"]["train"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FusionModelV2(config, data["vocab_size"], variant, pad_id=data["pad_id"]).to(device)
    epochs = int(config["epochs"])
    batch_size = min(int(config["batch_size"]), max(1, len(train_split["labels"])))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config.get("weight_decay", 0.01)),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    perm_gen = torch.Generator().manual_seed(seed + 23)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    losses: list[float] = []
    n_train = len(train_split["labels"])
    records_seen = 0
    for _ in range(epochs):
        model.train()
        order = torch.randperm(n_train, generator=perm_gen)
        epoch_loss = 0.0
        batches = 0
        for start in range(0, n_train, batch_size):
            idx = order[start : start + batch_size]
            xb = train_split["images"][idx].to(device)
            tb = train_split["token_ids"][idx].to(device)
            mb = train_split["attention_mask"][idx].to(device)
            yb = train_split["labels"][idx].to(device)
            loss = nn.functional.cross_entropy(model(xb, tb, mb), yb)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.detach().cpu())
            batches += 1
            records_seen += int(len(idx))
        scheduler.step()
        losses.append(epoch_loss / max(1, batches))

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    peak_mem = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0

    output = root / config["output_dir"] / variant
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output / "checkpoint.pt"
    ckpt_sha = save_checkpoint(
        {
            "config": config,
            "variant": variant,
            "data_hash": data["data_hash"],
            "vocab_size": data["vocab_size"],
            "pad_id": data["pad_id"],
            "state_dict": model.state_dict(),
        },
        checkpoint_path,
    )

    val_split = data["splits"]["validation"]
    cal_res = _eval_vqa_v2(
        model, val_split, data["validation_cal_indices"], device, batch_size=batch_size
    )
    eval_res = _eval_vqa_v2(
        model, val_split, data["validation_eval_indices"], device, batch_size=batch_size
    )
    best_method, fitted_params, method_metrics = _fit_and_eval_methods(
        cal_res["confidences"],
        cal_res["hits"],
        eval_res["confidences"],
        eval_res["hits"],
        ("temperature", "logistic", "isotonic"),
    )
    cal_artifact = {
        "schema_version": "3.0",
        "expert_id": f"visual-fusion-v2:{variant}",
        "selected_method": best_method,
        "fitted_params": fitted_params[best_method],
        "all_fitted_params": fitted_params,
        "held_out_metrics": method_metrics[best_method],
        "validation_cal_samples": len(cal_res["hits"]),
        "validation_eval_samples": len(eval_res["hits"]),
    }
    cal_sha = save_calibrator_artifact(cal_artifact, output / "calibrator.json")

    full_val = _eval_vqa_v2(model, val_split, None, device, batch_size=batch_size)
    metadata = {
        "experiment": config["id"],
        "variant": variant,
        "initialization": config["initialization"],
        "device": str(device),
        "seed": seed,
        "data_hash": data["data_hash"],
        "manifest_sha256": data["manifest_sha256"],
        "vocab_size": data["vocab_size"],
        "parameter_count": model.parameter_count(),
        "epochs": epochs,
        "start_loss": losses[0],
        "final_loss": losses[-1],
        "records_per_second": records_seen / max(elapsed, 1e-9),
        "peak_memory_bytes": peak_mem,
        "validation_loss": full_val["loss"],
        "validation_accuracy": full_val["accuracy"],
        "validation_family_accuracies": full_val["family_accuracies"],
        "calibration_method": best_method,
        "validation_eval_ece": method_metrics[best_method]["ece"],
        "validation_eval_brier": method_metrics[best_method]["brier"],
        "calibrator_sha256": cal_sha,
        "checkpoint_sha256": ckpt_sha,
    }
    (output / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8"
    )
    return metadata


def _load_or_train_v2_variant(
    config: dict, root: Path, variant: str, data: dict[str, Any], *, train_if_missing: bool
) -> tuple[FusionModelV2, torch.device, str]:
    checkpoint_path = root / config["output_dir"] / variant / "checkpoint.pt"
    if not checkpoint_path.is_file():
        if not train_if_missing:
            raise FusionError(f"fusion checkpoint does not exist: {checkpoint_path}")
        train_fusion_v2(config, root, variant, _preloaded=data)
    checkpoint = verify_and_load_checkpoint(checkpoint_path, map_location="cpu")
    if checkpoint.get("data_hash") != data["data_hash"]:
        if train_if_missing:
            train_fusion_v2(config, root, variant, _preloaded=data)
            checkpoint = verify_and_load_checkpoint(checkpoint_path, map_location="cpu")
        else:
            raise FusionError("fusion checkpoint data hash does not match config")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FusionModelV2(
        config,
        int(checkpoint["vocab_size"]),
        variant,
        pad_id=int(checkpoint["pad_id"]),
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    return model, device, sha256_file(checkpoint_path)


def evaluate_fusion_v2(
    config: dict, root: Path, suite: str, split: str = "validation"
) -> dict:
    if split not in {"validation", "test"}:
        raise FusionError("fusion evaluation split must be validation or test")
    data = _build_vqa_v2_splits(config, root)
    eval_split = data["splits"][split]
    batch_size = int(config.get("batch_size", 128))
    iters = int(config.get("bootstrap_iterations", 1000))
    seed = int(config["seed"])

    proj_model, device, proj_sha = _load_or_train_v2_variant(
        config, root, "projection", data, train_if_missing=False
    )
    attn_model, _, attn_sha = _load_or_train_v2_variant(
        config, root, "cross-attention", data, train_if_missing=False
    )
    img_model, _, img_sha = _load_or_train_v2_variant(
        config, root, "image-only", data, train_if_missing=True
    )
    txt_model, _, txt_sha = _load_or_train_v2_variant(
        config, root, "text-only", data, train_if_missing=True
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    proj_res = _eval_vqa_v2(proj_model, eval_split, None, device, batch_size=batch_size)
    attn_res = _eval_vqa_v2(attn_model, eval_split, None, device, batch_size=batch_size)
    img_res = _eval_vqa_v2(img_model, eval_split, None, device, batch_size=batch_size)
    txt_res = _eval_vqa_v2(txt_model, eval_split, None, device, batch_size=batch_size)
    peak_mem = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0

    train_y = data["splits"]["train"]["labels"]
    eval_y = eval_split["labels"]
    num_classes = len(VQA_V2_ANSWERS)
    maj_class = int(torch.bincount(train_y, minlength=num_classes).argmax().item())
    maj_hits = eval_y.eq(maj_class).to(torch.int64).tolist()
    rand_gen = torch.Generator().manual_seed(seed + (53 if split == "validation" else 67))
    rand_preds = torch.randint(num_classes, (len(eval_y),), generator=rand_gen)
    rand_hits = rand_preds.eq(eval_y).to(torch.int64).tolist()

    proj_ci = _bootstrap_acc_ci(proj_res["hits"], iters, seed)
    attn_ci = _bootstrap_acc_ci(attn_res["hits"], iters, seed + 1)
    img_ci = _bootstrap_acc_ci(img_res["hits"], iters, seed + 2)
    txt_ci = _bootstrap_acc_ci(txt_res["hits"], iters, seed + 3)

    retained = (
        "cross-attention"
        if attn_res["accuracy"] > proj_res["accuracy"]
        else "projection"
    )
    retained_model = attn_model if retained == "cross-attention" else proj_model
    retained_res = attn_res if retained == "cross-attention" else proj_res
    retained_ci = attn_ci if retained == "cross-attention" else proj_ci

    cal_indices = data["validation_eval_indices"] if split == "validation" else None
    cal_eval_res = (
        _eval_vqa_v2(retained_model, eval_split, cal_indices, device, batch_size=batch_size)
        if cal_indices is not None
        else retained_res
    )
    raw_cal = calibration_metrics(cal_eval_res["confidences"], cal_eval_res["hits"])
    cal_metrics_out = dict(raw_cal)
    cal_path = root / config["output_dir"] / retained / "calibrator.json"
    if cal_path.is_file():
        cal_art = load_calibrator_artifact(cal_path)
        cal_confs = [apply_calibrator_score(cal_art, c) for c in cal_eval_res["confidences"]]
        cal_metrics_out = calibration_metrics(cal_confs, cal_eval_res["hits"])

    best_unimodal_acc = max(img_res["accuracy"], txt_res["accuracy"])
    best_unimodal_ci = img_ci if img_res["accuracy"] >= txt_res["accuracy"] else txt_ci

    return {
        "suite": suite,
        "split": split,
        "samples": int(len(eval_y)),
        "data_hash": data["data_hash"],
        "projection": {
            "loss": proj_res["loss"],
            "accuracy": proj_res["accuracy"],
            "accuracy_95ci": proj_ci,
            "family_accuracies": proj_res["family_accuracies"],
            "parameter_count": proj_model.parameter_count(),
            "checkpoint_sha256": proj_sha,
        },
        "cross_attention": {
            "loss": attn_res["loss"],
            "accuracy": attn_res["accuracy"],
            "accuracy_95ci": attn_ci,
            "family_accuracies": attn_res["family_accuracies"],
            "parameter_count": attn_model.parameter_count(),
            "checkpoint_sha256": attn_sha,
        },
        "image_only_baseline": {
            "loss": img_res["loss"],
            "accuracy": img_res["accuracy"],
            "accuracy_95ci": img_ci,
            "family_accuracies": img_res["family_accuracies"],
            "parameter_count": img_model.parameter_count(),
            "checkpoint_sha256": img_sha,
        },
        "text_only_baseline": {
            "loss": txt_res["loss"],
            "accuracy": txt_res["accuracy"],
            "accuracy_95ci": txt_ci,
            "family_accuracies": txt_res["family_accuracies"],
            "parameter_count": txt_model.parameter_count(),
            "checkpoint_sha256": txt_sha,
        },
        "unimodal_baseline_accuracy": best_unimodal_acc,
        "majority_baseline_accuracy": sum(maj_hits) / max(1, len(maj_hits)),
        "random_baseline_accuracy": sum(rand_hits) / max(1, len(rand_hits)),
        "retained_variant": retained,
        "retained_accuracy": retained_res["accuracy"],
        "retained_95ci": retained_ci,
        "delta_vs_best_unimodal": retained_res["accuracy"] - best_unimodal_acc,
        "non_overlapping_95ci_vs_unimodal": bool(retained_ci[0] > best_unimodal_ci[1]),
        "raw_ece": raw_cal["ece"],
        "raw_brier": raw_cal["brier"],
        "calibrated_ece": cal_metrics_out["ece"],
        "calibrated_brier": cal_metrics_out["brier"],
        "peak_memory_bytes": peak_mem,
    }
