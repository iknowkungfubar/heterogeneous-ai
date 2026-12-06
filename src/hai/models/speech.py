from __future__ import annotations

import hashlib
import json
import math
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch import Tensor, nn

from hai.common.checkpoints import save_checkpoint, verify_and_load_checkpoint
from hai.data.pipeline import load_fsdd_split, sha256_file
from hai.decoding.pda import load_or_build_bpe_assets
from hai.models.audio import (
    ConformerBlock,
    LogMelFrontend,
    TinyAudioCNN,
    pad_waveforms,
    spec_augment_batch,
)
from hai.models.audio import _dataset as audio_dataset


class SpeechError(ValueError):
    """Raised when audio-text alignment or ASR provenance is invalid."""


TRANSCRIPTS = ("low", "midlow", "midhigh", "high")


def _seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _speech_data(config: dict) -> dict:
    base = audio_dataset(config)
    group_size = config["source_group_size"]
    groups = config["samples"] // group_size
    generator = torch.Generator().manual_seed(config["seed"] + 17)
    group_order = torch.randperm(groups, generator=generator)
    train_groups = int(groups * config["train_fraction"])
    validation_groups = int(groups * config["validation_fraction"])
    group_splits = {
        "train": group_order[:train_groups],
        "validation": group_order[train_groups : train_groups + validation_groups],
        "test": group_order[train_groups + validation_groups :],
    }
    splits = {
        split: torch.tensor(
            [
                group * group_size + offset
                for group in groups_for_split
                for offset in range(group_size)
            ],
            dtype=torch.long,
        )
        for split, groups_for_split in group_splits.items()
    }
    source_ids = torch.arange(config["samples"], dtype=torch.long) // group_size
    transcript_ids = base["labels"].clone()
    payload = {
        "audio_hash": base["data_hash"],
        "source_ids": source_ids.tolist(),
        "transcript_ids": transcript_ids.tolist(),
        "splits": {key: value.tolist() for key, value in splits.items()},
    }
    data_hash = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return {
        "waveforms": base["waveforms"],
        "transcript_ids": transcript_ids,
        "source_ids": source_ids,
        "splits": splits,
        "data_hash": data_hash,
        "audio_hash": base["data_hash"],
    }


def _config(path: Path) -> dict:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or config.get("id") not in {"audio-v1", "audio-v2"}:
        raise SpeechError("speech commands require an audio-v1 or audio-v2 config")
    if config.get("initialization") != "random":
        raise SpeechError("speech models must explicitly request random initialization")
    return config


class AudioTextAlignment(nn.Module):
    def __init__(self, config: dict) -> None:
        super().__init__()
        self.audio = TinyAudioCNN(config).features
        self.audio_projection = nn.Linear(32, config["alignment_dim"])
        self.text = nn.Embedding(config["classes"], config["alignment_dim"])

    def forward(self, waveforms: Tensor, transcript_ids: Tensor) -> tuple[Tensor, Tensor]:
        audio = nn.functional.normalize(
            self.audio_projection(self.audio(waveforms).squeeze(-1)), dim=1
        )
        text = nn.functional.normalize(self.text(transcript_ids), dim=1)
        return audio, text


def _alignment_loss(audio: Tensor, text: Tensor, labels: Tensor) -> Tensor:
    logits = audio @ text.T * 10.0
    positive = labels[:, None].eq(labels[None, :])
    first = -(
        torch.logsumexp(logits.masked_fill(~positive, float("-inf")), dim=1)
        - torch.logsumexp(logits, dim=1)
    ).mean()
    second = -(
        torch.logsumexp(logits.T.masked_fill(~positive.T, float("-inf")), dim=1)
        - torch.logsumexp(logits.T, dim=1)
    ).mean()
    return (first + second) / 2


def data_verify(config_path: Path, root: Path | None = None) -> dict:
    config = _config(config_path)
    if config["id"] == "audio-v2":
        return speech_data_verify_v2(config, config_path, root or Path.cwd())
    data = _speech_data(config)
    train_sources = set(data["source_ids"][data["splits"]["train"]].tolist())
    validation_sources = set(data["source_ids"][data["splits"]["validation"]].tolist())
    return {
        "dataset": "procedural-tones-speech-pairs-v1",
        "data_hash": data["data_hash"],
        "audio_hash": data["audio_hash"],
        "train_records": len(data["splits"]["train"]),
        "validation_records": len(data["splits"]["validation"]),
        "test_records": len(data["splits"]["test"]),
        "source_overlap": bool(train_sources & validation_sources),
        "external_download": False,
        "config_sha256": sha256_file(config_path),
    }


def train_alignment(config_path: Path, root: Path) -> dict:
    config = _config(config_path)
    if config["id"] == "audio-v2":
        return train_alignment_v2(config, root)
    _seed(config["seed"])
    data = _speech_data(config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AudioTextAlignment(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])
    train_indices = data["splits"]["train"]
    losses = []
    for step in range(config["alignment_steps"]):
        start = (step * config["batch_size"]) % len(train_indices)
        indices = train_indices[start : start + config["batch_size"]]
        if len(indices) < config["batch_size"]:
            indices = torch.cat((indices, train_indices[: config["batch_size"] - len(indices)]))
        waveforms = data["waveforms"][indices].to(device)
        labels = data["transcript_ids"][indices].to(device)
        audio, text = model(waveforms, labels)
        loss = _alignment_loss(audio, text, labels)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    output = root / config["output_dir"] / "alignment"
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output / "checkpoint.pt"
    save_checkpoint(
        {"data_hash": data["data_hash"], "state_dict": model.state_dict()},
        checkpoint_path,
    )
    validation = data["splits"]["validation"]
    with torch.no_grad():
        audio, text = model(
            data["waveforms"][validation].to(device),
            data["transcript_ids"][validation].to(device),
        )
        scores = audio @ text.T
        ranks = scores.argsort(dim=1, descending=True)
        hits = data["transcript_ids"][validation].to(device)[ranks].eq(
            data["transcript_ids"][validation].to(device)[:, None]
        )
    return {
        "device": str(device),
        "initialization": config["initialization"],
        "data_hash": data["data_hash"],
        "training_steps": config["alignment_steps"],
        "start_loss": losses[0],
        "final_loss": losses[-1],
        "validation_recall_at_1": float(hits[:, :1].any(dim=1).float().mean()),
        "random_recall_at_1": 1.0 / config["classes"],
        "checkpoint_sha256": sha256_file(checkpoint_path),
    }


def train_asr(config_path: Path, root: Path) -> dict:
    config = _config(config_path)
    if config["id"] == "audio-v2":
        return train_asr_v2(config, root)
    _seed(config["seed"])
    data = _speech_data(config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TinyAudioCNN(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])
    train_indices = data["splits"]["train"]
    losses = []
    for step in range(config["asr_steps"]):
        start = (step * config["batch_size"]) % len(train_indices)
        indices = train_indices[start : start + config["batch_size"]]
        if len(indices) < config["batch_size"]:
            indices = torch.cat((indices, train_indices[: config["batch_size"] - len(indices)]))
        waveforms = data["waveforms"][indices].to(device)
        labels = data["transcript_ids"][indices].to(device)
        loss = nn.functional.cross_entropy(model(waveforms), labels)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    output = root / config["output_dir"] / "asr"
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output / "checkpoint.pt"
    save_checkpoint(
        {"data_hash": data["data_hash"], "state_dict": model.state_dict()},
        checkpoint_path,
    )
    return {
        "device": str(device),
        "initialization": config["initialization"],
        "data_hash": data["data_hash"],
        "training_steps": config["asr_steps"],
        "start_loss": losses[0],
        "final_loss": losses[-1],
        "checkpoint_sha256": sha256_file(checkpoint_path),
    }


def _edit_distance(reference: list[str], hypothesis: list[str]) -> int:
    distance = [[0] * (len(hypothesis) + 1) for _ in range(len(reference) + 1)]
    for row in range(len(reference) + 1):
        distance[row][0] = row
    for column in range(len(hypothesis) + 1):
        distance[0][column] = column
    for row in range(1, len(reference) + 1):
        for column in range(1, len(hypothesis) + 1):
            distance[row][column] = min(
                distance[row - 1][column] + 1,
                distance[row][column - 1] + 1,
                distance[row - 1][column - 1] + (reference[row - 1] != hypothesis[column - 1]),
            )
    return distance[-1][-1]


def _wer(reference: list[str], hypothesis: list[str]) -> float:
    return _edit_distance(reference, hypothesis) / max(1, len(reference))


def evaluate_alignment(config_path: Path, root: Path, split: str = "validation") -> dict:
    config = _config(config_path)
    if config["id"] == "audio-v2":
        return evaluate_alignment_v2(config, root, split)
    data = _speech_data(config)
    checkpoint_path = root / config["output_dir"] / "alignment" / "checkpoint.pt"
    if not checkpoint_path.is_file():
        raise SpeechError(f"alignment checkpoint does not exist: {checkpoint_path}")
    checkpoint = verify_and_load_checkpoint(checkpoint_path, map_location="cpu")
    if checkpoint["data_hash"] != data["data_hash"]:
        raise SpeechError("alignment checkpoint data hash does not match config")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AudioTextAlignment(config).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    indices = data["splits"]["validation"]
    with torch.no_grad():
        audio, text = model(
            data["waveforms"][indices].to(device), data["transcript_ids"][indices].to(device)
        )
        retrieved_indices = (audio @ text.T).argmax(dim=1)
    labels = data["transcript_ids"][indices].to(device)
    retrieved_labels = labels[retrieved_indices]
    return {
        "validation_recall_at_1": float(retrieved_labels.eq(labels).float().mean()),
        "class_aware_alignment_accuracy": float(retrieved_labels.eq(labels).float().mean()),
        "random_recall_at_1": 1.0 / config["classes"],
        "data_hash": data["data_hash"],
        "checkpoint_sha256": sha256_file(checkpoint_path),
    }


def evaluate_asr(config_path: Path, root: Path, split: str = "validation") -> dict:
    config = _config(config_path)
    if config["id"] == "audio-v2":
        return evaluate_asr_v2(config, root, split)
    data = _speech_data(config)
    checkpoint_path = root / config["output_dir"] / "asr" / "checkpoint.pt"
    if not checkpoint_path.is_file():
        raise SpeechError(f"ASR checkpoint does not exist: {checkpoint_path}")
    checkpoint = verify_and_load_checkpoint(checkpoint_path, map_location="cpu")
    if checkpoint["data_hash"] != data["data_hash"]:
        raise SpeechError("ASR checkpoint data hash does not match config")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TinyAudioCNN(config).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    indices = data["splits"]["validation"]
    with torch.no_grad():
        predictions = model(data["waveforms"][indices].to(device)).argmax(dim=1).cpu()
    references = [TRANSCRIPTS[int(label)] for label in data["transcript_ids"][indices]]
    hypotheses = [TRANSCRIPTS[int(label)] for label in predictions]
    return {
        "split": "validation",
        "wer": _wer(references, hypotheses),
        "exact_transcript_accuracy": (
            sum(ref == hyp for ref, hyp in zip(references, hypotheses, strict=True))
            / len(references)
        ),
        "held_out_source_groups": len(set(data["source_ids"][indices].tolist())),
        "source_overlap_with_train": bool(
            set(data["source_ids"][indices].tolist())
            & set(data["source_ids"][data["splits"]["train"]].tolist())
        ),
        "data_hash": data["data_hash"],
        "checkpoint_sha256": sha256_file(checkpoint_path),
    }


# ---------------------------------------------------------------------------
# Stage 3 Remediation (P24-v2): Variable-Length CTC ASR & Sequence Alignment
# ---------------------------------------------------------------------------


CTC_VOCAB: tuple[str, ...] = ("<blank>", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", " ")
CTC_CHAR_TO_ID: dict[str, int] = {ch: idx for idx, ch in enumerate(CTC_VOCAB) if idx > 0}
DIGIT_WORDS: tuple[str, ...] = (
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
)


def corpus_wer(references: list[str], hypotheses: list[str]) -> float:
    total_edits = 0
    total_words = 0
    for ref, hyp in zip(references, hypotheses, strict=True):
        ref_w = ref.split()
        hyp_w = hyp.split()
        total_edits += _edit_distance(ref_w, hyp_w)
        total_words += max(1, len(ref_w))
    return total_edits / max(1, total_words)


def corpus_cer(references: list[str], hypotheses: list[str]) -> float:
    total_edits = 0
    total_chars = 0
    for ref, hyp in zip(references, hypotheses, strict=True):
        ref_c = list(ref)
        hyp_c = list(hyp)
        total_edits += _edit_distance(ref_c, hyp_c)
        total_chars += max(1, len(ref_c))
    return total_edits / max(1, total_chars)


def greedy_ctc_decode(log_probs: Tensor, out_lengths: Tensor) -> list[str]:
    """Collapse CTC frame argmax predictions into normalized digit sequences."""
    preds = log_probs.argmax(dim=-1).cpu()
    lens = out_lengths.cpu().tolist()
    decoded: list[str] = []
    for row, length in zip(preds.tolist(), lens, strict=True):
        prev = 0
        chars: list[str] = []
        for tid in row[:length]:
            if tid != 0 and tid != prev:
                chars.append(CTC_VOCAB[tid])
            prev = tid
        decoded.append(" ".join("".join(chars).split()))
    return decoded


def _build_utterance_splits_v2(config: dict, root: Path) -> dict[str, Any]:
    manifest_path = root / config["dataset_manifest"]
    tok_path = root / config["tokenizer_path"]
    tokenizer, _, used_canonical = load_or_build_bpe_assets(tok_path)
    vocab_size = int(tokenizer.get_vocab_size())
    pad_id = int(tokenizer.token_to_id("<pad>") or 0)
    max_text_len = 24
    seed = int(config["seed"])
    sr = int(config.get("sample_rate", 8000))
    min_d = int(config.get("min_digits", 2))
    max_d = int(config.get("max_digits", 5))
    min_gap = max(1, int(sr * int(config.get("min_silence_ms", 40)) / 1000))
    max_gap = max(min_gap, int(sr * int(config.get("max_silence_ms", 120)) / 1000))

    counts = {
        "train": int(config.get("train_utterances", 1200)),
        "validation": int(config.get("validation_utterances", 256)),
        "test": int(config.get("test_utterances", 256)),
    }

    raw_splits = {
        name: load_fsdd_split(manifest_path, root, name)
        for name in ("train", "validation", "test")
    }
    train_spk = set(raw_splits["train"]["speakers"])
    val_spk = set(raw_splits["validation"]["speakers"])
    test_spk = set(raw_splits["test"]["speakers"])
    if (train_spk & val_spk) or (train_spk & test_spk) or (val_spk & test_spk):
        raise SpeechError("speaker overlap detected across FSDD splits")

    digest = hashlib.sha256()
    digest.update(
        json.dumps(
            {
                "seed": seed,
                "counts": counts,
                "min_d": min_d,
                "max_d": max_d,
                "min_gap": min_gap,
                "max_gap": max_gap,
            },
            sort_keys=True,
        ).encode("utf-8")
    )

    splits: dict[str, dict[str, Any]] = {}
    manifest_sha = raw_splits["train"]["manifest_sha256"]

    for split_offset, (split_name, utt_count) in enumerate(counts.items()):
        sdata = raw_splits[split_name]
        by_speaker_digit: dict[str, dict[int, list[int]]] = {}
        for idx, (spk, lbl) in enumerate(
            zip(sdata["speakers"], sdata["labels"].tolist(), strict=True)
        ):
            by_speaker_digit.setdefault(spk, {}).setdefault(int(lbl), []).append(idx)
        spk_names = sorted(by_speaker_digit)
        rng = np.random.default_rng(seed + split_offset * 193)
        unique_required = split_name in {"validation", "test"}
        seen_seqs: set[tuple[int, ...]] = set()

        waveforms: list[np.ndarray] = []
        ctc_transcripts: list[str] = []
        word_transcripts: list[str] = []
        ctc_targets: list[list[int]] = []
        speakers: list[str] = []
        token_ids = torch.full((utt_count, max_text_len), pad_id, dtype=torch.long)
        attn_mask = torch.zeros((utt_count, max_text_len), dtype=torch.bool)

        for u_idx in range(utt_count):
            spk = spk_names[u_idx % len(spk_names)]
            avail_digits = sorted(by_speaker_digit[spk])
            for _attempt in range(500):
                n_digits = int(rng.integers(min_d, max_d + 1))
                seq = tuple(int(rng.choice(avail_digits)) for _ in range(n_digits))
                if not unique_required or seq not in seen_seqs:
                    seen_seqs.add(seq)
                    break
            else:
                raise SpeechError(
                    f"unable to sample {utt_count} unique digit sequences for {split_name}"
                )

            parts: list[np.ndarray] = []
            for d_pos, digit in enumerate(seq):
                clip_idx = int(rng.choice(by_speaker_digit[spk][digit]))
                parts.append(sdata["waveforms"][clip_idx])
                if d_pos + 1 < len(seq):
                    gap_len = int(rng.integers(min_gap, max_gap + 1))
                    parts.append((rng.standard_normal(gap_len) * 1e-4).astype(np.float32))
            waveforms.append(np.concatenate(parts).astype(np.float32))

            ctc_str = " ".join(str(d) for d in seq)
            word_str = " ".join(DIGIT_WORDS[d] for d in seq)
            ctc_transcripts.append(ctc_str)
            word_transcripts.append(word_str)
            ctc_targets.append([CTC_CHAR_TO_ID[ch] for ch in ctc_str])
            speakers.append(spk)
            enc = tokenizer.encode(word_str).ids[:max_text_len] or [pad_id]
            token_ids[u_idx, : len(enc)] = torch.tensor(enc, dtype=torch.long)
            attn_mask[u_idx, : len(enc)] = True

        padded_wav, wav_lengths = pad_waveforms(waveforms)
        digest.update(sdata["split_sha256"].encode("utf-8"))
        digest.update(json.dumps(ctc_transcripts).encode("utf-8"))
        splits[split_name] = {
            "waveforms": padded_wav,
            "lengths": wav_lengths,
            "ctc_transcripts": ctc_transcripts,
            "word_transcripts": word_transcripts,
            "ctc_targets": ctc_targets,
            "token_ids": token_ids,
            "attention_mask": attn_mask,
            "speakers": speakers,
            "unique_transcripts": len(set(ctc_transcripts)),
            "split_sha256": sdata["split_sha256"],
        }

    return {
        "splits": splits,
        "vocab_size": vocab_size,
        "pad_id": pad_id,
        "used_canonical_tokenizer": used_canonical,
        "manifest_sha256": manifest_sha,
        "data_hash": digest.hexdigest(),
    }


class SpeechTextAlignmentV2(nn.Module):
    """Scratch Conformer audio + BPE Transformer text dual encoder for utterance retrieval."""

    def __init__(self, config: dict, vocab_size: int, pad_id: int = 0) -> None:
        super().__init__()
        self.frontend = LogMelFrontend(
            sample_rate=int(config.get("sample_rate", 8000)),
            n_fft=int(config.get("n_fft", 256)),
            win_length=int(config.get("win_length", 128)),
            hop_length=int(config.get("hop_length", 64)),
            n_mels=int(config.get("n_mels", 40)),
        )
        n_mels = int(config.get("n_mels", 40))
        d_model = int(config.get("alignment_dim", config.get("d_model", 128)))
        heads = int(config.get("attention_heads", 4))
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
        self.audio_proj_in = nn.Linear(64 * sub_mels, d_model)
        self.audio_blocks = nn.ModuleList(
            [ConformerBlock(d_model, heads, dropout=dropout) for _ in range(2)]
        )
        self.audio_proj_out = nn.Linear(d_model * 2, d_model)

        self.token_emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos_emb = nn.Parameter(torch.randn(1, 24, d_model) * 0.02)
        t_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=heads,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.text_encoder = nn.TransformerEncoder(
            t_layer, num_layers=2, enable_nested_tensor=False
        )
        self.text_norm = nn.LayerNorm(d_model)
        self.text_proj = nn.Linear(d_model, d_model)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(14.0)))

    def encode_audio(self, waveforms: Tensor, lengths: Tensor) -> Tensor:
        mel, frame_lengths = self.frontend(waveforms, lengths)
        feat = self.conv(mel.unsqueeze(1))
        b, c, t_sub, f_sub = feat.shape
        x = self.audio_proj_in(feat.permute(0, 2, 1, 3).reshape(b, t_sub, c * f_sub))
        sub_lengths = (((frame_lengths + 1) // 2) + 1) // 2
        sub_lengths = sub_lengths.clamp(min=1, max=t_sub)
        t_idx = torch.arange(t_sub, device=x.device).unsqueeze(0)
        valid_mask = t_idx < sub_lengths.unsqueeze(1)
        for block in self.audio_blocks:
            x = block(x, valid_mask)
        w = valid_mask.unsqueeze(-1).float()
        denom = w.sum(dim=1).clamp_min(1.0)
        mean = (x * w).sum(dim=1) / denom
        std = torch.sqrt(((x - mean.unsqueeze(1)).pow(2) * w).sum(dim=1) / denom + 1e-5)
        return nn.functional.normalize(self.audio_proj_out(torch.cat((mean, std), dim=-1)), dim=-1)

    def encode_text(self, token_ids: Tensor, attention_mask: Tensor) -> Tensor:
        seq_len = token_ids.shape[1]
        x = self.token_emb(token_ids) + self.pos_emb[:, :seq_len]
        encoded = self.text_norm(self.text_encoder(x, src_key_padding_mask=~attention_mask))
        w = attention_mask.unsqueeze(-1).float()
        pooled = (encoded * w).sum(dim=1) / w.sum(dim=1).clamp_min(1.0)
        return nn.functional.normalize(self.text_proj(pooled), dim=-1)

    def forward(
        self, waveforms: Tensor, lengths: Tensor, token_ids: Tensor, attention_mask: Tensor
    ) -> tuple[Tensor, Tensor]:
        return self.encode_audio(waveforms, lengths), self.encode_text(token_ids, attention_mask)

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())


class CTCAudioASR(nn.Module):
    """Scratch Log-Mel + 2x subsampled Conformer CTC ASR over digit sequences (P24-v2)."""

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
        d_model = int(config.get("d_model", 128))
        heads = int(config.get("attention_heads", 4))
        layers = int(config.get("layers", 3))
        dropout = float(config.get("dropout", 0.1))

        # Only 2x time subsampling so T_out >> 2 * target_len for variable-length utterances
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=(2, 2), padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=(1, 2), padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.GELU(),
        )
        sub_mels = ((n_mels + 1) // 2 + 1) // 2
        self.in_proj = nn.Linear(64 * sub_mels, d_model)
        self.blocks = nn.ModuleList(
            [ConformerBlock(d_model, heads, dropout=dropout) for _ in range(layers)]
        )
        self.ctc_head = nn.Linear(d_model, len(CTC_VOCAB))

    def forward(
        self,
        waveforms: Tensor,
        lengths: Tensor,
        *,
        spec_aug_gen: torch.Generator | None = None,
    ) -> tuple[Tensor, Tensor]:
        mel, frame_lengths = self.frontend(waveforms, lengths)
        if spec_aug_gen is not None and self.training:
            mel = spec_augment_batch(mel, frame_lengths, spec_aug_gen)
        feat = self.conv(mel.unsqueeze(1))  # (B, 64, T_sub, F_sub)
        b, c, t_sub, f_sub = feat.shape
        x = self.in_proj(feat.permute(0, 2, 1, 3).reshape(b, t_sub, c * f_sub))
        out_lengths = ((frame_lengths + 1) // 2).clamp(min=1, max=t_sub)
        t_idx = torch.arange(t_sub, device=x.device).unsqueeze(0)
        valid_mask = t_idx < out_lengths.unsqueeze(1)
        for block in self.blocks:
            x = block(x, valid_mask)
        logits = self.ctc_head(x)
        return torch.log_softmax(logits.float(), dim=-1), out_lengths

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())


def speech_data_verify_v2(config: dict, config_path: Path, root: Path) -> dict:
    data = _build_utterance_splits_v2(config, root)
    splits = data["splits"]
    return {
        "dataset": "fsdd-multi-digit-utterances-v2",
        "data_hash": data["data_hash"],
        "manifest_sha256": data["manifest_sha256"],
        "vocab_size": data["vocab_size"],
        "ctc_vocab_size": len(CTC_VOCAB),
        "train_records": len(splits["train"]["ctc_transcripts"]),
        "validation_records": len(splits["validation"]["ctc_transcripts"]),
        "test_records": len(splits["test"]["ctc_transcripts"]),
        "validation_unique_transcripts": splits["validation"]["unique_transcripts"],
        "test_unique_transcripts": splits["test"]["unique_transcripts"],
        "speakers": {k: sorted(set(v["speakers"])) for k, v in splits.items()},
        "source_overlap_with_train": False,
        "config_sha256": sha256_file(config_path),
    }


def _utterance_retrieval_metrics(
    audio_emb: Tensor, text_emb: Tensor, seed: int
) -> dict[str, dict[str, float]]:
    similarity = audio_emb @ text_emb.T
    n = int(similarity.shape[0])
    targets = torch.arange(n, device=similarity.device)[:, None]
    metrics: dict[str, dict[str, float]] = {}
    for direction, scores in (("audio_to_text", similarity), ("text_to_audio", similarity.T)):
        ranks = scores.argsort(dim=1, descending=True)
        hits = ranks.eq(targets)
        vals: dict[str, float] = {}
        for k in (1, 5, 10):
            eff_k = min(k, n)
            vals[f"recall_at_{k}"] = float(hits[:, :eff_k].any(dim=1).float().mean().cpu())
        first = hits.float().argmax(dim=1)
        vals["mrr"] = float((1.0 / (first + 1)).mean().cpu())
        metrics[direction] = vals

    gen = torch.Generator().manual_seed(seed + 83)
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


def train_alignment_v2(config: dict, root: Path) -> dict:
    seed = int(config["seed"])
    _seed(seed)
    data = _build_utterance_splits_v2(config, root)
    train_split = data["splits"]["train"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SpeechTextAlignmentV2(config, data["vocab_size"], pad_id=data["pad_id"]).to(device)
    epochs = int(config.get("alignment_epochs", 30))
    batch_size = min(int(config["batch_size"]), max(1, len(train_split["ctc_transcripts"])))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config.get("weight_decay", 0.01)),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    perm_gen = torch.Generator().manual_seed(seed + 31)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    losses: list[float] = []
    n_train = len(train_split["ctc_transcripts"])
    for _ in range(epochs):
        model.train()
        order = torch.randperm(n_train, generator=perm_gen)
        epoch_loss = 0.0
        batches = 0
        for start in range(0, n_train, batch_size):
            idx = order[start : start + batch_size]
            if len(idx) < 2:
                continue
            wb = train_split["waveforms"][idx].to(device)
            lb = train_split["lengths"][idx].to(device)
            tb = train_split["token_ids"][idx].to(device)
            mb = train_split["attention_mask"][idx].to(device)
            ae, te = model(wb, lb, tb, mb)
            scale = model.logit_scale.exp().clamp(max=50.0)
            logits = scale * (ae @ te.T)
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
        scheduler.step()
        losses.append(epoch_loss / max(1, batches))

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    peak_mem = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0

    output = root / config["output_dir"] / "alignment"
    output.mkdir(parents=True, exist_ok=True)
    ckpt_path = output / "checkpoint.pt"
    ckpt_sha = save_checkpoint(
        {
            "config": config,
            "data_hash": data["data_hash"],
            "vocab_size": data["vocab_size"],
            "pad_id": data["pad_id"],
            "state_dict": model.state_dict(),
        },
        ckpt_path,
    )
    val_res = evaluate_alignment_v2(config, root, "validation")
    metadata = {
        "experiment": f"{config['id']}-alignment",
        "initialization": config["initialization"],
        "device": str(device),
        "seed": seed,
        "data_hash": data["data_hash"],
        "parameter_count": model.parameter_count(),
        "epochs": epochs,
        "start_loss": losses[0],
        "final_loss": losses[-1],
        "elapsed_seconds": elapsed,
        "peak_memory_bytes": peak_mem,
        "validation_retrieval": val_res["retrieval"],
        "validation_random_baseline": val_res["random_baseline"],
        "checkpoint_sha256": ckpt_sha,
    }
    (output / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8"
    )
    return metadata


def evaluate_alignment_v2(config: dict, root: Path, split: str = "validation") -> dict:
    if split not in {"validation", "test"}:
        raise SpeechError("alignment evaluation split must be validation or test")
    data = _build_utterance_splits_v2(config, root)
    ckpt_path = root / config["output_dir"] / "alignment" / "checkpoint.pt"
    if not ckpt_path.is_file():
        raise SpeechError(f"alignment checkpoint does not exist: {ckpt_path}")
    checkpoint = verify_and_load_checkpoint(ckpt_path, map_location="cpu")
    if checkpoint.get("data_hash") != data["data_hash"]:
        raise SpeechError("alignment checkpoint data hash does not match config")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SpeechTextAlignmentV2(
        config, int(checkpoint["vocab_size"]), pad_id=int(checkpoint["pad_id"])
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    eval_split = data["splits"][split]
    n = len(eval_split["ctc_transcripts"])
    batch_size = int(config.get("batch_size", 64))
    audio_embs: list[Tensor] = []
    text_embs: list[Tensor] = []
    with torch.no_grad():
        for start in range(0, n, batch_size):
            wb = eval_split["waveforms"][start : start + batch_size].to(device)
            lb = eval_split["lengths"][start : start + batch_size].to(device)
            tb = eval_split["token_ids"][start : start + batch_size].to(device)
            mb = eval_split["attention_mask"][start : start + batch_size].to(device)
            ae, te = model(wb, lb, tb, mb)
            audio_embs.append(ae)
            text_embs.append(te)

    metrics = _utterance_retrieval_metrics(
        torch.cat(audio_embs, dim=0), torch.cat(text_embs, dim=0), int(config["seed"])
    )
    return {
        "experiment": f"{config['id']}-alignment",
        "split": split,
        "utterances": n,
        "unique_transcripts": eval_split["unique_transcripts"],
        "unique_transcripts_ratio": eval_split["unique_transcripts"] / max(1, n),
        "speakers": sorted(set(eval_split["speakers"])),
        "source_overlap_with_train": False,
        "parameter_count": model.parameter_count(),
        "retrieval": {
            "audio_to_text": metrics["audio_to_text"],
            "text_to_audio": metrics["text_to_audio"],
        },
        "random_baseline": metrics["random"],
        "data_hash": data["data_hash"],
        "checkpoint_sha256": sha256_file(ckpt_path),
    }


def train_asr_v2(config: dict, root: Path) -> dict:
    seed = int(config["seed"])
    _seed(seed)
    data = _build_utterance_splits_v2(config, root)
    train_split = data["splits"]["train"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CTCAudioASR(config).to(device)
    epochs = int(config.get("asr_epochs", 40))
    batch_size = min(int(config["batch_size"]), max(1, len(train_split["ctc_transcripts"])))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config.get("weight_decay", 0.01)),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    perm_gen = torch.Generator().manual_seed(seed + 43)
    aug_gen = torch.Generator().manual_seed(seed + 47)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    losses: list[float] = []
    n_train = len(train_split["ctc_transcripts"])
    for _ in range(epochs):
        model.train()
        order = torch.randperm(n_train, generator=perm_gen)
        epoch_loss = 0.0
        batches = 0
        for start in range(0, n_train, batch_size):
            idx = order[start : start + batch_size]
            wb = train_split["waveforms"][idx].to(device)
            lb = train_split["lengths"][idx].to(device)
            targets_list = [train_split["ctc_targets"][int(i)] for i in idx.tolist()]
            target_lens = torch.tensor([len(t) for t in targets_list], dtype=torch.long)
            flat_targets = torch.tensor([tok for t in targets_list for tok in t], dtype=torch.long)
            log_probs, out_lengths = model(wb, lb, spec_aug_gen=aug_gen)
            loss = nn.functional.ctc_loss(
                log_probs.transpose(0, 1),
                flat_targets.to(device),
                out_lengths,
                target_lens.to(device),
                blank=0,
                zero_infinity=True,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            epoch_loss += float(loss.detach().cpu())
            batches += 1
        scheduler.step()
        losses.append(epoch_loss / max(1, batches))

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    peak_mem = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0

    output = root / config["output_dir"] / "asr"
    output.mkdir(parents=True, exist_ok=True)
    ckpt_path = output / "checkpoint.pt"
    ckpt_sha = save_checkpoint(
        {"config": config, "data_hash": data["data_hash"], "state_dict": model.state_dict()},
        ckpt_path,
    )
    val_res = evaluate_asr_v2(config, root, "validation")
    metadata = {
        "experiment": f"{config['id']}-ctc-asr",
        "initialization": config["initialization"],
        "device": str(device),
        "seed": seed,
        "data_hash": data["data_hash"],
        "ctc_vocab": list(CTC_VOCAB),
        "parameter_count": model.parameter_count(),
        "epochs": epochs,
        "start_loss": losses[0],
        "final_loss": losses[-1],
        "elapsed_seconds": elapsed,
        "peak_memory_bytes": peak_mem,
        "validation_wer": val_res["wer"],
        "validation_cer": val_res["cer"],
        "validation_exact_sequence_accuracy": val_res["exact_sequence_accuracy"],
        "checkpoint_sha256": ckpt_sha,
    }
    (output / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8"
    )
    return metadata


def evaluate_asr_v2(config: dict, root: Path, split: str = "validation") -> dict:
    if split not in {"validation", "test"}:
        raise SpeechError("ASR evaluation split must be validation or test")
    data = _build_utterance_splits_v2(config, root)
    ckpt_path = root / config["output_dir"] / "asr" / "checkpoint.pt"
    if not ckpt_path.is_file():
        raise SpeechError(f"ASR checkpoint does not exist: {ckpt_path}")
    checkpoint = verify_and_load_checkpoint(ckpt_path, map_location="cpu")
    if checkpoint.get("data_hash") != data["data_hash"]:
        raise SpeechError("ASR checkpoint data hash does not match config")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CTCAudioASR(config).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    eval_split = data["splits"][split]
    refs = eval_split["ctc_transcripts"]
    n = len(refs)
    batch_size = int(config.get("batch_size", 64))
    hyps: list[str] = []

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    with torch.no_grad():
        for start in range(0, n, batch_size):
            wb = eval_split["waveforms"][start : start + batch_size].to(device)
            lb = eval_split["lengths"][start : start + batch_size].to(device)
            log_probs, out_lengths = model(wb, lb)
            hyps.extend(greedy_ctc_decode(log_probs, out_lengths))
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    peak_mem = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0

    wer = corpus_wer(refs, hyps)
    cer = corpus_cer(refs, hyps)
    exact_acc = sum(r == h for r, h in zip(refs, hyps, strict=True)) / max(1, n)

    # Empirical baselines computed directly on TRAIN modal token/length & empty blank decoding
    train_refs = data["splits"]["train"]["ctc_transcripts"]
    digit_counts = Counter(tok for s in train_refs for tok in s.split())
    modal_digit = digit_counts.most_common(1)[0][0]
    len_counts = Counter(len(s.split()) for s in train_refs)
    modal_len = len_counts.most_common(1)[0][0]
    maj_str = " ".join([modal_digit] * modal_len)
    maj_hyps = [maj_str] * n
    blank_hyps = [""] * n

    return {
        "experiment": f"{config['id']}-ctc-asr",
        "split": split,
        "utterances": n,
        "speakers_evaluated": sorted(set(eval_split["speakers"])),
        "source_overlap_with_train": False,
        "parameter_count": model.parameter_count(),
        "wer": wer,
        "cer": cer,
        "exact_sequence_accuracy": exact_acc,
        "majority_baseline_wer": corpus_wer(refs, maj_hyps),
        "majority_baseline_cer": corpus_cer(refs, maj_hyps),
        "majority_baseline_exact_accuracy": (
            sum(r == h for r, h in zip(refs, maj_hyps, strict=True)) / max(1, n)
        ),
        "blank_baseline_wer": corpus_wer(refs, blank_hyps),
        "blank_baseline_exact_accuracy": 0.0,
        "utterances_per_second": n / max(elapsed, 1e-9),
        "peak_memory_bytes": peak_mem,
        "sample_predictions": [
            {"reference": r, "hypothesis": h}
            for r, h in list(zip(refs, hyps, strict=True))[:5]
        ],
        "data_hash": data["data_hash"],
        "checkpoint_sha256": sha256_file(ckpt_path),
    }
