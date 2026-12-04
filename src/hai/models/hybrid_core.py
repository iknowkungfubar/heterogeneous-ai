from __future__ import annotations

import json
import math
import random
import re
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import yaml
from torch import Tensor, nn

from hai.common.checkpoints import save_checkpoint, verify_and_load_checkpoint
from hai.data.pipeline import _repo_path, sha256_file
from hai.evaluation.benchmark import _manifest_path, _read_records, load_benchmark_config
from hai.memory.wtable import NUM_CHANNELS, WTableBank, load_wtable_bank
from hai.models.factor_engram import FactorEngram, RMSNorm
from hai.models.mamba2_ssd import Mamba2SSD, Mamba2State
from hai.models.mla import MLACache, MultiHeadLatentAttention
from hai.models.transformer_smoke import _split_tokens, _tracking_run


class HybridCoreError(ValueError):
    """Raised when hybrid sequence model config, provenance, or evaluation fails."""


SUPPORTED_ARCHITECTURES = frozenset({"transformer_mla", "mamba2_ssd", "hybrid_8_1"})


def load_hybrid_config(path: Path) -> dict[str, Any]:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or config.get("initialization") != "random":
        raise HybridCoreError("hybrid core config must explicitly request random initialization")
    arch = config.get("architecture")
    if arch not in SUPPORTED_ARCHITECTURES:
        raise HybridCoreError(
            f"unsupported architecture {arch!r}; expected one of {sorted(SUPPORTED_ARCHITECTURES)}"
        )
    required = ("hidden_size", "num_hidden_layers", "context_length", "seed")
    missing = [key for key in required if key not in config]
    if missing:
        raise HybridCoreError(f"hybrid core config missing required keys: {', '.join(missing)}")
    return config


class SwiGLU(nn.Module):
    """SwiGLU feed-forward network."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class HybridBlock(nn.Module):
    """Residual block pairing either Mamba-2 SSD or MLA with SwiGLU and optional FactorEngram."""

    def __init__(
        self,
        block_type: str,
        d_model: int,
        d_ff: int,
        config: dict[str, Any],
        *,
        use_engram: bool = False,
    ) -> None:
        super().__init__()
        self.block_type = block_type
        self.seq_norm = RMSNorm(d_model)
        if block_type == "mla":
            num_heads = int(config.get("num_attention_heads", 8))
            self.seq_mixer: nn.Module = MultiHeadLatentAttention(
                d_model=d_model,
                num_heads=num_heads,
                d_head=int(config.get("d_head", d_model // num_heads)),
                d_kv_latent=int(config.get("d_kv_latent", max(16, d_model // 4))),
                d_rope=int(config.get("d_rope", 16)),
            )
        elif block_type == "mamba2_ssd":
            self.seq_mixer = Mamba2SSD(
                d_model=d_model,
                num_heads=int(config.get("ssm_num_heads", config.get("num_attention_heads", 8))),
                d_state=int(config.get("ssm_d_state", 16)),
                expand=int(config.get("ssm_expand", 2)),
                conv_kernel_size=int(config.get("ssm_conv_kernel", 4)),
                chunk_size=int(config.get("ssm_chunk_size", 32)),
            )
        else:
            raise HybridCoreError(f"unknown block_type {block_type!r}")

        self.engram = (
            FactorEngram(
                d_model=d_model,
                d_mem=int(config.get("engram_d_mem", max(16, d_model // 4))),
                orders=tuple(config.get("engram_orders", (2, 3, 4))),
                num_buckets=int(config.get("engram_num_buckets", 2048)),
                slice_dim_per_order=int(config.get("engram_slice_dim", 16)),
                conv_kernel_size=int(config.get("engram_conv_kernel", 4)),
                offload_to_cpu=bool(config.get("engram_offload_to_cpu", False)),
            )
            if use_engram
            else None
        )
        self.ffn_norm = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff)

    def forward(
        self,
        hidden: Tensor,
        token_ids: Tensor,
        state: MLACache | Mamba2State | None = None,
        *,
        use_absorption: bool = False,
    ) -> tuple[Tensor, MLACache | Mamba2State]:
        normed = self.seq_norm(hidden)
        if self.block_type == "mla":
            mixed, next_state = self.seq_mixer(normed, cache=state, use_absorption=use_absorption)
        else:
            mixed, next_state = self.seq_mixer(normed, state=state)
        h = hidden + mixed
        if self.engram is not None:
            h = self.engram(h, token_ids)
        h = h + self.ffn(self.ffn_norm(h))
        return h, next_state

    def step(
        self,
        hidden_t: Tensor,
        token_window: Tensor,
        state: tuple[MLACache | Mamba2State | None, Tensor | None] | None = None,
    ) -> tuple[Tensor, tuple[MLACache | Mamba2State, Tensor | None]]:
        seq_state, engram_conv = state if state is not None else (None, None)
        if hidden_t.ndim == 2:
            hidden_t = hidden_t.unsqueeze(1)
        normed = self.seq_norm(hidden_t)
        if self.block_type == "mla":
            mixed, next_seq_state = self.seq_mixer.decode_step(normed, cache=seq_state)
        else:
            mixed, next_seq_state = self.seq_mixer.step(normed, state=seq_state)
        h = hidden_t + mixed
        next_engram_conv = engram_conv
        if self.engram is not None:
            h_step, next_engram_conv = self.engram.step(
                h.squeeze(1), token_window, conv_state=engram_conv
            )
            h = h_step.unsqueeze(1)
        h = h + self.ffn(self.ffn_norm(h))
        return h.squeeze(1), (next_seq_state, next_engram_conv)


def _hash_key_torch(cols: list[Tensor], num_buckets: int) -> Tensor:
    """Vectorized PyTorch equivalent of `hai.memory.wtable._hash_key`."""
    acc = torch.full_like(cols[0], 0x9E3779B1, dtype=torch.int64)
    for idx, col in enumerate(cols):
        mult = (0x85EBCA6B + idx * 0xC2B2AE35) & 0xFFFFFFFF
        term = ((col.to(torch.int64) + 1) * mult) & 0xFFFFFFFF
        acc = (acc ^ term) & 0xFFFFFFFF
        acc = ((acc << 13) | (acc >> 19)) & 0xFFFFFFFF
    return acc % max(1, int(num_buckets))


class WTableLogitFusion(nn.Module):
    """Learns per-channel weights and hidden-state gate over frozen TRAIN wtable-lm tables."""

    def __init__(self, d_model: int, vocab_size: int, num_channels: int = NUM_CHANNELS) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.num_channels = num_channels
        self.channel_logits = nn.Parameter(torch.zeros(num_channels))
        self.gate_proj = nn.Linear(d_model, 1)
        nn.init.constant_(self.gate_proj.bias, -2.0)
        self._gpu_cache: dict[tuple[int, str], tuple[Tensor, Tensor, Tensor, Tensor, Tensor]] = {}

    def _cached_static_tensors(
        self, wtable_bank: WTableBank, device: torch.device
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        key = (id(wtable_bank), str(device))
        cached = self._gpu_cache.get(key)
        if cached is not None:
            return cached
        dense_ids_np, dense_scores_np = wtable_bank.dense_static_tables()
        dense_ids = torch.from_numpy(dense_ids_np).to(device=device, dtype=torch.long)
        dense_scores = torch.from_numpy(dense_scores_np).to(device=device, dtype=torch.float32)
        shape_b = torch.from_numpy(wtable_bank.token_shape_buckets).to(
            device=device, dtype=torch.long
        )
        left_c = torch.from_numpy(wtable_bank.left_synonym_clusters).to(
            device=device, dtype=torch.long
        )
        right_c = torch.from_numpy(wtable_bank.right_synonym_clusters).to(
            device=device, dtype=torch.long
        )
        packed = (dense_ids, dense_scores, shape_b, left_c, right_c)
        self._gpu_cache[key] = packed
        return packed

    def forward(
        self,
        neural_logits: Tensor,
        hidden: Tensor,
        token_ids: Tensor,
        wtable_bank: WTableBank,
    ) -> Tensor:
        bsz, seq_len, _ = neural_logits.shape
        device = neural_logits.device
        if seq_len <= 1:
            cand_ids_np, cand_scores_np = wtable_bank.query_top_k_batch(
                token_ids.detach().cpu().numpy()
            )
            cand_ids = torch.from_numpy(cand_ids_np).to(device=device, dtype=torch.long)
            cand_scores = torch.from_numpy(cand_scores_np).to(device=device, dtype=torch.float32)
            cand_ids = cand_ids.clamp(0, self.vocab_size - 1)
            ch_weights = F.softmax(self.channel_logits.float(), dim=0).view(
                1, 1, self.num_channels, 1
            )
            weighted = (ch_weights * torch.exp(cand_scores.clamp(-20.0, 0.0))).reshape(
                bsz, seq_len, -1
            )
            flat_ids = cand_ids.reshape(bsz, seq_len, -1)
            table_probs = torch.zeros(
                (bsz, seq_len, self.vocab_size), dtype=torch.float32, device=device
            )
            table_probs.scatter_add_(dim=-1, index=flat_ids, src=weighted)
            table_logits = torch.log(table_probs.clamp_min(1e-7))
            gate = torch.sigmoid(self.gate_proj(hidden).float())
            fused = (1.0 - gate) * neural_logits.float() + gate * table_logits
            return fused.to(dtype=neural_logits.dtype)

        # Fully vectorized on-device fusion for sequence lengths > 1 (zero CPU transfer per batch)
        dense_ids, dense_scores, shape_b, left_c, right_c = self._cached_static_tensors(
            wtable_bank, device
        )
        b_buckets = wtable_bank.num_buckets
        cur = token_ids.to(torch.long) % self.vocab_size
        p1 = F.pad(cur[:, :-1], (1, 0), value=0) if seq_len >= 2 else torch.zeros_like(cur)
        p2 = F.pad(cur[:, :-2], (2, 0), value=0) if seq_len >= 3 else torch.zeros_like(cur)
        p3 = F.pad(cur[:, :-3], (3, 0), value=0) if seq_len >= 4 else torch.zeros_like(cur)
        t_pos = torch.arange(seq_len, device=device).view(1, seq_len)

        k1 = _hash_key_torch([cur], b_buckets)
        k2 = _hash_key_torch([p1, cur], b_buckets)
        k3 = _hash_key_torch([p2, p1, cur], b_buckets)
        k4 = _hash_key_torch([p3, p2, p1, cur], b_buckets)
        ks11 = _hash_key_torch([p2, cur], b_buckets)
        ks21 = _hash_key_torch([p3, cur], b_buckets)
        ks11_lag = _hash_key_torch([p3, p1], b_buckets)
        k_pair_or_uni = torch.where(t_pos >= 1, k2, k1)
        zero_k = torch.zeros_like(cur)

        static_keys: list[tuple[Tensor, int]] = [
            (zero_k, 0),
            (k1, 0),
            (k2, 1),
            (k3, 2),
            (k4, 3),
            (ks11, 2),
            (ks21, 3),
            (ks11_lag, 3),
            (left_c[cur], 0),
            (right_c[cur], 0),
            (k1, 0),
            (k_pair_or_uni, 0),
            (shape_b[cur], 0),
            (k_pair_or_uni, 0),
        ]

        ch_weights = F.softmax(self.channel_logits.float(), dim=0)
        table_probs = torch.zeros(
            (bsz, seq_len, self.vocab_size), dtype=torch.float32, device=device
        )
        top_k = dense_ids.shape[-1]
        for ch_idx, (keys_bt, min_t) in enumerate(static_keys):
            c_ids = dense_ids[ch_idx][keys_bt].clamp(0, self.vocab_size - 1)
            c_probs = torch.exp(dense_scores[ch_idx][keys_bt].clamp(-20.0, 0.0))
            if min_t > 0:
                mask = (t_pos >= min_t).unsqueeze(-1).to(c_probs.dtype)
                c_probs = c_probs * mask
            weighted_c = c_probs * ch_weights[ch_idx]
            table_probs.scatter_add_(
                dim=-1, index=c_ids.reshape(bsz, seq_len, top_k), src=weighted_c
            )

        # Vectorized causal in-context channels (14..17)
        tril_mask = torch.tril(torch.ones((seq_len, seq_len), device=device, dtype=torch.bool))
        tok_src = cur.unsqueeze(1).expand(bsz, seq_len, seq_len)

        # 14: ic_unigram (normalized prefix counts)
        uni_weights = tril_mask.to(torch.float32).unsqueeze(0).expand(bsz, seq_len, seq_len)
        uni_weights = uni_weights / uni_weights.sum(dim=-1, keepdim=True).clamp_min(1.0)
        table_probs.scatter_add_(dim=-1, index=tok_src, src=uni_weights * ch_weights[14])

        # 17: ic_recency (trailing 32-token exponential decay)
        dist = t_pos.view(seq_len, 1) - t_pos.view(1, seq_len)
        rec_valid = (dist >= 0) & (dist < 32)
        rec_raw = torch.where(
            rec_valid,
            torch.exp(-0.15 * dist.clamp_min(0).to(torch.float32)),
            torch.zeros_like(dist, dtype=torch.float32),
        )
        rec_norm_base = rec_raw / rec_raw.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        rec_norm = rec_norm_base.unsqueeze(0).expand(bsz, seq_len, seq_len)
        table_probs.scatter_add_(dim=-1, index=tok_src, src=rec_norm * ch_weights[17])

        # 15 & 16: ic_bigram / ic_trigram matching past positions s < t
        if seq_len >= 2:
            strict_past = torch.tril(
                torch.ones((seq_len, seq_len - 1), device=device, dtype=torch.bool), diagonal=-1
            ).unsqueeze(0)
            eq_prev = (cur[:, :, None] == cur[:, None, :-1]) & strict_past
            nxt_idx = cur[:, None, 1:].expand(bsz, seq_len, seq_len - 1)
            bi_denom = eq_prev.sum(dim=-1, keepdim=True).clamp_min(1).to(torch.float32)
            bi_w = (eq_prev.to(torch.float32) / bi_denom) * ch_weights[15]
            table_probs.scatter_add_(dim=-1, index=nxt_idx, src=bi_w)

            if seq_len >= 3:
                eq_p1 = (p1[:, :, None] == F.pad(cur[:, :-2], (1, 0), value=-1)[:, None, :]) & (
                    t_pos[:, :, None] >= 1
                )
                tri_match = eq_prev & eq_p1
                tri_denom = tri_match.sum(dim=-1, keepdim=True).clamp_min(1).to(torch.float32)
                tri_w = (tri_match.to(torch.float32) / tri_denom) * ch_weights[16]
                table_probs.scatter_add_(dim=-1, index=nxt_idx, src=tri_w)

        table_logits = torch.log(table_probs.clamp_min(1e-7))
        gate = torch.sigmoid(self.gate_proj(hidden).float())
        fused = (1.0 - gate) * neural_logits.float() + gate * table_logits
        return fused.to(dtype=neural_logits.dtype)

    def forward_last(
        self,
        neural_logits_last: Tensor,
        hidden_last: Tensor,
        full_tokens: Tensor,
        wtable_bank: WTableBank,
    ) -> Tensor:
        """Vectorized on-device wtable fusion for the final position of `full_tokens` (B, T)."""
        bsz, seq_len = full_tokens.shape
        device = neural_logits_last.device
        if seq_len == 0:
            return neural_logits_last
        dense_ids, dense_scores, shape_b, left_c, right_c = self._cached_static_tensors(
            wtable_bank, device
        )
        b_buckets = wtable_bank.num_buckets
        cur_all = full_tokens.to(torch.long) % self.vocab_size
        cur = cur_all[:, -1]
        p1 = cur_all[:, -2] if seq_len >= 2 else torch.zeros_like(cur)
        p2 = cur_all[:, -3] if seq_len >= 3 else torch.zeros_like(cur)
        p3 = cur_all[:, -4] if seq_len >= 4 else torch.zeros_like(cur)
        t_last = seq_len - 1

        k1 = _hash_key_torch([cur], b_buckets)
        k2 = _hash_key_torch([p1, cur], b_buckets)
        k3 = _hash_key_torch([p2, p1, cur], b_buckets)
        k4 = _hash_key_torch([p3, p2, p1, cur], b_buckets)
        ks11 = _hash_key_torch([p2, cur], b_buckets)
        ks21 = _hash_key_torch([p3, cur], b_buckets)
        ks11_lag = _hash_key_torch([p3, p1], b_buckets)
        k_pair_or_uni = k2 if t_last >= 1 else k1
        zero_k = torch.zeros_like(cur)

        static_keys: list[tuple[Tensor, int]] = [
            (zero_k, 0),
            (k1, 0),
            (k2, 1),
            (k3, 2),
            (k4, 3),
            (ks11, 2),
            (ks21, 3),
            (ks11_lag, 3),
            (left_c[cur], 0),
            (right_c[cur], 0),
            (k1, 0),
            (k_pair_or_uni, 0),
            (shape_b[cur], 0),
            (k_pair_or_uni, 0),
        ]

        ch_weights = F.softmax(self.channel_logits.float(), dim=0)
        table_probs = torch.zeros(
            (bsz, 1, self.vocab_size), dtype=torch.float32, device=device
        )
        top_k = dense_ids.shape[-1]
        for ch_idx, (keys_b, min_t) in enumerate(static_keys):
            if t_last < min_t:
                continue
            c_ids = dense_ids[ch_idx][keys_b].clamp(0, self.vocab_size - 1)
            c_probs = torch.exp(dense_scores[ch_idx][keys_b].clamp(-20.0, 0.0))
            weighted_c = (c_probs * ch_weights[ch_idx]).unsqueeze(1)
            table_probs.scatter_add_(
                dim=-1, index=c_ids.reshape(bsz, 1, top_k), src=weighted_c
            )

        # 14: ic_unigram
        uni_w = torch.full(
            (bsz, 1, seq_len), ch_weights[14] / float(seq_len), dtype=torch.float32, device=device
        )
        table_probs.scatter_add_(dim=-1, index=cur_all.unsqueeze(1), src=uni_w)

        # 17: ic_recency
        dist = (seq_len - 1) - torch.arange(seq_len, device=device)
        rec_raw = torch.where(
            dist < 32,
            torch.exp(-0.15 * dist.to(torch.float32)),
            torch.zeros_like(dist, dtype=torch.float32),
        )
        rec_norm = (rec_raw / rec_raw.sum().clamp_min(1e-6)) * ch_weights[17]
        table_probs.scatter_add_(
            dim=-1,
            index=cur_all.unsqueeze(1),
            src=rec_norm.view(1, 1, seq_len).expand(bsz, 1, seq_len),
        )

        # 15 & 16: ic_bigram / ic_trigram
        if seq_len >= 2:
            eq_prev = cur[:, None] == cur_all[:, :-1]
            nxt_idx = cur_all[:, 1:].unsqueeze(1)
            bi_denom = eq_prev.sum(dim=-1, keepdim=True).clamp_min(1).to(torch.float32)
            bi_w = ((eq_prev.to(torch.float32) / bi_denom) * ch_weights[15]).unsqueeze(1)
            table_probs.scatter_add_(dim=-1, index=nxt_idx, src=bi_w)

            if seq_len >= 3:
                eq_p1 = p1[:, None] == F.pad(cur_all[:, :-2], (1, 0), value=-1)
                tri_match = eq_prev & eq_p1
                tri_denom = tri_match.sum(dim=-1, keepdim=True).clamp_min(1).to(torch.float32)
                tri_w = ((tri_match.to(torch.float32) / tri_denom) * ch_weights[16]).unsqueeze(1)
                table_probs.scatter_add_(dim=-1, index=nxt_idx, src=tri_w)

        table_logits = torch.log(table_probs.clamp_min(1e-7))
        gate = torch.sigmoid(self.gate_proj(hidden_last).float())
        fused = (1.0 - gate) * neural_logits_last.float() + gate * table_logits
        return fused.to(dtype=neural_logits_last.dtype)


def _block_schedule(architecture: str, num_layers: int, mla_interval: int = 9) -> list[str]:
    if architecture == "transformer_mla":
        return ["mla"] * num_layers
    if architecture == "mamba2_ssd":
        return ["mamba2_ssd"] * num_layers
    if architecture == "hybrid_8_1":
        schedule = [
            "mla" if ((idx + 1) % mla_interval == 0) else "mamba2_ssd"
            for idx in range(num_layers)
        ]
        if num_layers > 1 and "mla" not in schedule:
            schedule[-1] = "mla"
        return schedule
    raise HybridCoreError(f"unsupported architecture: {architecture!r}")


class HybridSequenceModel(nn.Module):
    """Configurable scratch sequence core: transformer_mla, mamba2_ssd, or hybrid_8_1."""

    def __init__(
        self, config: dict[str, Any], wtable_bank: WTableBank | None = None
    ) -> None:
        super().__init__()
        self.config = dict(config)
        self.architecture = config["architecture"]
        self.vocab_size = int(config["vocab_size"])
        self.d_model = int(config["hidden_size"])
        self.d_ff = int(config.get("intermediate_size", self.d_model * 3))
        self.num_layers = int(config["num_hidden_layers"])
        self.context_length = int(config["context_length"])
        self.mla_interval = int(config.get("mla_interval", 9))

        self.token_embedding = nn.Embedding(self.vocab_size, self.d_model)
        schedule = _block_schedule(self.architecture, self.num_layers, self.mla_interval)
        self.block_schedule = tuple(schedule)

        default_engram_layers = (
            [1] if self.architecture == "hybrid_8_1" and self.num_layers > 1 else []
        )
        engram_layers = set(config.get("factor_engram_layers", default_engram_layers))
        self.blocks = nn.ModuleList(
            [
                HybridBlock(
                    block_type=btype,
                    d_model=self.d_model,
                    d_ff=self.d_ff,
                    config=config,
                    use_engram=(idx in engram_layers),
                )
                for idx, btype in enumerate(schedule)
            ]
        )
        self.final_norm = RMSNorm(self.d_model)
        self.lm_head = nn.Linear(self.d_model, self.vocab_size, bias=False)
        nn.init.normal_(self.token_embedding.weight, mean=0.0, std=0.02)
        if config.get("tie_word_embeddings", True):
            self.lm_head.weight = self.token_embedding.weight
        else:
            nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)

        self.wtable_bank = wtable_bank
        self.wtable_fusion = (
            WTableLogitFusion(self.d_model, self.vocab_size)
            if config.get("wtable_enabled", False)
            else None
        )

    def forward(self, tokens: Tensor, *, use_absorption: bool = False) -> Tensor:
        hidden = self.token_embedding(tokens)
        for block in self.blocks:
            hidden, _ = block(hidden, tokens, use_absorption=use_absorption)
        normed = self.final_norm(hidden)
        logits = self.lm_head(normed)
        if self.wtable_fusion is not None and self.wtable_bank is not None:
            logits = self.wtable_fusion(logits, normed, tokens, self.wtable_bank)
        return logits

    def forward_next_logits(self, tokens: Tensor, *, use_absorption: bool = False) -> Tensor:
        """Compute next-token logits (B, V) without materializing full-sequence wtable fusion."""
        hidden = self.token_embedding(tokens)
        for block in self.blocks:
            hidden, _ = block(hidden, tokens, use_absorption=use_absorption)
        normed_last = self.final_norm(hidden[:, -1:, :])
        logits = self.lm_head(normed_last)
        if self.wtable_fusion is not None and self.wtable_bank is not None:
            logits = self.wtable_fusion.forward_last(
                logits, normed_last, tokens, self.wtable_bank
            )
        return logits[:, 0, :]

    def step_decode(
        self,
        token_t: Tensor,
        history_tokens: Tensor,
        layer_states: list[Any] | None = None,
    ) -> tuple[Tensor, list[Any]]:
        if token_t.ndim == 1:
            token_t = token_t.unsqueeze(1)
        hidden = self.token_embedding(token_t).squeeze(1)
        next_states: list[Any] = []
        for idx, block in enumerate(self.blocks):
            prev_state = None if layer_states is None else layer_states[idx]
            hidden, nxt = block.step(hidden, history_tokens, state=prev_state)
            next_states.append(nxt)
        normed = self.final_norm(hidden)
        logits = self.lm_head(normed)
        if self.wtable_fusion is not None and self.wtable_bank is not None:
            logits = self.wtable_fusion.forward_last(
                logits.unsqueeze(1), normed.unsqueeze(1), history_tokens, self.wtable_bank
            ).squeeze(1)
        return logits, next_states

    def parameter_count(self) -> int:
        seen: set[int] = set()
        total = 0
        for param in self.parameters():
            pid = id(param)
            if pid not in seen:
                seen.add(pid)
                total += param.numel()
        return total


def _autocast_ctx(device: torch.device, precision: str):
    if device.type != "cuda" or precision not in {"fp16", "bf16"}:
        return nullcontext()
    dtype = torch.float16 if precision == "fp16" else torch.bfloat16
    return torch.amp.autocast(device_type="cuda", dtype=dtype)


def _cosine_lr(step: int, total_steps: int, base_lr: float, warmup_ratio: float) -> float:
    warmup_steps = max(0, int(total_steps * warmup_ratio))
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * float(step + 1) / float(warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(max(progress, 0.0), 1.0)
    return base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))


def evaluate_full_split_blocks(
    model: nn.Module,
    blocks: list[Tensor],
    batch_size: int,
    vocab_size: int,
    device: torch.device,
    *,
    precision: str = "fp32",
) -> dict[str, Any]:
    """Evaluate exact token-weighted cross-entropy across ALL blocks of a split."""
    if not blocks:
        raise HybridCoreError("cannot evaluate an empty split")
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    with torch.no_grad():
        for start in range(0, len(blocks), max(1, batch_size)):
            chunk = torch.stack(blocks[start : start + max(1, batch_size)]).to(device)
            inputs, targets = chunk[:, :-1], chunk[:, 1:]
            with _autocast_ctx(device, precision):
                logits = model(inputs)
                loss_sum = F.cross_entropy(
                    logits.float().reshape(-1, vocab_size),
                    targets.reshape(-1),
                    reduction="sum",
                )
            total_loss += float(loss_sum.cpu())
            total_tokens += int(targets.numel())
    mean_loss = total_loss / max(1, total_tokens)
    return {
        "loss": mean_loss,
        "perplexity": float(math.exp(min(mean_loss, 20.0))),
        "evaluated_blocks": len(blocks),
        "evaluated_tokens": total_tokens,
    }


def _resolve_wtable_bank(config: dict[str, Any], root: Path) -> WTableBank | None:
    if not config.get("wtable_enabled", False):
        return None
    wtable_dir_raw = config.get("wtable_dir")
    if not wtable_dir_raw:
        return None
    wtable_dir = Path(wtable_dir_raw)
    if not wtable_dir.is_absolute():
        wtable_dir = root / wtable_dir
    if not (wtable_dir / "manifest.json").is_file():
        return None
    return load_wtable_bank(wtable_dir)


def train_hybrid_model(
    config_path: Path,
    tokenizer_path: Path,
    manifest_path: Path,
    output: Path,
    max_steps: int,
    resume: Path | None = None,
    *,
    wtable_bank: WTableBank | None = None,
) -> dict[str, Any]:
    config = load_hybrid_config(config_path)
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    root = config_path.resolve().parents[2]
    train = manifest["processed"]["train"]
    validation = manifest["processed"]["validation"]
    train_path = _repo_path(root, train["path"], "train")
    validation_path = _repo_path(root, validation["path"], "validation")
    if (
        sha256_file(train_path) != train["sha256"]
        or sha256_file(validation_path) != validation["sha256"]
    ):
        raise HybridCoreError("dataset split checksum verification failed")

    config["vocab_size"] = len(
        json.loads(tokenizer_path.read_text(encoding="utf-8"))["model"]["vocab"]
    )
    torch.manual_seed(config["seed"])
    random.seed(config["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bank = wtable_bank if wtable_bank is not None else _resolve_wtable_bank(config, root)
    model = HybridSequenceModel(config, wtable_bank=bank).to(device)

    base_lr = float(config.get("learning_rate", 3e-4))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=base_lr,
        weight_decay=float(config.get("weight_decay", 0.1)),
    )
    precision = str(config.get("precision", "fp32"))
    use_scaler = device.type == "cuda" and precision == "fp16"
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    start_step = 0
    if resume:
        ckpt = verify_and_load_checkpoint(resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_step = int(ckpt["step"])

    train_blocks = _split_tokens(train_path, tokenizer_path, config["context_length"])
    if not train_blocks:
        raise HybridCoreError("train split produced no token blocks")

    accum_steps = max(1, int(config.get("gradient_accumulation_steps", 1)))
    micro_bsz = int(config.get("micro_batch_size", 4))
    warmup_ratio = float(config.get("warmup_ratio", 0.03))
    scheduler_kind = str(config.get("scheduler", "cosine"))
    clip_norm = float(config.get("gradient_clip_norm", 1.0))

    model.train()
    losses: list[float] = []
    block_cursor = start_step * accum_steps
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started_at = time.perf_counter()
    with _tracking_run(output, config, manifest, tokenizer_path) as tracker:
        for step in range(start_step, max_steps):
            if scheduler_kind == "cosine":
                lr_now = _cosine_lr(step, max_steps, base_lr, warmup_ratio)
                for group in optimizer.param_groups:
                    group["lr"] = lr_now
            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0
            for _ in range(accum_steps):
                selected = [
                    train_blocks[(block_cursor * micro_bsz + idx) % len(train_blocks)]
                    for idx in range(micro_bsz)
                ]
                block_cursor += 1
                batch = torch.stack(selected).to(device)
                inputs, targets = batch[:, :-1], batch[:, 1:]
                with _autocast_ctx(device, precision):
                    logits = model(inputs)
                    loss = F.cross_entropy(
                        logits.float().reshape(-1, config["vocab_size"]),
                        targets.reshape(-1),
                    )
                scaled_loss = loss / float(accum_steps)
                if use_scaler:
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()
                step_loss += float(loss.detach().cpu()) / float(accum_steps)
            if use_scaler:
                scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
            if use_scaler:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            losses.append(step_loss)
            if tracker is not None:
                tracker.log_metric("train_loss", step_loss, step=step + 1)

        elapsed_seconds = max(time.perf_counter() - started_at, 1e-6)
        steps_ran = max(1, max_steps - start_step)
        tokens_processed = steps_ran * accum_steps * micro_bsz * int(config["context_length"])
        peak_memory_bytes = (
            int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
        )

        checkpoint_path = output / "checkpoint.pt"
        ckpt_sha = save_checkpoint(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "step": max_steps,
                "config": config,
                "rng": torch.get_rng_state(),
            },
            checkpoint_path,
        )
        summary = {
            "experiment": output.name,
            "architecture": model.architecture,
            "device": str(device),
            "precision": precision,
            "parameter_count": model.parameter_count(),
            "start_loss": losses[0] if losses else 0.0,
            "final_loss": losses[-1] if losses else 0.0,
            "steps": max_steps,
            "micro_batch_size": micro_bsz,
            "gradient_accumulation_steps": accum_steps,
            "tokens_processed": tokens_processed,
            "elapsed_seconds": elapsed_seconds,
            "steps_per_second": steps_ran / elapsed_seconds,
            "tokens_per_second": tokens_processed / elapsed_seconds,
            "peak_memory_bytes": peak_memory_bytes,
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": ckpt_sha,
        }
        (output / "metadata.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
        )
        if tracker is not None:
            tracker.log_metric("parameter_count", model.parameter_count(), step=max_steps)
            tracker.log_metric("peak_memory_bytes", peak_memory_bytes, step=max_steps)
            tracker.log_metric("tokens_per_second", summary["tokens_per_second"], step=max_steps)
            tracker.log_artifact(str(checkpoint_path), artifact_path="checkpoints")

    return summary


def evaluate_hybrid_model(
    config_path: Path,
    tokenizer_path: Path,
    manifest_path: Path,
    checkpoint_path: Path,
    *,
    split: str = "validation",
    wtable_bank: WTableBank | None = None,
) -> dict[str, Any]:
    if split not in {"validation", "test"}:
        raise HybridCoreError("evaluation split must be validation or test")
    config = load_hybrid_config(config_path)
    config["vocab_size"] = len(
        json.loads(tokenizer_path.read_text(encoding="utf-8"))["model"]["vocab"]
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = verify_and_load_checkpoint(checkpoint_path, map_location=device)
    root = config_path.resolve().parents[2]
    bank = wtable_bank if wtable_bank is not None else _resolve_wtable_bank(config, root)
    model = HybridSequenceModel(config, wtable_bank=bank).to(device)
    model.load_state_dict(checkpoint["model"])

    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    split_info = manifest["processed"][split]
    split_path = _repo_path(root, split_info["path"], split)
    if sha256_file(split_path) != split_info["sha256"]:
        raise HybridCoreError(f"{split} split SHA-256 verification failed")
    blocks = _split_tokens(split_path, tokenizer_path, config["context_length"])
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started_at = time.perf_counter()
    metrics = evaluate_full_split_blocks(
        model,
        blocks,
        int(config.get("micro_batch_size", 4)),
        config["vocab_size"],
        device,
        precision=str(config.get("precision", "fp32")),
    )
    elapsed_seconds = max(time.perf_counter() - started_at, 1e-6)
    peak_memory_bytes = (
        int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
    )
    return {
        "split": split,
        "architecture": model.architecture,
        "parameter_count": model.parameter_count(),
        **metrics,
        "elapsed_seconds": elapsed_seconds,
        "tokens_per_second": metrics["evaluated_tokens"] / elapsed_seconds,
        "peak_memory_bytes": peak_memory_bytes,
        "checkpoint_sha256": sha256_file(checkpoint_path),
    }


def generate_hybrid_text(
    config_path: Path,
    tokenizer_path: Path,
    checkpoint_path: Path,
    prompt: str,
    max_new_tokens: int = 32,
) -> dict[str, Any]:
    config = load_hybrid_config(config_path)
    config["vocab_size"] = len(
        json.loads(tokenizer_path.read_text(encoding="utf-8"))["model"]["vocab"]
    )
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = verify_and_load_checkpoint(checkpoint_path, map_location=device)
    root = config_path.resolve().parents[2]
    bank = _resolve_wtable_bank(config, root)
    model = HybridSequenceModel(config, wtable_bank=bank).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    tokens = torch.tensor([tokenizer.encode(prompt).ids], dtype=torch.long, device=device)
    with torch.no_grad():
        for _ in range(max_new_tokens):
            context = tokens[:, -config["context_length"] :]
            next_token = model.forward_next_logits(context).argmax(dim=-1, keepdim=True)
            tokens = torch.cat((tokens, next_token), dim=1)
    return {
        "prompt": prompt,
        "architecture": model.architecture,
        "text": tokenizer.decode(tokens[0].tolist(), skip_special_tokens=False),
    }


def _augment_formalizer_train_record(
    prompt: str, formal_target: dict[str, Any], rng: random.Random
) -> tuple[str, dict[str, str]]:
    """Generate a number-consistent TRAIN-only formalizer variant without touching val/test."""
    op = str(formal_target["op"])
    expr = str(formal_target["formal_expr"])
    matches = list(re.finditer(r"\d+(?:\.\d+)?", prompt))
    orig_nums = [m.group(0) for m in matches]
    if not orig_nums or len(set(orig_nums)) != len(orig_nums):
        return prompt, {"op": op, "formal_expr": expr}

    new_nums: list[str] | None = None
    if op == "unit_conversion" and len(orig_nums) == 1:
        new_nums = [str(rng.randint(2, 55))]
    elif op == "arithmetic" and len(orig_nums) == 3:
        for _ in range(16):
            p = rng.randint(2, 15)
            e = rng.randint(3, 15)
            g = rng.randint(1, min(28, p * e - 1))
            cand = [str(p), str(e), str(g)]
            if len(set(cand)) == 3:
                new_nums = cand
                break
    elif op == "linear_equations" and len(orig_nums) == 3:
        for _ in range(16):
            a = rng.randint(2, 9)
            x = rng.randint(4, 15)
            b = rng.randint(1, min(20, a * x - 1))
            c = (a * x + b) if "+" in expr else (a * x - b)
            cand = [str(a), str(b), str(c)]
            if c > 0 and len(set(cand)) == 3:
                new_nums = cand
                break
    elif op == "date_arithmetic" and len(orig_nums) == 4 and "2026" in orig_nums:
        date_m = re.search(r"(\d{4})-(\d{2})-(\d{2})", expr)
        if date_m is not None:
            y_s, m_s, d_s = date_m.groups()
            if {y_s, m_s, d_s}.issubset(orig_nums):
                for _ in range(16):
                    mo = f"{rng.randint(2, 9):02d}"
                    da = f"{rng.randint(1, 22):02d}"
                    off = str(rng.randint(3, 25))
                    if len({y_s, mo, da, off}) == 4:
                        new_nums = []
                        for tok in orig_nums:
                            if tok == y_s:
                                new_nums.append(y_s)
                            elif tok == m_s:
                                new_nums.append(mo)
                            elif tok == d_s:
                                new_nums.append(da)
                            else:
                                new_nums.append(off)
                        break

    if not new_nums or len(new_nums) != len(orig_nums):
        return prompt, {"op": op, "formal_expr": expr}

    mapping = dict(zip(orig_nums, new_nums, strict=True))
    new_prompt = re.sub(
        r"\d+(?:\.\d+)?", lambda m: mapping.get(m.group(0), m.group(0)), prompt
    )
    new_expr = re.sub(
        r"\d+(?:\.\d+)?", lambda m: mapping.get(m.group(0), m.group(0)), expr
    )
    try:
        from hai.experts.protocol import execute_formal_spec

        execute_formal_spec(op, new_expr)
    except Exception:
        return prompt, {"op": op, "formal_expr": expr}

    prompt_num_set = set(re.findall(r"\d+(?:\.\d+)?", new_prompt))
    expr_num_set = set(re.findall(r"\d+(?:\.\d+)?", new_expr))
    if not expr_num_set.issubset(prompt_num_set):
        return prompt, {"op": op, "formal_expr": expr}
    return new_prompt, {"op": op, "formal_expr": new_expr}


def sft_adapt_hybrid_model(
    config_path: Path,
    tokenizer_path: Path,
    checkpoint_path: Path,
    benchmark_config_path: Path,
    output: Path,
    *,
    max_steps: int = 150,
    learning_rate: float = 1.5e-4,
    target_schema: str = "direct_answer",
    wtable_bank: WTableBank | None = None,
) -> dict[str, Any]:
    """Fine-tune a project scratch checkpoint strictly on benchmark TRAIN JSON outputs."""
    if target_schema not in {"direct_answer", "formalizer"}:
        raise HybridCoreError(f"unsupported target_schema: {target_schema!r}")
    config = load_hybrid_config(config_path)
    config["vocab_size"] = len(
        json.loads(tokenizer_path.read_text(encoding="utf-8"))["model"]["vocab"]
    )
    root = config_path.resolve().parents[2]
    bench_cfg = load_benchmark_config(benchmark_config_path)
    bench_manifest = yaml.safe_load(_manifest_path(root, bench_cfg).read_text(encoding="utf-8"))
    # Strict split isolation: read TRAIN records only (never validation or test).
    train_records = _read_records(root, bench_manifest, "train")
    train_sha = bench_manifest["splits"]["train"]["sha256"]

    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    eos_id = tokenizer.token_to_id("<eos>")
    pad_id = tokenizer.token_to_id("<pad>") or 0
    if eos_id is None:
        raise HybridCoreError("tokenizer has no <eos> token")

    max_ctx = int(config["context_length"])
    aug_rng = random.Random(int(config["seed"]) + 17)
    samples: list[tuple[list[int], list[int]]] = []
    for rec in train_records:
        if target_schema == "formalizer":
            formal_target = rec.get("formal_target")
            if not isinstance(formal_target, dict):
                continue
            pairs = [
                (
                    str(rec["prompt"]),
                    {
                        "op": str(formal_target["op"]),
                        "formal_expr": str(formal_target["formal_expr"]),
                    },
                )
            ]
            for _ in range(4):
                pairs.append(
                    _augment_formalizer_train_record(
                        str(rec["prompt"]), formal_target, aug_rng
                    )
                )
        else:
            pairs = [(str(rec["prompt"]), {"answer": rec["answer"]})]

        for prompt_text, target_payload in pairs:
            prompt_ids = tokenizer.encode(prompt_text.rstrip() + "\n").ids
            target_json = json.dumps(target_payload, ensure_ascii=False)
            target_ids = tokenizer.encode(target_json).ids + [int(eos_id)]
            full = prompt_ids + target_ids
            labels = ([-100] * len(prompt_ids)) + target_ids
            if len(full) > max_ctx:
                full = full[-max_ctx:]
                labels = labels[-max_ctx:]
            samples.append((full, labels))
    if not samples:
        raise HybridCoreError(
            f"benchmark TRAIN split produced no SFT samples for target_schema={target_schema!r}"
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    parent_sha = sha256_file(checkpoint_path)
    parent_ckpt = verify_and_load_checkpoint(checkpoint_path, map_location=device)
    bank = wtable_bank if wtable_bank is not None else _resolve_wtable_bank(config, root)
    model = HybridSequenceModel(config, wtable_bank=bank).to(device)
    model.load_state_dict(parent_ckpt["model"])

    torch.manual_seed(int(config["seed"]))
    random.seed(int(config["seed"]))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=float(config.get("weight_decay", 0.05)),
    )
    precision = str(config.get("precision", "fp32"))
    use_scaler = device.type == "cuda" and precision == "fp16"
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    batch_size = min(16, len(samples))
    clip_norm = float(config.get("gradient_clip_norm", 1.0))

    model.train()
    losses: list[float] = []
    rng = random.Random(int(config["seed"]))
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started_at = time.perf_counter()

    for step in range(max_steps):
        lr_now = _cosine_lr(step, max_steps, learning_rate, 0.05)
        for group in optimizer.param_groups:
            group["lr"] = lr_now

        chosen = [samples[rng.randrange(len(samples))] for _ in range(batch_size)]
        seq_max = min(max_ctx, max(len(item[0]) for item in chosen))
        in_mat = torch.full((batch_size, seq_max), pad_id, dtype=torch.long, device=device)
        lbl_mat = torch.full((batch_size, seq_max), -100, dtype=torch.long, device=device)
        for b_idx, (inp, lbl) in enumerate(chosen):
            length = min(len(inp), seq_max)
            in_mat[b_idx, :length] = torch.tensor(inp[:length], dtype=torch.long, device=device)
            lbl_mat[b_idx, :length] = torch.tensor(lbl[:length], dtype=torch.long, device=device)

        x_in = in_mat[:, :-1]
        y_tgt = lbl_mat[:, 1:]
        optimizer.zero_grad(set_to_none=True)
        with _autocast_ctx(device, precision):
            logits = model(x_in)
            loss = F.cross_entropy(
                logits.float().reshape(-1, config["vocab_size"]),
                y_tgt.reshape(-1),
                ignore_index=-100,
            )
        if use_scaler:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
            optimizer.step()
        losses.append(float(loss.detach().cpu()))

    elapsed_seconds = max(time.perf_counter() - started_at, 1e-6)
    peak_memory_bytes = (
        int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
    )
    ckpt_path = output / "checkpoint.pt"
    ckpt_sha = save_checkpoint(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "step": max_steps,
            "config": config,
            "rng": torch.get_rng_state(),
        },
        ckpt_path,
    )
    summary = {
        "experiment": output.name,
        "architecture": model.architecture,
        "target_schema": target_schema,
        "train_samples": len(samples),
        "parent_checkpoint": str(checkpoint_path),
        "parent_checkpoint_sha256": parent_sha,
        "benchmark_id": bench_manifest["benchmark_id"],
        "benchmark_train_sha256": train_sha,
        "train_split_only": True,
        "sft_prompt_newline": True,
        "steps": max_steps,
        "start_loss": losses[0] if losses else 0.0,
        "final_loss": losses[-1] if losses else 0.0,
        "elapsed_seconds": elapsed_seconds,
        "peak_memory_bytes": peak_memory_bytes,
        "checkpoint": str(ckpt_path),
        "checkpoint_sha256": ckpt_sha,
    }
    (output / "metadata.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    return summary
