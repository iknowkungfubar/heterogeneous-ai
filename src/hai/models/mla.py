from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from hai.models.factor_engram import RMSNorm


@dataclass
class MLACache:
    """Compressed KV cache storing only (c_t^{KV}, k_t^R) per token."""

    c_kv: Tensor  # (B, T_cached, d_kv_latent)
    k_rope: Tensor  # (B, T_cached, d_rope)


def apply_rope(x: Tensor, positions: Tensor, base: float = 10000.0) -> Tensor:
    """Apply Rotary Position Embeddings along the last dimension (even size)."""
    dim = x.shape[-1]
    if dim % 2 != 0:
        raise ValueError(f"RoPE dimension must be even, got {dim}")
    half = dim // 2
    inv_freq = 1.0 / (
        base ** (torch.arange(0, half, device=x.device, dtype=torch.float32) / half)
    )
    angles = positions.to(dtype=torch.float32).unsqueeze(-1) * inv_freq.unsqueeze(0)
    cos = torch.cos(angles)
    sin = torch.sin(angles)
    while cos.ndim < x.ndim:
        cos = cos.unsqueeze(-2)
        sin = sin.unsqueeze(-2)
    x_fp32 = x.float()
    x_even = x_fp32[..., 0::2]
    x_odd = x_fp32[..., 1::2]
    out_even = x_even * cos - x_odd * sin
    out_odd = x_even * sin + x_odd * cos
    out = torch.stack((out_even, out_odd), dim=-1).flatten(-2)
    return out.to(dtype=x.dtype)


class MultiHeadLatentAttention(nn.Module):
    """Decoupled-RoPE Multi-Head Latent Attention with matrix absorption (Eqs. 3-4)."""

    def __init__(
        self,
        d_model: int,
        num_heads: int = 8,
        d_head: int = 64,
        d_kv_latent: int = 64,
        d_rope: int = 32,
    ) -> None:
        super().__init__()
        if d_rope % 2 != 0:
            raise ValueError("d_rope must be even")
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_head = d_head
        self.d_kv_latent = d_kv_latent
        self.d_rope = d_rope
        self.scale = 1.0 / math.sqrt(d_head + d_rope)

        # Eq. (3): compressed latent c_t^{KV} and shared decoupled RoPE key k_t^R
        self.w_dkv = nn.Linear(d_model, d_kv_latent, bias=False)
        self.kv_norm = RMSNorm(d_kv_latent)
        self.w_kr = nn.Linear(d_model, d_rope, bias=False)

        # Per-head content and RoPE queries
        self.w_qc = nn.Linear(d_model, num_heads * d_head, bias=False)
        self.w_qr = nn.Linear(d_model, num_heads * d_rope, bias=False)

        # Per-head up-projections W_i^{UK}, W_i^{UV} in R^{d_h x d_c}
        init_scale = d_kv_latent**-0.5
        self.w_uk = nn.Parameter(torch.randn(num_heads, d_head, d_kv_latent) * init_scale)
        self.w_uv = nn.Parameter(torch.randn(num_heads, d_head, d_kv_latent) * init_scale)
        self.w_o = nn.Linear(num_heads * d_head, d_model, bias=False)

    def kv_cache_elements_per_token(self) -> int:
        return self.d_kv_latent + self.d_rope

    def mha_kv_elements_per_token(self) -> int:
        return 2 * self.num_heads * (self.d_head + self.d_rope)

    def forward(
        self,
        hidden: Tensor,
        cache: MLACache | None = None,
        *,
        use_absorption: bool = False,
    ) -> tuple[Tensor, MLACache]:
        bsz, seq_len, _ = hidden.shape
        past_len = 0 if cache is None else cache.c_kv.shape[1]
        positions = torch.arange(
            past_len, past_len + seq_len, device=hidden.device, dtype=torch.long
        ).unsqueeze(0)

        c_kv_new = self.kv_norm(self.w_dkv(hidden))
        k_rope_new = apply_rope(self.w_kr(hidden), positions)
        if cache is not None:
            c_kv_all = torch.cat((cache.c_kv, c_kv_new), dim=1)
            k_rope_all = torch.cat((cache.k_rope, k_rope_new), dim=1)
        else:
            c_kv_all = c_kv_new
            k_rope_all = k_rope_new
        next_cache = MLACache(c_kv=c_kv_all, k_rope=k_rope_all)

        q_c = self.w_qc(hidden).view(bsz, seq_len, self.num_heads, self.d_head)
        q_r = apply_rope(
            self.w_qr(hidden).view(bsz, seq_len, self.num_heads, self.d_rope),
            positions,
        )

        total_len = c_kv_all.shape[1]
        if use_absorption:
            # Eq. (4) absorbed path: never materialize uncompressed K, V
            q_absorbed = torch.einsum("bshf,hfd->bshd", q_c, self.w_uk)
            scores_c = torch.einsum("bshd,btd->bhst", q_absorbed, c_kv_all)
        else:
            k_c = torch.einsum("btd,hfd->bthf", c_kv_all, self.w_uk)
            scores_c = torch.einsum("bshf,bthf->bhst", q_c, k_c)

        scores_r = torch.einsum("bshr,btr->bhst", q_r, k_rope_all)
        scores = (scores_c + scores_r) * self.scale

        # Causal mask over [past_len .. past_len + seq_len - 1] vs [0 .. total_len - 1]
        q_idx = torch.arange(past_len, past_len + seq_len, device=hidden.device)[:, None]
        k_idx = torch.arange(total_len, device=hidden.device)[None, :]
        causal_mask = k_idx <= q_idx
        scores = scores.masked_fill(~causal_mask.view(1, 1, seq_len, total_len), float("-inf"))
        attn = F.softmax(scores.float(), dim=-1).to(dtype=hidden.dtype)

        if use_absorption:
            latent_ctx = torch.einsum("bhst,btd->bshd", attn, c_kv_all)
            out_heads = torch.einsum("bshd,hfd->bshf", latent_ctx, self.w_uv)
        else:
            v = torch.einsum("btd,hfd->bthf", c_kv_all, self.w_uv)
            out_heads = torch.einsum("bhst,bthf->bshf", attn, v)

        out = self.w_o(out_heads.reshape(bsz, seq_len, self.num_heads * self.d_head))
        return out, next_cache

    def decode_step(
        self, hidden_t: Tensor, cache: MLACache | None = None
    ) -> tuple[Tensor, MLACache]:
        """Single-token matrix-absorbed decode step."""
        squeezed = hidden_t.ndim == 2
        if squeezed:
            hidden_t = hidden_t.unsqueeze(1)
        out, next_cache = self.forward(hidden_t, cache=cache, use_absorption=True)
        return (out.squeeze(1) if squeezed else out), next_cache
