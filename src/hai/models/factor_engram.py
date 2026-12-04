from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        x_fp32 = x.float()
        rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_fp32 * rms).to(dtype=x.dtype) * self.weight


class FactorEngram(nn.Module):
    """Factorized N-gram memory with basis-level gating (Eqs. 6-10)."""

    def __init__(
        self,
        d_model: int,
        d_mem: int = 64,
        orders: tuple[int, ...] = (2, 3, 4),
        num_buckets: int = 4096,
        slice_dim_per_order: int = 16,
        conv_kernel_size: int = 4,
        offload_to_cpu: bool = False,
    ) -> None:
        super().__init__()
        if not orders:
            raise ValueError("FactorEngram requires at least one N-gram order")
        self.d_model = d_model
        self.d_mem = d_mem
        self.orders = tuple(orders)
        self.num_buckets = num_buckets
        self.slice_dim_per_order = slice_dim_per_order
        self.conv_kernel_size = conv_kernel_size
        self.offload_to_cpu = offload_to_cpu
        self.basis_dim = len(self.orders) * slice_dim_per_order

        # Sparse N-gram coefficient tables E_b in R^{M_b x s_b}
        self.tables = nn.ParameterList(
            [
                nn.Parameter(torch.randn(num_buckets, slice_dim_per_order) * 0.02)
                for _ in self.orders
            ]
        )
        # Shared dictionary matrix D in R^{s x d_m}, query Q and value V in R^{d x d_m}
        self.dictionary = nn.Parameter(torch.randn(self.basis_dim, d_mem) * (d_mem**-0.5))
        self.query_proj = nn.Linear(d_model, d_mem, bias=False)
        self.value_proj = nn.Linear(d_mem, d_model, bias=False)
        self.query_norm = RMSNorm(d_mem)
        self.conv_norm = RMSNorm(d_model)
        self.conv = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=conv_kernel_size,
            groups=d_model,
            padding=0,
        )

    def _causal_ngram_hashes(self, token_ids: Tensor, order: int) -> Tensor:
        """Compute deterministic causal rolling hash phi_b(g_{t, n_b}) strictly from <= t."""
        bsz, seq_len = token_ids.shape
        device = token_ids.device
        padded = F.pad(token_ids.long(), (order - 1, 0), value=0)
        acc = torch.zeros((bsz, seq_len), dtype=torch.int64, device=device)
        primes = (1315423911, 2654435761, 2246822519, 3266489917, 668265263)
        for offset in range(order):
            window_tok = padded[:, offset : offset + seq_len]
            mult = primes[offset % len(primes)]
            acc = (acc * 131 + (window_tok + 1) * mult) % self.num_buckets
        return acc

    def lookup_coefficients(self, token_ids: Tensor) -> Tensor:
        """Gather sparse coefficients z_t in R^{B x T x s} (Eq. 6)."""
        target_device = token_ids.device
        slices: list[Tensor] = []
        for order, table in zip(self.orders, self.tables, strict=True):
            indices = self._causal_ngram_hashes(token_ids, order)
            if self.offload_to_cpu and table.device.type == "cpu" and target_device.type != "cpu":
                gathered = table[indices.cpu()].to(target_device, non_blocking=True)
            else:
                gathered = table[indices.to(table.device)].to(target_device)
            slices.append(gathered)
        return torch.cat(slices, dim=-1)

    def forward(self, hidden: Tensor, token_ids: Tensor) -> Tensor:
        """Apply FactorEngram basis-level gating and causal depthwise conv (Eqs. 6-10)."""
        z_t = self.lookup_coefficients(token_ids)
        # Eq. (7): q_t = RMSNorm(Q^T h_t), alpha_t = sigmoid((D q_t) / sqrt(d_m))
        q_t = self.query_norm(self.query_proj(hidden))
        gate_logits = torch.matmul(q_t, self.dictionary.t()) / math.sqrt(self.d_mem)
        alpha_t = torch.sigmoid(gate_logits)
        # Eq. (8): z_tilde = z_t * alpha_t, e_t = D^T z_tilde
        z_tilde = z_t * alpha_t
        e_t = torch.matmul(z_tilde, self.dictionary)
        # Eq. (9): u_t = V e_t, m_t = u_t + SiLU(Conv1D(RMSNorm(u_{<= t}))_t)
        u_t = self.value_proj(e_t)
        normed = self.conv_norm(u_t).transpose(1, 2)
        padded = F.pad(normed, (self.conv_kernel_size - 1, 0))
        conv_out = self.conv(padded).transpose(1, 2)
        m_t = u_t + F.silu(conv_out)
        # Eq. (10): residual connection
        return hidden + m_t

    def step(
        self,
        hidden_t: Tensor,
        token_window: Tensor,
        conv_state: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Single-step causal execution matching forward() at the final token."""
        if hidden_t.ndim == 2:
            hidden_t = hidden_t.unsqueeze(1)
        bsz = hidden_t.shape[0]
        device = hidden_t.device
        # Lookup only at the final token position of token_window
        last_indices = [
            self._causal_ngram_hashes(token_window, order)[:, -1:] for order in self.orders
        ]
        slices = []
        for idx, table in zip(last_indices, self.tables, strict=True):
            slices.append(table[idx.to(table.device)].to(device))
        z_t = torch.cat(slices, dim=-1)

        q_t = self.query_norm(self.query_proj(hidden_t))
        alpha_t = torch.sigmoid(torch.matmul(q_t, self.dictionary.t()) / math.sqrt(self.d_mem))
        e_t = torch.matmul(z_t * alpha_t, self.dictionary)
        u_t = self.value_proj(e_t)
        u_norm = self.conv_norm(u_t).transpose(1, 2)  # (B, d, 1)

        if conv_state is None:
            conv_state = torch.zeros(
                (bsz, self.d_model, self.conv_kernel_size - 1),
                dtype=u_norm.dtype,
                device=device,
            )
        window = torch.cat([conv_state, u_norm], dim=-1)
        conv_out = self.conv(window).transpose(1, 2)
        next_conv_state = window[:, :, 1:].detach()
        m_t = u_t + F.silu(conv_out)
        return (hidden_t + m_t).squeeze(1), next_conv_state
