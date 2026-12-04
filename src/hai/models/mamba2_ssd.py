from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from hai.models.factor_engram import RMSNorm


@dataclass
class Mamba2State:
    """O(1)-memory recurrent inference state for Mamba-2 SSD."""

    conv_state: Tensor  # (B, conv_dim, conv_kernel_size - 1)
    ssm_state: Tensor  # (B, num_heads, d_state, d_head)


def ssd_chunked_forward(
    x: Tensor,
    a: Tensor,
    b_proj: Tensor,
    c_proj: Tensor,
    d_skip: Tensor,
    chunk_size: int = 32,
    initial_state: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Chunked 1-semiseparable SSD matmul forward (Eqs. 1-2).

    Shapes:
        x: (B, L, H, d_head)
        a: (B, L, H) in (0, 1)
        b_proj: (B, L, H, N)
        c_proj: (B, L, H, N)
        d_skip: (H,)
    """
    bsz, seq_len, num_heads, d_head = x.shape
    d_state = b_proj.shape[-1]
    device = x.device
    orig_dtype = x.dtype

    state = (
        torch.zeros((bsz, num_heads, d_state, d_head), dtype=torch.float32, device=device)
        if initial_state is None
        else initial_state.float()
    )

    pad_len = (chunk_size - (seq_len % chunk_size)) % chunk_size
    if pad_len > 0:
        x_f = F.pad(x.float(), (0, 0, 0, 0, 0, pad_len))
        b_f = F.pad(b_proj.float(), (0, 0, 0, 0, 0, pad_len))
        c_f = F.pad(c_proj.float(), (0, 0, 0, 0, 0, pad_len))
        # Pad decay with 1.0 so final state matches the state at seq_len - 1 exactly.
        a_f = F.pad(a.float(), (0, 0, 0, pad_len), value=1.0)
    else:
        x_f = x.float()
        b_f = b_proj.float()
        c_f = c_proj.float()
        a_f = a.float()

    num_chunks = x_f.shape[1] // chunk_size
    x_c = x_f.view(bsz, num_chunks, chunk_size, num_heads, d_head)
    b_c = b_f.view(bsz, num_chunks, chunk_size, num_heads, d_state)
    c_c = c_f.view(bsz, num_chunks, chunk_size, num_heads, d_state)
    a_c = a_f.view(bsz, num_chunks, chunk_size, num_heads)

    log_a = torch.log(a_c.clamp_min(1e-7))
    g = torch.cumsum(log_a, dim=2)  # (B, K, C, H)

    # 1. Intra-chunk causal 1-SS block: L_{i,j} = exp(g_i - g_j) for i >= j
    g_bh = g.permute(0, 1, 3, 2)  # (B, K, H, C)
    diff = g_bh.unsqueeze(-1) - g_bh.unsqueeze(-2)  # (B, K, H, C, C)
    causal = torch.tril(torch.ones((chunk_size, chunk_size), dtype=torch.bool, device=device))
    l_mask = torch.exp(diff.masked_fill(~causal, float("-inf")))
    cb = torch.einsum("bkihn,bkjhn->bkhij", c_c, b_c)
    y_diag = torch.einsum("bkhij,bkjhd->bkihd", l_mask * cb, x_c)

    # 2. Local chunk final state and decay across chunks
    decay_to_end = torch.exp(g[:, :, -1:, :] - g)  # (B, K, C, H)
    h_local = torch.einsum("bkch,bkchn,bkchd->bkhnd", decay_to_end, b_c, x_c)
    chunk_decay = torch.exp(g[:, :, -1, :])  # (B, K, H)

    states_before: list[Tensor] = []
    for k_idx in range(num_chunks):
        states_before.append(state)
        state = chunk_decay[:, k_idx, :, None, None] * state + h_local[:, k_idx]

    s_before = torch.stack(states_before, dim=1)  # (B, K, H, N, d_head)
    decay_from_start = torch.exp(g)  # (B, K, C, H)
    y_off = torch.einsum("bkch,bkhnd,bkchn->bkchd", decay_from_start, s_before, c_c)

    y_full = (y_diag + y_off).reshape(bsz, num_chunks * chunk_size, num_heads, d_head)
    y_out = y_full[:, :seq_len] + d_skip.float().view(1, 1, num_heads, 1) * x.float()
    return y_out.to(dtype=orig_dtype), state.to(dtype=orig_dtype)


class Mamba2SSD(nn.Module):
    """Plain-PyTorch / ROCm Mamba-2 Structured State Space Duality layer (Eqs. 1-2)."""

    def __init__(
        self,
        d_model: int,
        num_heads: int = 8,
        d_head: int | None = None,
        d_state: int = 16,
        expand: int = 2,
        conv_kernel_size: int = 4,
        chunk_size: int = 32,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.expand = expand
        self.d_inner = d_model * expand
        self.num_heads = num_heads
        self.d_head = d_head if d_head is not None else self.d_inner // num_heads
        if self.d_head * num_heads != self.d_inner:
            raise ValueError(
                f"d_inner ({self.d_inner}) != num_heads * d_head ({num_heads * self.d_head})"
            )
        self.d_state = d_state
        self.conv_kernel_size = conv_kernel_size
        self.chunk_size = chunk_size
        self.conv_dim = self.d_inner + 2 * num_heads * d_state

        # Project input to [z, x, B, C, dt]
        total_proj = self.d_inner + self.conv_dim + num_heads
        self.in_proj = nn.Linear(d_model, total_proj, bias=False)
        self.conv1d = nn.Conv1d(
            self.conv_dim,
            self.conv_dim,
            kernel_size=conv_kernel_size,
            groups=self.conv_dim,
            padding=0,
        )
        self.dt_bias = nn.Parameter(torch.zeros(num_heads))
        # Initialize A_log so initial decays sit cleanly in (0.7, 0.98)
        self.a_log = nn.Parameter(torch.full((num_heads,), math.log(0.5)))
        self.d_skip = nn.Parameter(torch.ones(num_heads))
        self.out_norm = RMSNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> Mamba2State:
        return Mamba2State(
            conv_state=torch.zeros(
                (batch_size, self.conv_dim, self.conv_kernel_size - 1),
                device=device,
                dtype=dtype,
            ),
            ssm_state=torch.zeros(
                (batch_size, self.num_heads, self.d_state, self.d_head),
                device=device,
                dtype=dtype,
            ),
        )

    def recurrent_state_elements(self) -> int:
        return (
            self.conv_dim * (self.conv_kernel_size - 1)
            + self.num_heads * self.d_state * self.d_head
        )

    def forward(
        self, hidden: Tensor, state: Mamba2State | None = None
    ) -> tuple[Tensor, Mamba2State]:
        bsz, seq_len, _ = hidden.shape
        proj = self.in_proj(hidden)
        z, xbc, dt_raw = torch.split(proj, [self.d_inner, self.conv_dim, self.num_heads], dim=-1)

        xbc_t = xbc.transpose(1, 2)  # (B, conv_dim, L)
        if state is None:
            padded = F.pad(xbc_t, (self.conv_kernel_size - 1, 0))
            init_ssm = None
        else:
            padded = torch.cat((state.conv_state, xbc_t), dim=-1)
            init_ssm = state.ssm_state

        conv_out = F.silu(self.conv1d(padded)).transpose(1, 2)  # (B, L, conv_dim)
        next_conv_state = padded[:, :, -(self.conv_kernel_size - 1) :].detach()

        bc_dim = self.num_heads * self.d_state
        x_conv, b_conv, c_conv = torch.split(conv_out, [self.d_inner, bc_dim, bc_dim], dim=-1)

        x_heads = x_conv.view(bsz, seq_len, self.num_heads, self.d_head)
        b_heads = b_conv.view(bsz, seq_len, self.num_heads, self.d_state)
        c_heads = c_conv.view(bsz, seq_len, self.num_heads, self.d_state)

        # Positive step decay a_t in (0, 1)
        dt = F.softplus(dt_raw.float() + self.dt_bias.float())
        a_step = torch.exp(-dt * torch.exp(self.a_log.float())).clamp(min=1e-6, max=0.99999)

        y_heads, next_ssm_state = ssd_chunked_forward(
            x_heads,
            a_step,
            b_heads,
            c_heads,
            self.d_skip,
            chunk_size=self.chunk_size,
            initial_state=init_ssm,
        )
        y_flat = y_heads.reshape(bsz, seq_len, self.d_inner)
        gated = self.out_norm(y_flat * F.silu(z))
        return self.out_proj(gated), Mamba2State(
            conv_state=next_conv_state,
            ssm_state=next_ssm_state.detach(),
        )

    def step(
        self, hidden_t: Tensor, state: Mamba2State | None = None
    ) -> tuple[Tensor, Mamba2State]:
        """O(1)-memory single-token recurrent decode step (Eq. 1)."""
        squeezed = hidden_t.ndim == 2
        if squeezed:
            hidden_t = hidden_t.unsqueeze(1)
        bsz = hidden_t.shape[0]
        if state is None:
            state = self.init_state(bsz, hidden_t.device, hidden_t.dtype)

        proj = self.in_proj(hidden_t.squeeze(1))
        z, xbc, dt_raw = torch.split(proj, [self.d_inner, self.conv_dim, self.num_heads], dim=-1)

        conv_window = torch.cat((state.conv_state, xbc.unsqueeze(-1)), dim=-1)
        conv_out = F.silu(self.conv1d(conv_window).squeeze(-1))
        next_conv_state = conv_window[:, :, 1:].detach()

        bc_dim = self.num_heads * self.d_state
        x_conv, b_conv, c_conv = torch.split(conv_out, [self.d_inner, bc_dim, bc_dim], dim=-1)

        x_t = x_conv.view(bsz, self.num_heads, self.d_head).float()
        b_t = b_conv.view(bsz, self.num_heads, self.d_state).float()
        c_t = c_conv.view(bsz, self.num_heads, self.d_state).float()

        dt = F.softplus(dt_raw.float() + self.dt_bias.float())
        a_t = torch.exp(-dt * torch.exp(self.a_log.float())).clamp(min=1e-6, max=0.99999)

        # Eq. (1): h_t = a_t * h_{t-1} + b_t * x_t^T, y_t = h_t^T c_t + D * x_t
        h_next = (
            a_t[:, :, None, None] * state.ssm_state.float()
            + b_t.unsqueeze(-1) * x_t.unsqueeze(-2)
        )
        y_t = torch.einsum("bhnd,bhn->bhd", h_next, c_t) + self.d_skip.float().view(
            1, self.num_heads, 1
        ) * x_t
        y_flat = y_t.to(dtype=hidden_t.dtype).reshape(bsz, self.d_inner)
        gated = self.out_norm(y_flat * F.silu(z))
        out = self.out_proj(gated)
        next_state = Mamba2State(
            conv_state=next_conv_state,
            ssm_state=h_next.to(dtype=hidden_t.dtype).detach(),
        )
        return (out if squeezed else out.unsqueeze(1)), next_state
