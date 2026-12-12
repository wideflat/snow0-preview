"""The action side of a FLOWER-style model (a flow transformer).

**Written from scratch to perform the same computation as FLOWER's public code (MIT, Copyright (c) 2025 Moritz Reuss; `flower/models/flower.py`, `networks/transformers.py`).**
Agreement with the original is checked by a test that is not part of this release, which compares outputs against FLOWER's original code with the same weights.

| Part | Contents |
|---|---|
| Hand-over of inputs | VLM feature sequence -> `RmsNorm(vlm_dim)` -> linear (no bias) -> **every layer cross-attends to the same context** |
| `FlowBlock` | RMSNorm pre-norm; adaLN-zero (shift/scale/gate from the time condition; low rank 256 plus a shared AdaLN); causal self-attention (RoPE, RMSNorm on q/k); cross-attention (RMSNorm on q/k, no gate); SwiGLU |
| Time | `TimestepEmbedder` (sinusoidal 256-dim -> MLP). The control frequency is an embedding of the **constant** 3 (the original LIBERO setting). Each is passed through `stateless_norm` and added |
| Input/output | Action encoder MLP(A -> D -> D), decoder linear(D -> A). **`forward_with_io` swaps only the input and output and runs the same body** (for human actions; `forward` calls it with its own input and output). **No state is fed in by default** (only when `state_dim` > 0 is the output of `StateEmbedder` passed through `stateless_norm` and added to the time and frequency conditions) |

**There is exactly one intentional difference from the original:** cross-attention is **always given an attention mask** (`feature_mask`). The original also attends to padded positions.
With an all-True mask the output equals the original's (asserted by a test).

Warning: no default arguments (project coding style). Depends only on torch.
Warning: no random numbers are drawn here. Randomness for time, noise and dropout is managed by the caller (the policy).
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn.functional as F
from torch import nn

CONTROL_FREQUENCY = 3.0
"""The original LIBERO setting feeds the constant 3 into the control-frequency embedding (`encode_observations`)."""


class FlowerDiTShapeError(RuntimeError):
    """An input shape contradicts what was declared at construction."""


def find_multiple(n: int, k: int) -> int:
    return n if n % k == 0 else n + k - (n % k)


def stateless_norm(x: torch.Tensor) -> torch.Tensor:
    """Normalize the last axis to mean 0 and variance 1 (no learned parameters)."""
    mean = x.mean(dim=-1, keepdim=True)
    var = x.var(dim=-1, keepdim=True, unbiased=False)
    return (x - mean) / torch.sqrt(var + 1e-6)


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class RmsNorm(nn.Module):
    """`x / sqrt(mean(x^2) + eps) * weight`. The parameter name `weight` is the same as timm's `RmsNorm`."""

    def __init__(self, dim: int, eps: float) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (x.shape[-1],), self.weight, self.eps)


class SwiGlu(nn.Module):
    """The hidden width is `find_multiple(int(2 * 4 * dim / 3), 256)` (2816 for dim 1024)."""

    def __init__(self, dim: int, dropout: float) -> None:
        super().__init__()
        hidden = find_multiple(int(2 * (4 * dim) / 3), 256)
        self.fc1 = nn.Linear(dim, hidden, bias=False)
        self.fc2 = nn.Linear(dim, hidden, bias=False)
        self.proj = nn.Linear(hidden, dim, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.dropout(F.silu(self.fc1(x)) * self.fc2(x)))


def rope_tables(head_dim: int, max_seq_len: int, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
    """(cos, sin). The shape is (max_seq_len, head_dim / 2)."""
    freqs = theta ** (-torch.arange(0, head_dim, 2).float() / head_dim)
    angles = torch.arange(max_seq_len).float().unsqueeze(1) * freqs.unsqueeze(0)
    return angles.cos(), angles.sin()


def apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """q and k have shape (B, heads, T, head_dim). Positions are 0, 1, ..., T-1."""
    positions = torch.arange(q.size(-2), device=q.device)
    cos = cos[positions].unsqueeze(0).unsqueeze(0)
    sin = sin[positions].unsqueeze(0).unsqueeze(0)
    q1, q2 = q.chunk(2, dim=-1)
    k1, k2 = k.chunk(2, dim=-1)
    return (
        torch.cat([q1 * cos - q2 * sin, q2 * cos + q1 * sin], dim=-1),
        torch.cat([k1 * cos - k2 * sin, k2 * cos + k1 * sin], dim=-1),
    )


class SelfAttention(nn.Module):
    """Causal, RoPE, RMSNorm on q/k."""

    def __init__(self, dim: int, heads: int, attn_pdrop: float, resid_pdrop: float, max_seq_len: int, rope_theta: float) -> None:
        super().__init__()
        if dim % heads != 0:
            raise FlowerDiTShapeError(f"dim {dim} must be divisible by heads {heads}.")
        self.heads = heads
        self.head_dim = dim // heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.q_norm = RmsNorm(self.head_dim, 1e-6)
        self.k_norm = RmsNorm(self.head_dim, 1e-6)
        self.attn_pdrop = attn_pdrop
        self.resid_dropout = nn.Dropout(resid_pdrop)
        cos, sin = rope_tables(self.head_dim, max_seq_len, rope_theta)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.max_seq_len = max_seq_len

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, width = x.shape
        if length > self.max_seq_len:
            raise FlowerDiTShapeError(f"sequence length {length} exceeds the RoPE table {self.max_seq_len}.")
        q, k, v = self.qkv(x).reshape(batch, length, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
        q, k = self.q_norm(q), self.k_norm(k)
        q, k = apply_rope(q, k, self.cos, self.sin)
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=self.attn_pdrop if self.training else 0.0, is_causal=True)
        return self.resid_dropout(self.proj(out.transpose(1, 2).reshape(batch, length, width)))


class CrossAttention(nn.Module):
    """RMSNorm on q/k, no RoPE. **`context_mask` (True = may attend) is required** (the one intentional difference from the original)."""

    def __init__(self, dim: int, heads: int, attn_pdrop: float, resid_pdrop: float) -> None:
        super().__init__()
        if dim % heads != 0:
            raise FlowerDiTShapeError(f"dim {dim} must be divisible by heads {heads}.")
        self.heads = heads
        self.head_dim = dim // heads
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.q_norm = RmsNorm(self.head_dim, 1e-6)
        self.k_norm = RmsNorm(self.head_dim, 1e-6)
        self.attn_pdrop = attn_pdrop
        self.resid_dropout = nn.Dropout(resid_pdrop)

    def forward(self, x: torch.Tensor, context: torch.Tensor, context_mask: torch.Tensor) -> torch.Tensor:
        batch, length, width = x.shape
        source = context.shape[1]
        if context_mask.shape != (batch, source) or context_mask.dtype != torch.bool:
            raise FlowerDiTShapeError(f"context_mask must be bool of shape {(batch, source)}, got {context_mask.dtype} {tuple(context_mask.shape)}.")
        q = self.q_proj(x).reshape(batch, length, self.heads, self.head_dim).permute(0, 2, 1, 3)
        k = self.k_proj(context).reshape(batch, source, self.heads, self.head_dim).permute(0, 2, 1, 3)
        v = self.v_proj(context).reshape(batch, source, self.heads, self.head_dim).permute(0, 2, 1, 3)
        q, k = self.q_norm(q), self.k_norm(k)
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=context_mask[:, None, None, :], dropout_p=self.attn_pdrop if self.training else 0.0
        )
        return self.resid_dropout(self.proj(out.transpose(1, 2).reshape(batch, length, width)))


class FlowBlock(nn.Module):
    """One adaLN-zero layer. `global_adaln` adds only the first 6 of the shared AdaLN's 9 signals (as in the original)."""

    LORA_DIM = 256

    def __init__(self, dim: int, heads: int, attn_pdrop: float, resid_pdrop: float, mlp_pdrop: float,
                 max_seq_len: int, rope_theta: float) -> None:
        super().__init__()
        self.norm1 = RmsNorm(dim, 1e-6)
        self.norm2 = RmsNorm(dim, 1e-6)
        self.norm3 = RmsNorm(dim, 1e-6)
        self.self_attn = SelfAttention(dim, heads, attn_pdrop, resid_pdrop, max_seq_len, rope_theta)
        self.cross_attn = CrossAttention(dim, heads, attn_pdrop, resid_pdrop)
        self.mlp = SwiGlu(dim, mlp_pdrop)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, self.LORA_DIM), nn.Linear(self.LORA_DIM, 6 * dim))

    def forward(self, cx: torch.Tensor, c: torch.Tensor, context: torch.Tensor, context_mask: torch.Tensor,
                global_adaln: Sequence[torch.Tensor]) -> torch.Tensor:
        signals = self.adaLN_modulation(c).chunk(6, dim=1)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = [signals[i] + global_adaln[i] for i in range(6)]
        x = cx + gate_msa.unsqueeze(1) * self.self_attn(modulate(self.norm1(cx), shift_msa, scale_msa))
        x = x + self.cross_attn(self.norm2(x), context, context_mask)
        return x + gate_mlp.unsqueeze(1) * self.mlp(modulate(self.norm3(x), shift_mlp, scale_mlp))


class TimestepEmbedder(nn.Module):
    """Time t (0 to 1) -> sinusoid (frequencies multiplied by 1000) -> MLP."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(256, width), nn.SiLU(), nn.Linear(width, width))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = 128
        freqs = 1000 * torch.exp(-math.log(10000) * torch.arange(half) / half).to(t.device)
        args = t[:, None] * freqs[None]
        return self.mlp(torch.cat([torch.cos(args), torch.sin(args)], dim=-1).to(dtype=self.mlp[0].weight.dtype))


class FrequencyEmbedder(nn.Module):
    """Control frequency -> sinusoid (maximum period 1000) -> MLP."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(256, width), nn.SiLU(), nn.Linear(width, width))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = 128
        freqs = torch.exp(-math.log(1000) * torch.arange(half, dtype=torch.float32, device=t.device) / half)
        args = t[:, None].float() * freqs[None]
        return self.mlp(torch.cat([torch.cos(args), torch.sin(args)], dim=-1).to(dtype=self.mlp[0].weight.dtype))


class StateEmbedder(nn.Module):
    """State (B x state_dim) -> MLP(Linear -> SiLU -> Linear) -> B x width. The same form as the time and frequency embeddings (the state-conditioned variant)."""

    def __init__(self, state_dim: int, width: int) -> None:
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(state_dim, width), nn.SiLU(), nn.Linear(width, width))

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.mlp(state.to(dtype=self.mlp[0].weight.dtype))


class SharedAdaLN(nn.Module):
    """Build 9 modulation signals from the time condition (the last linear layer is zero-initialized). A block uses the first 6."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.modCX = nn.Sequential(nn.SiLU(), nn.Linear(dim, 9 * dim, bias=False))
        nn.init.zeros_(self.modCX[-1].weight)

    def forward(self, global_cond: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return self.modCX(global_cond).chunk(9, dim=-1)


class ActionEncoder(nn.Module):
    """MLP(A -> D -> D). The names (`fc1`, `fc2`) are the same as timm's `Mlp`."""

    def __init__(self, action_dim: int, width: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(action_dim, width)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(width, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class HumanActionHead(nn.Module):
    """Input and output for human actions (dimension `action_dim`). The DiT body is shared; only these two are human-specific. The names follow `FlowerDiT.action_encoder` and `action_decoder`."""

    def __init__(self, action_dim: int, width: int) -> None:
        super().__init__()
        self.action_dim = action_dim
        self.encoder = ActionEncoder(action_dim, width)
        self.decoder = nn.Linear(width, action_dim)


class FlowerDiT(nn.Module):
    """Produce the velocity field v(z_t, t | feature sequence). The output shape is (batch, chunk, action_dim)."""

    def __init__(self, vlm_dim: int, dit_dim: int, n_heads: int, n_layers: int, action_dim: int, chunk_size: int,
                 attn_pdrop: float, resid_pdrop: float, mlp_pdrop: float, query_seq_len: int, rope_theta: float, state_dim: int) -> None:
        super().__init__()
        self.vlm_dim, self.dit_dim, self.action_dim, self.chunk_size, self.state_dim = vlm_dim, dit_dim, action_dim, chunk_size, state_dim
        self.cond_norm = RmsNorm(vlm_dim, 1e-6)
        self.cond_linear = nn.Linear(vlm_dim, dit_dim, bias=False)
        self.t_embedder = TimestepEmbedder(dit_dim)
        self.frequency_embedder = FrequencyEmbedder(dit_dim)
        if state_dim > 0:                                                         # State-conditioned variant: with state_dim = 0 no weights are created (so existing checkpoints load strictly)
            self.state_embedder = StateEmbedder(state_dim, dit_dim)
        self.dit = nn.ModuleList([
            FlowBlock(dit_dim, n_heads, attn_pdrop, resid_pdrop, mlp_pdrop, query_seq_len, rope_theta) for _ in range(n_layers)
        ])
        self.action_encoder = ActionEncoder(action_dim, dit_dim)
        self.action_decoder = nn.Linear(dit_dim, action_dim)
        self.adaln_controller = SharedAdaLN(dit_dim)

    def forward(self, noisy_actions: torch.Tensor, time: torch.Tensor, features: torch.Tensor, feature_mask: torch.Tensor,
                state: torch.Tensor | None) -> torch.Tensor:
        return self.forward_with_io(noisy_actions, time, features, feature_mask, state, self.action_encoder, self.action_decoder, self.action_dim)

    def forward_with_io(self, noisy_actions: torch.Tensor, time: torch.Tensor, features: torch.Tensor, feature_mask: torch.Tensor, state: torch.Tensor | None,
                        action_encoder: nn.Module, action_decoder: nn.Module, action_dim: int) -> torch.Tensor:
        """The same computation as `forward`, but **only the action input and output are swapped through arguments** (human actions have a different dimension, so human-specific input and output are used while the body is shared).
        `forward` calls this with its own input and output (the same input gives a bit-identical output)."""
        batch = noisy_actions.shape[0]
        if noisy_actions.shape != (batch, self.chunk_size, action_dim):
            raise FlowerDiTShapeError(f"noisy_actions must be (batch, {self.chunk_size}, {action_dim}), got {tuple(noisy_actions.shape)}.")
        if time.shape != (batch,):
            raise FlowerDiTShapeError(f"time must be ({batch},), got {tuple(time.shape)}.")
        if features.ndim != 3 or features.shape[0] != batch or features.shape[2] != self.vlm_dim:
            raise FlowerDiTShapeError(f"features must be ({batch}, S, {self.vlm_dim}), got {tuple(features.shape)}.")
        if self.state_dim == 0 and state is not None:
            raise FlowerDiTShapeError("this DiT was built without a state (state_dim=0), but a state was given.")
        if self.state_dim > 0 and (state is None or tuple(state.shape) != (batch, self.state_dim)):
            raise FlowerDiTShapeError(f"state must be ({batch}, {self.state_dim}), got {None if state is None else tuple(state.shape)}.")
        # Warning: the check for rows with nothing to attend to is done **once here**, not per layer (previously each of the 18 cross-attention layers caused a GPU -> CPU sync every time and split the `torch.compile` graph per layer.
        #   The mask is the same for all layers). It is skipped while compile is tracing (the M1 mask always has the `<Flow>` token valid, so an empty row cannot occur by construction even when every slot is empty; a test that is not part of this release checks that). It is checked in eager mode, on a partial batch, and at inference.
        if not torch.compiler.is_compiling() and not bool(feature_mask.any(dim=1).all()):
            raise FlowerDiTShapeError("every sample needs at least one attendable context token.")
        context = self.cond_linear(self.cond_norm(features))
        frequency = self.frequency_embedder(torch.full((batch,), CONTROL_FREQUENCY, device=noisy_actions.device))
        global_cond = stateless_norm(self.t_embedder(time)) + stateless_norm(frequency)
        if self.state_dim > 0:
            global_cond = global_cond + stateless_norm(self.state_embedder(state))           # added to the global condition, as the time and frequency are
        global_adaln = self.adaln_controller(global_cond)
        z = action_encoder(noisy_actions)
        for block in self.dit:
            z = block(z, global_cond, context, feature_mask, global_adaln)
        return action_decoder(z)
