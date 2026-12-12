"""Components of the human-video auxiliary task (predict the visual features of the frame about 1 second later). torch only; no dependency on lerobot.

What it does:
  - `FutureHead`: a small transformer of about 2 layers in which `n_tokens` learned queries read the encoder output sequence (image, `<Flow>`, text) by cross-attention and produce `(B, n_tokens, width)`.
    **It is discarded after pretraining** (it is not on the inference path and is excluded from saving, see `modeling_flower_flow.py`). It has no self-attention (the queries do not read each other; minimal form).
  - `future_target`: the target is **the output of the same frozen vision tower and bridge** (before `slot_embed` is added). It is computed without gradients, **with the vision tower and the bridge put in inference mode**
    (M1 puts stochastic depth 0.1 on the vision tower, and freezing only does `requires_grad_(False)`, leaving the module in training mode. Passing the images as is would make the target a different stochastic value every time).
    The modes are restored to the flags they had on entry (a failure aborts the whole training, so `try/finally` is not used).
  - `future_aux_loss`: the **mean L1 over all elements** of prediction and target. An input whose target carries gradient is rejected.
Guarantees:
  - Gradients flow from the prediction head to the language encoder, the shared embedding and `slot_embed` (the rows of the slots used), and **do not reach the target, the vision tower, the bridge or the DiT**.
  - Missing values are never filled with defaults (a mismatch in shape, dtype or valid positions raises `FutureError`).
"""

from __future__ import annotations

from typing import Sequence

import torch
from torch import nn


class FutureError(RuntimeError):
    """The input contradicts an assumption (never passed through silently)."""


class _Block(nn.Module):
    """The queries read the memory by cross-attention, then an MLP. Pre-norm, residual."""

    def __init__(self, width: int, n_heads: int) -> None:
        super().__init__()
        self.query_norm = nn.LayerNorm(width)
        self.memory_norm = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, n_heads, batch_first=True)
        self.mlp_norm = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, queries: torch.Tensor, memory: torch.Tensor, key_padding_mask: torch.Tensor) -> torch.Tensor:
        attended, _ = self.attention(self.query_norm(queries), self.memory_norm(memory), self.memory_norm(memory), key_padding_mask=key_padding_mask, need_weights=False)
        hidden = queries + attended
        return hidden + self.mlp(self.mlp_norm(hidden))


class FutureHead(nn.Module):
    def __init__(self, width: int, n_tokens: int, n_layers: int, n_heads: int) -> None:
        super().__init__()
        if width % n_heads != 0:
            raise FutureError(f"width {width} must be divisible by n_heads {n_heads}.")
        if n_tokens < 1 or n_layers < 1:
            raise FutureError(f"n_tokens and n_layers must be positive, got {n_tokens} and {n_layers}.")
        self.width = width
        self.n_tokens = n_tokens
        self.queries = nn.Parameter(torch.randn(n_tokens, width) * 0.02)
        self.layers = nn.ModuleList([_Block(width, n_heads) for _ in range(n_layers)])
        self.out_norm = nn.LayerNorm(width)
        self.out_proj = nn.Linear(width, width)

    def forward(self, memory: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """memory: (B, L, width); valid: (B, L) bool (True = position that may be read) -> (B, n_tokens, width). A row with no valid position is rejected (attention would become NaN)."""
        if memory.ndim != 3 or memory.shape[2] != self.width:
            raise FutureError(f"memory must be (batch, length, {self.width}), got {tuple(memory.shape)}.")
        if valid.dtype != torch.bool or tuple(valid.shape) != tuple(memory.shape[:2]):
            raise FutureError(f"valid must be bool of shape {tuple(memory.shape[:2])}, got {valid.dtype} {tuple(valid.shape)}.")
        if not bool(valid.any(dim=1).all()):
            raise FutureError("a row has no valid memory position.")
        hidden = self.queries.to(memory.dtype)[None].expand(memory.shape[0], -1, -1)
        for layer in self.layers:
            hidden = layer(hidden, memory, ~valid)
        return self.out_proj(self.out_norm(hidden))


def _all_modules(roots: Sequence[nn.Module]) -> list[nn.Module]:
    return [module for root in roots for module in root.modules()]


def enter_eval_mode(modules: Sequence[nn.Module]) -> list[bool]:
    """Put every subtree of `modules` into inference mode and return the `training` flags they had before (in subtree order)."""
    everything = _all_modules(modules)
    flags = [module.training for module in everything]
    for root in modules:
        root.train(False)
    return flags


def restore_modes(modules: Sequence[nn.Module], flags: Sequence[bool]) -> None:
    """Restore the flags returned by `enter_eval_mode` to each subtree one by one (values that differed per branch are restored as they were)."""
    everything = _all_modules(modules)
    if len(flags) != len(everything):
        raise FutureError(f"flags has {len(flags)} entries but the modules have {len(everything)} submodules.")
    for module, flag in zip(everything, flags):
        module.training = flag


def future_target(network, future_images: torch.Tensor) -> torch.Tensor:
    """Future frame `(B, 3, H, W)` (after resize and shift, in [0, 1]) -> output of the frozen vision tower plus bridge `(B, tokens, width)`. No gradient, inference mode."""
    if future_images.ndim != 4 or future_images.shape[1] != 3:
        raise FutureError(f"future images must be (batch, 3, height, width), got {tuple(future_images.shape)}.")
    modules = [network.backbone.vision_tower, network.backbone.bridge]
    flags = enter_eval_mode(modules)
    with torch.no_grad():
        target = network.backbone.encode_images(future_images.unsqueeze(1))
    restore_modes(modules, flags)
    return target


def future_aux_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean L1 over all elements of prediction and target (computed in float)."""
    if tuple(prediction.shape) != tuple(target.shape):
        raise FutureError(f"prediction and target must have the same shape, got {tuple(prediction.shape)} and {tuple(target.shape)}.")
    if target.requires_grad:
        raise FutureError("the target must not have requires_grad (it is a frozen feature, not a quantity to learn).")
    return (prediction.float() - target.float()).abs().mean()
