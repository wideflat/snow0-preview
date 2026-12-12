"""The 6 tensors that turn a DaViT feature map into a feature sequence the language side can take.

Source: `modeling_florence2.py` of Florence-2-base @ `5ca5edf`
(`Florence2ForConditionalGeneration._encode_image`: lines 2598-2641,
`LearnedAbsolutePositionEmbedding2D`: line 70, `PositionalEmbeddingCosine1D`: line 103).
**This is a rewrite after reading that code. Remote code is not used at run time.**

**The same values were checked against the original exactly once, by hand** (2026-09-06):
`modeling_florence2.py` was loaded with transformers 4.57.5, and with the same weights and the same
input the part of `_encode_image` after DaViT was traced. The outputs were **bitwise identical**
(max abs diff 0.0). **A wrong order does not show up in the shape**, so one comparison against the
real thing is needed.

**From here on it is computation, not name mapping.** The 400 vision and 259 language tensors only
needed their names copied, so they could all be verified without torch. The bridge changes value
with the order of additions, the order of concatenation and the axis averaged over.
**It breaks in the way where the shape passes and only the values differ**, so the order is asserted
numerically (by a test that is not part of this release).

**The state_dict names are the same as Florence's.** The 6 bridge tensors then load by identity
mapping and no mapping table is needed (`florence_weights.BRIDGE_TENSORS`).

**timm and Florence differ in feature shape.**

| | shape |
|---|---|
| `davit_base_fl.forward_features` of `timm` | **(B, C, H, W)** (NCHW feature map) |
| `DaViT.forward_features_unpool` of Florence | (B, N, C) (token sequence) |

This module **takes NCHW.** That removes the assumption Florence needed, that the number of tokens is
a perfect square (H and W are known directly). **For square inputs the values are the same.**

**The time axis T is 1.** For a 4-dimensional input, Florence's `_encode_image` sets `T = 1` and
raises on any other shape. **Florence-2-base itself only ever produces T=1**, so this is written with 1
as well. As a result `temporal_avg_pool` is the identity and `spatial_avg_pool` is a single token,
but **concatenating both is what the `image_feature_source` setting says**
(`['spatial_avg_pool', 'temporal_avg_pool']`; the spatial mean comes first).

Note: depends only on torch. It pulls in none of timm, transformers or lerobot
(same reason as `snow0/policies/flow_expert.py`).
"""

from __future__ import annotations

import math

import torch
from torch import nn

FLORENCE2_BASE_BRIDGE = {
    "embed_dim": 1024,
    "projection_dim": 768,
    "num_pos": 50,
    "max_temporal": 100,
}
"""From `config.json` of Florence-2-base @ `5ca5edf`.

`vision_config.dim_embed[-1]` = 1024 / `projection_dim` = 768 /
`vision_config.image_pos_embed.max_pos_embeddings` = 50 /
`vision_config.visual_temporal_embedding.max_temporal_embeddings` = 100.
Note: do not turn these into default arguments. A value that belongs in the provenance must not be
buried in an implicit default.
"""


class BridgeShapeError(RuntimeError):
    """The shape of the feature map given to the bridge disagrees with the declaration made at construction."""


class LearnedAbsolutePositionEmbedding2D(nn.Module):
    """A 2-D position embedding with separate learned tables for rows and columns, concatenated **columns first**.

    Note: the concatenation order (column, then row) determines the values. Swapping them still
    passes the shape check. Florence writes `cat([x_emb (column), y_emb (row)], dim=-1)` (lines 74-101).
    """

    def __init__(self, embed_dim: int, num_pos: int) -> None:
        super().__init__()
        # Note: split in half. Florence splits into embed_dim // 2 and embed_dim - embed_dim // 2.
        self.row_embeddings = nn.Embedding(num_pos, embed_dim // 2)
        self.column_embeddings = nn.Embedding(num_pos, embed_dim - embed_dim // 2)

    def forward(self, height: int, width: int) -> torch.Tensor:
        """Return (height, width, embed_dim).

        Note: this does not take the feature values. Florence only reads height / width from the
        input tensor and never uses its contents, which makes it **an argument that accepts anything**.
        We made it a form that is not passed in.
        """
        columns = self.column_embeddings(
            torch.arange(width, device=self.column_embeddings.weight.device)
        )
        rows = self.row_embeddings(
            torch.arange(height, device=self.row_embeddings.weight.device)
        )
        return torch.cat(
            [
                columns.unsqueeze(0).expand(height, width, -1),
                rows.unsqueeze(1).expand(height, width, -1),
            ],
            dim=-1,
        )


class PositionalEmbeddingCosine1D(nn.Module):
    """A sinusoidal table for the time axis. It is a **buffer that is not trained.**

    Note: it can be rebuilt deterministically, but **the rebuilt table does not match the
    checkpoint's values bitwise.** Measured (2026-09-06): in fp16 it differs by up to 4.88e-4
    (about 1 ulp). Check 1b allows no tolerance, so **it has to be loaded.** That is why it is
    registered as a buffer.
    """

    def __init__(self, embed_dim: int, max_seq_len: int) -> None:
        super().__init__()
        factor = math.log(10_000.0)
        denominator = torch.exp(-factor * torch.arange(0, embed_dim, 2) / embed_dim)
        frequencies = torch.arange(0, max_seq_len).reshape(max_seq_len, 1) * denominator
        table = torch.zeros((max_seq_len, embed_dim))
        table[:, 0::2] = torch.sin(frequencies)
        table[:, 1::2] = torch.cos(frequencies)
        self.register_buffer("pos_idx_to_embed", table)


class FlorenceVisionBridge(nn.Module):
    """DaViT feature map (B, C, H, W) -> feature sequence for the language side (B, 1 + H*W, projection_dim)."""

    def __init__(
        self, embed_dim: int, projection_dim: int, num_pos: int, max_temporal: int
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_pos = num_pos
        self.image_pos_embed = LearnedAbsolutePositionEmbedding2D(
            embed_dim=embed_dim, num_pos=num_pos
        )
        self.visual_temporal_embed = PositionalEmbeddingCosine1D(
            embed_dim=embed_dim, max_seq_len=max_temporal
        )
        # Note: do not use nn.Linear. Florence multiplies an nn.Parameter from the right; with
        #   Linear both the name (weight) and the orientation (transposed) change, and it would no
        #   longer load by identity mapping.
        self.image_projection = nn.Parameter(torch.empty(embed_dim, projection_dim))
        nn.init.normal_(self.image_projection, std=0.02)
        self.image_proj_norm = nn.LayerNorm(projection_dim)

    def _check(self, features: torch.Tensor) -> None:
        if features.dim() != 4:
            raise BridgeShapeError(
                f"expected a (batch, channels, height, width) feature map,"
                f" got shape {tuple(features.shape)}."
                " timm's forward_features returns NCHW."
                " Turning it into a token sequence is this module's job."
            )
        if features.shape[1] != self.embed_dim:
            raise BridgeShapeError(
                f"expected {self.embed_dim} channels, got {features.shape[1]}."
                " Check that the output of forward_head was not passed in."
            )
        height, width = features.shape[2], features.shape[3]
        if height > self.num_pos or width > self.num_pos:
            raise BridgeShapeError(
                f"feature grid {height}x{width} exceeds the learned position table"
                f" ({self.num_pos})."
                " The position embedding is a learned table and is not extrapolated. Make the input image smaller."
            )

    def assemble_tokens(self, features: torch.Tensor) -> torch.Tensor:
        """Do everything up to, but **not including**, the projection. (B, C, H, W) -> (B, 1 + H*W, C).

        Note: the projection and the LayerNorm are kept separate so that the order of concatenation
        can be checked numerically. After the LayerNorm the relation "the first token is the mean of
        the rest" is broken and can no longer be asserted.
        """
        self._check(features)
        batch, channels, height, width = features.shape

        # Note: NCHW -> token sequence. Row-major (h * width + w), the same order as Florence's view.
        tokens = features.flatten(2).transpose(1, 2)

        position = self.image_pos_embed(height=height, width=width)
        tokens = tokens + position.reshape(1, height * width, channels)

        # Note: T = 1, so only row 0 of the table is added. It is not "the identity because T=1":
        #   row 0 is [0, 1, 0, 1, ...], so 1.0 is added to the odd channels.
        tokens = tokens + self.visual_temporal_embed.pos_idx_to_embed[0].reshape(
            1, 1, channels
        )

        # Note: spatial_avg_pool (the single spatial-mean token) comes first.
        #   temporal_avg_pool is just `tokens`, because T = 1.
        spatial_avg_pool = tokens.mean(dim=1, keepdim=True)
        return torch.cat([spatial_avg_pool, tokens], dim=1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        tokens = self.assemble_tokens(features)
        return self.image_proj_norm(tokens @ self.image_projection)
