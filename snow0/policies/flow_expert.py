"""Flow-matching action expert.

**Conditioned on the frozen VLM's feature sequence, the robot state and the time, it outputs a velocity field.**
The output is (batch, chunk, action_dim); the design fixes chunk = 50 and action_dim = 7.

Warning: this module is the part that is "our own" in this stage.
  It is not taken from ready-made weights. It starts from random initialization, and only this part is trained.
  SmolVLA's action expert was trained conditioned on SmolVLM2's feature sequence,
  so it has no meaning for Florence-2 features.

Warning: depends only on torch. It pulls in neither transformers nor lerobot,
  so that it can be tested on the development machine (macOS).

Warning: shapes are checked at the entrance, not left to broadcasting.
  If the time or the feature sequence is wired up wrongly the shapes can still pass and the loss goes down,
  but what is being learned is something else (the project's zero-fallback rule).
"""

from __future__ import annotations

import math

import torch
from torch import nn


class FlowExpertShapeError(RuntimeError):
    """A shape passed to the action expert contradicts what was declared at construction."""


def sinusoidal_time_embedding(time: torch.Tensor, width: int) -> torch.Tensor:
    """Turn the time (batch,) into an embedding (batch, width).

    Warning: do not make it a learnable table. Time is a continuous quantity and must act smoothly even for an unseen t.
    """
    if width % 2 != 0:
        raise FlowExpertShapeError(f"width must be even, got {width}.")
    half = width // 2
    frequencies = torch.exp(
        -math.log(10_000.0) * torch.arange(half, dtype=torch.float32) / half
    ).to(device=time.device)
    angles = time.reshape(-1, 1).to(dtype=torch.float32) * frequencies.reshape(1, -1)
    return torch.cat([angles.sin(), angles.cos()], dim=-1)


class FlowExpert(nn.Module):
    """A Transformer decoder that cross-attends to the VLM's feature sequence.

    Warning: no default arguments (project coding style).
      The construction values must remain on record with their origin; do not bury them in implicit defaults.
    """

    def __init__(
        self,
        feature_dim: int,
        state_dim: int,
        action_dim: int,
        chunk_size: int,
        hidden_size: int,
        num_layers: int,
        num_heads: int,
    ):
        super().__init__()
        self.feature_dim = feature_dim
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.chunk_size = chunk_size
        self.hidden_size = hidden_size

        # project the frozen VLM feature sequence and the state to a common width
        self.feature_projection = nn.Linear(feature_dim, hidden_size)
        self.state_projection = nn.Linear(state_dim, hidden_size)

        # make each step of the action chunk one token
        self.action_projection = nn.Linear(action_dim, hidden_size)
        self.chunk_positions = nn.Parameter(torch.zeros(chunk_size, hidden_size))
        nn.init.normal_(self.chunk_positions, std=0.02)

        self.time_projection = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )

        self.blocks = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(
                d_model=hidden_size,
                nhead=num_heads,
                dim_feedforward=hidden_size * 4,
                batch_first=True,
                norm_first=True,
            ),
            num_layers=num_layers,
        )
        self.output_norm = nn.LayerNorm(hidden_size)
        self.velocity_head = nn.Linear(hidden_size, action_dim)

    def _check(
        self,
        features: torch.Tensor,
        state: torch.Tensor,
        noisy_actions: torch.Tensor,
        time: torch.Tensor,
    ) -> int:
        if features.ndim != 3 or features.shape[-1] != self.feature_dim:
            raise FlowExpertShapeError(
                f"feature dimension: expected (batch, sequence, {self.feature_dim}),"
                f" got {tuple(features.shape)}."
            )
        if noisy_actions.ndim != 3 or noisy_actions.shape[1] != self.chunk_size:
            raise FlowExpertShapeError(
                f"chunk: expected (batch, {self.chunk_size}, {self.action_dim}),"
                f" got {tuple(noisy_actions.shape)}."
            )
        if noisy_actions.shape[-1] != self.action_dim:
            raise FlowExpertShapeError(
                f"action dimension: expected {self.action_dim},"
                f" got {noisy_actions.shape[-1]} (the design fixes it at 7)."
            )
        if state.ndim != 2 or state.shape[-1] != self.state_dim:
            raise FlowExpertShapeError(
                f"state dimension: expected (batch, {self.state_dim}), got {tuple(state.shape)}."
            )

        batch_size = noisy_actions.shape[0]
        sizes = {
            "features": features.shape[0],
            "state": state.shape[0],
            "noisy_actions": batch_size,
            "time": time.shape[0] if time.ndim == 1 else -1,
        }
        if len(set(sizes.values())) != 1:
            raise FlowExpertShapeError(
                f"batch sizes disagree: {sizes}."
                " Relying on broadcasting would silently compute something different."
            )
        return batch_size

    def forward(
        self,
        features: torch.Tensor,
        state: torch.Tensor,
        noisy_actions: torch.Tensor,
        time: torch.Tensor,
    ) -> torch.Tensor:
        """Return the velocity field (batch, chunk_size, action_dim)."""
        self._check(features, state, noisy_actions, time)

        # memory: one state token + the VLM feature sequence
        state_token = self.state_projection(state).unsqueeze(1)
        memory = torch.cat([state_token, self.feature_projection(features)], dim=1)

        # target: action chunk + position + time
        time_embedding = self.time_projection(
            sinusoidal_time_embedding(time, self.hidden_size).to(dtype=noisy_actions.dtype)
        )
        tokens = (
            self.action_projection(noisy_actions)
            + self.chunk_positions.unsqueeze(0)
            + time_embedding.unsqueeze(1)
        )

        hidden = self.blocks(tgt=tokens, memory=memory)
        return self.velocity_head(self.output_norm(hidden))
