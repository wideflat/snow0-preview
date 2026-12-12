"""A frozen Florence-2 plus a trained action expert.

Covers where the weights start from, the checks on the frozen/trained split, and the action space.

**This is what makes it "our own VLA".**

| Layer | Starting point | Trained? |
|---|---|---|
| `backbone` (DaViT + bridge + BART) | **The pinned Florence-2 weights** | **Frozen** (`unfreeze_language_encoder` unfreezes the 99 tensors of `encoder`; `unfreeze_vision_tower` additionally unfreezes the 400 tensors of `vision_tower`) |
| `expert` (flow matching) | **Random initialisation** | **Trained** |

If a ready-made action expert were carried over, the total count and the frozen set would still match,
the VLM-side check would only look at the VLM, and the remaining checks would pass too. **The only thing that
catches it is "no expert name appears anywhere in the manifest".** The tests assert exactly that.

**Freezing happens at construction time.** It is not left to the caller's discipline: if it is forgotten,
nothing notices until the final parameter-count check.

**Randomness is drawn only from the generator that is passed in.**
However, **in train mode dropout draws from the global RNG.** Reproducibility only holds when that is
combined with fixing the global seed (both seeds are kept as provenance).
"""

from __future__ import annotations

import math

import torch
from torch import nn

from snow0.policies import flow_matching
from snow0.policies.florence_backbone import FlorenceBackbone
from snow0.policies.flow_expert import FlowExpert

BACKBONE_FEATURE_DIM = 768
"""Output width of `FlorenceBackbone`. Same as `projection_dim` of Florence-2-base."""

FLORENCE2_LIBERO_POLICY = {
    "state_dim": 8,
    "action_dim": 7,
    "chunk_size": 50,
    "hidden_size": 512,
    "num_layers": 4,
    "num_heads": 8,
}
"""The shape used in stage 1 (LIBERO). **Not a default argument**: these values are kept as provenance.

| | Value | Source |
|---|---|---|
| `state_dim` | **8** | `meta/info.json` of `lerobot/libero` @ `a1aaacb` (`observation.state` is `[8]`). **What was left out of stage 1 is the breakdown of `state`, not its dimensionality.** |
| `action_dim` | **7** | **Fixed up front** (6 arm + 1 gripper) |
| `chunk_size` | **50** | **Fixed up front** |
| `hidden_size` / `num_layers` / `num_heads` | **512 / 4 / 8** | Not specified anywhere, so chosen here. Read the note below. |

> **The smaller width and depth were chosen.** Stage 1 only checks
> **whether training runs to the end and the loss goes down**, not performance.
> With batch 8, 5,000 steps and a **1 hour limit**, this is the only part being trained, so
> **the smaller size lets the loss check (mean of the first 100 steps > mean of the last 100 steps) be decided.**
> No numbers are being chased, so there is no reason to go bigger for a better score.
> **These three values were not frozen in advance.** If they change, the trained-side reference value of the
> parameter-count check changes with them.
"""


FLORENCE2_LIBERO_IMAGE_SHAPE = (3, 256, 256)
"""Shape of the 2 cameras of `lerobot/libero` @ `a1aaacb` (`meta/info.json`). **Not a default argument.**

Added on 2026-09-08 while isolating an evaluation-side problem. The default of the evaluation environment
`LiberoEnv` is 360x360, and neither the policy nor LeRobot's default preprocessing downsizes, so
**two stage-1 checks received 360x360 images.**
DaViT runs at any resolution, so no exception is raised and the input silently comes from a different distribution.
**It is kept out of `FLORENCE2_LIBERO_POLICY` because it does not affect the parameter count (so it does not move
the reference value of the parameter-count check).**
"""


class PolicyShapeError(RuntimeError):
    """The shape of a batch passed to the policy disagrees with the declaration made at construction."""


def unfreeze_flag_errors(*, unfreeze_language_encoder: object, unfreeze_vision_tower: object) -> list[str]:
    """List the errors in the freezing flags (empty means correct). `FlorenceFlowNetwork` checks them at construction,
    and a pre-run check tool can record them without writing a `try`.

    The only combinations registered in advance are three: everything frozen, `encoder` only, and
    `encoder` + `vision_tower`.
    """
    errors = []
    if not isinstance(unfreeze_language_encoder, bool):
        errors.append(
            f"unfreeze_language_encoder must be a bool, got {type(unfreeze_language_encoder).__name__}."
            " Non-boolean input is not interpreted (ZERO-FALLBACK)."
        )
    if not isinstance(unfreeze_vision_tower, bool):
        errors.append(
            f"unfreeze_vision_tower must be a bool, got {type(unfreeze_vision_tower).__name__}."
            " Non-boolean input is not interpreted (ZERO-FALLBACK)."
        )
    if unfreeze_vision_tower is True and unfreeze_language_encoder is not True:
        errors.append(
            "unfreeze_vision_tower=True needs unfreeze_language_encoder=True."
            " The only combinations registered in advance are \"encoder only\" and \"encoder + vision_tower\"."
        )
    return errors


VISION_TOWER_PREFIX = "backbone.vision_tower."
VISION_TOWER_TENSORS = 400
"""Number of `vision_tower` (DaViT) tensors (the `vision_tower.` prefix in the Florence-2 manifest)."""


def lr_scale_errors(scale: object, *, unfreeze_vision_tower: object) -> list[str]:
    """List the errors in the learning-rate multiplier for `vision_tower` (empty means correct). Checked when the config
    is constructed, and a pre-run check tool can record them without writing a `try`.

    The only values registered in advance are 1.0 (one learning rate for everything) and a multiplier above 0 and at
    most 1 when `vision_tower` is unfrozen.
    **Booleans, integers, strings and non-finite values are not interpreted** (ZERO-FALLBACK: `1` is not read as `1.0`).
    """
    errors = []
    if isinstance(scale, bool) or not isinstance(scale, float):
        errors.append(
            f"vision_tower_lr_scale must be a float, got {type(scale).__name__}."
            " Booleans, integers and strings are not interpreted (ZERO-FALLBACK)."
        )
        return errors
    if not math.isfinite(scale) or not 0.0 < scale <= 1.0:
        errors.append(
            f"vision_tower_lr_scale must be finite and in (0, 1], got {scale}."
            " Only lowering the rate was registered in advance."
        )
    if not isinstance(unfreeze_vision_tower, bool):
        errors.append(
            f"unfreeze_vision_tower must be a bool, got {type(unfreeze_vision_tower).__name__}."
            " Non-boolean input is not interpreted (ZERO-FALLBACK)."
        )
    elif scale != 1.0 and not unfreeze_vision_tower:
        errors.append(
            f"vision_tower_lr_scale={scale} needs unfreeze_vision_tower=True."
            " A learning rate for a frozen `vision_tower` is meaningless."
        )
    return errors


class FlorenceFlowNetwork(nn.Module):
    """Velocity field of an action chunk, given images, a task sentence and the state.

    This is a `Network`, not a `Policy`. **LeRobot's `FlorenceFlowPolicy`
    (`modeling_florence_flow.py`) wraps it.** That name is required by the naming convention of
    `lerobot.policies.factory` and cannot be chosen
    (`FlorenceFlowConfig` -> drop `Config` and add `Policy`).

    This module imports only torch. **Being testable on a development machine without lerobot**
    is the reason for the split. The parts that touch LeRobot stay inside `modeling_florence_flow.py`.
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        chunk_size: int,
        hidden_size: int,
        num_layers: int,
        num_heads: int,
        image_shape: tuple[int, int, int],
        *,
        unfreeze_language_encoder: bool,
        unfreeze_vision_tower: bool,
    ) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.chunk_size = chunk_size
        if (
            len(image_shape) != 3
            or image_shape[0] != 3
            or image_shape[1] <= 0
            or image_shape[2] <= 0
        ):
            raise ValueError(
                f"image_shape must be (3, height, width) with positive sizes, got {image_shape}."
                " Declare the camera shape of the training data (lerobot/libero is (3, 256, 256))."
            )
        self.image_shape = tuple(int(value) for value in image_shape)
        # Put the check before construction. `FlorenceBackbone()` takes a few seconds on CPU, so fail early, together with the `image_shape` check.
        errors = unfreeze_flag_errors(
            unfreeze_language_encoder=unfreeze_language_encoder, unfreeze_vision_tower=unfreeze_vision_tower
        )
        if errors:
            raise ValueError(" ".join(errors))
        self.unfreeze_language_encoder = unfreeze_language_encoder
        self.unfreeze_vision_tower = unfreeze_vision_tower

        self.backbone = FlorenceBackbone()
        # Freeze at construction time. If it were left to the caller, a forgotten call would go unnoticed
        # until the parameter-count check, by which time GPU time has already been spent.
        if unfreeze_vision_tower:
            self.backbone.freeze_except_language_encoder_and_vision_tower()
        elif unfreeze_language_encoder:
            self.backbone.freeze_except_language_encoder()
        else:
            self.backbone.freeze()

        self.expert = FlowExpert(
            feature_dim=BACKBONE_FEATURE_DIM,
            state_dim=state_dim,
            action_dim=action_dim,
            chunk_size=chunk_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            num_heads=num_heads,
        )

    def optim_param_groups(self, *, base_lr: float, vision_tower_lr_scale: float) -> list:
        """Parameters to hand to the optimizer. **Only those that receive gradients.**

        If `vision_tower_lr_scale == 1.0`, this is **the same flat list** as the earlier `get_optim_params()` (the
        optimizer of earlier runs does not change). Otherwise there are 2 groups: the rest (`encoder` and the action
        expert) at `base_lr`, and the 400 `vision_tower` tensors at `base_lr * scale`. The order is fixed (the rest first).
        """
        if not isinstance(base_lr, float) or not math.isfinite(base_lr) or base_lr <= 0.0:
            raise ValueError(f"base_lr must be a positive finite float, got {base_lr!r}.")
        errors = lr_scale_errors(vision_tower_lr_scale, unfreeze_vision_tower=self.unfreeze_vision_tower)
        if errors:
            raise ValueError(" ".join(errors))
        trainable = [(name, parameter) for name, parameter in self.named_parameters() if parameter.requires_grad]
        if vision_tower_lr_scale == 1.0:
            return [parameter for _, parameter in trainable]
        vision = [parameter for name, parameter in trainable if name.startswith(VISION_TOWER_PREFIX)]
        rest = [parameter for name, parameter in trainable if not name.startswith(VISION_TOWER_PREFIX)]
        if len(vision) != VISION_TOWER_TENSORS:
            raise RuntimeError(
                f"expected {VISION_TOWER_TENSORS} trainable tensors under {VISION_TOWER_PREFIX!r}, found {len(vision)}."
                " Do not split the learning rates when freezing missed some tensors and `vision_tower` is incomplete."
            )
        return [
            {"params": rest, "lr": base_lr},
            {"params": vision, "lr": base_lr * vision_tower_lr_scale},
        ]

    def _check_images(self, pixel_values: torch.Tensor) -> None:
        """Images must be (batch, cameras, 3, H, W), with H and W matching the declaration.

        Added on 2026-09-08. DaViT runs at any resolution, so a wrong shape raises no exception:
        the evaluation environment's default 360x360 silently went through while training used 256x256.
        **Input from a distribution other than the declared one is rejected at the entrance.**
        """
        expected = (3, self.image_shape[1], self.image_shape[2])
        if pixel_values.ndim != 5 or tuple(pixel_values.shape[2:]) != expected:
            raise PolicyShapeError(
                f"pixel_values: expected (batch, cameras, 3, {expected[1]}, {expected[2]}),"
                f" got {tuple(pixel_values.shape)}."
                " Match the evaluation environment resolution (--env.observation_height/width) to the training data."
            )

    def _check_batch(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
        state: torch.Tensor,
        actions: torch.Tensor,
    ) -> int:
        """Check batch size and widths at the entrance, and return the batch size.

        Do not leave it to broadcasting: even when the shapes go through, the meaning changes (same discipline as `flow_matching`).
        """
        self._check_images(pixel_values)
        if state.ndim != 2 or state.shape[1] != self.state_dim:
            raise PolicyShapeError(
                f"state: expected (batch, {self.state_dim}), got {tuple(state.shape)}."
                " observation.state of lerobot/libero is 8-dimensional"
                " (16 on the RoboCasa side)."
            )
        if actions.ndim != 3 or actions.shape[1:] != (self.chunk_size, self.action_dim):
            raise PolicyShapeError(
                f"actions: expected (batch, {self.chunk_size}, {self.action_dim}),"
                f" got {tuple(actions.shape)} (see the action-space declaration)."
            )

        sizes = {
            "pixel_values": pixel_values.shape[0],
            "input_ids": input_ids.shape[0],
            "state": state.shape[0],
            "actions": actions.shape[0],
        }
        if len(set(sizes.values())) != 1:
            raise PolicyShapeError(
                f"batch sizes disagree: {sizes}."
                " Leaving it to broadcasting silently computes something with a different meaning."
            )
        return actions.shape[0]

    def predict_velocity(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        state: torch.Tensor,
        noisy_actions: torch.Tensor,
        time: torch.Tensor,
    ) -> torch.Tensor:
        """Return the velocity field (batch, chunk_size, action_dim)."""
        self._check_batch(pixel_values, input_ids, state, noisy_actions)
        features = self.backbone(pixel_values, input_ids, attention_mask)
        return self.expert(features, state, noisy_actions, time)

    def loss(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        state: torch.Tensor,
        actions: torch.Tensor,
        generator: torch.Generator,
    ) -> torch.Tensor:
        """Flow matching loss (a scalar).

        Draw noise x0 and time t, build x_t, and fit the **time-independent target v = x1 - x0**.
        Draws come only from the generator that is passed in.
        """
        batch_size = self._check_batch(pixel_values, input_ids, state, actions)

        noise = flow_matching.sample_noise(tuple(actions.shape), generator).to(
            dtype=actions.dtype, device=actions.device
        )
        time = flow_matching.sample_time(batch_size, generator).to(
            device=actions.device
        )

        noisy_actions = flow_matching.interpolate(noise, actions, time)
        predicted = self.predict_velocity(
            pixel_values, input_ids, attention_mask, state, noisy_actions, time
        )
        return nn.functional.mse_loss(
            predicted, flow_matching.target_velocity(noise, actions)
        )

    def sample_actions(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        state: torch.Tensor,
        steps: int,
        generator: torch.Generator,
    ) -> torch.Tensor:
        """Integrate an action chunk starting from noise. Returns (batch, chunk_size, action_dim).

        **The feature sequence is computed only once.** The frozen VLM does not depend on time, so
        recomputing it at every step would waste a factor of `steps` (this matters in evaluation).

        The starting point x0 is drawn only from the generator that is passed in.
        **Whether a reload in another process gives the same output is decided here.**
        """
        self._check_images(pixel_values)
        batch_size = pixel_values.shape[0]
        noise = flow_matching.sample_noise(
            (batch_size, self.chunk_size, self.action_dim), generator
        ).to(
            dtype=pixel_values.dtype, device=pixel_values.device
        )

        features = self.backbone(pixel_values, input_ids, attention_mask)

        def velocity(actions: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
            return self.expert(features, state, actions, time)

        return flow_matching.integrate(velocity, noise=noise, steps=steps)
