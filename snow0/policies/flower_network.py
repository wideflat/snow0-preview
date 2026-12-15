"""FLOWER-style network body (does not depend on lerobot).

**A port of the LIBERO configuration of the public FLOWER code (MIT, `FLOWERVLA` in `flower/models/flower.py`).** The intentional differences from FLOWER are D1 to D10 in the original design notes (not included in this release).

| Stage | Content |
|---|---|
| Images | **Of the declared slots (`n_slots` = 2 or 3), only the slots that are not declared empty (`slot_ids`)** are computed as images (an empty slot is put through neither the vision tower nor the encoder). They are downscaled to `size` x `size` -> random shift during training (per-slot margin `shift_pads`; in stages where `size` is smaller than the final size `hyper.image_size` the margin is shrunk proportionally) -> normalized by the backbone (mean and standard deviation from the spec; FLOWER uses the CLIP values) |
| VLM | The Florence-2 vision tower plus bridge produce image tokens (per camera `1 + ceil(size/32)^2`: 17 at 112, 50 at 224), and a **per-slot embedding `slot_embed` (initialised to 0)** is added -> [slot 1; slot 2; (slot 3;) `<Flow>`; text] goes into the encoder (**with an attention mask**, D1. The valid positions on the image side are **`camera_present` (presence per slot)**, on the text side `attention_mask`) -> final output -> token dropout 0.1 (training only) |
| Action side | `FlowerDiT` (`flower_dit.py`). The VLM feature sequence is the context, and every layer is cross-attention |
| flow | `flower_flow.py` (time stratified-uniform over the batch, interpolation with noise, MSE. Inference is 4 Euler steps with a clamp to [-1, 1]) |

**The decoder is discarded after the network is built** (FLOWER also does `del vlm.language_model.model.decoder`). Weights are loaded for the whole backbone (decoder included) before it is discarded, so the loading check is unchanged.
**`<Flow>` is the mean of the existing embeddings (D2)** and is a persistent buffer (it goes into the checkpoint). It is not trained.
**Dropout (D10):** 0.1 for the encoder attention and activation (the Florence-2 setting FLOWER uses), and 0.1 stochastic depth in the vision tower.

NOTE: Random numbers (time, noise, shift) are drawn from a CPU `torch.Generator` supplied by the caller. Dropout uses the global RNG (the unit of reproducibility for training is the whole run).
NOTE: No default arguments. **The image size `image_size` and the presence `camera_present` are passed explicitly on every call** (pretraining uses 112 in the first half and 224 in the second, and the policy decides).
NOTE: The image of an empty slot (`camera_present` False) may be a zero tensor. The vision tower computes it, but it is excluded from both the encoder attention and the DiT cross-attention.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Callable, Sequence

import torch
from torch import nn

from snow0.policies import flower_compile, flower_flow, flower_future, flower_images
from snow0.policies.florence_backbone import FlorenceBackboneFromSpec, build_vision_tower_with_drop_path
from snow0.policies.florence_spec import FlorenceSpec
from snow0.policies.flower_dit import FlowerDiT, HumanActionHead, RmsNorm

NO_DECAY_SUBSTRINGS = ("bias", "layernorm", "ln", "norm", "slot_embed")
"""Name substrings (lower-cased) of parameters that get no weight decay. FLOWER's `no_decay` in `_get_param_groups`."""

SLOT_COUNTS = (2, 3)
STATE_MODES = ("none", "token", "token_zero", "adaln")      # values of the policy setting `state_mode`
STATE_ROUTES = ("none", "context", "adaln")                  # routes by which the network takes the state. `token` and `token_zero` use context, `adaln` uses adaln
"""Allowed numbers of camera slots. 2 = the old layout (third-person view, wrist), used to reproduce it; 3 = external, wrist of the main arm, wrist of the other arm."""


class FlowerNetworkError(RuntimeError):
    """The shape of an input disagrees with what was declared at construction."""


@dataclasses.dataclass(frozen=True)
class FlowerHyper:
    """Values of the FLOWER LIBERO configuration. NOTE: no default values."""

    dit_dim: int
    n_heads: int
    n_layers: int
    action_dim: int
    chunk_size: int
    attn_pdrop: float
    resid_pdrop: float
    mlp_pdrop: float
    query_seq_len: int
    rope_theta: float
    token_dropout: float
    encoder_attention_dropout: float
    encoder_activation_dropout: float
    vision_drop_path: float
    image_size: int
    n_slots: int
    shift_pads: tuple[int, ...]
    """Random-shift margin for each declared slot (a value for an image of `image_size`). Its length is `n_slots`."""
    slot_ids: tuple[int, ...]
    """Indices (0-based, ascending) of the declared slots that are computed as images. Slots declared empty are not included. Slot 1 (index 0) is always included."""
    state_dim: int
    """State dimension. 0 = the state is not used (no weights are created). If positive, the state enters the action head by the `state_route` route."""
    state_route: str
    """How the state is fed in. `none` (only when `state_dim` = 0) / `context` = make it one token and append it to the end of the action head's context / `adaln` = embed it to `dit_dim` with an MLP and add it to the global condition together with time and frequency."""

    def __post_init__(self) -> None:
        if type(self.state_dim) is not int or self.state_dim < 0:
            raise FlowerNetworkError(f"state_dim must be a non-negative int, got {self.state_dim!r}.")
        if self.state_route not in STATE_ROUTES:
            raise FlowerNetworkError(f"state_route must be one of {STATE_ROUTES}, got {self.state_route!r}.")
        if (self.state_dim == 0) != (self.state_route == "none"):
            raise FlowerNetworkError(f"state_route {self.state_route!r} disagrees with state_dim {self.state_dim} (state_route is 'none' exactly when state_dim is 0).")
        if self.n_slots not in SLOT_COUNTS:
            raise FlowerNetworkError(f"n_slots must be one of {SLOT_COUNTS}, got {self.n_slots}.")
        if len(self.shift_pads) != self.n_slots:
            raise FlowerNetworkError(f"shift_pads must have n_slots={self.n_slots} entries, got {self.shift_pads}.")
        ids = tuple(self.slot_ids)
        if len(ids) < 2 or ids[0] != 0 or any(b <= a for a, b in zip(ids, ids[1:])) or ids[-1] >= self.n_slots:
            raise FlowerNetworkError(f"slot_ids must be 2 or more increasing indices below n_slots={self.n_slots} starting at 0, got {self.slot_ids}.")


class FlowerBackbone(FlorenceBackboneFromSpec):
    """`FlorenceBackboneFromSpec` with stochastic depth added to the vision tower (tensor names and shapes are the same)."""

    def __init__(self, spec: FlorenceSpec, vision_drop_path: float) -> None:
        self._vision_drop_path = vision_drop_path          # may be set before nn.Module.__init__ (it is neither a Module nor a Parameter)
        super().__init__(spec)

    def _build_vision_tower(self, spec: FlorenceSpec) -> nn.Module:
        return build_vision_tower_with_drop_path(spec.timm_model, self._vision_drop_path)


class FlowerNetwork(nn.Module):
    def __init__(self, spec: FlorenceSpec, hyper: FlowerHyper) -> None:
        super().__init__()
        self.hyper = hyper
        self.backbone = FlowerBackbone(spec, hyper.vision_drop_path)
        width = self.backbone.language_model.config.d_model
        self.vlm_dim = width
        # D10: dropout of the encoder attention and activation (not among the 14 BartConfig items)
        for layer in self.backbone.language_model.encoder.layers:
            layer.self_attn.dropout = hyper.encoder_attention_dropout
            layer.activation_dropout = hyper.encoder_activation_dropout
        self.register_buffer("flow_embed", torch.zeros(1, 1, width))          # D2: filled with the mean after the weights are loaded (persistent)
        self.slot_embed = nn.Parameter(torch.zeros(hyper.n_slots, width))      # per-slot embedding. Initialised to 0, so the initial output is the same as without it. Goes in the VLM group, no weight decay
        self.token_dropout = nn.Dropout(hyper.token_dropout)
        if hyper.state_route == "context":                                       # one token for the state. If the state is not used no weights are created (existing checkpoints load strictly)
            self.state_proj = nn.Linear(hyper.state_dim, width)
            self.state_norm = RmsNorm(width, 1e-6)
        self.dit = FlowerDiT(
            vlm_dim=width, dit_dim=hyper.dit_dim, n_heads=hyper.n_heads, n_layers=hyper.n_layers, action_dim=hyper.action_dim,
            chunk_size=hyper.chunk_size, attn_pdrop=hyper.attn_pdrop, resid_pdrop=hyper.resid_pdrop, mlp_pdrop=hyper.mlp_pdrop,
            query_seq_len=hyper.query_seq_len, rope_theta=hyper.rope_theta,
            state_dim=hyper.state_dim if hyper.state_route == "adaln" else 0,        # only for adaln does the DiT hold the state embedding
        )
        self.decoder_dropped = False
        self._guards: dict[str, flower_compile.GuardedCompiled] = {}        # compiled paths (empty = no compile; see `enable_compile`)

    # --- finishing after the weights are loaded -----------------------------------------------------------------
    def finalize_after_loading(self) -> None:
        """Set `<Flow>` to the mean of the existing embeddings and discard the unused decoder. **Call once, right after the weights are loaded.**"""
        if self.decoder_dropped:
            raise FlowerNetworkError("finalize_after_loading was already called.")
        with torch.no_grad():
            self.flow_embed.copy_(self.backbone.language_model.shared.weight.mean(dim=0).reshape(1, 1, -1))
        del self.backbone.language_model.decoder
        self.decoder_dropped = True

    # --- compile -------------------------------------------------------------------------------------------------
    def enable_compile(self, mode: str, inference: bool) -> None:
        """Compile the DiT, the language encoder and the vision tower with guards (see the top of `flower_compile`). **Call once.** Weight names do not change.
        `inference` also sends inference through the compiled path."""
        if self._guards:
            raise FlowerNetworkError("enable_compile was already called.")
        is_training = lambda: self.training      # noqa: E731
        self._guards["dit"] = flower_compile.guarded(self.dit, mode, lambda z, t, context, *args, **kwargs: (tuple(z.shape), tuple(context.shape)), is_training, inference)
        self._guards["encoder"] = flower_compile.guarded(self.backbone.language_model.encoder, mode, lambda **kwargs: tuple(kwargs["inputs_embeds"].shape), is_training, inference)
        tower = self.backbone.vision_tower
        guard = flower_compile.guarded(tower.forward_features, mode, lambda images, *args, **kwargs: tuple(images.shape), is_training, inference)
        self._guards["vision"] = guard
        tower.forward_features = guard           # the backbone calls forward_features directly. An instance attribute is looked up before a method of the same name

    def reset_compile_guards(self) -> None:
        """When the input shape changes (switching the staged resolution), forget the 'satisfied shape' of the 3 guards and discard the compile cache (CUDA graphs included).
        Each is compiled again once, with the shape of the next training batch. Does nothing if nothing is compiled
        (`torch.compiler.reset()` discards the cache of the whole process, so a policy that is not compiled must not drag other compiled objects along)."""
        if not self._guards:
            return
        torch.compiler.reset()
        for guard in self._guards.values():
            guard.reset()

    def compile_shapes(self) -> dict[str, int]:
        """Per guard, the number of shapes compiled (2 after crossing one switch)."""
        return {name: guard.shapes_seen for name, guard in self._guards.items()}

    def compile_counts(self) -> dict[str, dict[str, int]]:
        return {name: dict(guard.counts) for name, guard in self._guards.items()}

    def _module(self, name: str, module):
        """The compiled path if there is one, otherwise the module itself."""
        return self._guards[name] if name in self._guards else module

    # --- encoding the observation ------------------------------------------------------------------------------
    def prepare_images(self, pixel_values: torch.Tensor, train: bool, generator: torch.Generator, size: int) -> torch.Tensor:
        """(B, slot, 3, H, W) in [0, 1] -> (B, slot, 3, size, size). Downscale, then (training only) shift.

        The shift margin is `shift_pads[slot] * size / hyper.image_size` (an error if it is not an integer). The 112 stage uses half the margin of the 224 stage, so the margin ratio does not change between stages.
        """
        slots = len(self.hyper.slot_ids)
        if pixel_values.ndim != 5 or pixel_values.shape[1] != slots or pixel_values.shape[2] != 3:
            raise FlowerNetworkError(f"pixel_values must be (batch, {slots}, 3, H, W), got {tuple(pixel_values.shape)}.")
        batch = pixel_values.shape[0]
        out = []
        for slot, declared in enumerate(self.hyper.slot_ids):
            pad = self.hyper.shift_pads[declared]
            scaled, remainder = divmod(pad * size, self.hyper.image_size)
            if remainder:
                raise FlowerNetworkError(f"shift pad {pad} at image_size {self.hyper.image_size} does not scale to an integer at size {size}.")
            images = flower_images.resize_images(pixel_values[:, slot], size)
            if train:
                images = flower_images.random_shift(images, scaled, generator)
            out.append(images)
        return torch.stack(out, dim=1).reshape(batch, slots, 3, size, size)

    def check_state(self, state: torch.Tensor | None, batch: int) -> torch.Tensor | None:
        """Check the state and return it. If `state_dim` = 0 the state must be None (None is returned); if positive it must be a finite floating-point tensor of shape (batch, state_dim) (regardless of route)."""
        h = self.hyper
        if h.state_dim == 0:
            if state is not None:
                raise FlowerNetworkError("this network was built without a state (state_dim=0), but a state was given.")
            return None
        if state is None:
            raise FlowerNetworkError(f"this network needs a state of shape (batch, {h.state_dim}), but state is None.")
        if state.ndim != 2 or tuple(state.shape) != (batch, h.state_dim):
            raise FlowerNetworkError(f"state must be of shape {(batch, h.state_dim)}, got {tuple(state.shape)}.")
        if not state.is_floating_point() or not bool(torch.isfinite(state).all()):
            raise FlowerNetworkError("state must be a finite floating-point tensor.")
        return state

    def state_token(self, state: torch.Tensor | None, batch: int) -> torch.Tensor | None:
        """Only for the `context` route, turn the state into one token (B x 1 x width). None for other routes (the check is `check_state`)."""
        checked = self.check_state(state, batch)
        if self.hyper.state_route != "context":
            return None
        return self.state_norm(self.state_proj(checked.to(self.state_proj.weight.dtype)))[:, None, :]

    def dit_state(self, state: torch.Tensor | None, batch: int) -> torch.Tensor | None:
        """Only for the `adaln` route, pass the checked state to the DiT. None otherwise."""
        checked = self.check_state(state, batch)
        if self.hyper.state_route != "adaln":
            return None
        return checked

    def encode(self, pixel_values: torch.Tensor, input_ids: torch.Tensor, attention_mask: torch.Tensor, train: bool,
               generator: torch.Generator, *, camera_present: torch.Tensor, image_size: int, state: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        """The VLM feature sequence and its valid positions (bool). The sequence is [slot 1; slot 2; (slot 3;) `<Flow>`; text].
        If `state` is given, **after the VLM encoding** (after token dropout) one token is appended at the end (always valid, never dropped)."""
        self._check_encode_inputs(pixel_values.shape[0], input_ids, attention_mask, camera_present)
        images = self.prepare_images(pixel_values, train, generator, image_size)
        return self.encode_prepared(images, input_ids, attention_mask, camera_present, state)

    def _check_encode_inputs(self, batch: int, input_ids: torch.Tensor, attention_mask: torch.Tensor, camera_present: torch.Tensor) -> None:
        if input_ids.shape != attention_mask.shape:
            raise FlowerNetworkError(f"input_ids {tuple(input_ids.shape)} and attention_mask {tuple(attention_mask.shape)} differ.")
        slots = len(self.hyper.slot_ids)
        if camera_present.dtype != torch.bool or tuple(camera_present.shape) != (batch, slots):
            raise FlowerNetworkError(f"camera_present must be bool of shape {(batch, slots)}, got {camera_present.dtype} {tuple(camera_present.shape)}.")

    def encode_prepared(self, images: torch.Tensor, input_ids: torch.Tensor, attention_mask: torch.Tensor, camera_present: torch.Tensor,
                        state: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        """Encoding from the images after `prepare_images` (B, slot, 3, size, size) onward (the second half of `encode`). The human-video path does its own downscale and shift and enters here."""
        slots = len(self.hyper.slot_ids)
        self._check_encode_inputs(images.shape[0], input_ids, attention_mask, camera_present)
        features = self.backbone.encode_images(images)
        batch, per_slot = features.shape[0], features.shape[1] // slots
        image_features = (features.reshape(batch, slots, per_slot, -1) + self.slot_embed[list(self.hyper.slot_ids)].to(features.dtype)[None, :, None, :]).reshape(batch, slots * per_slot, -1)
        text_embeds = self.backbone.language_model.get_input_embeddings()(input_ids)
        flow = self.flow_embed.to(image_features.dtype).expand(image_features.shape[0], -1, -1)
        merged = torch.cat([image_features, flow, text_embeds.to(image_features.dtype)], dim=1)
        valid = torch.cat([
            camera_present.repeat_interleave(per_slot, dim=1).to(merged.device),
            torch.ones(image_features.shape[0], 1, dtype=torch.bool, device=merged.device),
            attention_mask.to(torch.bool),
        ], dim=1)
        encoded = self._module("encoder", self.backbone.language_model.encoder)(inputs_embeds=merged, attention_mask=valid.to(merged.dtype)).last_hidden_state
        features, valid = self.token_dropout(encoded), valid
        token = self.state_token(state, features.shape[0])
        if token is None:
            return features, valid
        return torch.cat([features, token.to(features.dtype)], dim=1), torch.cat([valid, torch.ones(valid.shape[0], 1, dtype=torch.bool, device=valid.device)], dim=1)

    # --- auxiliary task on human video ---------------------------------------------------------------------------
    def enable_future_aux(self, n_layers: int, n_heads: int) -> None:
        """Add the prediction head (**once**). The head outputs `1 + ceil(image_size/32)^2` tokens (50 at 224). A network without it has the same parameters and the same computation as the current code."""
        if hasattr(self, "future_head"):
            raise FlowerNetworkError("enable_future_aux was already called.")
        tokens = 1 + math.ceil(self.hyper.image_size / 32) ** 2
        self.future_head = flower_future.FutureHead(width=self.vlm_dim, n_tokens=tokens, n_layers=n_layers, n_heads=n_heads)

    def prepare_future_pair(self, first: torch.Tensor, second: torch.Tensor, generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        """Current frame and future frame of human video `(B, 3, H, W)` ([0, 1]) -> both downscaled to `image_size`, **stacked into 6 channels and randomly shifted only once**, then split
        (they move by the same amount; shifting them separately would misalign positions and make the target wobble). The human batch uses `image_size` for the whole of pretraining (even while the robot uses 112). The margin is `shift_pads` of slot 1."""
        if first.ndim != 4 or first.shape[1] != 3 or first.shape != second.shape:
            raise FlowerNetworkError(f"first and second must be (batch, 3, H, W) of the same shape, got {tuple(first.shape)} and {tuple(second.shape)}.")
        size = self.hyper.image_size
        stacked = torch.cat([flower_images.resize_images(first, size), flower_images.resize_images(second, size)], dim=1)
        shifted = flower_images.random_shift(stacked, self.hyper.shift_pads[self.hyper.slot_ids[0]], generator)
        return shifted[:, :3], shifted[:, 3:]

    def future_prediction(self, first: torch.Tensor, second: torch.Tensor, input_ids: torch.Tensor, attention_mask: torch.Tensor,
                          generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """From the current frame (put in slot 1; other slots empty) and the instruction text, predict the visual features of the frame about 1 second later. Returns (prediction (B, tokens, width), current frame after downscale and shift, future frame likewise).
        The loss (`future_aux_loss`) and the G0 measurement tool (which builds the target and the reference features from the same images) share this one path."""
        if not hasattr(self, "future_head"):
            raise FlowerNetworkError("call enable_future_aux before using the human-video path.")
        if self.hyper.state_dim != 0:
            raise FlowerNetworkError("the human-video path has no robot state, but this network was built with a state (state_dim > 0).")
        current, future = self.prepare_future_pair(first, second, generator)          # the shape check of first and second happens here
        batch, slots, size = current.shape[0], len(self.hyper.slot_ids), self.hyper.image_size
        images = torch.cat([current[:, None], torch.zeros(batch, slots - 1, 3, size, size, dtype=current.dtype, device=current.device)], dim=1)
        present = torch.cat([torch.ones(batch, 1, dtype=torch.bool), torch.zeros(batch, slots - 1, dtype=torch.bool)], dim=1)
        features, valid = self.encode_prepared(images, input_ids, attention_mask, present, None)
        return self.future_head(features, valid), current, future

    def future_aux_loss(self, first: torch.Tensor, second: torch.Tensor, input_ids: torch.Tensor, attention_mask: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
        """Auxiliary loss (mean L1 over all elements of prediction and target). The target is the future frame passed through the frozen vision tower plus bridge. Gradients go to the language encoder, the shared embeddings, the slot 1 row of `slot_embed`, and the head."""
        prediction, _, future = self.future_prediction(first, second, input_ids, attention_mask, generator)
        return flower_future.future_aux_loss(prediction, flower_future.future_target(self, future))          # if prediction and target differ in token count, it fails here (shape check)

    # --- human actions -------------------------------------------------------------------------------------------
    def enable_human_actions(self, action_dim: int) -> None:
        """Add the human entry and exit (**once**). The body of the DiT is shared. A network without it has the same parameters and the same computation as the current code."""
        if hasattr(self, "human_head"):
            raise FlowerNetworkError("enable_human_actions was already called.")
        if self.hyper.state_dim != 0:
            raise FlowerNetworkError("the human-action path has no robot state, but this network was built with a state (state_dim > 0).")
        self.human_head = HumanActionHead(action_dim, self.hyper.dit_dim)

    def _human_features(self, first: torch.Tensor, input_ids: torch.Tensor, attention_mask: torch.Tensor, train: bool, generator: torch.Generator | None) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode a human frame (slot 1; other slots empty) and the instruction text. Downscale to `image_size` and, only in training, shift with the slot 1 margin (the same procedure as the human path of the future-frame task)."""
        if not hasattr(self, "human_head"):
            raise FlowerNetworkError("call enable_human_actions before using the human-action path.")
        if first.ndim != 4 or first.shape[1] != 3:
            raise FlowerNetworkError(f"first must be (batch, 3, H, W), got {tuple(first.shape)}.")
        size = self.hyper.image_size
        image = flower_images.resize_images(first, size)
        if train:
            image = flower_images.random_shift(image, self.hyper.shift_pads[self.hyper.slot_ids[0]], generator)
        batch, slots = image.shape[0], len(self.hyper.slot_ids)
        images = torch.cat([image[:, None], torch.zeros(batch, slots - 1, 3, size, size, dtype=image.dtype, device=image.device)], dim=1)
        present = torch.cat([torch.ones(batch, 1, dtype=torch.bool), torch.zeros(batch, slots - 1, dtype=torch.bool)], dim=1)
        return self.encode_prepared(images, input_ids, attention_mask, present, None)

    def human_action_loss(self, first: torch.Tensor, input_ids: torch.Tensor, attention_mask: torch.Tensor, actions: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
        """Flow-matching loss that predicts human actions `(B, chunk, human dim)` from a human frame and instruction text (same form and same time distribution as the robot `loss`). Uses the human entry and exit; the body of the DiT is shared."""
        features, valid = self._human_features(first, input_ids, attention_mask, True, generator)
        h = self.hyper
        head = self.human_head
        if actions.shape[1:] != (h.chunk_size, head.action_dim):
            raise FlowerNetworkError(f"actions must be (batch, {h.chunk_size}, {head.action_dim}), got {tuple(actions.shape)}.")
        batch, device = actions.shape[0], actions.device
        noise = torch.randn(actions.shape, generator=generator).to(device=device, dtype=actions.dtype)
        t = flower_flow.stratified_uniform_times(batch, generator, device).to(actions.dtype)
        velocity = self.dit.forward_with_io(flower_flow.interpolate(actions, noise, t), t, features, valid, None, head.encoder, head.decoder, head.action_dim)          # the human call does not go through compile (eager)
        return flower_flow.rectified_flow_loss(velocity.float(), actions.float(), noise.float())

    @torch.no_grad()
    def sample_human_actions(self, first: torch.Tensor, input_ids: torch.Tensor, attention_mask: torch.Tensor, noise: torch.Tensor, steps: int) -> torch.Tensor:
        """From a fixed noise `noise (B, chunk, human dim)`, produce human actions with `steps` Euler steps (for the G0-a measurement. No shift, clamped to [-1, 1]). The caller sets `eval` beforehand."""
        features, valid = self._human_features(first, input_ids, attention_mask, False, None)
        head = self.human_head
        if noise.shape != (first.shape[0], self.hyper.chunk_size, head.action_dim):
            raise FlowerNetworkError(f"noise must be (batch, {self.hyper.chunk_size}, {head.action_dim}), got {tuple(noise.shape)}.")
        noise = noise.to(device=features.device, dtype=features.dtype)
        return flower_flow.euler_sample(
            lambda z, t: self.dit.forward_with_io(z, t, features, valid, None, head.encoder, head.decoder, head.action_dim), noise, steps)

    @torch.no_grad()
    def human_velocity_field(self, first: torch.Tensor, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
        """Velocity field `v(z, t)` of human actions (for a measurement). The image and instruction encoding is done only once (same entry, exit and encoding as `sample_human_actions`; no shift). The caller sets `eval` beforehand.
        The returned function is `(z (B, chunk, human dim), t (B,)) -> v`, the same as the function inside the Euler loop of `sample_human_actions`."""
        features, valid = self._human_features(first, input_ids, attention_mask, False, None)
        head = self.human_head
        return lambda z, t: self.dit.forward_with_io(z, t, features, valid, None, head.encoder, head.decoder, head.action_dim)

    # --- training and inference --------------------------------------------------------------------------------
    def loss(self, pixel_values: torch.Tensor, input_ids: torch.Tensor, attention_mask: torch.Tensor, actions: torch.Tensor,
             generator: torch.Generator, *, camera_present: torch.Tensor, image_size: int, state: torch.Tensor | None) -> torch.Tensor:
        h = self.hyper
        if actions.shape[1:] != (h.chunk_size, h.action_dim):
            raise FlowerNetworkError(f"actions must be (batch, {h.chunk_size}, {h.action_dim}), got {tuple(actions.shape)}.")
        features, valid = self.encode(pixel_values, input_ids, attention_mask, True, generator, camera_present=camera_present, image_size=image_size, state=state)
        batch, device = actions.shape[0], actions.device
        noise = torch.randn(actions.shape, generator=generator).to(device=device, dtype=actions.dtype)
        t = flower_flow.stratified_uniform_times(batch, generator, device).to(actions.dtype)
        velocity = self._module("dit", self.dit)(flower_flow.interpolate(actions, noise, t), t, features, valid, self.dit_state(state, batch))
        return flower_flow.rectified_flow_loss(velocity.float(), actions.float(), noise.float())

    @torch.no_grad()
    def sample_actions(self, pixel_values: torch.Tensor, input_ids: torch.Tensor, attention_mask: torch.Tensor, steps: int,
                       generator: torch.Generator, *, camera_present: torch.Tensor, image_size: int, state: torch.Tensor | None) -> torch.Tensor:
        h = self.hyper
        features, valid = self.encode(pixel_values, input_ids, attention_mask, False, generator, camera_present=camera_present, image_size=image_size, state=state)
        batch = pixel_values.shape[0]
        noise = torch.randn((batch, h.chunk_size, h.action_dim), generator=generator).to(device=features.device, dtype=features.dtype)
        dit_state = self.dit_state(state, batch)
        return flower_flow.euler_sample(lambda z, t: self._module("dit", self.dit)(z, t, features, valid, dit_state), noise, steps)

    def freeze_vision_and_bridge(self) -> int:
        """Do not train the vision tower and the bridge (`requires_grad=False`). Returns the number of frozen elements. EMA and the optimizer hold only parameters with `requires_grad`, so these drop out as they are."""
        frozen = 0
        for name, parameter in self.named_parameters():
            if name.startswith(("backbone.vision_tower.", "backbone.bridge.")):
                parameter.requires_grad_(False)
                frozen += parameter.numel()
        if frozen == 0:
            raise RuntimeError("no vision tower or bridge parameter was found to freeze")
        return frozen

    # --- optimizer groups --------------------------------------------------------------------------------------
    def param_groups(self, vlm_lr: float, dit_lr: float, weight_decay: float) -> list[dict]:
        """Split all trained parameters into 4 groups: {VLM, action side} x {with weight decay, without} (the split of FLOWER's `_get_param_groups`)."""
        groups: dict[tuple[bool, bool], list[nn.Parameter]] = {(v, d): [] for v in (True, False) for d in (True, False)}
        for name, parameter in self.named_parameters():
            if not parameter.requires_grad:
                continue
            is_vlm = is_vlm_parameter(name)
            decays = not any(token in name.lower() for token in NO_DECAY_SUBSTRINGS)
            groups[(is_vlm, decays)].append(parameter)
        out = []
        for (is_vlm, decays), parameters in groups.items():
            if parameters:
                out.append({"params": parameters, "lr": vlm_lr if is_vlm else dit_lr, "weight_decay": weight_decay if decays else 0.0})
        return out


def is_vlm_parameter(name: str) -> bool:
    """Whether the name belongs to the VLM group (learning rate vlm_lr). `slot_embed` is part of the image features, so it is on the VLM side."""
    return name.startswith(("backbone.", "slot_embed"))


def parameter_counts(network: FlowerNetwork) -> dict[str, int]:
    """The number of trained elements, split into VLM and action side (for the record)."""
    counts = {"vlm": 0, "dit": 0, "frozen": 0}
    for name, parameter in network.named_parameters():
        if not parameter.requires_grad:
            counts["frozen"] += parameter.numel()
        elif is_vlm_parameter(name):
            counts["vlm"] += parameter.numel()
        else:
            counts["dit"] += parameter.numel()
    return counts


OBS_CAMERA_PRESENT = "observation.camera_present"
"""The key the data side supplies when `camera_presence="batch"` (B x number of slots, bool)."""

EMPTY_SLOT = "-"
"""Sentinel in `camera_slots` meaning 'a slot declared to be always empty'."""


def check_camera_slots(slots: Sequence[str]) -> tuple[str, ...]:
    """Check the slot declaration (feature names, or the sentinel for an empty slot) and return it. Slot 1 cannot be empty. Names must not repeat."""
    declared = tuple(slots)
    if len(declared) not in SLOT_COUNTS:
        raise FlowerNetworkError(f"camera_slots must have {SLOT_COUNTS} entries, got {declared}.")
    if declared[0] == EMPTY_SLOT:
        raise FlowerNetworkError(f"slot 1 (the external camera) cannot be declared empty: {declared}.")
    real = [name for name in declared if name != EMPTY_SLOT]
    if len(real) != len(set(real)):
        raise FlowerNetworkError(f"camera_slots repeats a camera: {declared}.")
    return declared
