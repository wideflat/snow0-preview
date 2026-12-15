"""LeRobot policy body (FLOWER style).

**The only responsibilities of this module are translation between a LeRobot batch and `FlowerNetwork`, loading weights, and plugging in the EMA**; the computation lives in `flower_network.py` (which does not depend on lerobot).

**EMA (D9 of the original design):** the built-in EMA of the pinned LeRobot (v0.6.2) requires `diffusers`, which is not in the frozen environment. Instead, the module's own EMA (`flower_ema.ModuleEma`) is advanced by
**`update()`**, which `lerobot_train.py` calls after each update, and **the weights are swapped to the EMA weights only during saving (`_save_pretrained`)**.
The saved checkpoint holds the EMA weights, and `lerobot-eval --policy.path=<checkpoint>/pretrained_model` reads it as it is (FLOWER uses the EMA weights for evaluation).
The EMA shadow (a copy of the trained weights, about 0.9B x 4 bytes) is not put in the checkpoint; it cannot be used to resume training (this project does not resume).
The EMA is created at the first `update()` (it starts by copying the weights at that time, which equals the first update with decay 0).

**Camera slots and staged resolution:** the slots are declared by `config.camera_slots` (an empty slot is filled with a zero image and removed by the presence mask). Presence is `camera_presence` (`declared` / `batch`).
The image size is decided by `_image_size()`: during training, `warmup_image_size` until the number of `update()` calls reaches `warmup_steps`, otherwise `image_size`.

**Loss from human wrist motion -> actions:** if `config.human_actions` is set, each training `forward` draws one human batch (images, instruction text, y) and returns `loss = action loss + human_loss_weight * human action loss`.
The human entry and exit (`human_head`) are discarded after pretraining, and **the saved artifact has the same key set as the standard M1** (the layers go to `human_head.safetensors`). It cannot be used together with the auxiliary loss on human video (`future_aux`).
**Image shuffle:** if `config.human_image_shuffle` is set, only the images of the human batch are shifted by one (`_rolled_images`; control S; y, instruction text and mask are not moved).

**Inference speed:** with `config.compile_model` each `predict_action_chunk` uses the compiled parts (one CUDA-graph step per call). With `config.inference_dtype="bfloat16"` the weights are bf16, inference runs under autocast,
the returned actions are float32, and `forward` refuses. With both at their defaults the computation is unchanged.

NOTE: Random numbers are drawn only from the CPU generator that the policy holds. The noise, time and shift of training follow LeRobot's seed (one number is drawn from the global RNG and used as the seed).
"""

from __future__ import annotations

import dataclasses
import hashlib
import logging
from collections import deque
from pathlib import Path

import torch
from huggingface_hub import save_torch_state_dict
from lerobot.distributed.checkpoint import full_model_state_dict
from lerobot.distributed.utils import is_main_process
from lerobot.policies.pretrained import _SINGLE_FILE_SHARD_SIZE, PreTrainedPolicy
from lerobot.utils.constants import ACTION, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS, OBS_STATE
from safetensors.torch import save_file
from torch import Tensor

from snow0.policies.configuration_flower_flow import FlowerFlowConfig
from snow0.policies.florence_load import load_pinned_weights_for_spec
from snow0.policies.florence_spec import FlorenceSpec, spec_by_name
from snow0.policies.flower_ema import ModuleEma
from snow0.policies.flower_images import CLIP_MEAN, CLIP_STD
from snow0.policies.flower_network import EMPTY_SLOT, OBS_CAMERA_PRESENT, FlowerHyper, FlowerNetwork, check_camera_slots


def flower_spec(config: FlowerFlowConfig) -> FlorenceSpec:
    """The Florence-2 spec with FLOWER's pixel normalisation (CLIP mean and standard deviation) applied. The original spec is not rewritten."""
    return dataclasses.replace(spec_by_name(config.florence_variant), image_mean=CLIP_MEAN, image_std=CLIP_STD)


def _image_hash(image: Tensor) -> str:
    """The first 12 hex digits of the sha256 of the bytes of one image (to confirm in the log that the shift took effect)."""
    return hashlib.sha256(image.detach().cpu().contiguous().flatten().view(torch.uint8).numpy().tobytes()).hexdigest()[:12]


STATE_ROUTE_OF_MODE = {"none": "none", "token": "context", "token_zero": "context", "adaln": "adaln"}      # config state_mode -> network route


def flower_hyper(config: FlowerFlowConfig) -> FlowerHyper:
    return FlowerHyper(
        dit_dim=config.dit_dim, n_heads=config.n_heads, n_layers=config.n_layers, action_dim=config.action_feature.shape[0],
        chunk_size=config.chunk_size, attn_pdrop=config.attn_pdrop, resid_pdrop=config.resid_pdrop, mlp_pdrop=config.mlp_pdrop,
        query_seq_len=config.query_seq_len, rope_theta=config.rope_theta, token_dropout=config.token_dropout,
        encoder_attention_dropout=config.encoder_attention_dropout, encoder_activation_dropout=config.encoder_activation_dropout,
        vision_drop_path=config.vision_drop_path, image_size=config.image_size, n_slots=len(config.camera_slots),
        shift_pads=tuple(config.shift_pads), slot_ids=tuple(i for i, name in enumerate(config.camera_slots) if name != EMPTY_SLOT),
        state_dim=0 if config.state_mode == "none" else config.robot_state_feature.shape[0],
        state_route=STATE_ROUTE_OF_MODE[config.state_mode],
    )


class FlowerFlowPolicy(PreTrainedPolicy):
    """Florence-2 encoder (all trained) + FLOWER-style flow transformer."""

    config_class = FlowerFlowConfig
    name = "flower_flow"

    def __init__(self, config: FlowerFlowConfig, **kwargs) -> None:
        super().__init__(config, **kwargs)
        config.validate_features()
        self.config = config
        spec = flower_spec(config)
        self.model = FlowerNetwork(spec, flower_hyper(config))
        if config.load_vlm_weights:
            load_pinned_weights_for_spec(self.model.backbone, spec, config.compare_dtype)
        self.model.finalize_after_loading()
        if config.freeze_vision_tower:
            self.model.freeze_vision_and_bridge()
        if config.future_aux:
            self.model.enable_future_aux(config.future_head_layers, config.future_head_heads)          # prediction head of the auxiliary loss on human video (left out of the saved artifact)
        if config.human_actions:
            self.model.enable_human_actions(config.human_action_dim)          # entry and exit for human actions (left out of the saved artifact)
        if config.compile_mode != "none":
            self.model.enable_compile(config.compile_mode, config.compile_model)
        self._shuffle_logged = False          # emit the before/after hash line only once
        self._human_iterator = None          # supply of human batches (created at the first training forward)
        self._ema: ModuleEma | None = None
        self._micro_batches = 0
        self._compiled_size: int | None = None          # image size of the most recent training forward (if it changes, the compile guards are rebuilt)
        self._updates = 0          # number of optimizer steps (advanced by `update()`). The basis of the staged-resolution switch. Assumes no resume (not restored by `load_state_dict`)
        self._action_queue: deque[Tensor] = deque([], maxlen=config.n_action_steps)
        self.reseed()
        self.reset()
        if config.inference_dtype == "bfloat16":
            self.model.to(torch.bfloat16)          # loading saved weights afterwards copies into these bf16 parameters

    # --- what LeRobot requires --------------------------------------------------------------------------------
    def get_optim_params(self) -> list:
        return self.model.param_groups(self.config.vlm_lr, self.config.dit_lr, self.config.optimizer_weight_decay)

    def reseed(self) -> None:
        """Rebuild the inference noise generator from `inference_seed`. **Call once at construction** (test and recording tools may call it explicitly for reproducibility).

        NOTE: The inference generator is always created on the CPU (CPU and CUDA give different random sequences even with the same seed). It does not touch the global RNG.
        NOTE: It is not rebuilt in `reset()`. LeRobot calls `reset()` at every episode, so going back to the seed there would make
          **the i-th chunk of every episode start from the same noise** (FLOWER draws from the global RNG and gets different noise each time; D11 of the original design).
        """
        self._generator = torch.Generator(device="cpu").manual_seed(self.config.inference_seed)

    def reset(self) -> None:
        """Start of an episode. Only empties the action queue. The noise sequence continues (see `reseed`)."""
        self._action_queue.clear()

    def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict | None]:
        if self.config.inference_dtype != "float32":
            raise ValueError(f"inference_dtype={self.config.inference_dtype!r} is inference only; train with inference_dtype='float32' and --accelerator.mixed_precision.")
        if self.training:
            self._micro_batches += 1
        observation = self._observation(batch)
        if self.training and self._compiled_size is not None and observation["image_size"] != self._compiled_size:
            self.model.reset_compile_guards()          # staged-resolution switch: compile again with the new shape
            logging.getLogger(__name__).info("image size %s -> %s at update %s: compile guards reset", self._compiled_size, observation["image_size"], self._updates)
        if self.training:
            self._compiled_size = observation["image_size"]
        action_loss = self.model.loss(**observation, actions=batch[ACTION], generator=self._training_generator())
        if self.training and self.config.human_actions:
            return self._with_human_actions(action_loss, observation["pixel_values"].device)
        if not (self.training and self.config.future_aux):
            return action_loss, {"loss": action_loss.item()}
        human = self._next_human_batch(observation["pixel_values"].device)
        aux = self.model.future_aux_loss(human["first"], human["second"], human["input_ids"], human["attention_mask"], self._training_generator())
        loss = action_loss + self.config.future_lambda * aux
        info = {"loss": loss.item(), "action_loss": action_loss.item(), "future_aux_loss": aux.item()}
        every = self.config.future_grad_log_every
        if every > 0 and self._updates % every == 0:
            info.update(self._encoder_gradient_norms(action_loss, aux))
        return loss, info

    def _encoder_gradient_norms(self, action_loss: Tensor, aux: Tensor) -> dict[str, float]:
        """Gradient norms that the action loss and the auxiliary loss (before multiplying by lambda) give the language encoder, and their ratio. Separate `autograd.grad` calls (the graph is kept, so the backward that follows is unchanged).
        If the gradient of the action loss is 0, the encoder is not connected to the action loss, which is a wiring error, so this fails."""
        parameters = [p for p in self.model.backbone.language_model.encoder.parameters() if p.requires_grad]
        norms = []
        for loss in (action_loss, aux):
            grads = torch.autograd.grad(loss, parameters, retain_graph=True, allow_unused=True)
            used = [g for g in grads if g is not None]
            if not used:
                raise RuntimeError("a loss gives the language encoder no gradient at all (the encoder is not connected to it).")
            norms.append(float(torch.sqrt(sum(g.float().pow(2).sum() for g in used))))
        if norms[0] == 0.0:
            raise RuntimeError("the action loss gives the language encoder a zero gradient (the encoder is not connected to the action loss).")
        return {"grad_norm_action": norms[0], "grad_norm_aux": norms[1], "grad_ratio_aux_to_action": norms[1] / norms[0]}

    def _with_human_actions(self, action_loss: Tensor, device: torch.device) -> tuple[Tensor, dict]:
        """Add the action loss of the human batch (`human_loss_weight` times) to the robot action loss. The robot forward is already done (it comes first because `GuardedCompiled` remembers the first shape)."""
        human = self._next_human_batch(device)
        human_loss = self.model.human_action_loss(human["first"], human["input_ids"], human["attention_mask"], human["actions"], self._training_generator())
        loss = action_loss + self.config.human_loss_weight * human_loss
        info = {"loss": loss.item(), "action_loss": action_loss.item(), "human_action_loss": human_loss.item()}
        every = self.config.human_grad_log_every
        if every > 0 and self._updates % every == 0:
            info.update(self._dit_gradient_norms(action_loss, human_loss))
        return loss, info

    def _dit_gradient_norms(self, robot_loss: Tensor, human_loss: Tensor) -> dict[str, float]:
        """Gradient norms that the robot action loss and the human action loss (before applying the weight) give **the shared body of the DiT** (all parameters except the entry and exit), and their ratio (human / robot).
        Separate `autograd.grad` calls (the graph is kept, so the backward that follows is unchanged). The material from which a rule decides `w_h`. If the robot-side gradient is 0 it is a wiring error, so this fails."""
        parameters = [p for name, p in self.model.dit.named_parameters() if p.requires_grad and not name.startswith(("action_encoder.", "action_decoder."))]
        norms = []
        for loss in (robot_loss, human_loss):
            grads = torch.autograd.grad(loss, parameters, retain_graph=True, allow_unused=True)
            used = [g for g in grads if g is not None]
            if not used:
                raise RuntimeError("a loss gives the DiT body no gradient at all (the body is not connected to it).")
            norms.append(float(torch.sqrt(sum(g.float().pow(2).sum() for g in used))))
        if norms[0] == 0.0:
            raise RuntimeError("the robot action loss gives the DiT body a zero gradient (the body is not connected to the robot loss).")
        return {"grad_norm_robot": norms[0], "grad_norm_human": norms[1], "grad_ratio_human_to_robot": norms[1] / norms[0]}

    def _make_human_source(self):
        """Supply that returns human batches endlessly. Built from the config values. With `human_actions` it carries y (`flower_human_actions`, human prefix); otherwise it is the `HumanPairSource` of the auxiliary loss on human video."""
        if self.config.human_actions:
            from snow0.policies import flower_human_actions

            return flower_human_actions.make_action_source(self.config)
        from snow0.policies import flower_human_pairs

        return flower_human_pairs.make_source(self.config)

    def _next_human_batch(self, device: torch.device) -> dict:
        if self._human_iterator is None:
            self._human_iterator = iter(self._make_human_source())
        batch = next(self._human_iterator)
        keys = ("first", "input_ids", "attention_mask", "actions") if self.config.human_actions else ("first", "second", "input_ids", "attention_mask")          # the human-actions path does not use `second` (it is not transferred)
        moved = {key: batch[key].to(device) for key in keys}
        if self.config.human_image_shuffle:
            return {**moved, "first": self._rolled_images(moved["first"])}
        return moved

    def _rolled_images(self, first: Tensor) -> Tensor:
        """Shift the images by one (`first[i]` <- the original `first[i-1]`). y, instruction text and mask are not moved by the caller.
        If the batch has only one item, the shift is a no-op (and the result could be misread as 'the images are not used'), so this stops. It also stops if the bytes of the first image do not change. Only the first time, the hashes before and after are logged."""
        if first.shape[0] < 2:
            raise RuntimeError(f"human_image_shuffle needs a human batch of at least 2 (the roll would do nothing), got {first.shape[0]}.")
        rolled = torch.roll(first, 1, dims=0)
        before, after = _image_hash(first[0]), _image_hash(rolled[0])
        if before == after:
            raise RuntimeError(f"human_image_shuffle: the first image did not change after the roll (hash {before}); the shuffle would be a no-op.")
        if not self._shuffle_logged:
            logging.getLogger(__name__).info("human_image_shuffle: first-image hash before=%s after=%s", before, after)
            self._shuffle_logged = True
        return rolled

    @torch.no_grad()
    def predict_action_chunk(self, batch: dict[str, Tensor], **kwargs) -> Tensor:
        if self.config.compile_model:
            torch.compiler.cudagraph_mark_step_begin()
        if self.config.inference_dtype == "float32":
            return self._sample(batch)
        with torch.autocast(self.model.flow_embed.device.type, dtype=torch.bfloat16):
            chunk = self._sample(batch)
        return chunk.to(torch.float32)

    def _sample(self, batch: dict[str, Tensor]) -> Tensor:
        return self.model.sample_actions(**self._observation(batch), steps=self.config.num_inference_steps, generator=self._generator)

    @torch.no_grad()
    def select_action(self, batch: dict[str, Tensor], **kwargs) -> Tensor:
        """Return one action at a time. When the queue is empty, rebuild the chunk (stack `n_action_steps` entries in time order)."""
        if not self._action_queue:
            chunk = self.predict_action_chunk(batch, **kwargs)
            self._action_queue.extend(chunk[:, : self.config.n_action_steps].transpose(0, 1))
        return self._action_queue.popleft()

    # --- EMA (D9) --------------------------------------------------------------------------------------------
    def update(self) -> None:
        """Called by `lerobot_train.py` after each optimizer update.

        NOTE: At each update, check that the number of micro-batches since the previous update equals `grad_accumulation_steps`. If LeRobot's `--accelerator.gradient_accumulation.steps`
          and the config value disagree, the total steps of the scheduler silently drift (`cfg.steps` is the number of micro-batches).
        """
        if self._micro_batches != self.config.grad_accumulation_steps:
            raise RuntimeError(
                f"{self._micro_batches} micro-batches since the last update, but grad_accumulation_steps is {self.config.grad_accumulation_steps}."
                " Set --accelerator.gradient_accumulation.steps and --policy.grad_accumulation_steps to the same value."
            )
        self._micro_batches = 0
        self._updates += 1
        if self._ema is None:
            self._ema = ModuleEma(self.model, self.config.ema_max_decay)
        self._ema.update(self.model)

    @property
    def ema_updates(self) -> int:
        return 0 if self._ema is None else self._ema.updates

    def _save_pretrained(self, save_directory: Path) -> None:
        """Swap to the EMA weights only during saving. **Saving without an EMA is not allowed** (so that raw weights are not silently saved in place of the EMA)."""
        if self._ema is None:
            raise RuntimeError("no EMA yet: update() has not been called, so there is no EMA weight to save. Save only after the first update.")
        with self._ema.swapped(self.model):
            if not (self.config.future_aux or self.config.human_actions):
                super()._save_pretrained(save_directory)
            else:
                self._save_pretrained_without_head(save_directory)

    def _save_pretrained_without_head(self, save_directory: Path) -> None:
        """Remove the auxiliary layers (the prediction head of the auxiliary loss on human video and the human entry and exit of the human-action loss) from the standard saved artifact: `model.safetensors` with **the same key set** as the standard M1,
        a separate file per layer (`future_head.safetensors`, `human_head.safetensors`; for diagnosis, not used for fine-tuning), and a config with the auxiliary parts disabled.
        It follows the same procedure as lerobot's `_save_pretrained` (collect all keys; only the main process writes), and only separates the keys of those layers. The original config is not changed."""
        state_dict = full_model_state_dict(self)
        if not state_dict or not is_main_process():
            return
        active = {"model.future_head.": ("future_head.safetensors", self.config.future_aux), "model.human_head.": ("human_head.safetensors", self.config.human_actions)}
        body = dict(state_dict)
        written = {}
        for prefix, (filename, enabled) in active.items():
            if not enabled:
                continue
            part = {key: value for key, value in state_dict.items() if key.startswith(prefix)}
            if not part:
                raise RuntimeError(f"{filename} is enabled but the state dict has no {prefix}* keys.")
            written[filename] = part
            body = {key: value for key, value in body.items() if not key.startswith(prefix)}
        dataclasses.replace(self.config, future_aux=False, human_actions=False, human_pairs_dir=None, human_actions_dir=None, human_prompt_style="robot", human_image_shuffle=False)._save_pretrained(save_directory)
        save_torch_state_dict(body, str(save_directory), max_shard_size=_SINGLE_FILE_SHARD_SIZE)
        for filename, part in written.items():
            save_file(part, str(Path(save_directory) / filename))

    # --- translation ------------------------------------------------------------------------------------------
    def _training_generator(self) -> torch.Generator:
        """CPU generator from which the noise, time and shift of training are drawn. One number is drawn from the global RNG and used as the seed (so `--seed` reproduces the run)."""
        return torch.Generator(device="cpu").manual_seed(int(torch.randint(0, 2**31 - 1, (1,)).item()))

    def _image_size(self) -> int:
        """During training, `warmup_image_size` until the number of updates reaches `warmup_steps`. Otherwise (evaluation, inference, after the switch) `image_size`."""
        if self.training and self._updates < self.config.warmup_steps:
            return self.config.warmup_image_size
        return self.config.image_size

    def _state(self, batch: dict[str, Tensor], batch_size: int) -> Tensor | None:
        """Only when not `none`, extract the state (B x state dimension). With `none`, the state in the batch is **not read** (as before). A missing or mis-shaped state fails. `token_zero` returns the state with its values zeroed."""
        if self.config.state_mode == "none":
            return None
        if OBS_STATE not in batch:
            raise ValueError(f"state_mode={self.config.state_mode!r} needs {OBS_STATE} in the batch, but it is missing (keys: {sorted(batch)}).")
        state, expected = batch[OBS_STATE], (batch_size, self.config.robot_state_feature.shape[0])
        if tuple(state.shape) != expected:
            raise ValueError(f"{OBS_STATE} must be of shape {expected}, got {tuple(state.shape)}.")
        if self.config.state_mode == "token_zero":
            return torch.zeros_like(state)               # after the checks (presence, shape) are done, zero only the values just before they are passed to the network
        return state

    def _observation(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        """Stack only the slots that are not declared empty (an empty slot is not built as an image).
        `camera_present` is for the stacked slots (B x number of slots). With `batch`, the data passes the columns of all declared slots (B x number of declared slots), and the columns of the stacked slots are taken out here."""
        slots = check_camera_slots(self.config.camera_slots)
        real = [name for name in slots if name != EMPTY_SLOT]
        wrong = {key: tuple(batch[key].shape) for key in real if batch[key].ndim != 4}
        if wrong:
            raise ValueError(f"expected (batch, 3, height, width) for each camera, got {wrong}.")
        template = batch[real[0]]
        active = [i for i, name in enumerate(slots) if name != EMPTY_SLOT]
        if self.config.camera_presence == "declared":
            present = torch.ones(template.shape[0], len(real), dtype=torch.bool, device=template.device)
        else:
            full = batch[OBS_CAMERA_PRESENT].to(template.device)
            if full.dtype != torch.bool or tuple(full.shape) != (template.shape[0], len(slots)):
                raise ValueError(f"{OBS_CAMERA_PRESENT} must be bool of shape {(template.shape[0], len(slots))}, got {full.dtype} {tuple(full.shape)}.")
            empty = [i for i, name in enumerate(slots) if name == EMPTY_SLOT]
            if empty and bool(full[:, empty].any()):
                raise ValueError(f"{OBS_CAMERA_PRESENT} marks a slot present that camera_slots {slots} declares empty.")
            present = full[:, active]
        return {
            "state": self._state(batch, template.shape[0]),
            "pixel_values": torch.stack([batch[name] for name in real], dim=1),
            "input_ids": batch[OBS_LANGUAGE_TOKENS],
            "attention_mask": batch[OBS_LANGUAGE_ATTENTION_MASK],
            "camera_present": present,
            "image_size": self._image_size(),
        }
