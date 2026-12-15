"""LeRobot policy config (FLOWER style).

NOTE: The file name and the class name cannot be chosen (`lerobot.policies.factory` resolves them by naming convention, the same as `configuration_florence_flow.py`):
`configuration_flower_flow.py` / `FlowerFlowConfig` (ends in `Config`) / `FlowerFlowPolicy` in `modeling_flower_flow.py` /
`make_flower_flow_pre_post_processors` in `processor_flower_flow.py`. These names are checked with ast by a test that is not part of this release.

**Defaults are the FLOWER LIBERO configuration** (public code `intuitive-robots/flower_vla_calvin` @ `acb32ee8`, MIT). The intentional differences D1 to D10 are described in the original design notes (not included in this release).
NOTE: **The ban on default arguments does not apply here.** `PreTrainedConfig` is a draccus dataclass, and a default value becomes the CLI default as it is.
  The origin of each value is written in the note on its field. The default of `load_vlm_weights` is **True** (so that, by default, we avoid the failure where training runs on randomly initialised weights).

**Learning-rate curve:** FLOWER's TriStage (warmup 5% -> constant 10% -> cosine down to 0.5x for 85%). **FLOWER stops a schedule of 50,000 total steps at 40,000 steps**
(`limit_train_batches: 1000 x 40 epochs`), so here the curve is drawn with `num_training_steps x 1.25` as the total steps (this copies the shape of ending partway through the decay).
The same factor is applied to the per-group peaks (VLM 2e-5, action side 1e-4).

**Inference speed:** `compile_model` compiles the three costly parts for inference and `inference_dtype` chooses its precision. Both are off / float32 by default, and neither changes training.
LeRobot's own `dtype` field (present at only one of the two pinned commits) is not used and is refused when set.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields

from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import FeatureType, NormalizationMode
from lerobot.optim.optimizers import AdamWConfig, OptimizerConfig
from lerobot.optim.schedulers import LRSchedulerConfig
import torch
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR

from snow0.policies.flower_network import EMPTY_SLOT, STATE_MODES, check_camera_slots
from snow0.policies.flower_schedule import factor_for_update


@LRSchedulerConfig.register_subclass("flower_tristage")
@dataclass
class FlowerTriStageSchedulerConfig(LRSchedulerConfig):
    """FLOWER's TriStage. `build` returns a `LambdaLR` whose factor multiplies the per-group peaks (`flower_schedule.factor_for_update`)."""

    num_warmup_steps: int | None = None
    grad_accumulation_steps: int = 1
    """NOTE: LeRobot's `cfg.steps` is the number of micro-batches, and the scheduler advances once per update (optimizer step). With accumulation A there are `steps / A` updates."""
    total_steps_ratio: float = 1.25
    schedule_steps: int | None = None
    """Length of the run for which the curve is drawn (same unit as `cfg.steps` = number of micro-batches). If None, the `--steps` run. If `--steps` is shorter than this the run stops partway along the curve (it can be continued later with `--resume`)."""
    phase_ratio: tuple[float, float, float] = (0.05, 0.1, 0.85)
    init_scale: float = 0.1
    final_scale: float = 0.5

    def build(self, optimizer: Optimizer, num_training_steps: int) -> LambdaLR:
        if self.schedule_steps is not None and num_training_steps > self.schedule_steps:
            raise ValueError(f"steps {num_training_steps} exceeds schedule_steps {self.schedule_steps}.")
        scheduled = num_training_steps if self.schedule_steps is None else self.schedule_steps
        total = int(scheduled / self.grad_accumulation_steps * self.total_steps_ratio)
        phase_ratio, init_scale, final_scale = tuple(self.phase_ratio), self.init_scale, self.final_scale

        def lr_lambda(update_index: int) -> float:
            return factor_for_update(update_index, total, phase_ratio, init_scale, final_scale)

        return LambdaLR(optimizer, lr_lambda, -1)


@OptimizerConfig.register_subclass("flower_adamw_fused")
@dataclass
class FusedAdamWConfig(AdamWConfig):
    """Same formula and arguments as `AdamWConfig`, but uses the CUDA fused kernel (`fused=True`). The difference exists because LeRobot's `AdamWConfig` cannot pass `fused`."""

    def build(self, params):
        kwargs = asdict(self)
        kwargs.pop("grad_clip_norm")
        return torch.optim.AdamW(params, fused=True, **kwargs)


@PreTrainedConfig.register_subclass("flower_flow")
@dataclass
class FlowerFlowConfig(PreTrainedConfig):
    """Florence-2 encoder + FLOWER-style flow transformer (the whole VLM is trained)."""

    n_obs_steps: int = 1
    chunk_size: int = 10
    n_action_steps: int = 10

    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            # Images are downscaled and normalised on the model side. Actions are already in [-1, 1], so they are not normalised (same as FLOWER). The state is not used by default (MEAN_STD only when `state_mode` is not 'none'; see `__post_init__`).
            "VISUAL": NormalizationMode.IDENTITY,
            "STATE": NormalizationMode.IDENTITY,
            "ACTION": NormalizationMode.IDENTITY,
        }
    )

    # --- VLM ----------------------------------------------------------------------------------------------
    florence_variant: str = "large"
    """A name for `florence_spec.spec_by_name`. `large` = `microsoft/Florence-2-large` @ `21a599d4...`."""
    load_vlm_weights: bool = True
    compare_dtype: str = "float32"

    # --- action side (FLOWER's `conf/model/flower.yaml`) -------------------------------------------------------
    dit_dim: int = 1024
    n_heads: int = 16
    n_layers: int = 18
    attn_pdrop: float = 0.1
    resid_pdrop: float = 0.1
    mlp_pdrop: float = 0.1
    query_seq_len: int = 100
    rope_theta: float = 32.0
    num_inference_steps: int = 4
    inference_seed: int = 0

    # --- state ---------------------------------------------------------------------------------------------
    state_mode: str = "none"
    """`none` = the state is not used (the conventional setting; FLOWER's LIBERO setting). `token` = turn the normalised state into one token and append it to the end of the action head's context (the VLM feature sequence) (S-A; close to the dedicated state token of pi0).
    `token_zero` = same structure, normalisation and parameter count as `token`, but only the state value passed to the network is zeroed (a control; a constant token goes in).
    `adaln` = embed the state to `dit_dim` with an MLP and add it to the global condition (adaLN) together with time and control frequency (S-B; the number of context tokens does not grow).
    When not `none`, the state normalisation becomes MEAN_STD (decided by `__post_init__`; images and actions stay IDENTITY). The config of an old checkpoint without this key is read as `none`."""

    # --- inputs and regularisation ---------------------------------------------------------------------------
    image_size: int = 224
    """Final (evaluation and fine-tuning) image size: 224. The old layout used 112."""
    warmup_image_size: int = 112
    warmup_steps: int = 0
    """The first `warmup_steps` updates of training run at `warmup_image_size`, then at `image_size` (pretraining switches from 112 to 224 at 15,000). 0 = `image_size` from the start.
    NOTE: Fine-tuning inherits the pretraining config through `--policy.path`, so always pass `--policy.warmup_steps=0`. Evaluation and inference always use `image_size`."""
    camera_slots: tuple[str, ...] = ("observation.images.image", "observation.images.image2", "-")
    """Declaration of the camera slots (the order is slots 1, 2, 3 = external, wrist of the main arm, wrist of the other arm). `-` = a slot declared to be always empty. Length 2 reproduces the old layout."""
    camera_presence: str = "declared"
    """`declared` = the presence of a slot is decided by `-` in `camera_slots` (LIBERO-X). `batch` = require `observation.camera_present` (B x number of slots, bool) in the batch (the mixed data of pretraining).
    NOTE: Always pass `--policy.camera_presence=declared` for fine-tuning and evaluation."""
    shift_pads: tuple[int, ...] = (20, 8, 8)
    """Random-shift margin per slot (a value for an image of `image_size`). It is shrunk proportionally at the 112 stage. The old layout was (10, 4) at 112."""
    token_dropout: float = 0.1
    encoder_attention_dropout: float = 0.1
    encoder_activation_dropout: float = 0.1
    vision_drop_path: float = 0.1
    tokenizer_max_length: int = 77
    pad_language_to: str = "longest"

    # --- optimisation (D4, D8, D9) ------------------------------------------------------------------------
    vlm_lr: float = 2e-5
    dit_lr: float = 1e-4
    optimizer_betas: tuple[float, float] = (0.9, 0.95)
    optimizer_eps: float = 1e-8
    optimizer_weight_decay: float = 0.05
    optimizer_grad_clip_norm: float = 10.0
    compile_mode: str = "none"
    """With `reduce-overhead`, compile the DiT, the language encoder and the vision tower with guards (CUDA graphs). Needs `pad_language_to="max_length"` (a changing instruction length would recompile). This setting alone affects training only; see `compile_model`."""
    compile_model: bool = False
    """If True, `predict_action_chunk` / `select_action` also use the compiled DiT, language encoder and vision tower (CUDA graphs), copying each output. Needs `compile_mode='reduce-overhead'` (the value saved with the released weights).
    Training is not affected: it is compiled by `compile_mode` alone. The first inference compiles and takes tens of seconds; a new input shape (e.g. another batch size) compiles again."""
    inference_dtype: str = "float32"
    """`float32` or `bfloat16`. With `bfloat16` the weights are converted to bf16, inference runs under bf16 autocast and the actions are returned as float32. **Inference only** (`forward` refuses it); for training use `--accelerator.mixed_precision`.
    Not named `dtype`: LeRobot's base config has a `dtype` field (a `torch.dtype`) at one of the two pinned commits and not at the other."""
    freeze_vision_tower: bool = False
    """If True, the vision tower (`model.backbone.vision_tower`) and the bridge (`model.backbone.bridge`) are not trained (`requires_grad=False`). The same range that the X_vis diagnostic restored to the original.
    NOTE: This setting goes into the checkpoint's `config.json`. **If it was True in pretraining, always pass `--policy.freeze_vision_tower=true/false` explicitly when fine-tuning** (because `--policy.path` inherits the saved config. false to train the vision tower too, true to fine-tune with it frozen. This was revised from 'always false')."""
    optimizer_fused: bool = False
    """If True, use the fused-kernel AdamW (same formula; reduces the time of the update of 925M parameters)."""
    scheduler_total_steps_ratio: float = 1.25
    schedule_steps: int | None = None
    """Length of the run for which the learning-rate curve is drawn (same unit as `--steps`). With `--steps=80000 --policy.schedule_steps=160000` the run stops partway along the 160k curve. If None, `--steps`."""
    ema_max_decay: float = 0.999
    grad_accumulation_steps: int = 1
    """NOTE: Pass the **same value** as `--accelerator.gradient_accumulation.steps`. If they differ, the per-update check (`FlowerFlowPolicy.update`) fails."""

    # --- auxiliary task on human video -------------------------------------------------------------------------
    future_aux: bool = False
    """If True, draw one human-video batch per forward and return `loss = action loss + future_lambda * auxiliary loss` (auxiliary loss = mean L1 predicting the visual features of the frame about 1 second later).
    The prediction head is discarded after pretraining: **the saved artifact has the same key set as the standard M1**, the head goes to a separate file `future_head.safetensors`, and the saved config has `future_aux=False`.
    Needs `compile_mode='none'` and `state_mode='none'`. The config of an old checkpoint without this key is read as False."""
    future_lambda: float = 0.1
    """Coefficient of the auxiliary loss (borrowed from the value in the public VLA-JEPA code; not tuned)."""
    human_pairs_dir: str | None = None
    """Location of the human pairs (output of the human-video export tool, which is not part of this release: manifest, pairs.jsonl, tar shards). Required when `future_aux` is set."""
    human_pairs_tag: str = "p1c-train"
    human_batch_size: int = 32
    human_num_workers: int = 2
    human_verify_sha256: bool = True
    """If True, at start-up check the sha256 of all shards against the manifest and fail on a mismatch."""
    human_seed: int = 1
    """Seed for the order of the human pairs (training seed + 1)."""
    future_head_layers: int = 2
    future_head_heads: int = 16
    future_grad_log_every: int = 500
    """When `future_aux` is set, every this-many updates add to the dict returned by `forward` the **gradient norms that the auxiliary loss and the action loss give the language encoder** (and their ratio) (separate `autograd.grad` calls; the training gradient is not changed).
    A diagnostic for whether the auxiliary loss moves the encoder (the concern about the prediction head). 0 = do not output."""

    # --- loss from human wrist motion -> actions ----------------------------------------------------------------
    human_actions: bool = False
    """If True, draw one human-video batch per forward and return `loss = action loss + human_loss_weight * human action loss` (the human action y = the motion of both wrists over 1 second / 10 steps. It uses the human entry and exit; the body of the DiT is shared).
    The human layers are discarded after pretraining: **the saved artifact has the same key set as the standard M1**, the layers go to a separate file `human_head.safetensors`, and the saved config has `human_actions=False`.
    Needs `human_pairs_dir` (images and instruction text) and `human_actions_dir` (the table of y). Needs `compile_mode='none'`, `state_mode='none'` and `pad_language_to='max_length'`. It cannot be used together with `future_aux`."""
    human_actions_dir: str | None = None
    """Location of the output of the human-action build tool, which is not part of this release (`actions-train.npy`, `actions-meta.json`). Required when `human_actions` is set."""
    human_loss_weight: float = 1.0
    """Coefficient `w_h` of the human action loss (decided by a rule from the ratio of gradient norms)."""
    human_action_dim: int = 18
    """Dimension of the human action (18 with rotation, 6 for position only). If it differs from the dimension in the table's `actions-meta.json`, start-up fails."""
    human_prompt_style: str = "robot"
    """Prefix of the instruction text of the human batch. `robot` = the fixed Franka sentence (the auxiliary loss of `future_aux`) / `human` = a fixed string for humans (used by `human_actions`)."""
    human_grad_log_every: int = 100
    """When `human_actions` is set, every this-many updates add to the dict returned by `forward` the **gradient norms that the robot action loss and the human action loss give the DiT body** (and their ratio) (the training gradient is not changed). 0 = do not output."""
    human_image_shuffle: bool = False
    """Control S. If True, shift only the images of the human batch by one with `torch.roll(first, 1, dims=0)` (the image of a pair and its y then belong to different pairs; instruction text, y and mask are not moved). Needs `human_actions`.
    Not used in evaluation or in the held-out loss. The saved config is reset to False (the saved artifact is the same as the standard M1). The config of an old checkpoint without this key is read as False."""

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.n_action_steps > self.chunk_size:
            raise ValueError(f"n_action_steps {self.n_action_steps} exceeds chunk_size {self.chunk_size}.")
        if self.num_inference_steps <= 0:
            raise ValueError(f"num_inference_steps must be positive, got {self.num_inference_steps}.")
        if type(self.grad_accumulation_steps) is not int or self.grad_accumulation_steps < 1:
            raise ValueError(f"grad_accumulation_steps must be a positive int, got {self.grad_accumulation_steps!r}.")
        if self.state_mode not in STATE_MODES:
            raise ValueError(f"state_mode must be one of {STATE_MODES}, got {self.state_mode!r}.")
        if self.state_mode != "none":
            self.normalization_mapping = {**self.normalization_mapping, "STATE": NormalizationMode.MEAN_STD}       # a value determined by state_mode (it also goes into the saved config)
        if self.n_obs_steps != 1:
            raise ValueError(f"n_obs_steps must be 1, got {self.n_obs_steps}.")
        if self.compile_mode not in ("none", "reduce-overhead"):
            raise ValueError(f"compile_mode must be 'none' or 'reduce-overhead', got {self.compile_mode!r}.")
        if self.compile_mode != "none" and self.pad_language_to != "max_length":
            raise ValueError("compile_mode needs pad_language_to='max_length' (a changing prompt length recompiles at every new length).")
        if self.compile_model and self.compile_mode == "none":
            raise ValueError("compile_model needs compile_mode='reduce-overhead'.")
        if self.inference_dtype not in ("float32", "bfloat16"):
            raise ValueError(f"inference_dtype must be 'float32' or 'bfloat16', got {self.inference_dtype!r}.")
        if any(item.name == "dtype" for item in fields(self)) and self.dtype is not None:
            raise ValueError(f"flower_flow does not use `dtype` (got {self.dtype}); use `inference_dtype` for inference, or `--accelerator.mixed_precision` for training.")
        if self.schedule_steps is not None and (type(self.schedule_steps) is not int or self.schedule_steps < 1):
            raise ValueError(f"schedule_steps must be a positive int or None, got {self.schedule_steps!r}.")
        if not 0.0 < self.ema_max_decay < 1.0:
            raise ValueError(f"ema_max_decay must be in (0, 1), got {self.ema_max_decay}.")
        slots = check_camera_slots(self.camera_slots)
        if self.camera_presence not in ("declared", "batch"):
            raise ValueError(f"camera_presence must be 'declared' or 'batch', got {self.camera_presence!r}.")
        if len(self.shift_pads) != len(slots):
            raise ValueError(f"shift_pads {self.shift_pads} must have one entry per camera slot ({len(slots)}).")
        if type(self.warmup_steps) is not int or self.warmup_steps < 0:
            raise ValueError(f"warmup_steps must be a non-negative int, got {self.warmup_steps!r}.")
        if self.warmup_steps > 0:
            if not 0 < self.warmup_image_size < self.image_size:
                raise ValueError(f"warmup_image_size {self.warmup_image_size} must be smaller than image_size {self.image_size}.")
            if any((pad * self.warmup_image_size) % self.image_size for pad in self.shift_pads):
                raise ValueError(f"shift_pads {self.shift_pads} do not scale to integers at warmup_image_size {self.warmup_image_size}.")
        if self.future_aux:
            if self.human_pairs_dir is None:
                raise ValueError("future_aux needs human_pairs_dir (where the human pair shards are).")
            if not self.future_lambda > 0.0:
                raise ValueError(f"future_lambda must be positive, got {self.future_lambda}.")
            if self.human_batch_size < 1 or self.human_num_workers < 0:
                raise ValueError(f"human_batch_size must be at least 1 and human_num_workers non-negative, got {self.human_batch_size} and {self.human_num_workers}.")
            if self.future_head_layers < 1 or self.future_head_heads < 1:
                raise ValueError(f"future_head_layers and future_head_heads must be positive, got {self.future_head_layers} and {self.future_head_heads}.")
            if self.future_grad_log_every < 0:
                raise ValueError(f"future_grad_log_every must be non-negative, got {self.future_grad_log_every}.")
            if not self.freeze_vision_tower:
                raise ValueError("future_aux needs freeze_vision_tower=True (otherwise the auxiliary gradient reaches the tower and the target moves with it: the collapse setup of JEPA without an EMA).")
            if self.compile_mode != "none":
                raise ValueError("future_aux needs compile_mode='none' (the vision tower and the encoder are called twice in one step; a CUDA graph would overwrite the first output).")
            if self.state_mode != "none":
                raise ValueError("future_aux needs state_mode='none' (human video has no robot state).")
            if self.pad_language_to != "max_length":
                raise ValueError("future_aux needs pad_language_to='max_length' (the human-pair batches have a fixed token length, like the robot batches of the pretraining).")
        self._check_human_actions()

    def _check_human_actions(self) -> None:
        if self.human_prompt_style not in ("robot", "human"):
            raise ValueError(f"human_prompt_style must be 'robot' or 'human', got {self.human_prompt_style!r}.")
        if self.human_actions and self.future_aux:
            raise ValueError("human_actions cannot be combined with future_aux (the attribution of the effect would be lost).")
        if self.future_aux and self.human_prompt_style != "robot":
            raise ValueError("future_aux (the auxiliary loss on human video) uses human_prompt_style='robot'.")
        if type(self.human_image_shuffle) is not bool:
            raise ValueError(f"human_image_shuffle must be a bool, got {self.human_image_shuffle!r}.")
        if self.human_image_shuffle and not self.human_actions:
            raise ValueError("human_image_shuffle needs human_actions (it rolls the images of the human-action batch).")
        if not self.human_actions:
            return
        if self.human_pairs_dir is None:
            raise ValueError("human_actions needs human_pairs_dir (where the human pair shards are).")
        if self.human_actions_dir is None:
            raise ValueError("human_actions needs human_actions_dir (where actions-train.npy is).")
        if not self.human_loss_weight > 0.0:
            raise ValueError(f"human_loss_weight must be positive, got {self.human_loss_weight}.")
        if type(self.human_action_dim) is not int or self.human_action_dim < 1:
            raise ValueError(f"human_action_dim must be a positive int, got {self.human_action_dim!r}.")
        if self.human_prompt_style != "human":
            raise ValueError("human_actions needs human_prompt_style='human' (the Franka prompt must not describe a human action).")
        if self.human_batch_size < 1 or self.human_num_workers < 0:
            raise ValueError(f"human_batch_size must be at least 1 and human_num_workers non-negative, got {self.human_batch_size} and {self.human_num_workers}.")
        if self.human_grad_log_every < 0:
            raise ValueError(f"human_grad_log_every must be non-negative, got {self.human_grad_log_every}.")
        if self.compile_mode != "none":
            raise ValueError("human_actions needs compile_mode='none' (the vision tower and the encoder are called twice in one step; a CUDA graph would overwrite the first output).")
        if self.state_mode != "none":
            raise ValueError("human_actions needs state_mode='none' (human video has no robot state).")
        if self.pad_language_to != "max_length":
            raise ValueError("human_actions needs pad_language_to='max_length' (the human-pair batches have a fixed token length, like the robot batches of the pretraining).")

    def validate_features(self) -> None:
        """Require that the declared slots (`camera_slots`) match the visual input features and that the action is present. If `state_mode='none'` a declared state is allowed but not used. Otherwise (`token`, `token_zero`, `adaln`) the declaration is required."""
        images = sorted(key for key, feature in self.input_features.items() if feature.type is FeatureType.VISUAL)
        slots = check_camera_slots(self.camera_slots)
        if images != sorted(name for name in slots if name != EMPTY_SLOT):
            raise ValueError(f"visual input features {images} do not match the declared camera_slots {slots}.")
        if self.action_feature is None:
            raise ValueError("no action feature.")
        if self.state_mode != "none" and self.robot_state_feature is None:
            raise ValueError(f"state_mode={self.state_mode!r} needs an observation.state feature in input_features, but none is declared.")

    def get_optimizer_preset(self) -> AdamWConfig:
        # The per-group lr and weight_decay are decided by the policy's `get_optim_params`. The lr and weight_decay here are values for when a group has none (not used).
        config_class = FusedAdamWConfig if self.optimizer_fused else AdamWConfig
        return config_class(
            lr=self.dit_lr, betas=self.optimizer_betas, eps=self.optimizer_eps,
            weight_decay=self.optimizer_weight_decay, grad_clip_norm=self.optimizer_grad_clip_norm,
        )

    def get_scheduler_preset(self) -> FlowerTriStageSchedulerConfig:
        return FlowerTriStageSchedulerConfig(
            grad_accumulation_steps=self.grad_accumulation_steps, total_steps_ratio=self.scheduler_total_steps_ratio,
            schedule_steps=self.schedule_steps
        )

    @property
    def observation_delta_indices(self) -> None:
        """Use only the current observation = no time window. NOTE: With `[0]`, a dataset of images (PNG) returns `(1, 3, H, W)` and `_observation` fails
        (a video dataset drops a window of length 1, so `[0]` and `None` give the same `(3, H, W)`. Found on 2026-10-17 in a dry run with synthetic LIBERO-X data)."""
        return None

    @property
    def action_delta_indices(self) -> list:
        return list(range(self.chunk_size))

    @property
    def reward_delta_indices(self) -> None:
        return None
