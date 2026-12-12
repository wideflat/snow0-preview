"""LeRobot policy config.

**The file name and the class name cannot be chosen.** `lerobot.policies.factory` **resolves them by naming convention**
(observed with lerobot @ `3f2c29e`).

| What is needed | Convention |
|---|---|
| This file | **`configuration_florence_flow.py`** |
| This class | **`FlorenceFlowConfig`** (must end in `Config`) |
| policy | **`FlorenceFlowPolicy`** in **`modeling_florence_flow.py`** |
| processor | **`make_florence_flow_pre_post_processors`** in **`processor_florence_flow.py`** |

A test that is not part of this release checks this convention statically with `ast`.
lerobot may not be installed locally, so it cannot be verified by import, but **a naming convention can be pinned down statically.**

The ban on default arguments does not apply here.
`PreTrainedConfig` is a draccus dataclass, and **a default value becomes the CLI default as is.**
Instead, **the default of `load_vlm_weights` is `True`** (below).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import FeatureType, NormalizationMode
from lerobot.optim.optimizers import AdamWConfig
from lerobot.optim.schedulers import CosineDecayWithWarmupSchedulerConfig

from snow0.policies.florence_policy import lr_scale_errors

from snow0.policies.florence_backbone import VLM_IDENTIFIER, VLM_REVISION


@PreTrainedConfig.register_subclass("florence_flow")
@dataclass
class FlorenceFlowConfig(PreTrainedConfig):
    """A frozen Florence-2 plus a flow-matching action expert."""

    n_obs_steps: int = 1
    chunk_size: int = 50
    n_action_steps: int = 50

    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            # Images are not normalised here. **The model side aligns them with Florence's mean and
            # standard deviation** (`florence_backbone.normalize_pixels`). Same division of work as SmolVLA.
            "VISUAL": NormalizationMode.IDENTITY,
            "STATE": NormalizationMode.MEAN_STD,
            "ACTION": NormalizationMode.MEAN_STD,
        }
    )

    # --- Where the weights start from -----------------------------------------
    vlm_repo_id: str = VLM_IDENTIFIER
    vlm_revision: str = VLM_REVISION
    load_vlm_weights: bool = True
    """The default is **True**.

    SmolVLA's `configuration_smolvla.py` has `load_vlm_weights: bool = False`, so
    **if it is forgotten, training goes through with a Florence-2-shaped random initialisation** (a known failure mode).
    The earlier gate only read the weights when `--policy.load_vlm_weights=true` was given **explicitly**.

    **This is a new config, so the default can be put on the safe side.**
    A test that is not part of this release checks this default.
    """
    encoder_weights_path: str | None = None
    """The 99 `encoder` tensors (safetensors) trained in an earlier stage. They are swapped in **after** `load_vlm_weights`.

    **Why the default `None` is allowed (an explicit exception to ZERO-FALLBACK):** the `config.json` of an earlier
    checkpoint has no such field, and draccus cannot read a field without a default from an old `config.json`. `None`
    has exactly one meaning, "stay with the pinned Florence-2", and it is kept in `config.json`.
    **It must always be given together with `encoder_weights_sha256`.**
    """
    encoder_weights_sha256: str | None = None
    """sha256 of the file at `encoder_weights_path` (64 lowercase hex digits). It is verified before reading."""

    # --- Extent of freezing ---------------------------------------------------
    unfreeze_language_encoder: bool = False
    """Whether to unfreeze the 99 tensors (43,316,736 parameters) of `language_model.encoder`. The vision encoder, the bridge and the shared embedding stay frozen even when this is True.

    **Why the default False is allowed (an explicit exception to ZERO-FALLBACK):** the `config.json` of earlier checkpoints has no such field,
    and draccus cannot read a field without a default from an old `config.json`. False has exactly one meaning: "everything frozen, as in the earlier runs".
    Because this is a `dataclass` field, it goes into `config.json` and round-trips at evaluation time. Without the round trip, a treatment arm would silently run fully frozen.
    """
    unfreeze_vision_tower: bool = False
    """Whether to also unfreeze `vision_tower` (400 DaViT tensors, 90,368,000 parameters). **It can be True only when `unfreeze_language_encoder=True`**
    (checked when the policy is constructed). The `bridge` and the shared embedding stay frozen even when this is True.

    **Why the default False is allowed (an explicit exception to ZERO-FALLBACK):** the existing `config.json` files have no such field,
    and draccus cannot read a field without a default from an old `config.json`. False has exactly one meaning: "`vision_tower` is frozen".
    """
    vision_tower_lr_scale: float = 1.0
    """Multiplier of `optimizer_lr` applied to the `vision_tower` learning rate. **It can differ from 1.0 only when `unfreeze_vision_tower=True`.**
    1.0 means one learning rate for everything, and the optimizer is the same as before. With 0.1, only `vision_tower` peaks at 1e-5 (the rest at 1e-4).

    **Why the default 1.0 is allowed (an explicit exception to ZERO-FALLBACK):** the existing `config.json` files have no such field,
    and draccus cannot read a field without a default from an old `config.json`. 1.0 has exactly one meaning: "one learning rate for everything".
    """
    compare_dtype: str = "float32"
    """dtype to load as. **F16 -> float32 is lossless.** Uses the same value as `compare_dtype` of the weight-equivalence check."""

    # --- Action expert (these values were not frozen in advance) --------------
    hidden_size: int = 512
    num_layers: int = 4
    num_heads: int = 8
    """If these change, `parameter_reference.trainable` in the Florence-2 manifest changes too."""

    # --- Task sentence --------------------------------------------------------
    tokenizer_max_length: int = 48
    pad_language_to: str = "longest"

    # --- Inference ------------------------------------------------------------
    num_inference_steps: int = 10
    inference_seed: int = 0
    """Seed of the starting point x0. The policy owns its own generator so that it **does not touch the global RNG**.

    Whether a reload in another process gives the same output is decided here.
    """

    # --- Training defaults (step count and batch size are decided elsewhere; this is the learning-rate side) ---
    optimizer_lr: float = 1e-4
    optimizer_betas: tuple[float, float] = (0.9, 0.95)
    optimizer_eps: float = 1e-8
    optimizer_weight_decay: float = 1e-10
    optimizer_grad_clip_norm: float = 10.0

    scheduler_warmup_steps: int = 200
    scheduler_decay_steps: int = 5_000
    scheduler_decay_lr: float = 2.5e-6
    """Matched to 5,000 steps. With SmolVLA's 30,000 left as is,
    the decay would barely take effect within 5,000 steps, and the loss check would effectively see a constant learning rate."""

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.n_action_steps > self.chunk_size:
            raise ValueError(
                f"n_action_steps {self.n_action_steps} exceeds chunk_size {self.chunk_size}."
            )
        errors = lr_scale_errors(self.vision_tower_lr_scale, unfreeze_vision_tower=self.unfreeze_vision_tower)
        if errors:
            raise ValueError(" ".join(errors))
        if self.num_inference_steps <= 0:
            raise ValueError(
                f"num_inference_steps must be positive, got {self.num_inference_steps}."
            )
        if (self.encoder_weights_path is None) != (self.encoder_weights_sha256 is None):
            raise ValueError("encoder_weights_path and encoder_weights_sha256 must be given together.")
        if self.encoder_weights_sha256 is not None:
            if not re.fullmatch(r"[0-9a-f]{64}", self.encoder_weights_sha256):
                raise ValueError(f"encoder_weights_sha256 {self.encoder_weights_sha256!r} is not 64 hex digits.")
            if not self.load_vlm_weights:
                raise ValueError("an encoder override needs load_vlm_weights=true; do not swap in a randomly initialised backbone.")

    def validate_features(self) -> None:
        """Do not let an empty config pass. Require that images, state and action are all present."""
        images = [
            key
            for key, feature in self.input_features.items()
            if feature.type is FeatureType.VISUAL
        ]
        if not images:
            raise ValueError(
                "no visual input feature."
                " Nothing to give to the Florence-2 vision side (lerobot/libero has 2 cameras)."
            )
        if self.robot_state_feature is None:
            raise ValueError("no observation.state feature.")
        if self.action_feature is None:
            raise ValueError("no action feature.")

    def get_optimizer_preset(self) -> AdamWConfig:
        return AdamWConfig(
            lr=self.optimizer_lr,
            betas=self.optimizer_betas,
            eps=self.optimizer_eps,
            weight_decay=self.optimizer_weight_decay,
            grad_clip_norm=self.optimizer_grad_clip_norm,
        )

    def get_scheduler_preset(self) -> CosineDecayWithWarmupSchedulerConfig:
        return CosineDecayWithWarmupSchedulerConfig(
            peak_lr=self.optimizer_lr,
            decay_lr=self.scheduler_decay_lr,
            num_warmup_steps=self.scheduler_warmup_steps,
            num_decay_steps=self.scheduler_decay_steps,
        )

    @property
    def observation_delta_indices(self) -> list:
        return [0]

    @property
    def action_delta_indices(self) -> list:
        return list(range(self.chunk_size))

    @property
    def reward_delta_indices(self) -> None:
        return None
