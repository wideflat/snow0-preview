"""The frozen VLM backbone that carries the Florence-2 weights.

Weight origin: Florence-2-base. The seam is "B": the backbone is rebuilt here
from the checkpoint's tensors, not loaded through remote code.

**Three parts are gathered under one namespace.**

| attribute | contents | count |
|---|---|---|
| `vision_tower` | `timm` `davit_base_fl` (**classification head removed**) | 400 |
| `bridge` | `FlorenceVisionBridge` (DaViT -> feature sequence) | 6 |
| `language_model` | transformers `BartModel` (encoder 6 + decoder 6) | 259 |

**Note: 665 tensors are loaded, not the checkpoint's 666.**
`language_model.final_logits_bias` has no counterpart in `BartModel`.

**Everything is frozen by default.** Only `snow0/policies/flow_expert.py` is trained.
Note: there are exactly two exceptions: `freeze_except_language_encoder` (the 99 tensors of
`encoder`) and `freeze_except_language_encoder_and_vision_tower` (additionally the 400 tensors of
`vision_tower`). The bridge is also pretrained Florence weights, so it is included here.

**The decoder is loaded but is not run by `forward` of this module.**
The language side is frozen as an "encoder-decoder", so it is loaded. The feature sequence that is
used is the **last hidden state of the encoder**. **That weights are loaded but unused is written
down here instead of being dropped silently** (it matters when judging stage 2).

**There is one deliberate difference from Florence itself.**
`_merge_input_ids_with_image_features` rebuilds the text-side attention mask with `ones` and
**throws away the caller's mask.** LIBERO task sentences are padded to a common length, so with
that behaviour attention would go to the padding. **Here the caller's mask is used.**

**Not Base-only.** `FlorenceBackboneFromSpec(spec)` builds Base or Large
(`snow0/policies/florence_spec.py`). The table and numbers above are for **Base**.
`FlorenceBackbone()` (no arguments) is a thin subclass that builds the same module as
`FlorenceBackboneFromSpec(BASE_SPEC)`, and changes no existing call site.
The tensor counts for Large are held by a test that is not part of this release.

Note: the name mapping lives in `snow0/policies/florence_weights.py` and does not need torch.
This module holds "do the targets of that mapping really exist" and "were the values really loaded".
"""

from __future__ import annotations

from typing import Mapping, Sequence

import timm
import torch
from torch import nn
from transformers import BartConfig, BartModel

from snow0.policies.florence_bridge import FlorenceVisionBridge
from snow0.policies.florence_spec import BASE_SPEC, FlorenceSpec
from snow0.policies.florence_weights import (
    BACKBONE_ATTRIBUTES,
    TIMM_MODEL,
    checkpoint_to_backbone_names,
)

FLORENCE2_BASE_LANGUAGE = {
    "vocab_size": 51289,
    "d_model": 768,
    "encoder_layers": 6,
    "decoder_layers": 6,
    "encoder_attention_heads": 12,
    "decoder_attention_heads": 12,
    "encoder_ffn_dim": 3072,
    "decoder_ffn_dim": 3072,
    "max_position_embeddings": 1024,
    "activation_function": "gelu",
    "scale_embedding": False,
    "pad_token_id": 1,
    "bos_token_id": 0,
    "eos_token_id": 2,
}
"""The 14 items copied from `text_config` in `config.json` of Florence-2-base @ `5ca5edf`.

Note: these are the same values as `config_kwargs` in the manifest that produced the reference
values (not part of this release). If the config that produced the reference values and the config
that is actually built disagree, the comparison still passes while a differently shaped BART is
being built. **A test asserts that they match.**

Note: do not turn this into a default argument. A value that belongs in the provenance must not be
buried in an implicit default.
"""


FLORENCE2_IMAGE_MEAN = (0.485, 0.456, 0.406)
FLORENCE2_IMAGE_STD = (0.229, 0.224, 0.225)
"""`preprocessor_config.json` of Florence-2-base @ `5ca5edf` (read on 2026-09-07). ImageNet values.

Note: **the model normalizes.** The LeRobot processor passes `VISUAL` through as `IDENTITY`
(as SmolVLA does), so raw pixels in [0, 1] arrive. **If they are not normalized here, the frozen
DaViT sees a different input distribution from the one it was trained on**: no exception is
raised, only the quality of the features drops.

Note: **do not make them persistent buffers** (`persistent=False`). Putting them in `state_dict`
adds 2 entries and breaks the check's claim that the only leftovers on the target side are the 2
tied-embedding entries.
"""

VLM_IDENTIFIER = "microsoft/Florence-2-base"
"""A "fact on the model side" for check 1a.

Seam B has **no** config field such as `vlm_model_name`. Check 1a is written independently of
config field names, so **the model carries its own identifier** (the attribute that the model
holds itself under seam B).

Note: this is a declaration of "what we intend to load". **It is not evidence that it was loaded.**
Check 1b looks at that by comparing every tensor. Editing this does not fool 1b.
"""

VLM_REVISION = "5ca5edf5bd017b9919c05d08aebef5e4c7ac3bac"
"""Same as above. **The revision is declared too.** The same repo_id at a different revision is a different set of weights."""


class BackboneLoadError(RuntimeError):
    """Construction, loading or an input shape disagrees with the declaration."""


def build_vision_tower_for(timm_model: str) -> nn.Module:
    """Return the `timm` DaViT (`davit_base_fl` / `davit_huge_fl`) with the same number of tensors as Florence.

    Note: the classification head is removed. Even with `num_classes=0` the 2 tensors `head.norm.*`
    remain and throw off the total count of check 1c (they are randomly initialised weights with no
    counterpart on the Florence side: 2,048 elements for Base, 4,096 for Large).
    `forward_features` only runs `stem` -> `stages` -> `norm_pre` (`Identity` in `_fl`), so
    removing the head does not change the path.
    """
    model = timm.create_model(timm_model, pretrained=False, num_classes=0)
    model.head = nn.Identity()
    return model


def build_vision_tower_with_drop_path(timm_model: str, drop_path_rate: float) -> nn.Module:
    """Same structure as `build_vision_tower_for` (same state_dict), with only the training-time stochastic depth set to `drop_path_rate`.

    FLOWER trains the vision tower at 0.1, as in the Florence-2 configuration. Tensor names and shapes do not change.
    """
    model = timm.create_model(timm_model, pretrained=False, num_classes=0, drop_path_rate=drop_path_rate)
    model.head = nn.Identity()
    return model


def build_vision_tower() -> nn.Module:
    """The Base (`davit_base_fl`) vision tower. Note: this is the existing call site. A caller that passes a spec uses `build_vision_tower_for`."""
    return build_vision_tower_for(TIMM_MODEL)


def build_language_model_from(language_kwargs: Mapping[str, object]) -> nn.Module:
    """Build a `BartModel` from the given `text_config` (14 items)."""
    return BartModel(BartConfig(**language_kwargs))


def build_language_model() -> nn.Module:
    """Build a `BartModel` from the `text_config` of Florence-2-base. Note: this is the existing call site."""
    return build_language_model_from(FLORENCE2_BASE_LANGUAGE)


class FlorenceBackboneFromSpec(nn.Module):
    """Images and task sentence -> frozen feature sequence (batch, cameras * (1 + H*W) + L, projection_dim).

    **`FlorenceSpec` decides which Florence-2 this is** (Base or Large, it is built the same way).
    Attribute names are state_dict prefixes, so they are fixed regardless of the spec (`BACKBONE_ATTRIBUTES`).
    """

    def __init__(self, spec: FlorenceSpec) -> None:
        super().__init__()
        # Note: the "fact on the model side" that check 1a reads. It is an nn.Module attribute, so it does not appear in state_dict.
        self.vlm_identifier = spec.repo_id
        self.vlm_revision = spec.revision
        # Note: attribute names become state_dict prefixes. They must match BACKBONE_ATTRIBUTES.
        self.vision_tower = self._build_vision_tower(spec)
        self.bridge = FlorenceVisionBridge(**spec.bridge_kwargs())
        self.language_model = build_language_model_from(spec.language_kwargs())

        # Note: persistent=False keeps them out of state_dict (so the reference values of checks 1b and 1c do not move).
        #   They are buffers so that device / dtype move together with the module.
        self.register_buffer(
            "pixel_mean",
            torch.tensor(spec.image_mean).reshape(3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "pixel_std",
            torch.tensor(spec.image_std).reshape(3, 1, 1),
            persistent=False,
        )

    def _build_vision_tower(self, spec: FlorenceSpec) -> nn.Module:
        """The hook that builds the vision tower. A derived class overrides it to change things such as stochastic depth (Base behaviour is unchanged)."""
        return build_vision_tower_for(spec.timm_model)

    def normalize_pixels(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Bring [0, 1] pixels to the Florence input distribution. **The last 3 axes are (3, H, W).**

        Note: subtract, then divide. Reversing the order still passes the shape check, so a test pins it numerically.
        """
        if pixel_values.shape[-3] != 3:
            raise BackboneLoadError(
                f"expected 3 channels at dim -3, got {tuple(pixel_values.shape)}."
            )
        mean = self.pixel_mean.to(dtype=pixel_values.dtype)
        std = self.pixel_std.to(dtype=pixel_values.dtype)
        return (pixel_values - mean) / std

    def load_checkpoint_tensors(
        self, tensors: Mapping[str, torch.Tensor], declared: Sequence[str]
    ) -> int:
        """Load every declared name, by name. Return the number loaded.

        declared: **the set we intend to load** (the 665 of `florence_weights.loadable_names`).
          Note: this is not the contents of the checkpoint (666).

        Note: dtypes are not converted here. **The caller aligns them.**
        `load_state_dict` converts silently, which would hide which dtype the reference values of
        check 1b were aligned to. A mismatch is an exception here.
        """
        if not declared:
            raise BackboneLoadError(
                "no tensor was declared."
                " An empty declaration lets \"every tensor was loaded\" pass vacuously."
            )

        mapping = checkpoint_to_backbone_names(declared)
        model = self.state_dict()

        missing = [name for name in declared if name not in tensors]
        if missing:
            raise BackboneLoadError(
                f"the checkpoint does not provide {missing}."
                " The declared set is not covered by the tensors that were passed."
            )

        for name in declared:
            target = mapping[name]
            value = tensors[name]
            if value.shape != model[target].shape:
                raise BackboneLoadError(
                    f"shape differs for {name!r} -> {target!r}:"
                    f" checkpoint {tuple(value.shape)}, model {tuple(model[target].shape)}."
                )
            if value.dtype != model[target].dtype:
                raise BackboneLoadError(
                    f"dtype differs for {name!r} -> {target!r}:"
                    f" checkpoint {value.dtype}, model {model[target].dtype}."
                    " Convert to the construction dtype before passing."
                    " Record the dtype that was used in the provenance."
                )

        incoming = {mapping[name]: tensors[name] for name in declared}
        report = self.load_state_dict(incoming, strict=False)

        # Note: do not discard the result of strict=False. If it is discarded, we are back to "silently loading fewer".
        #   The only entries reported as missing are the 2 that share memory with `shared.weight`
        #   (loading it fills all three, so nothing is actually missing).
        expected_missing = {
            f"{BACKBONE_ATTRIBUTES['language']}.encoder.embed_tokens.weight",
            f"{BACKBONE_ATTRIBUTES['language']}.decoder.embed_tokens.weight",
        }
        if set(report.missing_keys) != expected_missing:
            raise BackboneLoadError(
                f"unexpected missing keys: {sorted(set(report.missing_keys) - expected_missing)}."
                " The load target is not what was expected."
            )
        if report.unexpected_keys:
            raise BackboneLoadError(
                f"unexpected keys: {sorted(report.unexpected_keys)}."
                " A target of the mapping does not exist in the model."
            )
        return len(declared)

    def freeze(self) -> int:
        """Freeze every parameter and return the number of frozen elements."""
        frozen = 0
        for parameter in self.parameters():
            parameter.requires_grad_(False)
            frozen += parameter.numel()
        return frozen

    def freeze_except_language_encoder(self) -> int:
        """Unfreeze only `language_model.encoder` and return the number of unfrozen elements.

        Note: **the shared embedding must not be left trainable.** `shared.weight`,
        `encoder.embed_tokens.weight` and `decoder.embed_tokens.weight` are **the same Parameter**
        (the `data_ptr` values were measured to be equal). `requires_grad` is an attribute of the
        Parameter, so unfreezing `encoder` module-wise **turns on all three places and makes
        100,480,775 elements trainable.** **So we turn it on first, then turn the shared embedding
        off again.**

        Note: **the 159 tensors of `decoder` itself are never turned on.** What gets dragged along is
        that "`decoder` reads the same table", not that "the weights of `decoder` become trainable".

        Note: the return value is **the number of unfrozen elements** (the counterpart of `freeze()`
        returning the number it froze). The caller checks it against 43,316,736, a literal that was
        registered in advance.
        """
        self.freeze()
        shared = self.language_model.shared.weight
        for parameter in self.language_model.encoder.parameters():
            parameter.requires_grad_(True)
        # Note: turn on first, then turn off. In the opposite order the encoder loop would turn it back on.
        shared.requires_grad_(False)
        return sum(
            parameter.numel()
            for parameter in self.language_model.encoder.parameters()
            if parameter.requires_grad
        )

    def freeze_except_language_encoder_and_vision_tower(self) -> int:
        """Unfreeze only `language_model.encoder` and `vision_tower` and return the number of unfrozen elements.

        Note: after `freeze_except_language_encoder`, turn on the 400 tensors of `vision_tower`. The
        discipline of turning the shared embedding off again belongs to that function, so it is not
        repeated here. **`bridge`, the shared embedding and `decoder` are not turned on.**
        Note: the return value is the number of unfrozen backbone elements. It is checked against
        43,316,736 + 90,368,000 = 133,684,736, literals that were registered in advance.
        """
        encoder = self.freeze_except_language_encoder()
        for parameter in self.vision_tower.parameters():
            parameter.requires_grad_(True)
        return encoder + sum(parameter.numel() for parameter in self.vision_tower.parameters())

    def encode_images(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """(batch, cameras, 3, H, W) -> (batch, cameras * (1 + H*W), 768).

        Note: the camera axis is not added silently. `lerobot/libero` has 2 cameras, `image` and
        `image2` (`meta/info.json`), so **the caller states the number of cameras.** If
        (batch, 3, H, W) were treated as one camera, forgetting to wire the second camera would pass
        silently.

        Note: here, cameras are **distinguished only by their position in the sequence.** Florence
        has no camera axis, and every camera receives the same position embedding. A per-camera
        (per-slot) embedding is added outside this function (`slot_embed` in `FlowerNetwork.encode`;
        it lies outside the Florence weights, so it is outside the freeze). The number of cameras is
        2 or 3 (`FlowerNetwork` decides it from `slot_ids`, i.e. the slots that are non-empty by
        declaration).
        """
        if pixel_values.dim() != 5:
            raise BackboneLoadError(
                f"expected (batch, cameras, 3, height, width),"
                f" got {tuple(pixel_values.shape)}."
                " Do not omit the camera axis (lerobot/libero has 2 cameras)."
            )
        batch, cameras = pixel_values.shape[0], pixel_values.shape[1]
        # Note: flatten(0, 1) lays the cameras out inside the batch. It pairs with the reshape that restores them.
        per_camera = self.bridge(
            self.vision_tower.forward_features(
                self.normalize_pixels(pixel_values).flatten(0, 1)
            )
        )
        return per_camera.reshape(batch, cameras * per_camera.shape[1], -1)

    def forward(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Return (batch, cameras * (1 + H*W) + L, 768). **Images come first, the task sentence after.**"""
        if input_ids.shape != attention_mask.shape:
            raise BackboneLoadError(
                f"input_ids {tuple(input_ids.shape)} and attention_mask"
                f" {tuple(attention_mask.shape)} must have the same shape."
            )

        image_features = self.encode_images(pixel_values)

        # Note: scale_embedding is False, so the embeddings are not rescaled (confirmed in the config).
        text_embeds = self.language_model.get_input_embeddings()(input_ids)

        merged = torch.cat([image_features, text_embeds], dim=1)
        image_mask = torch.ones(
            image_features.shape[:2], device=merged.device, dtype=merged.dtype
        )
        merged_mask = torch.cat([image_mask, attention_mask.to(merged.dtype)], dim=1)

        encoded = self.language_model.encoder(
            inputs_embeds=merged, attention_mask=merged_mask
        )
        return encoded.last_hidden_state


class FlorenceBackbone(FlorenceBackboneFromSpec):
    """The Florence-2-**base** backbone. Note: this is the existing call site (no arguments).

    It builds the same module as `FlorenceBackboneFromSpec(BASE_SPEC)` (a test that is not part of
    this release asserts that the state_dict names and shapes, the buffers, and
    `vlm_identifier` / `vlm_revision` match).
    """

    def __init__(self) -> None:
        super().__init__(BASE_SPEC)
