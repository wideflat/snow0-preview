"""Bundles "which Florence-2 variant to load" in one place.

**Why it is needed.** The values that were specific to Base (the timm model name, `text_config`, the bridge
dimensions, the manifest paths, the preprocessing values, repo_id and revision) were scattered across
`florence_backbone.py`, `florence_bridge.py`, `florence_weights.py` and `florence_load.py`. To load Large, they
have to be made **one bundle of values** so that the caller can state explicitly which variant to build.

**What this module guarantees.**
- `FlorenceSpec` is a frozen dataclass and **has no field with a default value**.
  Values that must stay in the provenance are not buried in implicit defaults (project coding rule).
- It holds no dict. `language_config` and `bridge_config` are tuples of `(key, value)` tuples that cannot be
  modified after creation (a `dict` inside a frozen dataclass can still be modified).
  When used, `language_kwargs()` and `bridge_kwargs()` return **a new dict every time**.
- `BASE_SPEC` **matches exactly** the existing constants (`FLORENCE2_BASE_LANGUAGE`, `FLORENCE2_BASE_BRIDGE`,
  `FLORENCE2_IMAGE_MEAN/STD`, `VLM_IDENTIFIER/REVISION`, `TIMM_MODEL`, `MANIFEST_PATH`).
  The values are held twice, so a test asserts the match.
  This is a deliberate choice so that Base behaviour does not change by a single byte (if the existing constants
  were rebuilt from the spec, the match test would compare the spec with itself).
- `weights_sha256` is the fingerprint of the contents of `model.safetensors` (not the file name: inputs are identified by hash, not by file name).
  For Base it is from the local HF cache (`snapshots/5ca5edf...`); for Large it is the `shasum -a 256` of the file
  fetched from the revision pinned on 2026-10-15. A load that is given a spec verifies this before reading.
- The values of `LARGE_SPEC` were copied from `florence2_large_config.json` and
  `florence2_large_preprocessor_config.json` (fetched from sha-pinned URLs).
  The same test compares them against the saved JSON.

**The image normalisation values are part of the spec, but they are not fixed.** The FLOWER policy uses the CLIP
mean and standard deviation. In that case, pass **a new spec** made with
`dataclasses.replace(LARGE_SPEC, image_mean=..., image_std=...)` (the original spec is not modified).

This module imports none of torch, timm or transformers (same contract as `florence_weights.py`; every field can be checked on a development machine).
"""

from __future__ import annotations

import pathlib
from dataclasses import dataclass
from typing import Mapping

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
"""Resolved from `__file__`. It must not depend on the CWD (same reason as `florence_load.MANIFEST_PATH`)."""

ARTIFACTS = REPO_ROOT / "artifacts"


class FlorenceSpecError(RuntimeError):
    """A spec value is not in a form that can be used for assembly."""


@dataclass(frozen=True)
class FlorenceSpec:
    """A bundle of values that decides which Florence-2 variant to load. No field has a default value."""

    name: str
    repo_id: str
    revision: str
    weights_sha256: str
    timm_model: str
    language_config: tuple[tuple[str, object], ...]
    bridge_config: tuple[tuple[str, int], ...]
    image_mean: tuple[float, float, float]
    image_std: tuple[float, float, float]
    manifest_path: pathlib.Path
    timm_manifest_path: pathlib.Path
    language_manifest_path: pathlib.Path

    def __post_init__(self) -> None:
        for field_name in ("name", "repo_id", "revision", "timm_model"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value:
                raise FlorenceSpecError(f"{field_name} must be a non-empty string, got {value!r}.")
        digest = self.weights_sha256
        if not isinstance(digest, str) or len(digest) != 64 or any(
            character not in "0123456789abcdef" for character in digest
        ):
            raise FlorenceSpecError(
                f"weights_sha256 must be 64 lowercase hex digits, got {digest!r}."
            )
        for field_name in ("language_config", "bridge_config"):
            _require_items(field_name, getattr(self, field_name))
        for field_name in ("image_mean", "image_std"):
            value = getattr(self, field_name)
            if not isinstance(value, tuple) or len(value) != 3:
                raise FlorenceSpecError(
                    f"{field_name} must be a tuple of 3 floats (RGB), got {value!r}."
                )
        for field_name in ("manifest_path", "timm_manifest_path", "language_manifest_path"):
            value = getattr(self, field_name)
            if not isinstance(value, pathlib.Path) or not value.is_absolute():
                raise FlorenceSpecError(
                    f"{field_name} must be an absolute pathlib.Path, got {value!r}."
                    " A relative path depends on the CWD."
                )

    def language_kwargs(self) -> dict[str, object]:
        """The 14 items to pass to `BartConfig(**...)`. Returns a new dict every time."""
        return dict(self.language_config)

    def bridge_kwargs(self) -> dict[str, int]:
        """The 4 items to pass to `FlorenceVisionBridge(**...)`. Returns a new dict every time."""
        return dict(self.bridge_config)


def _require_items(field_name: str, items: object) -> None:
    if not isinstance(items, tuple) or not items:
        raise FlorenceSpecError(
            f"{field_name} must be a non-empty tuple of (key, value) pairs, got {items!r}."
            " Do not pass a dict (it can still be modified inside a frozen dataclass)."
        )
    keys = []
    for item in items:
        if not isinstance(item, tuple) or len(item) != 2 or not isinstance(item[0], str):
            raise FlorenceSpecError(f"{field_name}: {item!r} is not a (str, value) pair.")
        keys.append(item[0])
    if len(keys) != len(set(keys)):
        raise FlorenceSpecError(f"{field_name} has duplicate keys: {sorted(keys)}.")


def items_of(mapping: Mapping[str, object]) -> tuple[tuple[str, object], ...]:
    """Convert a `dict` into a tuple of `(key, value)` tuples that can go into a spec (keeping the declared order)."""
    return tuple(mapping.items())


# ImageNet values. `preprocessor_config.json` of Base @ 5ca5edf and Large @ 21a599d has the same values.
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)

BASE_SPEC = FlorenceSpec(
    name="base",
    repo_id="microsoft/Florence-2-base",
    revision="5ca5edf5bd017b9919c05d08aebef5e4c7ac3bac",
    weights_sha256="03075d2d2d2bbd3e180b9ba0afae4aa8563226e2d32911656966e05b2f2ee060",
    timm_model="davit_base_fl",
    language_config=(
        ("vocab_size", 51289),
        ("d_model", 768),
        ("encoder_layers", 6),
        ("decoder_layers", 6),
        ("encoder_attention_heads", 12),
        ("decoder_attention_heads", 12),
        ("encoder_ffn_dim", 3072),
        ("decoder_ffn_dim", 3072),
        ("max_position_embeddings", 1024),
        ("activation_function", "gelu"),
        ("scale_embedding", False),
        ("pad_token_id", 1),
        ("bos_token_id", 0),
        ("eos_token_id", 2),
    ),
    bridge_config=(
        ("embed_dim", 1024),
        ("projection_dim", 768),
        ("num_pos", 50),
        ("max_temporal", 100),
    ),
    image_mean=_IMAGENET_MEAN,
    image_std=_IMAGENET_STD,
    manifest_path=ARTIFACTS / "florence2_manifest.json",
    timm_manifest_path=ARTIFACTS / "davit_base_fl_manifest.json",
    language_manifest_path=ARTIFACTS / "bart_florence2_language_manifest.json",
)

LARGE_SPEC = FlorenceSpec(
    name="large",
    repo_id="microsoft/Florence-2-large",
    revision="21a599d414c4d928c9032694c424fb94458e3594",
    weights_sha256="4f38ce741c6b71188fe2b3419a55e11917a8a7b321ae2e63c61da0191b0ebad7",
    timm_model="davit_huge_fl",
    language_config=(
        ("vocab_size", 51289),
        ("d_model", 1024),
        ("encoder_layers", 12),
        ("decoder_layers", 12),
        ("encoder_attention_heads", 16),
        ("decoder_attention_heads", 16),
        ("encoder_ffn_dim", 4096),
        ("decoder_ffn_dim", 4096),
        ("max_position_embeddings", 4096),
        ("activation_function", "gelu"),
        ("scale_embedding", False),
        ("pad_token_id", 1),
        ("bos_token_id", 0),
        ("eos_token_id", 2),
    ),
    bridge_config=(
        ("embed_dim", 2048),
        ("projection_dim", 1024),
        ("num_pos", 50),
        ("max_temporal", 100),
    ),
    image_mean=_IMAGENET_MEAN,
    image_std=_IMAGENET_STD,
    manifest_path=ARTIFACTS / "florence2_large_manifest.json",
    timm_manifest_path=ARTIFACTS / "davit_huge_fl_manifest.json",
    language_manifest_path=ARTIFACTS / "bart_florence2_large_language_manifest.json",
)

SPECS = {BASE_SPEC.name: BASE_SPEC, LARGE_SPEC.name: LARGE_SPEC}


def spec_by_name(name: str) -> FlorenceSpec:
    """Look up a spec by name. An unknown name raises an exception (it does not fall back to Base)."""
    if name not in SPECS:
        raise FlorenceSpecError(f"unknown Florence spec {name!r}; known: {sorted(SPECS)}.")
    return SPECS[name]
