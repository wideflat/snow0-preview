"""Load the 665 declared tensors of the pinned Florence-2 into `FlorenceBackbone`.
In the arm-B experiment, only the 99 `encoder` tensors are then replaced with weights from an earlier stage.

Warning: **the policy (`modeling_florence_flow.FlorenceFlowPolicy.load_vlm_weights`) and the earlier training stage call the same function.**
With two separate implementations, a mismatch between the stage's `encoder` starting point and the policy's would go unnoticed.
It reads through the `florence_checkpoint` path, like the stage's own judgement tool (not part of this release).

Warning: this does not live in `florence_weights.py`, because that module promises not to pull in torch
(a test that is not part of this release checks that it does not put torch into `sys.modules`).
"""

from __future__ import annotations

import json
import pathlib
import re
from typing import Mapping, Sequence

import torch
from safetensors.torch import load_file

from snow0.gamedata.fingerprint import file_sha256
from snow0.policies import florence_checkpoint
from snow0.policies.florence_spec import FlorenceSpec
from snow0.policies.florence_weights import encoder_backbone_names, loadable_names
from snow0.policies.introspect import declared_manifest

SHA256_FORM = re.compile(r"\A[0-9a-f]{64}\Z")

MANIFEST_PATH = (
    pathlib.Path(__file__).resolve().parents[2] / "artifacts/florence2_manifest.json"
)
"""Warning: the declared set is read from a committed JSON file. **It is not built from the model.**

Warning: do not use a relative path. Launching `lerobot-eval` from another directory changes the CWD, and
  **it would fail as "tried to load the weights but the manifest is missing".**
  Resolve it from `__file__`, as the rest of the repo does.
"""


def _pinned_checkpoint(repo_id: str, revision: str) -> pathlib.Path:
    """Fetch the weight file of the pinned revision. Warning: this is the only place that calls out to fetch weights.

    A test that is not part of this release enforces "one call to download, and its argument is `repo_id`".
    Both entry points, the one for Base and the one for a spec, go through here (no entry point writes its own download).
    """
    return florence_checkpoint.download(repo_id, revision)


def _load_from_checkpoint(backbone, declared: Sequence[str], checkpoint: pathlib.Path,
                          compare_dtype: str) -> int:
    """Read only the declared names from `checkpoint` and load them into the backbone by name. Returns the number loaded."""
    tensors = florence_checkpoint.read_tensors(checkpoint, declared, compare_dtype)
    return backbone.load_checkpoint_tensors(
        {name: torch.from_numpy(value) for name, value in tensors.items()}, declared
    )


def load_pinned_weights(backbone, *, repo_id: str, revision: str, compare_dtype: str) -> int:
    """Load every declared name of the pinned Florence-2 (**Base**) by name and return the number loaded.

    Warning: the manifest is fixed to Base (`MANIFEST_PATH`). For Large, use `load_pinned_weights_for_spec`.
    """
    declared = loadable_names(declared_manifest(MANIFEST_PATH, require_resolved=True))
    checkpoint = _pinned_checkpoint(repo_id, revision)
    return _load_from_checkpoint(backbone, declared, checkpoint, compare_dtype)


class SpecMismatch(RuntimeError):
    """The spec, backbone, manifest and weight file passed in do not all point to the same revision."""


def require_manifest_matches_spec(spec: FlorenceSpec) -> None:
    """The manifest of the declared set must declare the same repo_id and revision as the spec.

    Warning: passing a Large spec with the Base manifest (or the reverse) would fail later on a shape difference,
      but **fail earlier on "which revision does this declaration belong to"**. When the failure is far from the cause, the cause is hard to see.
    """
    payload = json.loads(spec.manifest_path.read_text(encoding="utf-8"))
    for key, expected in (("repo_id", spec.repo_id), ("revision", spec.revision)):
        if payload[key] != expected:
            raise SpecMismatch(
                f"{spec.manifest_path} declares {key} {payload[key]!r}, the spec {expected!r}."
            )


def load_pinned_weights_for_spec(backbone, spec: FlorenceSpec, compare_dtype: str) -> int:
    """Load every declared name of the Florence-2 that `spec` points to by name and return the number loaded.

    **Four things are checked before reading** (if any fails, nothing is loaded):

    | | |
    |---|---|
    | the backbone's `vlm_identifier` / `vlm_revision` | equal to the spec (never load Large weights into a Base backbone) |
    | the manifest's `repo_id` / `revision` | equal to the spec |
    | the sha256 of the fetched file | `spec.weights_sha256` (a fingerprint of the contents, not the file name) |
    """
    if backbone.vlm_identifier != spec.repo_id or backbone.vlm_revision != spec.revision:
        raise SpecMismatch(
            f"the backbone is {backbone.vlm_identifier}@{backbone.vlm_revision},"
            f" the spec {spec.repo_id}@{spec.revision}."
        )
    require_manifest_matches_spec(spec)
    declared = loadable_names(declared_manifest(spec.manifest_path, require_resolved=True))
    checkpoint = _pinned_checkpoint(spec.repo_id, spec.revision)
    actual = file_sha256(checkpoint)
    if actual != spec.weights_sha256:
        raise SpecMismatch(
            f"{checkpoint} hashes to sha256 {actual}, the spec {spec.name!r} pins {spec.weights_sha256}."
        )
    return _load_from_checkpoint(backbone, declared, checkpoint, compare_dtype)


# --- arm B: replacing the encoder ------------------------------------------


class EncoderOverrideUnusable(RuntimeError):
    """The `encoder` to swap in is not as declared. Warning: **never load only part of it silently.**"""


def require_sha256_form(value: str, *, source: str) -> None:
    """Must be 64 lowercase hex digits (the value recorded in `config.json`)."""
    if not SHA256_FORM.match(value):
        raise EncoderOverrideUnusable(f"{source}: {value!r} is not 64 lowercase hex digits")


def read_encoder_override(path: pathlib.Path, *, sha256: str, source: str) -> dict:
    """Warning: check the file's sha256 **before reading its contents**."""
    require_sha256_form(sha256, source=source)
    actual = file_sha256(path)
    if actual != sha256:
        raise EncoderOverrideUnusable(f"{source}: {path} hashes to sha256 {actual}, expected {sha256}")
    return load_file(str(path))


def apply_encoder_override(backbone, tensors: Mapping[str, torch.Tensor], *, expected: Sequence[str],
                           source: str) -> int:
    """Only when the set of names equals `expected` exactly and the shapes match, `copy_` every tensor. Returns the number loaded."""
    if set(tensors) != set(expected):
        raise EncoderOverrideUnusable(
            f"{source}: the override names differ from the declared encoder"
            f" ({len(set(tensors) - set(expected))} extra, {len(set(expected) - set(tensors))} missing)"
        )
    parameters = dict(backbone.named_parameters(remove_duplicate=False))
    for name in expected:
        if tuple(tensors[name].shape) != tuple(parameters[name].shape):
            raise EncoderOverrideUnusable(
                f"{source}: {name} has shape {tuple(tensors[name].shape)},"
                f" the backbone {tuple(parameters[name].shape)}"
            )
    with torch.no_grad():
        for name in expected:
            parameters[name].copy_(tensors[name].to(dtype=parameters[name].dtype))
    return len(expected)


def load_encoder_override(backbone, *, path: pathlib.Path, sha256: str) -> int:
    """Arm B: replace the declared 99 `encoder` tensors from a file whose sha256 has been checked."""
    expected = encoder_backbone_names(loadable_names(declared_manifest(MANIFEST_PATH, require_resolved=True)))
    tensors = read_encoder_override(path, sha256=sha256, source=str(path))
    return apply_encoder_override(backbone, tensors, expected=expected, source=str(path))
