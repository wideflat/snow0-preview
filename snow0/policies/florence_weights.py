"""Map Florence-2 weights onto the names of `timm`'s DaViT and transformers' `BartModel`.

**Why this is needed.** Florence-2's remote code fails on transformers 5.5.4, which LeRobot
requires. We drop `trust_remote_code` and load **only the weights, by name**. This removes the
coupling to the transformers version.

**This module handles 659 of the 666 tensors.**

| | Count | Rule |
|---|---|---|
| Vision side `vision_tower.*` | **400** | **13 rules.** A single prefix cannot be stripped |
| Language side `language_model.model.*` | **259** | **1 rule.** Just strip the prefix |
| Bridge (`image_projection` etc.) | 6 | **Not handled in this module.** About 40 lines of its own |
| `language_model.final_logits_bias` | 1 | No counterpart in `BartModel`. **Dropped by name** |

The vision side is shifted because `timm` holds the layers Florence wraps
(`window_attn.fn` / `ffn.fn.net` / `conv1.fn.dw`) in a folded form, and because the stage's
patch embedding is placed elsewhere.

**What this module guarantees.**
- It holds only the name mapping. **It looks at neither values nor shapes** (the reference
  values live in the artifacts).
- **It never lets an unknown name through.** A name with no rule fails with `*NameUnmapped`.
- **The mapping is injective.** If two sources land on one destination it fails. On overlap only
  the later one would be loaded, and check 1b would still say "loaded".
- **Leftovers are never dropped silently.** Names left over on the destination side are declared
  as constants, and a test asserts that they match.

This module imports none of torch, timm or transformers. It only matches strings, so all names
can be checked on a development machine (macOS). Check 1b is closed off before it runs on a VM.

The correctness of the mapping is backed by shapes. `convs.0.proj.weight` is [128, 3, 7, 7],
which matches `stem.conv.weight`, and `convs.1.norm` is [128] (the input-side dimension), which
matches `stages.1.downsample.norm` -- **the norm of a downsample is applied to its input.**
"""

from __future__ import annotations

import re
from typing import Mapping, Sequence

TIMM_MODEL = "davit_base_fl"
"""The destination. `_fl` is the Florence variant, and depths / embed_dims / num_heads match."""

VISION_PREFIX = "vision_tower."
"""The prefix carried by the vision side on the Florence-2 checkpoint side."""

TIMM_TENSORS_NOT_IN_FLORENCE = ("head.norm.bias", "head.norm.weight")
"""The 2 tensors left over on the timm side are declared here. They are not dropped silently.

`timm`'s `davit_base_fl` has 402 tensors, while Florence's vision side has 400. The difference
is `NormMlpClassifierHead.norm` of the classification head, and `forward_features` only goes
as far as `norm_pre` (an `Identity` in `davit_base_fl`). **They are not used for feature
extraction.** Florence's DaViT has no counterpart because Florence has no classification head.
"""

_CONVS = re.compile(
    r"vision_tower\.convs\.(?P<stage>\d+)\.(?P<module>proj|norm)\.(?P<leaf>weight|bias)"
)
_BLOCK = re.compile(
    r"vision_tower\.blocks\.(?P<stage>\d+)\.(?P<block>\d+)"
    r"\.(?P<kind>spatial_block|channel_block)\.(?P<inner>.+)\.(?P<leaf>weight|bias)"
)

_STEM_STAGE = "0"
"""timm puts only the patch embedding of stage 0 in `stem`, and that of stages 1 to 3 in `stages.{i}.downsample`."""

_CONV_MODULE = {"proj": "conv", "norm": "norm"}

_INNER_MODULE = {
    # Florence wraps the conditional position encoding in `ConvEmbed`. timm folds it.
    "conv1.fn.dw": "cpe1.proj",
    "conv2.fn.dw": "cpe2.proj",
    # Florence wraps attention in a PreNorm wrapper (`norm` -> `fn`).
    # timm lists them directly under the block as norm1 / attn. Only the wrapper name
    # differs between the spatial side and the channel side, and the destinations have the
    # same form (`kind` tells the two apart).
    "window_attn.norm": "norm1",
    "window_attn.fn.qkv": "attn.qkv",
    "window_attn.fn.proj": "attn.proj",
    "channel_attn.norm": "norm1",
    "channel_attn.fn.qkv": "attn.qkv",
    "channel_attn.fn.proj": "attn.proj",
    # The feed-forward, likewise wrapped in PreNorm. `net` is the inside of Florence's `Mlp`.
    "ffn.norm": "norm2",
    "ffn.fn.net.fc1": "mlp.fc1",
    "ffn.fn.net.fc2": "mlp.fc2",
}


class VisionNameUnmapped(RuntimeError):
    """A vision-side name is not in the mapping table, or the mapping is not injective."""


def select_vision_names(declared: Sequence[str]) -> list[str]:
    """Pick out only the vision side from the declared set of 666.

    Do not make this "return empty if there are none". The caller expects 400, so returning
    empty would let the later all-names check go green without comparing anything.
    """
    names = [name for name in declared if name.startswith(VISION_PREFIX)]
    if not names:
        raise VisionNameUnmapped(
            f"no declared tensor starts with {VISION_PREFIX!r}."
            " The declared set does not contain the vision side."
            " Check that artifacts/florence2_manifest.json was passed."
        )
    return names


def timm_vision_name(florence_name: str) -> str:
    """Map one checkpoint-side name to the name on the `timm` `davit_base_fl` side.

    A name with no rule fails. Do not let it through: a name that passes through stays
    "loaded in intent but not actually loaded" and slips past check 1b.
    """
    conv = _CONVS.fullmatch(florence_name)
    if conv is not None:
        module = _CONV_MODULE[conv["module"]]
        if conv["stage"] == _STEM_STAGE:
            return f"stem.{module}.{conv['leaf']}"
        return f"stages.{conv['stage']}.downsample.{module}.{conv['leaf']}"

    block = _BLOCK.fullmatch(florence_name)
    if block is not None:
        inner = block["inner"]
        if inner not in _INNER_MODULE:
            raise VisionNameUnmapped(
                f"no rule for inner module {inner!r} in {florence_name!r}."
                " This layer is not in the mapping table. Add a rule, or check that the name"
                f" really belongs to Florence-2-base @ 5ca5edf (compare against the {TIMM_MODEL} side)."
            )
        return (
            f"stages.{block['stage']}.blocks.{block['block']}"
            f".{block['kind']}.{_INNER_MODULE[inner]}.{block['leaf']}"
        )

    raise VisionNameUnmapped(
        f"{florence_name!r} is not a Florence-2 vision tensor name."
        f" The vision side has only two kinds, {VISION_PREFIX}convs.* and {VISION_PREFIX}blocks.*."
        " The language side (language_model.*) and the 6 bridge tensors are not handled here."
    )


def vision_name_map(vision_names: Sequence[str]) -> dict[str, str]:
    """Fold a set of vision-side names into a mapping {checkpoint side: timm side}.

    Do not write this as a dict comprehension. When two sources land on the same destination,
    one is silently overwritten and only the count shrinks (a weight-manifest tool that is not
    part of this release reports that as "missing", but the cause being a collision in the
    mapping table is not visible). Fail here, naming both.
    """
    if not vision_names:
        raise VisionNameUnmapped(
            "no vision tensor name was given."
            " An empty input passes straight through the all-names check."
        )

    mapping: dict[str, str] = {}
    targets: dict[str, str] = {}
    for name in vision_names:
        target = timm_vision_name(name)
        if target in targets:
            raise VisionNameUnmapped(
                f"{name!r} and {targets[target]!r} both map to {target!r}."
                " The mapping table is not injective. On overlap only one is loaded and it passes quietly."
            )
        targets[target] = name
        mapping[name] = target
    return mapping


# --- Language side, 259 tensors ------------------------------------------------
#
# Unlike the vision side, there is only 1 rule. Stripping `language_model.model.` makes
# 259 / 259 match the names of `BartModel`, and all the shapes match too.
# **Even with 1 rule there are 3 leftovers.** Their reasons differ one by one, so instead of
# settling it with "roughly right", each is declared by name.

LANGUAGE_PREFIX = "language_model.model."
"""The prefix, on the Florence-2 checkpoint side, of the part that corresponds to `BartModel`."""

BART_TENSORS_TIED_TO_SHARED = (
    "decoder.embed_tokens.weight",
    "encoder.embed_tokens.weight",
)
"""The 2 tensors left over on the BART side. **They are not missing weights.**

Measured (transformers 5.5.4): together with `shared.weight`, the `data_ptr()` of the 3 match.
They are only 3 names pointing at the same memory, so loading `shared.weight` loads all 3.
"""

FLORENCE_TENSORS_NOT_IN_BART = ("language_model.final_logits_bias",)
"""The 1 tensor left over on the Florence side. **It is for text generation and is not needed to obtain the feature sequence.**

`language_model.*` has 260 tensors, but under `language_model.model.` there are 259. The
difference is this 1 tensor, which corresponds to the output bias of
`BartForConditionalGeneration`. `BartModel` (that is, up to the feature sequence) has no
counterpart.
"""


class LanguageNameUnmapped(RuntimeError):
    """A language-side name does not map into the namespace of `BartModel`, or the mapping is not injective."""


def select_language_names(declared: Sequence[str]) -> list[str]:
    """Pick out from the declared set of 666 the 259 that are loaded onto `BartModel`.

    Select by `language_model.model.`, not by `language_model.`. Selecting by the latter mixes
    in `final_logits_bias`, and it fails trying to load something that cannot be loaded.
    """
    names = [name for name in declared if name.startswith(LANGUAGE_PREFIX)]
    if not names:
        raise LanguageNameUnmapped(
            f"no declared tensor starts with {LANGUAGE_PREFIX!r}."
            " The declared set does not contain the language side."
            " Check that artifacts/florence2_manifest.json was passed."
        )
    return names


def bart_language_name(florence_name: str) -> str:
    """Map one checkpoint-side name to the name on the `BartModel` side.

    Only the single prefix `language_model.model.` is stripped (the same discipline as
    `project_to_reference_namespace` in a weight-manifest tool that is not part of this release).
    """
    if not florence_name.startswith(LANGUAGE_PREFIX):
        raise LanguageNameUnmapped(
            f"{florence_name!r} does not start with {LANGUAGE_PREFIX!r}."
            f" The language side loads only the 259 tensors under {LANGUAGE_PREFIX}*."
            f" {FLORENCE_TENSORS_NOT_IN_BART[0]!r} has no counterpart in BartModel, and"
            " the vision side (vision_tower.*) and the 6 bridge tensors are not handled here."
        )
    return florence_name[len(LANGUAGE_PREFIX) :]


def language_name_map(language_names: Sequence[str]) -> dict[str, str]:
    """Fold a set of language-side names into a mapping {checkpoint side: BartModel side}.

    Since only the prefix is stripped, collisions cannot occur, but the injectivity check is
    placed in the same form as on the vision side. If we leaned on there being a single rule,
    the check would not remain once more rules are added.
    """
    if not language_names:
        raise LanguageNameUnmapped(
            "no language tensor name was given."
            " An empty input passes straight through the all-names check."
        )

    mapping: dict[str, str] = {}
    targets: dict[str, str] = {}
    for name in language_names:
        target = bart_language_name(name)
        if target in targets:
            raise LanguageNameUnmapped(
                f"{name!r} and {targets[target]!r} both map to {target!r}."
                " The mapping table is not injective. On overlap only one is loaded and it passes quietly."
            )
        targets[target] = name
        mapping[name] = target
    return mapping


# --- The 6 bridge tensors, and the split of the 666 -----------------------------
#
# The bridge has **0** rules. The own-module side is built with the same names as Florence, so
# no mapping is needed. The decision **not to change the names** is fixed here.

BRIDGE_TENSORS = (
    "image_pos_embed.column_embeddings.weight",
    "image_pos_embed.row_embeddings.weight",
    "image_proj_norm.bias",
    "image_proj_norm.weight",
    "image_projection",
    "visual_temporal_embed.pos_idx_to_embed",
)
"""The 6 tensors that turn the DaViT output into a form that can be passed to the language side.

`snow0/policies/florence_bridge.py` holds them **under the same names**, so they are
loaded by the identity mapping. Only `visual_temporal_embed.pos_idx_to_embed` is a **buffer**
rather than a learned parameter -- it appears in `state_dict()` but not in
`named_parameters()`. **It looks different in checks 1b and 1c.**
"""


class CheckpointNotPartitioned(RuntimeError):
    """The declared set does not split exactly into the 4 destination groups."""


def partition_checkpoint_names(declared: Sequence[str]) -> dict[str, list[str]]:
    """Split the declared set of 666 into 4 groups by destination.

    The groups returned are `vision` / `language` / `bridge` / `not_loaded`, and it asserts
    that **their union is exactly equal to declared** (no overlap and nothing missed).

    Do not create an "other" group. If there is even one unknown name, it fails. If it were
    routed to "other", a tensor with no destination would pass as "loaded in intent" while the
    counts still add up.
    """
    if len(declared) != len(set(declared)):
        duplicated = sorted({name for name in declared if declared.count(name) > 1})
        raise CheckpointNotPartitioned(
            f"declared names contain duplicates: {duplicated}."
            " It was not a set before the split."
        )

    bridge = [name for name in declared if name in BRIDGE_TENSORS]
    if len(bridge) != len(BRIDGE_TENSORS):
        raise CheckpointNotPartitioned(
            f"declared set is missing bridge tensors:"
            f" {sorted(set(BRIDGE_TENSORS) - set(bridge))}."
            " The 6 bridge tensors are needed for the bridge computation."
        )

    groups = {
        "vision": [name for name in declared if name.startswith(VISION_PREFIX)],
        "language": [name for name in declared if name.startswith(LANGUAGE_PREFIX)],
        "bridge": bridge,
        "not_loaded": [
            name for name in declared if name in FLORENCE_TENSORS_NOT_IN_BART
        ],
    }

    covered = [name for group in groups.values() for name in group]
    if len(covered) != len(set(covered)):
        raise CheckpointNotPartitioned(
            "the groups overlap. The same tensor would be loaded in 2 places."
        )
    unaccounted = sorted(set(declared) - set(covered))
    if unaccounted:
        raise CheckpointNotPartitioned(
            f"no destination for {unaccounted}."
            " Do not route them to an \"other\" group."
            " Decide a destination, or add the fact that they are not loaded to FLORENCE_TENSORS_NOT_IN_BART."
        )
    return groups


def loadable_names(declared: Sequence[str]) -> list[str]:
    """Return the declared set (665) to pass to check 1b.

    What is in the checkpoint (666) and the set we intend to load (665) are different things.
    Passing the 666 as they are to `verify_manifest` fails because `final_logits_bias` has no
    counterpart, and at that point it is tempting to escape by "taking the intersection" --
    that is where the hole closed by the all-names check would open again.
    """
    groups = partition_checkpoint_names(declared)
    return groups["vision"] + groups["language"] + groups["bridge"]


# --- Map to the namespace of the backbone's state_dict --------------------------
#
# There are **3** destination prefixes. `project_to_reference_namespace` of a weight-manifest
# tool that is not part of this release (which strips a single prefix) was written assuming
# approach A. It does not work for B -- on the vision side it is not even a prefix swap, so
# the only option is to **take the inverse of the mapping** (`invert_backbone_names`).

BACKBONE_ATTRIBUTES = {
    "vision": "vision_tower",
    "language": "language_model",
    "bridge": "bridge",
}
"""The attribute names under which `FlorenceBackbone` holds its 3 parts. **They become the prefixes of the state_dict.**

Changing these changes the destinations of all 665 tensors. They are declared as a constant,
and a test asserts that they match the state_dict of the assembled model.
"""


def checkpoint_to_backbone_names(declared: Sequence[str]) -> dict[str, str]:
    """Map the 665 to {checkpoint side: backbone state_dict side}.

    This needs no torch. **Before the model is built, this mapping alone closes over all the
    names.** Comparing against the assembled model is the job of a separate test.
    """
    groups = partition_checkpoint_names(declared)

    mapping: dict[str, str] = {}
    targets: dict[str, str] = {}
    destinations = (
        (groups["vision"], BACKBONE_ATTRIBUTES["vision"], timm_vision_name),
        (groups["language"], BACKBONE_ATTRIBUTES["language"], bart_language_name),
        # The bridge does not change names. Only the attribute name is prepended.
        (groups["bridge"], BACKBONE_ATTRIBUTES["bridge"], lambda name: name),
    )
    for names, attribute, rename in destinations:
        for name in names:
            target = f"{attribute}.{rename(name)}"
            if target in targets:
                raise CheckpointNotPartitioned(
                    f"{name!r} and {targets[target]!r} both map to {target!r}."
                    " The destinations overlap. Only one is loaded and it passes quietly."
                )
            targets[target] = name
            mapping[name] = target
    return mapping


ENCODER_BACKBONE_PREFIX = "language_model.encoder."
"""The prefix, on the backbone side, of the `encoder` that is trained and that arm B swaps out."""


def encoder_backbone_names(declared: Sequence[str]) -> list[str]:
    """Of the 665 declared tensors, those that land on `language_model.encoder.` on the backbone side (sorted).

    This is the **only definition** of the set that is trained and that the arm B policy swaps
    out (99 tensors on the real checkpoint). The shared embedding is declared as
    `language_model.shared.weight`, so it is not included here.
    """
    return sorted(target for target in checkpoint_to_backbone_names(declared).values()
                  if target.startswith(ENCODER_BACKBONE_PREFIX))


def invert_backbone_names(mapping: Mapping[str, str]) -> dict[str, str]:
    """Reverse {checkpoint side: backbone side}.

    Check 1b compares in the **checkpoint-side namespace**, so the state_dict of the assembled
    model has to be pulled back into it. A single prefix cannot undo this (see the note above).
    """
    inverted: dict[str, str] = {}
    for source, target in mapping.items():
        if target in inverted:
            raise CheckpointNotPartitioned(
                f"{target!r} is the destination of both {source!r} and {inverted[target]!r}."
                " The mapping is not injective, so the inverse cannot be taken."
            )
        inverted[target] = source
    return inverted


def project_to_checkpoint_namespace(
    loaded: Mapping[str, object], declared: Sequence[str]
) -> dict[str, object]:
    """Pull the state_dict of the assembled model back into the checkpoint-side namespace.

    Check 1b (`verify_manifest` of a weight-manifest tool that is not part of this release)
    compares by checkpoint-side name, so convert to this form before passing it.

    This is the B version of that tool's `project_to_reference_namespace`. That one **strips a
    single prefix**, a form that assumes approach A (inheriting `SmolVLAPolicy`), and it cannot
    be undone for B (there are 3 destination prefixes, and the vision side is not even a swap).

    All of the declared set is required as the reference. If even one cannot be pulled back, it
    fails. If this quietly returned fewer, check 1b would go "green without comparing anything".
    Names left over on the model side (the 2 aliases of `shared.weight`) are not in the
    declaration, so they simply do not map.
    """
    if not loaded:
        raise CheckpointNotPartitioned(
            "loaded state dict is empty."
            " Tensors could not be extracted from the assembled model."
        )

    inverted = invert_backbone_names(checkpoint_to_backbone_names(declared))
    projected = {
        inverted[target]: value
        for target, value in loaded.items()
        if target in inverted
    }

    missing = [name for name in declared if name not in projected]
    if missing:
        raise CheckpointNotPartitioned(
            f"the model does not expose {missing}."
            " The destination names are not in the model. Do not paper over this by taking an intersection."
        )
    return projected
