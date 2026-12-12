"""Extract from a constructed model only the facts that checks 1b and 1c need.

Do not import torch at module level. The caller passes a sequence of
`named_parameters()` tuples, so the heavy dependency stays outside this module.
This lets the module run on a development machine (macOS, no lerobot).

Do not build the declared set from the model under test. It is read from a committed
JSON file. If it were built from the model, check 1b would compare the model with itself.
"""

from __future__ import annotations

import json
import pathlib
from typing import Iterable

# Keys that cannot be used for a check while unresolved. Never run check 1b with a null value.
#
# `policy_prefix` was replaced by `policy_projection`.
#   At seam B there are three target prefixes to attach to, and the vision side is not even a
#   re-attachment, so the mapping cannot be undone by "strip one prefix".
#   Requiring a prefix would make a key mandatory for which no correct value exists.
REQUIRED_RESOLVED_KEYS = ("policy_projection", "compare_dtype")


class ManifestUnusable(RuntimeError):
    """The declared set or the parameter table is not in a usable form for the check."""


def declared_manifest(path: pathlib.Path, require_resolved: bool) -> list[str]:
    """Read the committed declared set.

    require_resolved: whether `policy_projection` and `compare_dtype` must be resolved.
      True when check 1b is actually run. False only for the check made right after the manifest is built.
      No default value is given (zero-fallback rule).
    """
    payload = json.loads(path.read_text(encoding="utf-8"))
    tensors = payload["tensors"]

    if not tensors:
        raise ManifestUnusable(
            f"{path} declares an empty tensor set."
            " An empty declaration lets the full comparison pass vacuously."
        )
    if len(tensors) != payload["count"]:
        raise ManifestUnusable(
            f"{path} says count {payload['count']} but lists {len(tensors)} tensors."
            " The declared set has been rewritten."
        )

    if require_resolved:
        # Do not use `.get(key)`. Collapsing a missing key and a null value into one expression
        # makes "the key was renamed" indistinguishable from "the value is unresolved".
        unresolved = [
            key
            for key in REQUIRED_RESOLVED_KEYS
            if key not in payload or payload[key] is None
        ]
        if unresolved:
            raise ManifestUnusable(
                f"{path} still has unresolved keys: {unresolved}."
                " Resolve them by inspecting the constructed model, record them in the"
                " manifest and its provenance, and only then run check 1b."
            )

    return tensors


def parameter_table(
    named: Iterable[tuple[str, int, bool]],
) -> dict[str, tuple[int, bool]]:
    """Fold a sequence of (name, numel, requires_grad) into the form that `tools.param_report` reads.

    Do not write this as a dict comprehension: a duplicated name would be silently overwritten
    and the total count would be wrong.
    """
    table: dict[str, tuple[int, bool]] = {}
    for name, numel, requires_grad in named:
        if name in table:
            raise ManifestUnusable(
                f"duplicate parameter name {name!r}."
                " Folding would corrupt the total count, which makes check 1c meaningless."
            )
        table[name] = (numel, requires_grad)

    if not table:
        raise ManifestUnusable(
            "the model exposed no named parameters."
            " Parameters could not be extracted from the constructed model (check 1c)."
        )
    return table
