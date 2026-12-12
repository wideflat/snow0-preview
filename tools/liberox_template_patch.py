"""Apply, at run time only, a minimal patch (`data/liberox_eval_template_steps.json`) to LIBERO-X's `eval_template.py`.

The patch only adds the `steps` of successful episodes to the result jsonl (logging only; the evaluation behaviour is unchanged). The template inside the image is not rewritten: the driver script extracts a copy from the image,
makes a patched copy with this tool, and mounts it read-only over the original in the container.

Guarantees:
  - If the sha256 of the original template differs from the expected one (the pin held by the driver script), it fails without writing anything.
  - Each `old` of the patch occurs in the template exactly once (0 or 2 or more fails).
  - If the patched text does not parse as python, or its sha256 does not match the expected one (the pin held by the driver script), it fails without writing anything.
  - Fails if the output path already exists.
The pins (sha256) are held by the driver script and passed to this tool as arguments (they are not held twice). No default values. No `try` / `except`.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import pathlib
from typing import Mapping, Sequence


class TemplatePatchUnusable(RuntimeError):
    """The template or the patch does not have the expected form."""


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def apply_edits(text: str, edits: Sequence[Mapping[str, str]]) -> str:
    patched = text
    for number, edit in enumerate(edits):
        found = patched.count(edit["old"])
        if found != 1:
            raise TemplatePatchUnusable(f"edit {number}: the text to replace occurs {found} times in the template (must be exactly once)")
        patched = patched.replace(edit["old"], edit["new"])
    return patched


def apply_patch(template: pathlib.Path, patch: pathlib.Path, output: pathlib.Path, expect_before: str, expect_after: str) -> dict:
    original = template.read_text(encoding="utf-8")
    before = sha256_text(original)
    if before != expect_before:
        raise TemplatePatchUnusable(f"the template sha256 is {before}, expected {expect_before}")
    patched = apply_edits(original, json.loads(patch.read_text(encoding="utf-8"))["edits"])
    ast.parse(patched)
    after = sha256_text(patched)
    if after != expect_after:
        raise TemplatePatchUnusable(f"the patched template sha256 is {after}, expected {expect_after}")
    with open(output, "x", encoding="utf-8") as handle:
        handle.write(patched)
    return {"template_sha256": before, "patched_sha256": after}


def main(argv: Sequence[str] | None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for flag in ("--template", "--patch", "--output", "--expect-before", "--expect-after"):
        parser.add_argument(flag, required=True)
    args = parser.parse_args(argv)
    result = apply_patch(pathlib.Path(args.template), pathlib.Path(args.patch), pathlib.Path(args.output), args.expect_before, args.expect_after)
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(None))
