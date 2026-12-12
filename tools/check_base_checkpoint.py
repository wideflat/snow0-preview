"""Check that a directory holds the Snow0-Preview-base weights and configuration that `scripts/train.sh` expects (no GPU needed).

  python3 -m tools.check_base_checkpoint --dir <directory with config.json and model.safetensors of Snow0-Preview-base>

`scripts/train.sh` starts from these weights with `--policy.path`, which inherits the saved configuration. List-valued settings (camera slots, shift pads)
cannot be overridden by a command-line flag, so the inherited values must be the ones the fine-tuning was run with. This tool fails, with every problem listed, if:
  * the sha256 of `model.safetensors` is not the pinned value (the checkpoint we released as Snow0-Preview-base), or
  * `config.json` lacks one of the settings below or has a different value or type (`True` and `1` are different), or the inputs/outputs differ:
    visual inputs exactly `observation.images.image` and `observation.images.image2`, one output `action` of type ACTION and shape [7].
The expected configuration is that of the base pretraining run: Florence-2-large encoder side, two camera slots plus one empty slot, 224 x 224,
no robot-state input, a FLOWER-style transformer (18 layers, width 1024), 10-action chunks.
No defaults. No `try` / `except`. Prints one line on success.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
from collections.abc import Sequence

BASE_SHA256 = "ce9cbe26a4a2216a95948596490cbfb9001b19baeb5d5489e06e091969797b9f"
CAMERAS = ["observation.images.image", "observation.images.image2"]
EXPECTED_CONFIG = {
    "type": "flower_flow", "florence_variant": "large", "camera_slots": CAMERAS + ["-"], "dit_dim": 1024, "n_layers": 18, "chunk_size": 10,
    "image_size": 224, "state_mode": "none", "shift_pads": [20, 8, 8], "compile_mode": "reduce-overhead", "optimizer_fused": True,
    "tokenizer_max_length": 77, "pad_language_to": "max_length",
}


def file_sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def config_problems(config: dict) -> list[str]:
    problems = [f"{key}: absent (expected {value!r})" for key, value in EXPECTED_CONFIG.items() if key not in config]
    problems += [f"{key}: {config[key]!r} (expected {value!r})" for key, value in EXPECTED_CONFIG.items()
                 if key in config and (config[key] != value or type(config[key]) is not type(value))]
    if "input_features" not in config or "output_features" not in config:
        return problems + ["input_features or output_features is absent"]
    visual = sorted(name for name, feature in config["input_features"].items() if feature["type"] == "VISUAL")
    if visual != CAMERAS:
        problems.append(f"visual input features {visual} (expected {CAMERAS})")
    outputs = config["output_features"]
    if sorted(outputs) != ["action"]:
        problems.append(f"output features {sorted(outputs)} (expected ['action'])")
    elif outputs["action"]["type"] != "ACTION" or outputs["action"]["shape"] != [7]:
        problems.append(f"action: {outputs['action']!r} (expected type ACTION, shape [7])")
    return problems


def main(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dir", type=pathlib.Path, required=True)
    args = parser.parse_args(list(argv))
    config = json.loads((args.dir / "config.json").read_text(encoding="utf-8"))
    problems = config_problems(config)
    actual = file_sha256(args.dir / "model.safetensors")
    if actual != BASE_SHA256:
        problems.append(f"model.safetensors sha256 {actual} (expected {BASE_SHA256})")
    if problems:
        raise SystemExit("this is not the Snow0-Preview-base checkpoint that scripts/train.sh expects:\n  " + "\n  ".join(problems))
    print(f"ok: {args.dir} is Snow0-Preview-base (model.safetensors sha256 {actual})")
    return 0


if __name__ == "__main__":
    import sys

    raise SystemExit(main(sys.argv[1:]))
