"""Gates that the LIBERO-plus evaluation chain passes before any GPU job. Each one raises an exception on failure (the chain maps it to its own exit code).
The result is not to be used for any claim about unseen embodiments. The expected values are written **here, separately from the chain's flags**, so that a forgotten or mixed-up flag is caught.

  `ckpt-config`   Is the checkpoint's config.json (JSON) the production configuration (A, 3 slots, 224px, the 2 LIBERO-plus cameras plus an empty slot, 7 action dimensions)? Is the n_action_steps overridden at evaluation within 1..chunk_size?
  `ckpt-load`     Can the **policy in the current code (--code-root)** read the checkpoint's config (an old-format config cannot be read)? Is the class located under code-root? The Florence declaration must also be readable. (Imports lerobot.)
  `rename-env`    Print as JSON the image keys the environment (LiberoPlusEnv) emits and the keys after applying `--rename-map` with **lerobot's `rename_batch_keys`**. (Imports lerobot.)
  `rename-check`  Cross-check the output above against the "image keys the policy takes" in the checkpoint's config: no rename given, a key not in the environment, two keys getting the same name, a policy camera not produced, or front (agentview) and wrist (eye-in-hand) mapped the wrong way round.
  `frame-check`   Does the image dump (output of tools/eval_frame_dump.py) have the keys passed to the policy, the shape (3x256x256), values in range, a non-constant image, and did it go through LiberoProcessorStep?
  `deps`          Do the evaluation image's pip freeze and the record of the training image agree on the versions of the dependencies that affect the policy's numerics (torch, transformers, ...)?

The camera correspondence (the environment's `image` = agentview = the data's `front`, `image2` = eye-in-hand = `wrist`) was confirmed by visual inspection.
No defaults. No `try` / `except`. Fails if the output path already exists.
"""

from __future__ import annotations

import argparse
import json
import pathlib
from typing import Mapping, Sequence

FRONT = "observation.images.front"
WRIST = "observation.images.wrist"
EMPTY_SLOT = "-"
EXPECTED_RENAME = {"observation.images.image": FRONT, "observation.images.image2": WRIST}
IMAGE_PREFIX = "observation.images."
POLICY_IMAGE_SHAPE = [3, 256, 256]
WANT_CONFIG = {"type": "flower_flow", "florence_variant": "large", "load_vlm_weights": True, "camera_slots": [FRONT, WRIST, EMPTY_SLOT], "camera_presence": "declared",
               "shift_pads": [20, 8, 8], "image_size": 224, "freeze_vision_tower": False, "state_mode": "none", "chunk_size": 10, "tokenizer_max_length": 77, "schedule_steps": 80000}


class GateFailed(RuntimeError):
    """A gate failed."""


def check_ckpt_config(config: Mapping, n_action_steps: int) -> dict:
    problems = []
    for key, value in WANT_CONFIG.items():
        if key not in config:
            problems.append(f"{key}: absent (expected {value!r})")
        elif config[key] != value or type(config[key]) is not type(value):
            problems.append(f"{key}: {config[key]!r} (expected {value!r})")
    saved = config.get("n_action_steps")
    if type(saved) is not int:
        problems.append(f"n_action_steps: {saved!r} (expected an int)")
    if type(n_action_steps) is not int or not 1 <= n_action_steps <= WANT_CONFIG["chunk_size"]:
        problems.append(f"n_action_steps: the evaluation override {n_action_steps!r} must be an int in 1..{WANT_CONFIG['chunk_size']}")
    visual: list[str] = []
    if "input_features" not in config or "output_features" not in config:
        problems.append("input_features or output_features is absent")
    else:
        visual = sorted(name for name, feature in config["input_features"].items() if feature["type"] == "VISUAL")
        if visual != sorted([FRONT, WRIST]):
            problems.append(f"visual input features {visual} (expected {sorted([FRONT, WRIST])})")
        for name in visual:
            if config["input_features"][name]["shape"] != POLICY_IMAGE_SHAPE:
                problems.append(f"{name}: shape {config['input_features'][name]['shape']!r} (expected {POLICY_IMAGE_SHAPE})")
        outputs = config["output_features"]
        if sorted(outputs) != ["action"] or outputs["action"]["type"] != "ACTION" or outputs["action"]["shape"] != [7]:
            problems.append(f"action output {outputs!r} (expected only an ACTION feature of shape [7])")
    if problems:
        raise GateFailed(f"the saved config differs from the expected LIBERO-plus configuration: {problems}")
    return {"camera_slots": list(config["camera_slots"]), "visual_inputs": visual, "n_action_steps_saved": saved, "n_action_steps_eval": n_action_steps,
            "image_size": config["image_size"], "chunk_size": config["chunk_size"], "schedule_steps": config["schedule_steps"]}


def ckpt_load(ckpt_dir: pathlib.Path, code_root: pathlib.Path) -> dict:
    """Read the checkpoint config with the policy class in the current code (imports lerobot)."""
    import snow0.policies.configuration_flower_flow as module
    from lerobot.configs.policies import PreTrainedConfig
    from snow0.policies.florence_load import require_manifest_matches_spec
    from snow0.policies.florence_spec import spec_by_name
    from snow0.policies.introspect import declared_manifest

    config_file = pathlib.Path(module.__file__).resolve()
    if not config_file.is_relative_to(code_root.resolve()):
        raise GateFailed(f"the policy code {config_file} is not under {code_root.resolve()} (the committed code)")
    config = PreTrainedConfig.from_pretrained(str(ckpt_dir))
    if type(config) is not module.FlowerFlowConfig:
        raise GateFailed(f"the checkpoint config loaded as {type(config)!r}, expected FlowerFlowConfig")
    spec = spec_by_name("large")
    require_manifest_matches_spec(spec)
    declared_manifest(spec.manifest_path, require_resolved=True)
    return {"config_class": f"{type(config).__module__}.{type(config).__qualname__}", "config_file": str(config_file), "florence_manifest": "ok"}


def rename_env(rename_map: Mapping[str, str]) -> dict:
    """The environment's image keys, and the keys after renaming with lerobot's rename_batch_keys (imports lerobot)."""
    from lerobot.envs.configs import LiberoPlusEnv
    from lerobot.processor.rename_processor import rename_batch_keys

    env = LiberoPlusEnv(task="libero_spatial", observation_height=256, observation_width=256)
    keys = [value for value in env.features_map.values() if value.startswith(IMAGE_PREFIX)]
    renamed = list(rename_batch_keys({key: None for key in keys}, dict(rename_map)))
    return {"env_image_keys": keys, "renamed": renamed, "rename_map": dict(rename_map)}


def check_rename(config: Mapping, env_info: Mapping, rename_map: Mapping[str, str]) -> dict:
    policy_cameras = [slot for slot in config["camera_slots"] if slot != EMPTY_SLOT]
    keys, renamed = list(env_info["env_image_keys"]), list(env_info["renamed"])
    if len(keys) != len(renamed):
        raise GateFailed(f"the renamed keys have a different length ({len(renamed)}) from the env image keys ({len(keys)})")
    if not rename_map:
        raise GateFailed(f"no rename map was given: the env emits {keys} but the policy takes {policy_cameras}")
    unknown = sorted(set(rename_map) - set(keys))
    if unknown:
        raise GateFailed(f"the rename map has keys that are not an env image key: {unknown} (env: {keys})")
    if len(set(renamed)) != len(renamed):
        raise GateFailed(f"two env image keys get the same name after the rename: {renamed}")
    absent = [camera for camera in policy_cameras if camera not in renamed]
    if absent:
        raise GateFailed(f"the policy camera(s) {absent} are not produced by the rename (the batch will have {renamed})")
    for key, name in zip(keys, renamed, strict=True):
        if EXPECTED_RENAME[key] != name:
            raise GateFailed(f"the rename does not map {key} to {EXPECTED_RENAME[key]} (it gives {name}): agentview is front and eye-in-hand is wrist")
    return {"policy_cameras": policy_cameras, "env_image_keys": keys, "renamed": renamed, "rename_map": dict(rename_map)}


def check_frame_dump(dump: Mapping, policy_cameras: Sequence[str]) -> dict:
    if dump["env_preprocessor"] != "LiberoProcessorStep":
        raise GateFailed(f"the dump did not go through LiberoProcessorStep: {dump['env_preprocessor']!r}")
    if not dump["files"]:
        raise GateFailed("the dump wrote no files")
    stats = dump["policy_keys"]
    if sorted(stats) != sorted(policy_cameras):
        raise GateFailed(f"the dumped keys {sorted(stats)} differ from the policy cameras {sorted(policy_cameras)}")
    for name, stat in stats.items():
        if stat["shape"] != POLICY_IMAGE_SHAPE:
            raise GateFailed(f"{name}: shape {stat['shape']} (expected {POLICY_IMAGE_SHAPE})")
        if not 0.0 <= stat["min"] <= stat["max"] <= 1.0:
            raise GateFailed(f"{name}: values are outside the range [0, 1] (min {stat['min']}, max {stat['max']})")
        if stat["min"] == stat["max"]:
            raise GateFailed(f"{name}: the image is constant ({stat['min']})")
    return {"keys": sorted(stats), "files": list(dump["files"])}


def parse_freeze(text: str) -> dict[str, str]:
    versions = {}
    for line in text.splitlines():
        if "==" in line:
            name, version = line.split("==", 1)
            versions[name.strip()] = version.strip()
    return versions


def check_deps(image_freeze: str, reference_freeze: str, packages: Sequence[str]) -> dict:
    if not packages:
        raise GateFailed("no packages to compare")
    image, reference = parse_freeze(image_freeze), parse_freeze(reference_freeze)
    problems = []
    for package in packages:
        if package not in image or package not in reference:
            problems.append(f"{package}: image {image.get(package)!r}, reference {reference.get(package)!r}")
        elif image[package] != reference[package]:
            problems.append(f"{package}: image {image[package]} differs from reference {reference[package]}")
    if problems:
        raise GateFailed(f"the evaluation image differs from the training image in a package the policy numerics depend on: {problems}")
    return {package: image[package] for package in packages}


def _write_new(path: pathlib.Path, payload: Mapping) -> None:
    if path.exists():
        raise GateFailed(f"{path} already exists")
    path.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("ckpt-config")
    p.add_argument("--config", type=pathlib.Path, required=True)
    p.add_argument("--n-action-steps", type=int, required=True)
    p.add_argument("--out", type=pathlib.Path, required=True)
    p = sub.add_parser("ckpt-load")
    p.add_argument("--ckpt-dir", type=pathlib.Path, required=True)
    p.add_argument("--code-root", type=pathlib.Path, required=True)
    p.add_argument("--out", type=pathlib.Path, required=True)
    p = sub.add_parser("rename-env")
    p.add_argument("--rename-map", required=True, help="JSON dict")
    p.add_argument("--out", type=pathlib.Path, required=True)
    p = sub.add_parser("rename-check")
    p.add_argument("--config", type=pathlib.Path, required=True)
    p.add_argument("--env-info", type=pathlib.Path, required=True)
    p.add_argument("--rename-map", required=True)
    p.add_argument("--out", type=pathlib.Path, required=True)
    p = sub.add_parser("frame-check")
    p.add_argument("--config", type=pathlib.Path, required=True)
    p.add_argument("--dump", type=pathlib.Path, required=True)
    p.add_argument("--out", type=pathlib.Path, required=True)
    p = sub.add_parser("deps")
    p.add_argument("--image-freeze", type=pathlib.Path, required=True)
    p.add_argument("--reference-freeze", type=pathlib.Path, required=True)
    p.add_argument("--packages", nargs="+", required=True)
    p.add_argument("--out", type=pathlib.Path, required=True)
    return parser


def _load(path: pathlib.Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main(argv: Sequence[str]) -> int:
    args = build_parser().parse_args(list(argv))
    if args.command == "ckpt-config":
        record = check_ckpt_config(_load(args.config), args.n_action_steps)
    elif args.command == "ckpt-load":
        record = ckpt_load(args.ckpt_dir, args.code_root)
    elif args.command == "rename-env":
        record = rename_env(json.loads(args.rename_map))
    elif args.command == "rename-check":
        record = check_rename(_load(args.config), _load(args.env_info), json.loads(args.rename_map))
    elif args.command == "frame-check":
        config = _load(args.config)
        record = check_frame_dump(_load(args.dump), [slot for slot in config["camera_slots"] if slot != EMPTY_SLOT])
    else:
        record = check_deps(args.image_freeze.read_text(encoding="utf-8"), args.reference_freeze.read_text(encoding="utf-8"), args.packages)
    _write_new(args.out, record)
    print(json.dumps(record))
    return 0


if __name__ == "__main__":
    import sys

    raise SystemExit(main(sys.argv[1:]))
