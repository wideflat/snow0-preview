"""Before the GPU evaluation, the evaluation chain **dumps one set (front, wrist) of the images the policy actually receives** (so a person can check the orientation and the camera mapping by eye).
It creates one environment (LiberoPlusEnv, EGL), resets it, and transforms the observation **in the same order as lerobot-eval's rollout**:
  `preprocess_observation` (uint8 -> float [0,1], channels first) -> the environment's preprocessing (`LiberoProcessorStep` rotates by 180 degrees; since the rotation happens here, the evaluation chain must not add another one) -> `rename_batch_keys` (--rename-map).
**It saves both the environment's raw image (before the rotation) and the image passed to the policy (after the rotation and with the renamed keys) as PNG**, and writes the keys, shapes and value ranges to a JSON.
The JSON is checked by `frame-check` in `tools/eval_gates.py` (keys are the policy cameras, shape 3x256x256, values in [0,1], not constant, passed through LiberoProcessorStep).
The orientation check is visual (a person looks at the PNGs and confirms they match the orientation of the training data's `front` and `wrist`). EGL GPU rendering is required (run the container with --gpus all).

No defaults. No `try` / `except`. Fails if the output path already exists. The result is not to be used for any claim about unseen embodiments.
"""

from __future__ import annotations

import argparse
import json
import pathlib
from typing import Sequence


def tensor_stats(tensor) -> dict:
    """Shape, min, max and mean of one (1, C, H, W) policy input image (to be written as JSON)."""
    return {"shape": list(tensor.shape[1:]), "min": float(tensor.min()), "max": float(tensor.max()), "mean": float(tensor.float().mean())}


def save_png(tensor, path: pathlib.Path) -> None:
    """Turn a (1, C, H, W) float [0,1] tensor into a (H, W, C) uint8 PNG."""
    from PIL import Image

    array = (tensor[0].permute(1, 2, 0).clamp(0.0, 1.0) * 255.0).round().byte().cpu().numpy()
    if path.exists():
        raise FileExistsError(f"{path} already exists")
    Image.fromarray(array).save(path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--suite", required=True)
    parser.add_argument("--task-id", type=int, required=True, help="0-based task_index")
    parser.add_argument("--rename-map", required=True, help="JSON dict")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out-dir", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    return parser


def main(argv: Sequence[str]) -> int:
    args = build_parser().parse_args(list(argv))
    if args.out.exists():
        raise FileExistsError(f"{args.out} already exists")
    from lerobot.envs.configs import LiberoPlusEnv
    from lerobot.envs.factory import make_env
    from lerobot.envs.utils import preprocess_observation
    from lerobot.processor.env_processor import LiberoProcessorStep
    from lerobot.processor.rename_processor import rename_batch_keys

    rename_map = json.loads(args.rename_map)
    config = LiberoPlusEnv(task=args.suite, task_ids=[args.task_id], observation_height=256, observation_width=256)
    envs = make_env(config, n_envs=1, use_async_envs=False)
    env = envs[args.suite][args.task_id]
    observation, _ = env.reset(seed=[args.seed])
    observation = preprocess_observation(observation)
    task_text = list(env.call("task_description"))[0]
    observation["task"] = [task_text]
    env_pre, _ = config.get_env_processors()
    raw = {key: value.clone() for key, value in observation.items() if key.startswith("observation.images.")}
    processed = rename_batch_keys(env_pre(observation), rename_map)
    names = [type(step).__name__ for step in env_pre.steps]
    args.out_dir.mkdir(parents=True)
    files = []
    for key, tensor in raw.items():
        path = args.out_dir / f"raw_{key.split('.')[-1]}.png"
        save_png(tensor, path)
        files.append(path.name)
    policy_keys = {}
    for key, tensor in processed.items():
        if key.startswith("observation.images."):
            path = args.out_dir / f"policy_{key.split('.')[-1]}.png"
            save_png(tensor, path)
            files.append(path.name)
            policy_keys[key] = tensor_stats(tensor)
    env.close()
    preprocessor = "LiberoProcessorStep" if any(isinstance(step, LiberoProcessorStep) for step in env_pre.steps) else "+".join(names)
    record = {"suite": args.suite, "task_id": args.task_id, "task": task_text, "seed": args.seed, "env_preprocessor": preprocessor, "env_preprocessor_steps": names,
              "rename_map": rename_map, "policy_keys": policy_keys, "files": files}
    args.out.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"dumped": files, "keys": sorted(policy_keys)}))
    return 0


if __name__ == "__main__":
    import sys

    raise SystemExit(main(sys.argv[1:]))
