"""Load test of a saved Snow0-Preview-LIBEROplus checkpoint with the model card's quick start (CPU, random images), plus a check that the camera keys are used.

The checkpoint's `config.json` declares the camera inputs as `observation.images.image` / `observation.images.image2` (the names of Snow0-Preview-base).
The saved preprocessor (`policy_preprocessor.json`) renames `observation.images.front` / `.wrist` to those. A check for "shape (1, 7) and finite" alone
cannot tell a working quick start from one whose cameras are silently ignored, so this tool also checks (with the sampler noise fixed by `policy.reseed()`):
  1. the same input gives the same action;
  2. the front/wrist keys give exactly the action of the declared keys (the saved rename works);
  3. a different pair of images gives a different action (the images are used).
It does not test whether the actions are good. The input is random, so it says nothing about behaviour in the simulator.

  cd <this repository> && PYTHONPATH=. python3 -m tools.quickstart_check <pretrained_model dir or Hugging Face repo id>

Prints one JSON line. Exits non-zero if an expectation fails (no fallback). Needs the pinned libraries of `docker/Dockerfile.train` (lerobot, torch).
"""

from __future__ import annotations

import dataclasses
import json
import sys
from collections.abc import Sequence

import torch
from lerobot.configs.parser import load_plugin
from lerobot.configs.policies import PreTrainedConfig
from lerobot.processor import PolicyProcessorPipeline

DECLARED_CAMERAS = ["observation.images.image", "observation.images.image2"]
SAME_INPUT_TOLERANCE = 1e-5
IMAGE_SENSITIVITY_MINIMUM = 1e-4


def main(argv: Sequence[str]) -> int:
    if len(argv) != 1:
        raise SystemExit("usage: python3 -m tools.quickstart_check <pretrained_model dir or Hugging Face repo id>")
    repo = argv[0]
    load_plugin("snow0.policies")
    from snow0.policies import modeling_flower_flow as m

    cfg = dataclasses.replace(PreTrainedConfig.from_pretrained(repo), device="cpu", compile_mode="none")
    declared = sorted(k for k in cfg.input_features if k.startswith("observation.images."))
    if declared != DECLARED_CAMERAS:
        raise SystemExit(f"declared cameras {declared}, expected {DECLARED_CAMERAS}")
    policy = m.FlowerFlowPolicy.from_pretrained(repo, config=cfg)
    policy.train(False)                                # inference mode
    pre = PolicyProcessorPipeline.from_pretrained(repo, config_filename="policy_preprocessor.json", overrides={"device_processor": {"device": "cpu"}})

    def act(front_key: str, wrist_key: str, seed: int) -> torch.Tensor:
        g = torch.Generator().manual_seed(seed)
        batch = {front_key: torch.rand(3, 256, 256, generator=g), wrist_key: torch.rand(3, 256, 256, generator=g),
                 "observation.state": torch.zeros(8), "task": "pick up the black bowl"}
        policy.reset()
        policy.reseed()  # the sampler's noise comes from the policy's own generator (not the global RNG); rebuild it so only the inputs differ
        with torch.no_grad():
            return policy.select_action(pre(batch))

    a = act("observation.images.image", "observation.images.image2", 1)
    a_again = act("observation.images.image", "observation.images.image2", 1)
    a_other_images = act("observation.images.image", "observation.images.image2", 2)
    a_front_wrist_keys = act("observation.images.front", "observation.images.wrist", 1)
    out = {
        "shape": list(a.shape), "finite": bool(torch.isfinite(a).all()), "min": float(a.min()), "max": float(a.max()),
        "same_input_max_abs_diff": float((a - a_again).abs().max()),
        "other_images_max_abs_diff": float((a - a_other_images).abs().max()),
        "front_wrist_keys_max_abs_diff": float((a - a_front_wrist_keys).abs().max()),
    }
    print(json.dumps(out))
    if tuple(a.shape) != (1, 7) or not out["finite"]:
        raise SystemExit("the action is not a finite array of shape (1, 7)")
    if out["same_input_max_abs_diff"] >= SAME_INPUT_TOLERANCE:
        raise SystemExit("the same input gives different actions: the noise is not fixed, so the other checks mean nothing")
    if out["front_wrist_keys_max_abs_diff"] >= SAME_INPUT_TOLERANCE:
        raise SystemExit("front/wrist keys do not give the action of the declared keys: the saved rename does not work")
    if out["other_images_max_abs_diff"] <= IMAGE_SENSITIVITY_MINIMUM:
        raise SystemExit("the action does not depend on the images")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
