"""Entry point that launches `lerobot-train` with `--policy.path` (fine-tuning starting from pretrained weights).

Why it is needed: `--policy.discover_packages_path=snow0.policies` (loads the plugin that registers the policy config), when passed together with `--policy.path`, fails in lerobot's config re-parsing stage with
`unrecognized arguments: --discover_packages_path=...` (found in a CPU dry run on 2026-10-17). So the plugin (`snow0.policies`) is **loaded explicitly first** (`load_plugin`),
and then lerobot's own `main()` is called.
Usage: `python -m tools.lerobot_train_pretrained --policy.path=<pretrained_model> <other lerobot-train arguments>` (do not pass `--policy.discover_packages_path`).
"""

from __future__ import annotations

from lerobot.configs.parser import load_plugin
from lerobot.scripts import lerobot_train

from tools import drop_last_loader

load_plugin("snow0.policies")      # Same effect as `--policy.discover_packages_path=snow0.policies` (registers the policy config `flower_flow` with lerobot)

if __name__ == "__main__":
    drop_last_loader.install()          # Drop the leftover partial batch (after one full pass over the data, the leftover goes through the non-compiled path and can run out of CUDA memory)
    lerobot_train.main()
