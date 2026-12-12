#!/usr/bin/env bash
# Evaluate one Snow0-Preview-LIBEROplus checkpoint on a block of LIBERO-plus tasks (one lerobot-eval call; one episode per task).
#
# Usage:   scripts/eval.sh <pretrained_model-dir> <suite> <task-ids> <output-dir>
#   <suite>      libero_spatial | libero_object | libero_goal | libero_10
#   <task-ids>   a comma-separated list of 0-based task ids inside that suite, e.g. 0,1,2   (see `python -m tools.eval_jobs`, which makes the full list of calls)
#   <output-dir> must not exist
#
# Run it inside the evaluation image (docker/Dockerfile.eval) with this repository and the benchmark's code on PYTHONPATH
# (PYTHONPATH=<this repo>:<LIBERO-plus checkout>, LIBERO_CONFIG_PATH=<the benchmark's config dir>, MUJOCO_GL=egl, PYOPENGL_PLATFORM=egl),
# one GPU. docs/REPRODUCE.md explains how the 700-task evaluation is cut into such calls and put back together.
# The success step of every episode is written, one JSON line each, to the file named by LIBERO_PLUS_EPISODES_JSONL.
#
# Camera names: the environment emits `observation.images.image` (third-person camera) and `observation.images.image2` (wrist camera), and the model
# (Snow0-Preview-LIBEROplus, saved from the base model's slots) declares inputs with exactly these names, so the rename map is EMPTY.
# (An empty map also makes lerobot compare the policy's and the environment's visual features itself. An older version of this script, for a model that declared
# `front` / `wrist`, mapped the names with `--rename_map`.) The checkpoint's saved preprocessor also accepts `front` / `wrist`, which is not used here.
# Settings of our runs: one episode per task, batch size 1, observations 256 x 256, n_action_steps 10 (the whole predicted chunk is executed),
# environment seed 7, LeRobot's default step limit per suite, mujoco 3.3.7. The result is counted with the step limits of the OpenVLA-OFT script
# (spatial 220, object 280, goal 300, libero_10 520) by `tools/eval_libero_plus.py summarize` and `tools/paired_s700_runs.py`.
set -euo pipefail
if [ "$#" -ne 4 ]; then echo "usage: $0 <pretrained_model-dir> <suite> <task-ids> <output-dir>" >&2; exit 2; fi
CKPT="$1"; SUITE="$2"; IDS="$3"; OUT_DIR="$4"
if [ -z "${LIBERO_PLUS_EPISODES_JSONL:-}" ]; then echo "set LIBERO_PLUS_EPISODES_JSONL to a new file path" >&2; exit 2; fi
if [ -e "$OUT_DIR" ]; then echo "output directory $OUT_DIR already exists" >&2; exit 2; fi
RENAME_MAP='{}'

python3 -m tools.eval_libero_plus_entry \
  "--policy.path=$CKPT" --policy.device=cuda --policy.n_action_steps=10 "--rename_map=$RENAME_MAP" \
  --env.type=libero_plus "--env.task=$SUITE" "--env.task_ids=[$IDS]" --env.observation_height=256 --env.observation_width=256 --env.max_parallel_tasks=1 \
  --eval.batch_size=1 --eval.n_episodes=1 --seed=7 "--output_dir=$OUT_DIR"
