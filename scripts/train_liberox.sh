#!/usr/bin/env bash
# Fine-tune Snow0-Preview-base on LIBERO-X: the run behind Snow0-Preview-LIBEROX (one seed, vision tower and bridge frozen, 80,000 steps).
#
# Usage:   scripts/train_liberox.sh <base-model-dir> <converted-dataset-root> <output-dir>
#   <base-model-dir>          the files of Snow0-Preview-base (config.json, model.safetensors, ...), e.g. a download of the Hugging Face repository
#                             `wideflat/Snow0-Preview-base`. Checked before training (sha256 of the weights and the saved configuration).
#   <converted-dataset-root>  the LeRobot v3.0 dataset made by `python -m tools.liberox_convert convert` (see docs/REPRODUCE_LIBEROX.md, step 2)
#   <output-dir>              must not exist; lerobot-train refuses an existing output directory
#
# Run it inside the training image (docker/Dockerfile.train) with this repository on PYTHONPATH, one GPU with 48 GB (we used one NVIDIA L40S).
#
# THE RELEASED WEIGHTS are the step-80,000 checkpoint, the end of the schedule (`<output-dir>/checkpoints/080000/pretrained_model`).
#
# These are the arguments of the run that produced the released weights. Only environment-specific values were edited:
#   - `--policy.path`: the run read the base weights from a local directory of its machine; here it is the first argument.
#   - `--dataset.repo_id`: `local/libero_x` is only a name for a local directory (the same label as in our run).
#   - `--output_dir`: the third argument. The saved config therefore records a different `pretrained_path` than the released one.
#   - `--save_freq`: our run saved every 5,000 steps (to measure 10k, 20k, 40k, 60k and 80k, and a few more); here it is 10,000 to save disk.
#     It changes which checkpoints are written, not the training.
# Environment of the run: docker --gpus all --shm-size=16g with MUJOCO_GL=egl, PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True and a video decoder cache
# of 32 (LEROBOT_VIDEO_DECODER_CACHE_SIZE=32; it changes memory use only). The saved base configuration has `load_vlm_weights=true`, so building the model loads the
# pinned Florence-2-large weights (revision 21a599d4..., see docs/REPRODUCE.md) before the base weights replace them; they must be reachable (cache or network).
#
# Camera names: the converted dataset calls the cameras `image` and `wrist_image` (`observation.images.image`, `observation.images.wrist_image`); the base model's
# slots are `observation.images.image` (third-person) and `observation.images.image2` (wrist), a third slot stays empty. `--rename_map` maps the wrist camera to its slot.
# Inherited from the base configuration (not on the command line; checked by tools/check_base_checkpoint.py): camera_slots, shift_pads, image_size=224,
# compile_mode=reduce-overhead, optimizer_fused, tokenizer_max_length=77, pad_language_to=max_length, dit_dim=1024, n_layers=18, state_mode=none.
# Overridden against the base configuration: freeze_vision_tower=true (the vision tower and the bridge stay at their Florence-2-large values, as in the pretraining),
# warmup_steps=0 (the base's 112-pixel phase is not repeated; 224 pixels from the first step), camera_presence=declared.
# Other hyper-parameters (learning rates 2e-5 language side and 1e-4 action side, AdamW betas 0.9/0.95, weight decay 0.05, gradient clip 10, EMA 0.999,
# three-stage schedule 5% / 10% / 85%) are the defaults of snow0/policies/configuration_flower_flow.py and the base configuration; the saved config.json of the released model lists all of them.
#
# Expected (from our run's log, `results/liberox/finetune_timing_liberox.json`): num_learnable_params=561967111 (the language encoder and the action expert);
# 0.25 s/step; 20,154 s (5.6 h) to step 80,000 including data loading and compilation, on one L40S. The saved weights are the EMA of the training weights.
# To check the loss curve afterwards:    python3 -m tools.loss_curve --log <log file> --log-freq 100 --steps 80000 --output loss_curve.csv
set -euo pipefail
if [ "$#" -ne 3 ]; then echo "usage: $0 <base-model-dir> <converted-dataset-root> <output-dir>" >&2; exit 2; fi
BASE_DIR="$1"
DATA_ROOT="$2"
OUT_DIR="$3"
if [ ! -d "$BASE_DIR" ]; then echo "base model directory $BASE_DIR does not exist" >&2; exit 2; fi
if [ ! -d "$DATA_ROOT" ]; then echo "dataset root $DATA_ROOT does not exist" >&2; exit 2; fi
if [ -e "$OUT_DIR" ]; then echo "output directory $OUT_DIR already exists" >&2; exit 2; fi

python3 -m tools.check_base_checkpoint --dir "$BASE_DIR"

python3 -m tools.lerobot_train_pretrained \
  "--policy.path=$BASE_DIR" --policy.push_to_hub=false --policy.freeze_vision_tower=true \
  --policy.camera_presence=declared --policy.warmup_steps=0 \
  --dataset.repo_id=local/libero_x --dataset.root="$DATA_ROOT" \
  '--rename_map={"observation.images.wrist_image": "observation.images.image2"}' \
  --batch_size=32 --steps=80000 --policy.schedule_steps=80000 --log_freq=100 --seed=0 --save_freq=10000 --num_workers=2 \
  --accelerator.mixed_precision=bf16 \
  "--output_dir=$OUT_DIR"
# Checkpoints appear under <output-dir>/checkpoints/<step>/pretrained_model. The released weights are step 080000.
