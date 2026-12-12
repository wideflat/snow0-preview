# Reproducing the LIBERO-X fine-tuning and evaluation

This is the path we took for `Snow0-Preview-LIBEROX`: start from the weights of `Snow0-Preview-base`, fine-tune on the LIBERO-X training data for 80,000 steps with the vision tower frozen,
keep the last checkpoint (the released weights), and evaluate it with LIBERO-X's own evaluation client against a policy server.
Common inputs (images, Florence-2 weights, base weights) are in `docs/REPRODUCE.md`; this file adds what is specific to LIBERO-X.

**Read first: "Verification status" at the end.** In short: the tools were not changed except for translation and one import path, and two checks were run from this repository (the paired comparisons, the policy loading);
**`scripts/eval_liberox.sh` has not been run from this repository, and `scripts/train_liberox.sh` only for 300 steps (see "Verification status").** They were written from the commands of the runs behind the model card.

**What you need:** one NVIDIA GPU with 48 GB for training (we used one L40S; 0.25 s/step, 5.6 h for 80,000 steps), any CUDA GPU with enough memory for the server plus 3 simulator clients for evaluation, Docker with the NVIDIA runtime,
about 100 GB of disk to download the LIBERO-X data and the same again for the converted copy, and 3.7 GB for each set of weights.

## Pinned inputs

| What | Where | Pin |
|---|---|---|
| Snow0-Preview-base (starting weights) | Hugging Face `wideflat/Snow0-Preview-base` | `model.safetensors` sha256 `ce9cbe26a4a2216a95948596490cbfb9001b19baeb5d5489e06e091969797b9f` |
| Snow0-Preview-LIBEROX (the result) | Hugging Face `wideflat/Snow0-Preview-LIBEROX` | `model.safetensors` sha256 `a64352053995d83a18b592f9ac863f5eeec714c8a73ef7efe9004b9f770f86bc` |
| LIBERO-X training data (LeRobot v2.1) | `meituan/LIBERO-X` (dataset) | revision `73053111f932d4dbaee995e3f06c2f42b3ad4adc`: 2,520 episodes, 889,277 frames, 428 task texts |
| LIBERO-X code, assets, task files and evaluation client | `https://github.com/meituan/LIBERO-X` | commit `f528726421c7211d8eb05fe48e9e5e2535ccc813` (cloned by `docker/Dockerfile.liberox`); `eval_template.py` sha256 `5ebd3224df0a4f350ffe1d2a3a2aa6e3574b779bf74a2cf08c78d0da3636a7f8` |
| Task counts of the full evaluation | the clone above | L1 600, L2 600, L3 600, L4 826 tasks; L5 = the 826 L4 tasks with 5 paraphrases (3,452 episodes at one episode per task) |

## 1. Build the images

```bash
docker build -f docker/Dockerfile.train   -t snow0-train   .      # the policy server and the training
docker build -f docker/Dockerfile.liberox -t snow0-liberox .      # LIBERO-X's client: Python 3.9, torch 1.11 (CPU), robosuite 1.4.0, mujoco 2.3.0
```

The client image is separate because LIBERO-X pins old libraries that cannot live in the training environment.

## 2. Get and convert the training data

```bash
python -m tools.liberox_convert fetch --destination <dir>/v21        # about 90-110 GB at the pinned revision; use a machine with a 500 GB disk
python -m tools.liberox_convert convert --source <dir>/v21 --destination <dir>/v30 --repo-id local/libero_x --expect full --report <dir>/convert_report.json
```

`convert` renames the columns (`image`, `wrist_image`, `state`, `actions` to `observation.images.image`, `observation.images.wrist_image`, `observation.state`, `action`), clips the actions to [-1, 1]
(0.99% of the frames have a translation component outside it, down to -20; LIBERO's simulator clips its input the same way, so the executed motion is unchanged), runs LeRobot's official v2.1 to v3.0 conversion and checks the counts. It refuses to overwrite.

## 3. Fine-tune from Snow0-Preview-base

```bash
scripts/train_liberox.sh <base-dir> <dir>/v30 <output-dir>        # inside the training image, as in docs/REPRODUCE.md section 3
```

80,000 steps, batch 32, seed 0, vision tower frozen (561,967,111 trained parameters), 224 x 224 from the first step. The released weights are `<output-dir>/checkpoints/080000/pretrained_model`.
Expected from our log (`results/liberox/finetune_timing_liberox.json`): 0.25 s/step, 20,154 s in total on one L40S. Check a saved checkpoint with the load test of `docs/REPRODUCE.md` section 3
(`tools.quickstart_check` needs the LIBERO-plus camera names; for this checkpoint use the keys `observation.images.image` and `observation.images.image2`, as in the model card's quick start).

## 4. Evaluate

```bash
scripts/eval_liberox.sh <model-dir> 080000 01 <out-dir> <hf-cache-dir>
```

It runs on the host and starts the containers itself: it patches LIBERO-X's `eval_template.py` with one logging change (`data/liberox_eval_template_steps.json`: records the step of the success; checked by sha256 before and after),
plans one episode per task, starts the server (`tools/liberox_serve.py`, which loads the checkpoint the way `lerobot-eval` does and speaks the websocket protocol of LIBERO-X's client), runs 3 clients in parallel waves and aggregates.
`01` is the first half (1,726 episodes, the numbers of the model card); `0123` is all 3,452. The settings of our runs: step limit 800, `--replan-steps 10` (the whole chunk of 10 actions is executed), 256 x 256 images, the template's default image flip (checked against a training episode),
server seed 0. The aggregation gives two views: success within 800 steps, and within 640 steps derived from the recorded success step. **The model card's by-level tables use the 800 view; the 500-episode check behind its curve used 640.**
The 500-episode check is a different, smaller plan (50 tasks per level for L1-L4 and 10 for L5, 2 or 10 episodes each, seed 0; initial positions drawn by the simulator): the same task lists for every model in the figure, the episodes not matched one by one.
It is not part of `scripts/eval_liberox.sh`; its summaries are in `results/liberox/check500/`.

## 5. Comparisons and results

`results/liberox/episodes/` has the per-episode outcomes (`SHA256SUMS` next to them): our model on the first half, and the three comparison models on all tasks. The paired comparisons of the model card are reproduced from them with:

```bash
python -m tools.liberox_paired --a results/liberox/episodes/p41d_liberox_half_080000.jsonl --b results/liberox/episodes/pi05_liberox_full_015000.jsonl --names p41d_half pi05 --view 800 --subset
```

(the same for `no_pretraining_liberox_full_080000` and `groot_n15_liberox_full_020000`; the outputs are in `results/liberox/paired/`). `p41d` is our internal name for this fine-tuned model. The standard errors come from the sampling of episodes only, not from training seeds.
The comparison models (π0.5, GR00T N1.5, SmolVLA) were fine-tuned and served by us with their own tools, which are not part of this release; only their per-episode results and summaries are. The SmolVLA run (8.2% after 100k steps) has not been traced to the model or to our set-up.

## Verification status

Run from this repository on 2026-12-11:
- **The paired comparisons** (`tools.liberox_paired`) reproduce, number for number, the records behind the model card from the per-episode files in `results/liberox/episodes/`.
- **The policy server's loader** (`tools.liberox_serve.load_served_policy`) loads the released weights on a CPU and reports the two cameras, the 256 x 256 images and the 8-dimensional state it expects. The server loop and the clients were not run.
- **The training script** (`scripts/train_liberox.sh`, with `--steps` and `--save_freq` changed to 300) ran on one L40S from this repository on 2026-12-11 on a converted copy of the data kept by us (1,177 files, 99,917,238,713 bytes): it wrote the step-300 checkpoint, `num_learnable_params=561967111`, about 0.25 s per step, and the checkpoint loads (`artifacts` record `release_verify_train2/rvt2_records` of our research repository, not in this release). The data conversion was not part of that run.
- **The ported tools** (`tools/liberox_*.py`, `docker/Dockerfile.liberox`) are the tools of our runs translated into English: a checker compared the code with comments, docstrings and string literals removed and the module names normalised, and found it identical. Two changes beyond translation: the report key `spec` became `tool`, and the policy imports of the server point to `snow0.policies` (the research code called the same package `vla_foundry.policies`; the files used here match the research ones except for options that are off by default and were added after our runs).

Not run from this repository: the 80,000-step run of `scripts/train_liberox.sh`, `scripts/eval_liberox.sh`, `tools.liberox_convert`, and the build of `docker/Dockerfile.liberox`. The runs behind the model card used the same commands from our research repository (with the old module names); the image was built from the same instructions.
Exact bit-for-bit reproduction on other hardware is not expected: one training seed, and the simulator draws initial positions for the 500-episode check.
