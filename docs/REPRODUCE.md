# Reproducing the fine-tuning, the evaluation and the comparisons

This is the path we took for `Snow0-Preview-LIBEROplus`: start from the weights of `Snow0-Preview-base`, fine-tune on the public LIBERO-plus training data
with an 80,000-step schedule, keep the step-40,000 checkpoint (the released weights), and evaluate on a fixed 700-task subset of LIBERO-plus.
Where a step needs something we do not redistribute, we say where to get it and which revision.

**Read first: what was verified and what was not** (section "Verification status" at the end). In short: both images, `scripts/train.sh` (up to its first checkpoint), the evaluation of the released weights on the 700 tasks (`scripts/eval_plan.sh`) and the aggregation tools were run from this repository; the data conversion was run from an earlier version of it. **The pretraining of `Snow0-Preview-base` cannot be reproduced from this repository** (section 7).
We did **not** evaluate on the full 10,030-task benchmark.

**What you need:** an NVIDIA GPU with 48 GB for training (we used one L40S; the fine-tuning ran at 0.53 s/step: 21,785 s to step 40,000, 43,223 s to step 80,000), any CUDA GPU with enough memory for evaluation
(we used L4 and L40S machines), Docker with the NVIDIA runtime, about 8 GB (download) + 16 GB (converted) of disk for the training data, about 3.7 GB for the base weights, and about 25 GB for the evaluation image's assets.

## Pinned inputs

| What | Where | Pin |
|---|---|---|
| Snow0-Preview-base (starting weights) | Hugging Face `wideflat/Snow0-Preview-base` | `model.safetensors` sha256 `ce9cbe26a4a2216a95948596490cbfb9001b19baeb5d5489e06e091969797b9f` (checked by `tools/check_base_checkpoint.py`) |
| Florence-2-large (inside the base model; the saved configuration loads it first; not needed with `--policy.load_vlm_weights=false`, see section 3) | `microsoft/Florence-2-large` on Hugging Face | revision `21a599d414c4d928c9032694c424fb94458e3594`; `model.safetensors` sha256 `4f38ce741c6b71188fe2b3419a55e11917a8a7b321ae2e63c61da0191b0ebad7` |
| LIBERO-plus training data (LeRobot v2.1) | `Sylvest/libero_plus_lerobot` (dataset) | revision `22c57433fef692b5b9ecc0795344daac7fa867a5` |
| LIBERO-plus code and task table | `https://github.com/sylvestf/LIBERO-plus` | commit `4976dc30028e805ff8094b55501d532c48fec182`; `libero/libero/benchmark/task_classification.json` sha256 `faa87cce3e3ba434da01df7c77523a391b5f2912e4774330b0aa1be5f6a999e6` |
| LIBERO-plus assets | `Sylvest/LIBERO-plus` (dataset), file `assets.zip` | revision `dd2bd61b7d9a6fef1abc52d606e983b41886a149`; 6,395,849,578 bytes; sha256 `96764a4bfbdaea98d4411598caeab235458318fe0f549611b93d1a323027b3cf` |
| LeRobot | `https://github.com/huggingface/lerobot` | training image: commit `3f2c29ef7e44b1ddccbcda3b6a63939e53639e9e`; evaluation image: commit `b9cb121cb7d4e3e26ec5c906d08dda68d151ba52` |
| Python libraries (training image) | `docker/constraints.txt` | torch 2.11.0, transformers 5.5.4, numpy 2.2.6, mujoco 3.3.7 and so on |
| 700-task subset | `data/s700_seed0.json` | sha256 `c1e500f2808007e3abd499775317f66b900983d1e6aa48db0a27a0b4e9accf9d` |

**One local change to the benchmark code.** With NumPy 2 the fog perturbation fails (`np.float_` was removed). The evaluation image changes one line in
`libero/libero/envs/env_wrapper.py`: `dtype=np.float_` becomes `dtype=np.float64` (the same type in NumPy 1). `docker/Dockerfile.eval` does it with `sed` and checks that exactly one line changed.
We do not redistribute the benchmark's code, because its repository has no licence file.

## 1. Build the images

```bash
docker build -f docker/Dockerfile.train -t snow0-train .      # training (build context: this repository)
docker build -f docker/Dockerfile.eval  -t snow0-eval  .      # evaluation (clones LIBERO-plus at the pinned commit, fetches the assets and checks their sha256)
```

## 2. Get and convert the training data

LeRobot v2.1 data is converted to v3.0, which the trainer reads. Run inside the training image (or any environment with the pinned libraries):

```bash
python -m tools.liberoplus_convert fetch --destination <dir>/v21                        # about 7.85 GB, 43,048 files, at the pinned revision
python -m tools.liberoplus_convert check-source --root <dir>/v21 --report <dir>/check_source.json   # stops on any action outside [-1, 1], NaN or infinity
python -m tools.liberoplus_convert convert --source <dir>/v21 --work <dir>/work         # runs lerobot's official converter on a copy
python -m tools.liberoplus_convert verify --v30 <dir>/work/v30 --v21-copy <dir>/work/v30_old --report <dir>/verify.json
python -m tools.liberoplus_convert record --root <dir>/work/v30 --out <dir>/libero_plus_v30.sha256
```

Expected after conversion: 14,347 episodes, 2,238,036 frames, 40 tasks, 82 files, 15,832,114,442 bytes. `verify` decodes video frames from both versions by two separate paths and stops if they differ more than the thresholds in the tool.

## 3. Fine-tune from Snow0-Preview-base

Download the base repository (for example `huggingface-cli download wideflat/Snow0-Preview-base --local-dir <base-dir>`), then, inside the training image:

```bash
scripts/train.sh <base-dir> <dir>/work/v30 <output-dir>
```

The script first runs `tools/check_base_checkpoint.py` (sha256 of the base weights and the saved configuration, which the run inherits through `--policy.path`), then trains. See the header of `scripts/train.sh` for every argument and for what was changed from our run (only paths and the local dataset label).

The command we ran to check this on a fresh machine (from the root of this repository; `<dir>` as in section 2):

```bash
docker run --rm --gpus all --shm-size=16g -e MUJOCO_GL=egl -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e LEROBOT_VIDEO_DECODER_CACHE_SIZE=32 \
  -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/work -e HF_HOME=/hf -v <hf-cache-dir>:/hf -v "$PWD":/work:ro -v <base-dir>:/base:ro -v <dir>/work:/data -v <runs-dir>:/runs -w /work \
  --entrypoint bash snow0-train scripts/train.sh /base /data/v30 /runs/out
```

- **The run has an 80,000-step schedule** (`--steps=80000 --policy.schedule_steps=80000`); checkpoints are saved every 10,000 steps (we measured 10k, 20k, 40k, 60k and 80k).
- **The released weights are the step-40,000 checkpoint** (`<output-dir>/checkpoints/040000/pretrained_model`; `model.safetensors` sha256 `e7d7c2e36eed75d849730918cb710324e464ab1eb78625be90b1fb0dd81d0e25`).
  You can stop the run at 40,000 steps, but the learning-rate schedule is that of the 80,000-step run: stopping at 40k reproduces our 40k checkpoint, not a run scheduled for 40,000 steps. The saved weights are the EMA (decay 0.999) of the training weights.
- Expected from our log (`results/paired/finetune_timing_liberoplus.json`): `num_learnable_params=924801031` (all parameters; the vision tower is trained here although it was frozen in the pretraining), 0.53 s/step, 21,785 s to step 40,000, 43,223 s to step 80,000, on one L40S.
  Read the same figures from your own log with `python3 -m tools.train_timing --log <log>`; the loss curve with `python3 -m tools.loss_curve --log <log> --log-freq 100 --steps 80000 --output loss_curve.csv`.
- We trained one seed (0). Exact bit-for-bit reproduction on other hardware is not expected.
- Check a saved checkpoint with the load test: `PYTHONPATH=. python3 -m tools.quickstart_check <output-dir>/checkpoints/040000/pretrained_model`
  (CPU, random images; the shape, finiteness, determinism with a fixed sampler noise, the `front`/`wrist` keys and image dependence; it does not say whether the actions are good).
  Our record for the released weights is `results/paired/quickstart_check_40k.json`.

## 4. Evaluate on the 700-task subset

**4a. The task list.** `data/s700_seed0.json` is the 700-task subset (7 perturbation types x 100 tasks, seed 0; `[suite, task_index]` pairs, 0-based index inside the suite; sha256 above). It was made by
`python -m tools.eval_plan_700 plan --classification <task_classification.json> --per-dimension 100 --seed 0 --out s700_seed0.json` (the tool refuses to overwrite an existing output).
`data/s700_plan.json` is the same subset in the `plan.json` form that `tools/eval_jobs.py` and `tools/eval_libero_plus.py summarize` read; it is made from it by
`python -m tools.eval_task_list prepare --root . --list data/s700_seed0.json --sha256 c1e500f2808007e3abd499775317f66b900983d1e6aa48db0a27a0b4e9accf9d --out s700_plan.json`.
The tools refuse a plan whose `classification_sha256` differs from the pinned one.

**4b. Run all jobs and summarise.** `scripts/eval_plan.sh` does the whole evaluation of one checkpoint: it cuts the plan into jobs, runs them one after another with `scripts/eval.sh`, merges the per-episode files and counts.
The command we ran (from the root of this repository; `<model-dir>` is the downloaded `Snow0-Preview-LIBEROplus` repository or a `pretrained_model` folder of your own run; `<out-dir>/s700` must not exist):

```bash
docker run --rm --gpus all --shm-size=8g -e MUJOCO_GL=egl -e PYOPENGL_PLATFORM=egl -e PYTHONDONTWRITEBYTECODE=1 -e HF_HOME=/hf \
  -e PYTHONPATH=/work:/opt/libero-plus -e LIBERO_CONFIG_PATH=/opt/libero_plus_cfg \
  -v <hf-cache-dir>:/hf -v "$PWD":/work:ro -v <model-dir>:/ckpt:ro -v <out-dir>:/out -w /work --entrypoint bash snow0-eval \
  scripts/eval_plan.sh /ckpt data/s700_plan.json 040000 /opt/libero-plus/libero/libero/benchmark/task_classification.json /out/s700
```

The results are `<out-dir>/s700/merged.jsonl` (one line per task) and `<out-dir>/s700/summary.json`. On one L4 (AWS g6.xlarge) building the evaluation image took about 50 minutes and the 700 tasks about 3.6 hours.

**4c. What it runs.** One job = one checkpoint x one suite x up to 100 consecutive tasks = one `lerobot-eval` call (8 jobs per checkpoint for this subset; `tools/eval_jobs.py`).
The settings of our runs: one episode per task, batch size 1, observations 256 x 256, `n_action_steps` 10 (the whole predicted chunk is executed), environment seed 7, LeRobot's default step limits per suite (spatial 280, object 280, goal 300, libero_10 520), mujoco 3.3.7.
**The rename map is empty:** the environment's camera names (`observation.images.image`, `observation.images.image2`) are the names the model declares. `tools/eval_libero_plus_entry.py` wraps `lerobot-eval` and writes one line per episode with the step at which it succeeded.
To share one evaluation between machines, run the jobs yourself with `tools/eval_jobs.py --shard i/n` and join them with `tools/merge_eval_shards.py` (`collect`, then `merge`); the script shows the commands and the directory layout they expect.

**4d. Expect some variation between runs.** We re-ran the released weights from this repository on a fresh machine (2026-12-10): 596 of 700 successes (85.1%) where the tables say 605 (86.4%), counted with the evaluation script's limits; 665 of 700 tasks had the same outcome, 13 succeeded only in the re-run and 22 only in the published run.
We have not identified the cause of the difference. The per-task rows are in `results/rerun_public_code_040000/`. The tables keep the numbers of the original run.

`summarize` reports two figures from the same run: counted with the run's own step limit, and counted only for successes within the limits of the OpenVLA-OFT evaluation script (spatial 220, object 280, goal 300, libero_10 520).
**All tables in docs/RESULTS.md use the second one** (the evaluation script's limits). The per-episode files in `results/b80_s700_by_checkpoint/` (Snow0-Preview-LIBEROplus at 10k, 20k, 40k, 60k, 80k) and `results/no_pretraining_s700_by_checkpoint/` (the comparison model; weights not released) are in the form `merged.jsonl` has;
`summary_<step>.json` next to them is what `summarize` writes.

**The full 10,030-task benchmark was not run for these models.** `--plan all` of `tools/eval_jobs.py` and `tools/merge_eval_shards.py` would evaluate it; `tools/combine_eval_phases.py` joins results of an evaluation that was done in phases. We have not used them for this release.

## 5. Paired comparisons, timing and figures

`tools/paired_s700_runs.py` compares two evaluation runs task by task on the 700-task subset (2x2 counts, paired difference and standard error, sign test; reading `a_higher` / `b_higher` / `not_separable` at 1.96 paired standard errors).
`results/paired/SOURCES.md` lists every file in `results/paired/` with the command that makes it. For example, the released checkpoint against OFT+:

```bash
python -m tools.paired_s700_runs --a results/b80_s700_by_checkpoint/episodes_040000.jsonl --b results/oft_plus_s700/episodes.jsonl --names liberoplus_40k oft_plus \
    --task-list data/s700_seed0.json --classification <task_classification.json> --out paired_s700_oftplus_040000.json
```

reproduces `results/paired/paired_s700_oftplus_040000.json`. The same tool with `--b results/no_pretraining_s700_by_checkpoint/episodes_040000.jsonl` gives the comparison with the no-pretraining version, and `python -m tools.language_by_suite` the Language breakdown by suite.
The figures of docs/RESULTS.md are made from these records by `python -m tools.build_figures --records results/paired --step 040000 --timing results/paired/finetune_timing_liberoplus.json --out-dir <dir>` (SVG; the PNG files in `docs/assets/` were converted from them).

## 6. The OFT+ comparison (optional)

We ran the public OpenVLA-OFT+ LIBERO-plus checkpoint (`Sylvest/openvla-7b-oft-finetuned-libero-plus-mixdata`, revision `a85655ec…`) through the same harness on the 700-task subset (our run, not the authors'). The per-episode file is `results/oft_plus_s700/episodes.jsonl`.
The tools that run it are `tools/oft_*.py`. `results/oft_plus_s700/paired_oft_limit.json` is an older paired record from `tools/paired_s700.py`: **the no-pretraining version at 80k** against OFT+, with a total weighted by the benchmark's perturbation mix; it is not used in the README:

```bash
python -m tools.paired_s700 --classification <task_classification.json> --a results/no_pretraining_s700_by_checkpoint/episodes_080000.jsonl --b results/oft_plus_s700/episodes.jsonl --table oft_limit --out paired.json
```

Known limits of the comparison: our image preprocessing for OFT+ is a PIL port and is not pixel-identical to the upstream TensorFlow preprocessing
(mean absolute difference about 3.1 of 255; see `tools/oft_preproc_diff.py`), we used environment seed 7 where the upstream default is 0, and there is one episode per task.
The OFT+ authors' own reported figure (79.6 in total) is **their claim over the full benchmark, not our measurement**.

## 7. Pretraining of Snow0-Preview-base: not reproducible from this repository

We released the weights of Snow0-Preview-base (CC BY-NC 4.0) and describe how they were made on their model card, but **this repository does not contain what is needed to repeat the pretraining**, and we have not written a `scripts/pretrain.sh` for it:
the conversion of BridgeData V2 and DROID (RLDS) to LeRobot format, the mixing of the two sources with the per-source action rescaling, and the mixed-dataset training entry are not included here.
We did not want to give you a command line that we have not been able to check against the files in this tree. What the model card states (and what you would have to rebuild): 80,000 steps at batch 32 (one pass over 2,571,203 frames: BridgeData V2 24,147 episodes / 863,694 frames and DROID 6,275 episodes / 1,707,509 frames), seed 0,
images at 112 x 112 for the first 53,334 steps and 224 x 224 for the rest, vision tower and projection bridge frozen, the same optimiser and learning rates as in `scripts/train.sh`, 4.14 h on one L40S.
The weights are the supported starting point; the pretraining is described, not offered as a reproducible step.

## What we did not check

- Training with a different seed, or on different hardware, was not run. The 40k and 80k results are one seed.
- We could not check whether training and evaluation instances overlap (the LIBERO-plus evaluation tasks are perturbed variants of the training tasks), so the scores measure robustness to perturbations of seen tasks.
- We did not evaluate on the full 10,030-task benchmark.
- The no-pretraining version cannot be re-run from released files (its weights are not released); only its per-task results are here.

## Verification status

Four levels. Please read them separately.

**A. Verified end to end in an earlier release verification of this tree** (two fresh Linux machines with one NVIDIA L40S each, Docker, nothing from our working repository on them; only this tree and the public inputs above). That verification was done with the weights of the
no-pretraining version (the model started from Florence-2-large), **before the tree was changed to the present release**. What it covered and what has not changed since:
- Both images built from `docker/Dockerfile.train` and `docker/Dockerfile.eval`; the training image's installed libraries match `docker/constraints.txt` (155 pins, no mismatch, none missing). (The build found a missing `timm` line, fixed in this tree.)
- The data steps of section 2 gave the numbers stated there: 14,347 episodes, 2,238,036 frames, 40 tasks, 82 files, 15,832,114,442 bytes; `verify` passed (worst pixel difference between the two decoding paths 3e-8, limit 0.0118).
- The previous `scripts/eval.sh` (which mapped the environment's camera names to `front` / `wrist` for that model) ran 18 tasks with those weights; all 18 succeeded as in our results, with the success step identical in 11 episodes and within 4 steps in the other 7.
- The previous `scripts/train.sh` (training from Florence-2-large, a different script) ran for 20 minutes and was stopped by us: 0.53 s per step, `num_learnable_params=924801031`.
- The aggregation tools `tools.eval_plan_700` and `tools.eval_jobs` reproduced `data/s700_seed0.json` and the job list; `tools/paired_s700.py` reproduced `results/oft_plus_s700/paired_oft_limit.json`.

**B. Run for this update, on one Mac (CPU, no GPU, no Docker) with local copies of the inputs** (not a clean machine):
- `tools/paired_s700_runs.py` was run from this tree on the per-episode files in `results/` and wrote records identical to every `results/paired/paired_s700_*.json` (apart from the normalised paths and run names described in `results/paired/SOURCES.md`); `tools/language_by_suite.py` reproduced `language_by_suite.json` (with renamed keys).
- `tools/eval_libero_plus.py summarize` on `results/b80_s700_by_checkpoint/episodes_040000.jsonl` with `data/s700_plan.json` reproduced `summary_040000.json`; `tools/eval_task_list.py prepare` reproduced `data/s700_plan.json`; `tools/eval_jobs.py` on that plan gave 8 jobs for one checkpoint.
- `tools/paired_s700.py` (the older tool of section 6), run with Python 3.11 on the moved per-episode file, reproduced `results/oft_plus_s700/paired_oft_limit.json` except for the last digit of one floating-point value (`81.5741774675972` against `81.57417746759721`);
  the earlier Linux verification (level A) reproduced it exactly, and the likely cause is that Python 3.12 sums floats with a compensated algorithm (`sum()`), which we did not confirm.
- `tools/build_figures.py` reproduced the three SVG figures of the model card byte for byte.
- `tools/train_timing.py` reproduced both `results/paired/finetune_timing_*.json` from the two training logs (the logs are not in this repository; their sha256 are in `results/paired/SOURCES.md`).
- `tools/quickstart_check.py` on the released step-40,000 weights (sha256 above) gave the numbers in `results/paired/quickstart_check_40k.json`.
- `tools/check_base_checkpoint.py` accepted the saved configuration of Snow0-Preview-base and rejected eight single-setting changes of it; its sha256 check failed on a dummy file, as it should (the real base weights are covered in level C).

**C. Fine-tuning and evaluation, run from this tree on fresh Linux machines** (2026-12-10; Docker, only this tree on them).

Fine-tuning (one NVIDIA L40S):
- The training image built from `docker/Dockerfile.train`.
- `scripts/train.sh`, unchanged, with the Snow0-Preview-base weights (sha256 above; `tools/check_base_checkpoint.py` accepted them), ran until it had written the 10,000-step checkpoint, and we stopped it there.
  The data was our converted copy of the section 2 output (every file checked against its sha256), not converted again on that machine.
- Compared with the run that produced the released weights: `num_learnable_params=924801031`; mean loss over steps 5,100 to 10,000 was 0.1151 in both (ratio 0.999); the saved `config.json` differed from the released one only in `pretrained_path`.
  We had set these checks before the run (loss ratio within 0.9 to 1.1).
- `tools/quickstart_check.py` passed on that 10,000-step checkpoint. Its success rate was not measured.
- **Without Florence-2-large** (2026-12-11, one L40S, a second run of the same kind): `scripts/train.sh` with three changes only (`--steps=1000`, `--save_freq=1000`, and `--policy.load_vlm_weights=false`; the learning-rate schedule still spans 80,000 steps), offline, with an empty Hugging Face cache and the base files as published (no `train_config.json`). It wrote the 1,000-step checkpoint, `num_learnable_params=924801031`, no Florence-2 file appeared in the cache, and the mean loss over steps 100 to 1,000 was 0.1597 against 0.1599 for the run above (ratio 0.999; checks set before the run). The checkpoint loads offline from an empty cache. On a CPU, the weights built with and without the flag are identical, tensor for tensor, so the two ways start fine-tuning from the same state.

Evaluation (one NVIDIA L4):
- The evaluation image built from `docker/Dockerfile.eval`.
- `scripts/eval_plan.sh` (which calls `scripts/eval.sh` once per job) ran the released step-40,000 weights (sha256 above) on all 700 tasks without errors.
- Checks set before the run: the same outcome as our published rows on at least 630 of 700 tasks, and a success rate within 2.5 points of 86.4. Result: 665 tasks and 85.1% (section 4d).

**D. Not run from this tree (unverified):**
- The data conversion was verified only as in level A, before this update.
- Training beyond 10,000 steps from this tree, and the whole path in one go (data conversion, training to 40,000 steps, evaluation of that checkpoint), have not been run.
- Loading the model from the Hugging Face repositories was tested on one Mac (CPU, empty cache, 2026-12-10, while they were still private): the quick start of both model cards ran. The evaluation above used a copy of the same files.
