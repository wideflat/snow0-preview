# snow0-preview

The code to run and fine-tune the **Snow0-Preview** vision-language-action models: lightweight (925M-parameter) robot policies built on Florence-2-large, with a flow-matching action head. They run on one GPU. The weights are on Hugging Face; this repository has the policy code that loads them, the fine-tuning and evaluation commands, and our measured results.

| Model | What it is | Use it for |
|---|---|---|
| [Snow0-Preview-base](https://huggingface.co/wideflat/Snow0-Preview-base) | Pretrained for 80,000 steps on BridgeData V2 and DROID (4.1 h on one NVIDIA L40S) | **A starting point for fine-tuning on your own robot and data** |
| [Snow0-Preview-LIBEROplus](https://huggingface.co/wideflat/Snow0-Preview-LIBEROplus) | The base, fine-tuned on [LIBERO-plus](https://github.com/sylvestf/LIBERO-plus) (all parameters trained). The released weights are the step-40,000 checkpoint of an 80,000-step schedule | LIBERO-plus, or as a fine-tuning start for LIBERO-like tasks |
| [Snow0-Preview-LIBEROX](https://huggingface.co/wideflat/Snow0-Preview-LIBEROX) | The base, fine-tuned on [LIBERO-X](https://github.com/meituan/LIBERO-X) (vision tower frozen). The released weights are the step-80,000 checkpoint, the end of the schedule | LIBERO-X |

All three weights are released under CC BY-NC 4.0.

## Quick start

Clone this repository, install the pinned versions (`lerobot` 0.6.2, `torch` 2.11.0, `transformers` 5.5.4; constraints and Docker images are in `docker/`), and run from the repository root (`PYTHONPATH=.`):

```python
import dataclasses, torch
from lerobot.configs.parser import load_plugin
from lerobot.configs.policies import PreTrainedConfig
from lerobot.processor import PolicyProcessorPipeline

load_plugin("snow0.policies")                      # registers the policy class
from snow0.policies import modeling_flower_flow as m

repo = "wideflat/Snow0-Preview-base"               # or Snow0-Preview-LIBEROplus / Snow0-Preview-LIBEROX
cfg = dataclasses.replace(PreTrainedConfig.from_pretrained(repo), device="cpu", compile_mode="none",
                          load_vlm_weights=False,       # use this repository's weights only
                          camera_presence="declared")   # the base's saved config says "batch", which needs an extra input
policy = m.FlowerFlowPolicy.from_pretrained(repo, config=cfg)
policy.train(False)                                # inference mode
pre = PolicyProcessorPipeline.from_pretrained(
    repo, config_filename="policy_preprocessor.json", overrides={"device_processor": {"device": "cpu"}})

batch = {"observation.images.image": torch.rand(3, 256, 256),    # third-person camera
         "observation.images.image2": torch.rand(3, 256, 256),   # wrist camera
         "observation.state": torch.zeros(8),                    # not used by the model
         "task": "put the bowl on the plate"}
with torch.no_grad():
    action = policy.select_action(pre(batch))                    # shape (1, 7), values in [-1, 1]
```

The model takes two camera images and a language instruction (the robot state is not used), and returns a chunk of 10 actions, each a 7-dimensional end-effector delta plus gripper in [−1, 1]. Each model's card on Hugging Face has the details for that model.

## Faster inference (optional)

Available from `v0.2.0`. Two options, both off by default. Neither changes training or the released weights.

- `compile_model=true`: inference runs the flow transformer, the language encoder and the vision tower through `torch.compile` with CUDA Graphs.
- `inference_dtype=bfloat16`: inference runs in bf16. It is for inference only; for training use `--accelerator.mixed_precision`.

With `lerobot-eval`, add to the command (with the released weights nothing else is needed; `scripts/eval.sh` takes no extra arguments, so add them to the call inside it):

```
--policy.compile_model=true --policy.inference_dtype=bfloat16
```

In Python, change the `cfg` of the Quick start. `compile_model` needs `compile_mode="reduce-overhead"`; with the Quick start's `"none"` it raises an error:

```python
cfg = dataclasses.replace(PreTrainedConfig.from_pretrained(repo), device="cuda",
                          load_vlm_weights=False, camera_presence="declared",
                          compile_mode="reduce-overhead", compile_model=True, inference_dtype="bfloat16")
# and in the preprocessor: overrides={"device_processor": {"device": "cuda"}}
```

Measured with Snow0-Preview-LIBEROplus on one NVIDIA L4, batch size 1, two cameras, in the evaluation image (`docker/Dockerfile.eval`). One call returns 10 actions; the time includes preprocessing, not camera capture or the environment.

| Setting | One call (median) | First call in a new process | GPU memory reserved by PyTorch (peak after loading) | Largest action difference from the default (actions are in [−1, 1]) |
|---|---|---|---|---|
| default (float32) | 135 ms | about 2 s | 3.8 GiB | — |
| `compile_model` | 95 ms | about 67 s | 4.0 GiB | 0.000008 |
| `compile_model` + `bfloat16` | 30 ms | about 66 s | 3.6 GiB | 0.0065 |

The action differences are from 4 observations.

Before you use it:

- **The first call compiles and takes about a minute, in every new process.** Call the policy once before you start a robot. A different batch size compiles again (the camera resolution does not matter; images are resized first).
- **Success rate.** With both options Snow0-Preview-LIBEROplus solved 594 of 700 LIBERO-plus tasks (84.9%), against 596 (85.1%) with the default, in one run each on the same tasks (`results/paired/paired_s700_compile_bf16_vs_default.json`). A difference below about 2.5 points cannot be seen with this measurement. We did not measure the success rate of `compile_model` alone, or of either option with Snow0-Preview-base or Snow0-Preview-LIBEROX.
- **A simulator evaluation gets only a little faster.** The 700 tasks took 3 h 12 min with both options and 3 h 34 min with the default (one run each, on different machines): most of that time is the simulator.
- **Only the L4 was measured.** We have not measured laptop or other GPUs, a real robot, or Windows.

## Fine-tune on your own data

`scripts/train.sh` is the command we used for LIBERO-plus (batch 32, 80,000 steps, one 48 GB GPU such as an L40S):

```
scripts/train.sh <Snow0-Preview-base files> <converted dataset> <output dir>
```

For your own robot, copy it and change:

- the dataset (`--dataset.root`): a LeRobot v3.0 dataset with 7-dimensional end-effector delta actions in [−1, 1];
- `--rename_map`: from your camera names to `observation.images.image` (third-person) and `observation.images.image2` (wrist).

Keep the other flags. Also:

- By default, training first loads the original Florence-2-large weights (about 1.4 GB, from Hugging Face), and the base weights then replace them. Add `--policy.load_vlm_weights=false` to the training command to skip that download. We trained 1,000 steps this way, offline with an empty cache, and the loss matched the default to within 0.2%.
- A different action dimension needs a new output layer, which we have not tested.
- `scripts/train_liberox.sh` is the LIBERO-X version. The settings that matter are in `docs/REPRODUCE.md` and the base model's card.

## Results

On a 700-task subset of LIBERO-plus, Snow0-Preview-LIBEROplus scores 86.4%, against 82.7% for OpenVLA-OFT+ (7B), run by us through the same harness; on LIBERO-X, Snow0-Preview-LIBEROX scores 37.6% on average over five levels, against 39.5% for π0.5 and 39.0% for GR00T N1.5 (both fine-tuned by us). The tables, the training curves, the per-perturbation and per-level results, and what these numbers do not show are in **[docs/RESULTS.md](docs/RESULTS.md)**. Every number there comes from the code in this repository; the per-episode result files are in `results/`.

## What is in this repository

| Path | What |
|---|---|
| `snow0/policies/` | The policy (`flower_flow`): Florence-2 encoder side, FLOWER-style flow transformer, EMA, processors. Registered as a LeRobot plugin (`snow0.policies`) |
| `tools/` | Data conversion, training entry, evaluation entry, task lists, aggregation, the paired comparison (`paired_s700_runs`), the OFT+ comparison (`oft_*`), the figure builder (`build_figures`), the load test (`quickstart_check`), the base-checkpoint check (`check_base_checkpoint`), the timing reader (`train_timing`), and the environment assertion run by the training image (`check_env`) |
| `scripts/train.sh`, `scripts/eval.sh`, `scripts/eval_plan.sh` | The LIBERO-plus fine-tuning command, one evaluation call, and the whole evaluation of a checkpoint on a task list |
| `scripts/train_liberox.sh`, `scripts/eval_liberox.sh` | The LIBERO-X fine-tuning command, and the LIBERO-X evaluation (policy server + LIBERO-X's own client; `tools/liberox_*.py`, `docker/Dockerfile.liberox`) |
| `docker/` | The two images (training, evaluation) and the pinned Python libraries |
| `data/` | Our own task lists: the 700-task subset (task numbers only) and the same subset as a plan file |
| `results/` | Per-episode results and summaries behind the tables in `docs/RESULTS.md`: `liberox/` (LIBERO-X: per-episode files, paired comparisons, the 500-episode check, timing), `b80_s700_by_checkpoint/` (Snow0-Preview-LIBEROplus, five checkpoints), `no_pretraining_s700_by_checkpoint/` (the comparison model), `oft_plus_s700/`, `rerun_public_code_040000/` (a re-run of the released weights from this repository, 85.1%; `docs/REPRODUCE.md` section 4d), `rerun_compile_bf16_040000/` (the same weights with `compile_model` and `bfloat16`, 84.9%; see Faster inference), and `paired/` (paired comparisons, timing, load-test records; `paired/SOURCES.md` says how each is made) |
| `docs/REPRODUCE.md`, `docs/REPRODUCE_LIBEROX.md` | Step-by-step reproduction (LIBERO-plus; LIBERO-X), pinned inputs, what was verified and what was not |
| `docs/LICENSES.md`, `NOTICE` | Licences, open questions and third-party notices (including the BridgeData V2 and DROID attributions) |
| `docs/RESULTS.md`, `docs/assets/` | The results tables and their two figures |

**Not in this repository:** the LIBERO-plus code and task table (no licence file in its repository; we give the commit and checksums), the LIBERO-X code and assets (`docker/Dockerfile.liberox` clones them at a pinned commit), the training data, the OFT+ weights, the weights of the no-pretraining version, the pretraining pipeline of Snow0-Preview-base, and any test suite.

## Licence

Code: Apache-2.0 (`LICENSE`); third-party notices in `NOTICE`. Result files: Apache-2.0. Model weights: Snow0-Preview-base, Snow0-Preview-LIBEROplus and Snow0-Preview-LIBEROX CC BY-NC 4.0, for reasons we could not resolve upstream; see `docs/LICENSES.md`. This is not legal advice.
Copyright 2026 Kohei Kudo.

## Citation

See `CITATION.cff`. Please also cite Florence-2, FLOWER, BridgeData V2, DROID, LIBERO, LIBERO-plus and LIBERO-X, whose work this builds on.

## Contact

Please open an issue in this repository. No email address is published.
