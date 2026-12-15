# Where the files in `results/paired/` come from

Everything here is an aggregate of the per-episode files in `results/` and of two training logs. There is no measurement in this directory that is not
derived from those. All commands run from the repository root; `<classification>` is LIBERO-plus's `task_classification.json`
(commit `4976dc3`, sha256 `faa87cce3e3ba434da01df7c77523a391b5f2912e4774330b0aa1be5f6a999e6`; not stored here, see `docs/REPRODUCE.md`).

"This model" below is `Snow0-Preview-LIBEROplus`; "no-pretraining version" is the model we trained with the same recipe from Florence-2-large with a random action side
(not released). Names of the runs inside the JSON files: `liberoplus_<k>k` = this model's checkpoint at step k thousand, `no_pretraining_<k>k` = the other model.

| File | What it is | How to make it again |
|---|---|---|
| `paired_s700_<step>.json` (steps 010000, 020000, 040000, 060000, 080000) | This model against the no-pretraining version at the same step, on the same 700 tasks (2x2 counts, paired difference and standard error, sign test, per perturbation and total) | `python3 -m tools.paired_s700_runs --a results/b80_s700_by_checkpoint/episodes_<step>.jsonl --b results/no_pretraining_s700_by_checkpoint/episodes_<step>.jsonl --names liberoplus_<k>k no_pretraining_<k>k --task-list data/s700_seed0.json --classification <classification> --out paired_s700_<step>.json` |
| `paired_s700_oftplus_<step>.json` | This model at that step against OFT+ (our run), same tasks | the same, with `--b results/oft_plus_s700/episodes.jsonl --names liberoplus_<k>k oft_plus` |
| `paired_s700_liberoplus_80k_vs_40k.json` | The step-80,000 checkpoint against the released step-40,000 checkpoint of this model (the check behind the choice of 40k) | `--a results/b80_s700_by_checkpoint/episodes_080000.jsonl --b results/b80_s700_by_checkpoint/episodes_040000.jsonl --names liberoplus_80k liberoplus_40k` |
| `paired_s700_compile_bf16_vs_default.json` | The released weights with `compile_model=true` and `inference_dtype=bfloat16` against the re-run with the default settings, same tasks (both are re-runs, not the run behind the tables) | `--a results/rerun_compile_bf16_040000/episodes_040000.jsonl --b results/rerun_public_code_040000/episodes_040000.jsonl --names compile_bf16 default` |
| `language_by_suite.json` | The 100 Language tasks split by LIBERO suite: tasks only this model solved vs only the no-pretraining version solved, per checkpoint (descriptive) | `python3 -m tools.language_by_suite --classification <classification> --task-list data/s700_seed0.json --this-dir results/b80_s700_by_checkpoint --other-dir results/no_pretraining_s700_by_checkpoint --out language_by_suite.json` |
| `finetune_timing_liberoplus.json` | Training elapsed time of the fine-tuning run of this model at each saved checkpoint (10k 1.58 h, 20k 3.07 h, 40k 6.05 h, 60k 9.03 h, 80k 12.01 h = 43,223 s; 0.53 s/step; one L40S) | `python3 -m tools.train_timing --log <finetune.log>`. The log we used is not in this repository: 6,608,542 bytes, sha256 `82142d0ab24334033691fdd3cdb93b597b40badab5c954beafe0ce9b7cc326ce` |
| `finetune_timing_no_pretraining.json` | The same for the no-pretraining version (80k = 42,848 s; 0.53 s/step) | the same; log of 6,606,105 bytes, sha256 `65452a890c4bd995365eb12e8b9d6ec70d01c93df0f13ab18542fa9953b5621c` |
| `quickstart_check_40k.json`, `quickstart_check_80k.json` | Records of the load test (`tools/quickstart_check.py`) on the step-40,000 (released) and step-80,000 weights: random images, CPU | `PYTHONPATH=. python3 -m tools.quickstart_check <pretrained_model>` |

Notes.

* **In the paired records, the paths and names were normalised for this release** (the file paths of the inputs are the paths in this repository; the run names are the
  ones above). The numbers and the input sha256 values are exactly those produced by the tool; the tool, run again on the files in this repository, writes records
  that are identical to these files (checked when this directory was assembled).
* **Timing logs.** The timing of the two fine-tuning runs is read from their logs; both logs were taken from the runs' own output and their sha256 values are given above.
  The 80,000-step run of this model took 375 s (0.9%) longer than the no-pretraining version's; both ran at 0.53 s/step on the same hardware with the same batch size (32),
  so the time per step does not differ between the two. What differs is how far the model gets in a given time (see the learning curve in `README.md`).
* **The time of the base pretraining** (Snow0-Preview-base: 4.14 h = 14,904 s on one L40S, from the start to the end of training including model set-up and compilation)
  is a separate quantity and is not included in the fine-tuning times above. Counting both for this model: 4.14 h + 12.0 h = about 16.2 h to step 80,000, or 4.14 h + 6.05 h = about 10.2 h
  to the released step 40,000. The no-pretraining version has no pretraining time.
* The standard errors in the records come from the sampling of tasks only and do not include the variation between training seeds (one seed per model).
