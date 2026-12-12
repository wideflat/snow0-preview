# Results

All measurements of the three Snow0-Preview models, with the code in this repository. Back to the [README](../README.md).

![Training curve](assets/fig3_training_curve.png)

- 700 LIBERO-plus tasks (7 perturbation types x 100, one episode per task; not the full 10,030-task benchmark), at the five checkpoints we measured (the ring is the released one, 40k), on one NVIDIA L40S.
- Blue: Snow0-Preview-LIBEROplus. Grey dotted: the same recipe started from Florence-2-large without robot pretraining (not released). Orange dashed: OpenVLA-OFT+ (7B), run by us through the same harness on the same tasks.


- All numbers are our own measurements with the code in this repository.
- One fixed 700-task subset of LIBERO-plus (`../data/s700_seed0.json`; 100 tasks for each of 7 perturbation types, seed 0), one episode per task, one training seed per model.
- Totals are unweighted means over the 700 tasks.
- Differences are paired (same tasks). "Higher" means the difference exceeds 1.96 paired standard errors; the standard errors come from the sampling of tasks only, not from training seeds.

**Not measured: the full benchmark.**

- We did not evaluate any of these models on the full 10,030-task benchmark, so there is no full-benchmark number; do not infer one from the 700-task subset.

## Learning curve against the no-pretraining version

- The two models share the network, the data and the recipe; only the starting weights differ: Snow0-Preview-base vs Florence-2-large with a random action side (seed 0), the "no-pretraining version".
- Its weights are not released, so this comparison cannot be re-run from released files. Its per-task results and timing are in `results/no_pretraining_s700_by_checkpoint/` and `results/paired/`.

| Fine-tuning steps | Time (h) | Snow0-Preview-LIBEROplus | No-pretraining version | Difference (paired SE) | Reading |
|---|---|---|---|---|---|
| 10k | 1.6 | 73.7 | 65.0 | +8.71 (1.82) | LIBEROplus higher |
| 20k | 3.1 | 80.9 | 72.9 | +8.00 (1.66) | LIBEROplus higher |
| **40k (released)** | 6.1 | **86.4** | 81.9 | +4.57 (1.39) | LIBEROplus higher |
| 60k | 9.0 | 86.4 | 80.6 | +5.86 (1.42) | LIBEROplus higher |
| 80k (not released) | 12.0 | 85.3 | 81.9 | +3.43 (1.33) | LIBEROplus higher |

**Why 40k is released.**

- The 80k checkpoint scores 85.3, 1.1 points below 40k (paired SE 1.29; not separable).
- We fixed a rule before the 80k result was in: release 80k only if it beats 40k by more than 1.96 paired standard errors, otherwise 40k, which reaches the same score with half the training.
- So 40k was chosen by looking at these 700 tasks, and its scores are slightly optimistic.

**Compute.** Hours in the figure and tables are LIBERO-plus fine-tuning only. Counting pretraining (4.1 h) plus fine-tuning (6.1 h), the released checkpoint took about 10 GPU-hours (one L40S).

## Per perturbation, with OFT+ (the released 40k checkpoint; 100 tasks each, the same tasks for all three)

- OFT+ is the public `Sylvest/openvla-7b-oft-finetuned-libero-plus-mixdata` checkpoint (revision `a85655ec…`), run by us through the same evaluation harness on the same 700 tasks.
- The models differ in size (7B vs about 0.9B), pretraining and training data, so this reports what we measured, not which model is better.

![Success rate per perturbation](assets/fig1_by_perturbation_vertical.png)

*Blue: Snow0-Preview-LIBEROplus (40k). Grey: the no-pretraining version (not released). Orange: OFT+, our run. Hollow diamonds: the OFT+ authors' own reported values (full 10,030 tasks, conditions not stated; claims, not measured by us).*

| Perturbation | LIBEROplus (40k) | No-pretraining version | OFT+ (our run) | LIBEROplus − OFT+ (paired SE) | Reading (vs OFT+) |
|---|---|---|---|---|---|
| Camera viewpoint | 93 | 91 | 93 | +0.0 (3.16) | not separable |
| Robot initial pose | 69 | 69 | 34 | +35.0 (5.36) | LIBEROplus higher |
| Language | 74 | 59 | 86 | −12.0 (4.53) | OFT+ higher |
| Light | 98 | 92 | 96 | +2.0 (1.99) | not separable |
| Background | 95 | 92 | 98 | −3.0 (2.22) | not separable |
| Sensor noise | 94 | 94 | 95 | −1.0 (3.32) | not separable |
| Object layout | 82 | 76 | 77 | +5.0 (4.09) | not separable |
| **Total (700, unweighted)** | **86.4** | **81.9** | **82.7** | **+3.71 (1.49)** | LIBEROplus higher |

With 100 tasks per perturbation the interval is about ±7 points, so a gap of a few points on one perturbation is not visible.

| | Total |
|---|---|
| OFT+ authors' reported figure (a claim: full 10,030 tasks, benchmark weighting, conditions not stated; not reproduced by us) | 79.6 |
| OFT+ our run, the 700-task subset above (unweighted) | 82.7 |

**Caveats for the OFT+ numbers.**

- Our image preprocessing is a PIL port, not pixel-identical to the upstream TensorFlow one (mean absolute difference about 3.1 / 255, about 1.2%). We did not measure which way this moves OFT+'s score.
- Environment seed 7 (the upstream default is 0).
- One episode per task.
- The authors' figure and ours cover different task sets and weightings, so they are not directly comparable.

## What these numbers do and do not show

- LIBERO-plus perturbs the same base tasks that its training set contains. We could not check whether evaluation instances also appear in training, so this measures robustness to perturbations of seen tasks, not generalisation to new tasks, new objects or a new robot.
- Simulation only; no real-robot evidence. One training seed; seed-to-seed variance is not in the standard errors.
- **Language is the weak spot against OFT+** (74 against 86 at 40k), and the gain over the no-pretraining version on Language is not stable across checkpoints (+11, 0, +15, +15, +5 points at 10k, 20k, 40k, 60k, 80k; it sits mostly in the libero_goal suite; `results/paired/language_by_suite.json`).
  Robot initial pose is 69, the lowest perturbation.

## Snow0-Preview-LIBEROX (LIBERO-X)

LIBERO-X has five levels (L1 easiest to L5 hardest). Success rate (%) on the first half of its all-task evaluation (1,726 of 3,452 episodes, one episode per task, step limit 800, the same episodes for every row), one training seed per model:

| | L1 | L2 | L3 | L4 | L5 | Average |
|---|---|---|---|---|---|---|
| **Snow0-Preview-LIBEROX (80k)** | 62.3 | 52.0 | 32.0 | 28.1 | 13.8 | 37.6 |
| Same model, no robot pretraining (80k; weights not released) | 63.0 | 54.3 | 32.0 | 24.2 | 16.2 | 38.0 |
| π0.5 (15k; fine-tuned by us) | 52.0 | 46.3 | 38.3 | 34.4 | 26.6 | 39.5 |
| GR00T N1.5 (20k; fine-tuned by us) | 56.0 | 50.3 | 38.3 | 27.8 | 22.3 | 39.0 |

Robot pretraining did not raise the final LIBERO-X score. The per-episode files are in `results/liberox/episodes/`, the paired comparisons in `results/liberox/paired/` (`python -m tools.liberox_paired` reproduces them from the episode files), the 500-episode check behind the training-time curve in `results/liberox/check500/`. Commands: `docs/REPRODUCE_LIBEROX.md`. The LIBERO-X training and evaluation scripts have not been re-run end to end from this repository; see its "Verification status".
