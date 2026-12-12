# Licences and attribution

This document says what licence applies to what, and what we could **not** settle. It is not legal advice.

## What is released, under which licence

| Thing | Licence | Note |
|---|---|---|
| The code in this repository | Apache-2.0 (`LICENSE`) | Third-party notices are in `NOTICE` |
| `Snow0-Preview-base` weights (Hugging Face `wideflat/Snow0-Preview-base`) | CC BY-NC 4.0 (research and evaluation use only), no gating | Reasons below. Attribution required; keep the notices in `NOTICE` (Florence-2 MIT notice; BridgeData V2 and DROID attributions) |
| `Snow0-Preview-LIBEROplus` weights (Hugging Face `wideflat/Snow0-Preview-LIBEROplus`; the step-40,000 checkpoint) | CC BY-NC 4.0 (research and evaluation use only), no gating | Reasons below |
| `Snow0-Preview-LIBEROX` weights (Hugging Face `wideflat/Snow0-Preview-LIBEROX`; the step-80,000 checkpoint) | CC BY-NC 4.0 (research and evaluation use only), no gating | Reasons below |
| The result files in `results/` and the task lists in `data/` | Apache-2.0 (same as the code; see `LICENSE`) | Our own measurements (episode outcomes: suite, task index, success, step) and derived records. They contain no third-party content |

Not released: the weights of the "no-pretraining versions" (Florence-2-large start, trained with the same recipes on LIBERO-plus and on LIBERO-X). We measured it only as a comparison model, and
nothing in this repository asks you to download it.

## Why all three models are non-commercial

1. **Florence-2.** The initialisation of all three models is `microsoft/Florence-2-large`, released by Microsoft under the MIT licence (we keep the notice, see `NOTICE`).
   Its training data (FLD-5B) was built partly from sources with non-commercial or academic-only terms (for example ImageNet-22k and Objects365).
   We found **no primary source that says whether, or not, those terms carry over to trained weights**. We cannot resolve this and do not claim it away.
   The vision tower in `Snow0-Preview-LIBEROplus` started from Florence-2's and was then trained further; in `Snow0-Preview-base` and `Snow0-Preview-LIBEROX` it is Florence-2's, unchanged (frozen throughout).
   **This question applies to all three models, so all are non-commercial.** The data we added to the base (BridgeData V2 and DROID) is CC BY 4.0 and would not require this by itself; if the question is settled in a way that allows it, we may release the base weights under a more permissive licence later. We state the open question rather than claim it away.
2. **LIBERO-plus training data.** `Sylvest/libero_plus_lerobot` is labelled MIT on its dataset card, but it consists of rendered simulation frames whose
   objects and textures come from several upstream asset collections with their own terms (some are non-commercial or restrict machine-learning use).
   We found **no primary source** on whether those terms reach weights trained on the renders. This is a second reason for `Snow0-Preview-LIBEROplus`, whose fine-tuning used this data
   (`Snow0-Preview-base` was not trained on it).
3. **LIBERO-X training data** (`Snow0-Preview-LIBEROX`). `meituan/LIBERO-X` is labelled CC BY 4.0 on its dataset card and in its README ("Datasets"; the code is MIT), but its rendered frames show 3D assets (`turbosquid_objects`, `stable_scanned_objects`, `stable_hope_objects`, its own `libero_x_objects`, scenes and textures) that are committed in its repository with **no licence, source or notice for them**. The upstream LIBERO has the same gap, and open questions there about third-party asset permission (issue 163) are unanswered. We found no primary source on whether those terms reach weights trained on the renders (checked 2026-12-11; our record is `docs/provenance` in our research repository, summarised here). This is a further reason for `Snow0-Preview-LIBEROX`, whose fine-tuning used this data.
4. **LIBERO demonstrations.** The original LIBERO demonstrations are under CC BY 4.0 according to the LIBERO README and Apache-2.0 according to the dataset card
   (the two disagree). Attribution is required either way.

Because of 1 (all models), 2 (`Snow0-Preview-LIBEROplus`) and 3 (`Snow0-Preview-LIBEROX`) the weights of all three models carry the non-commercial CC BY-NC 4.0 licence. If you need to use them commercially, ask a lawyer, and ask the
upstream owners; we cannot grant more than we have.

## The pretraining data of `Snow0-Preview-base`

BridgeData V2 (`gs://gresearch/robotics/bridge_data_v2/0.0.1/`, project page statement: "All data is provided under the Creative Commons Attribution 4.0 International License")
and DROID 1.0.0 (`gs://gresearch/robotics/droid/1.0.0/`, a CC BY 4.0 licence text in the same directory; the DROID paper also states CC-BY 4.0; version 1.0.1 has no licence text, so we did not use it).
Both are CC BY 4.0, which requires attribution; the full attributions, with the changes we made (subset, conversion to LeRobot format, action rescaling, gripper remapping), are in `NOTICE`.
Our statement that DROID is CC BY 4.0 rests on the licence text in the 1.0.0 bucket directory and on the paper; the official website and the GitHub README of DROID do not state a licence.
The datasets are not redistributed here. For `Snow0-Preview-base`, LIBERO-X was used only to take the standard deviation of its actions, for rescaling the pretraining actions. For `Snow0-Preview-LIBEROX` its training data was the fine-tuning data (attribution in `NOTICE`); nothing from it is redistributed.

## Third-party material this repository uses but does not redistribute

| Material | How you get it | Licence status |
|---|---|---|
| LIBERO-plus code and task list (`github.com/sylvestf/LIBERO-plus`, commit `4976dc3`) | `git clone` and check out that commit (see `docs/REPRODUCE.md`) | The repository has **no licence file** (we looked at the repository root on 2026-12-07). We therefore do **not** copy any of it here. The one change we made to run it with NumPy 2 is described in words in `docs/REPRODUCE.md`. |
| `Sylvest/libero_plus_lerobot` (training data), revision `22c57433fef692b5b9ecc0795344daac7fa867a5` | Hugging Face | MIT on the dataset card; see item 2 above |
| `meituan/LIBERO-X` (training data), revision `73053111f932d4dbaee995e3f06c2f42b3ad4adc`; code `github.com/meituan/LIBERO-X`, commit `f528726421c7211d8eb05fe48e9e5e2535ccc813` | Hugging Face; `git clone` (used by `docker/Dockerfile.liberox`) | Dataset CC BY 4.0, code MIT; assets undocumented, see item 3 above. The client image installs the code and its assets from the clone; we redistribute none of it |
| π0.5 (`lerobot/pi05_base`), GR00T N1.5, SmolVLA (`lerobot/smolvla_base`) | Hugging Face | Fine-tuned by us only to measure comparison models; not redistributed; their owners' licences apply (GR00T N1.5: non-commercial) |
| `microsoft/Florence-2-large`, revision `21a599d414c4d928c9032694c424fb94458e3594` | Hugging Face | MIT; see item 1 above |
| OpenVLA-OFT+ LIBERO-plus checkpoint (`Sylvest/openvla-7b-oft-finetuned-libero-plus-mixdata`, revision `a85655ec…`) | Hugging Face | Used only to measure a comparison; not redistributed. Its licence is its owner's |

## Per-episode LIBERO-X results

`results/liberox/episodes/*.jsonl` hold our own measurements as outcomes per episode (level, bddl file name, task and initial-state index, success, step); the local paths, videos and task texts of the original files were left out (`SHA256SUMS` next to them). The bddl file names are LIBERO-X's.

## Files we wrote ourselves that list task numbers

`data/s700_seed0.json` is our own list of `[suite, index]` pairs for the 700-task subset (7 perturbation types x 100 tasks, seed 0), and `data/s700_plan.json` is the same subset in the
form that `tools/eval_jobs.py` and `tools/eval_libero_plus.py summarize` read. They contain suite names, integer indices, counts and a checksum of the benchmark's task table,
not the LIBERO-plus task classification itself.

## Attribution

If you use the weights or the code, cite the works in `CITATION.cff` (Florence-2, FLOWER, LIBERO, LIBERO-plus, LIBERO-X, BridgeData V2, DROID) and this repository.
