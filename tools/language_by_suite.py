"""Where does the gain on the Language perturbation come from? A descriptive breakdown by LIBERO suite (no cause is tested here).

For the 100 Language tasks of the 700-task subset, count per suite and per checkpoint the tasks that only this model solved and the tasks that only the
no-pretraining version solved (same tasks, same per-episode files as the paired records, same counting as `tools/paired_s700_runs.py`),
with the paired standard error of the difference.

  python3 -m tools.language_by_suite --classification <task_classification.json> --task-list data/s700_seed0.json \
      --this-dir results/b80_s700_by_checkpoint --other-dir results/no_pretraining_s700_by_checkpoint --out results/paired/language_by_suite.json

Reads `episodes_<step>.jsonl` for the steps 010000, 020000, 040000, 060000 and 080000 from both directories. Refuses to overwrite `--out`.
No defaults. No `try` / `except`.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
from collections.abc import Sequence

from tools import eval_libero_plus as lp
from tools import paired_s700_runs as pr

STEPS = ("010000", "020000", "040000", "060000", "080000")
SUITES = ("libero_goal", "libero_10", "libero_spatial", "libero_object")


def build(classification_path: pathlib.Path, task_list: pathlib.Path, this_dir: pathlib.Path, other_dir: pathlib.Path) -> dict:
    classification = lp.load_classification(classification_path, lp.CLASSIFICATION_SHA256, lp.SUITE_COUNTS, lp.DIMENSION_COUNTS)
    tasks = pr.load_task_list(task_list, pr.S700_SHA256)
    dimension = pr.dimension_map(classification, tasks)
    language = [k for k in tasks if dimension[k] == "language"]
    result = {"n_language_tasks": len(language), "by_suite_n": {s: sum(k[0] == s for k in language) for s in SUITES}, "steps": {}}
    for step in STEPS:
        this = pr.load_outcomes(this_dir / f"episodes_{step}.jsonl", tasks)
        other = pr.load_outcomes(other_dir / f"episodes_{step}.jsonl", tasks)
        rows = {}
        for suite in SUITES:
            keys = [k for k in language if k[0] == suite]
            only_this = sum(this[k] and not other[k] for k in keys)
            only_other = sum(other[k] and not this[k] for k in keys)
            n = len(keys)
            rows[suite] = {"n": n, "this_model_solved": sum(this[k] for k in keys), "no_pretraining_solved": sum(other[k] for k in keys),
                           "only_this_model": only_this, "only_no_pretraining": only_other,
                           "difference_points": (only_this - only_other) / n * 100,
                           "paired_se_points": math.sqrt(only_this + only_other - (only_this - only_other) ** 2 / n) / n * 100}
        result["steps"][step] = rows
    return result


def main(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--classification", type=pathlib.Path, required=True)
    parser.add_argument("--task-list", type=pathlib.Path, required=True)
    parser.add_argument("--this-dir", type=pathlib.Path, required=True)
    parser.add_argument("--other-dir", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    args = parser.parse_args(list(argv))
    result = build(args.classification, args.task_list, args.this_dir, args.other_dir)
    with args.out.open("x", encoding="utf-8") as handle:      # FileExistsError if present
        json.dump(result, handle, indent=1)
    return 0


if __name__ == "__main__":
    import sys

    raise SystemExit(main(sys.argv[1:]))
