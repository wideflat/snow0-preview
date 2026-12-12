"""Compare two all-task LIBERO-X evaluations by pairing them on the same task and the same initial state.

The input is `results_restored_<step>.jsonl` (the rows, with the paraphrase tag restored, that `tools.liberox_eval_plan aggregate` writes).
The key is (level, bddl file name, episode_index). **If the key sets of the two evaluations differ, the tool fails** (pairing is meaningless).
The **views** are 800 (cutoff of 800 steps; the row's `success` as it is) and 640 (only successes with `steps <= 640`).

Output (per level and for M): the counts of only A succeeded / only B succeeded / both / both failed; the difference (in points); the paired standard error; and a sign test (two-sided, exact).
**The difference of M (the mean over the 5 levels)** is the mean of the per-level differences, and its standard error is sqrt(sum SE_level^2) / 5 (the levels have different counts [600 and 826], so the value pooled over all episodes would not be the difference of M).
The judgement is a reading fixed beforehand: if the difference D exceeds +2 x SE, A is higher; if it falls below -2 x SE, A is lower; otherwise "not separable".

The standard error is only the sampling noise of the evaluation and **does not include the variation between training seeds**. No default values. No `try` / `except`. The results must not be used for any claim about unseen embodiments.

  python3 -m tools.liberox_paired --a <jsonl> --b <jsonl> --names A B --view 800

**Pairing of a subset (`--subset`)**: when `--a` is a result of only the first half (quarter 0 and 1, for example) and `--b` is a result of all tasks,
**only the episodes in `--a`** are taken from `--b` and paired (the tool fails if even one episode in `--a` is missing from `--b`). The difference is a - b (with `--a` the candidate and `--b` the reference, the half-set delta = M(candidate) - M(reference)).
`futility_stop` is added to the output: **it is True if `difference + 2 x SE < FUTILITY_FLOOR_POINTS (2.5)`** (even on all tasks, the candidate cannot reach "it helps", that is, delta > max(2 x SE, 2.5)). Exactly 2.5 does not stop.
A first-half number never says "it helps" (the final judgement uses all tasks only). **The rule is used only for stopping.**

  python3 -m tools.liberox_paired --a <results_restored.jsonl of the candidate's first half> --b <results_restored.jsonl of the reference> --names candidate_half reference --view 800 --subset
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
from typing import Mapping, Sequence

from tools import liberox_paired_core as pairing

LEVELS = ("LEVEL1", "LEVEL2", "LEVEL3", "LEVEL4", "LEVEL5")
VIEWS = {"800": 800, "640": 640}
FUTILITY_FLOOR_POINTS = 2.5     # the line below which even all tasks cannot reach "it helps" (delta > max(2 x SE, 2.5))
Key = tuple[str, str, int]


class AllTasksPairMismatch(ValueError):
    pass


def load_outcomes(path: pathlib.Path, cutoff: int) -> dict[Key, bool]:
    out: dict[Key, bool] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row["success"], bool):
            raise AllTasksPairMismatch(f"success is not a bool: {row['success']!r}")
        if row["success"] and ("steps" not in row or not isinstance(row["steps"], int) or isinstance(row["steps"], bool)):
            raise AllTasksPairMismatch(f"a success without integer steps: {row['task_name']}")
        key = (row["level"], row["task_name"], int(row["episode_index"]))
        if key in out:
            raise AllTasksPairMismatch(f"the episode {key} appears twice")
        out[key] = row["success"] and row["steps"] <= cutoff
    return out


def compare(a: Mapping[Key, bool], b: Mapping[Key, bool]) -> dict:
    if set(a) != set(b):
        raise AllTasksPairMismatch(f"not the same episodes ({len(a)} vs {len(b)}; {len(set(a) ^ set(b))} differ)")
    keys = sorted(a)
    if {k[0] for k in keys} != set(LEVELS):
        raise AllTasksPairMismatch(f"the levels must be exactly {LEVELS}, got {sorted({k[0] for k in keys})}")
    per_level = {level: pairing.summarize(pairing.tally(a, b, [k for k in keys if k[0] == level])) for level in LEVELS}
    difference = sum(per_level[level]["difference_points"] for level in LEVELS) / len(LEVELS)
    error = math.sqrt(sum(per_level[level]["standard_error_points"] ** 2 for level in LEVELS)) / len(LEVELS)
    return {"per_level": per_level, "mean_difference_points": difference, "mean_standard_error_points": error, "reading": read(difference, error)}


def read(difference: float, error: float) -> str:
    if difference > 2 * error:
        return "a_higher"
    if difference < -2 * error:
        return "a_lower"
    return "not_separable"


def futility_stop(difference: float, error: float, threshold: float) -> bool:
    """True if the difference + 2 x SE does not reach the threshold (`<`; exactly equal does not stop). Even on all tasks it cannot reach "it helps"."""
    return difference + 2 * error < threshold


def restrict_to(partial: Mapping[Key, bool], full: Mapping[Key, bool]) -> dict[Key, bool]:
    """Take from full only the episodes that are in partial. Fails if partial has an episode that full lacks."""
    absent = sorted(set(partial) - set(full))
    if absent:
        raise AllTasksPairMismatch(f"{len(absent)} episodes of the partial file are missing from the full file (first {absent[:3]})")
    return {key: full[key] for key in partial}


def compare_subset(partial: Mapping[Key, bool], full: Mapping[Key, bool]) -> dict:
    """Pair partial (a) with full (b) restricted to the same episodes. The difference is a - b."""
    report = compare(partial, restrict_to(partial, full))
    return {**report, "paired_episodes": len(partial), "futility_floor_points": FUTILITY_FLOOR_POINTS,
            "futility_stop": futility_stop(report["mean_difference_points"], report["mean_standard_error_points"], FUTILITY_FLOOR_POINTS)}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--a", type=pathlib.Path, required=True)
    parser.add_argument("--b", type=pathlib.Path, required=True)
    parser.add_argument("--names", nargs=2, required=True)
    parser.add_argument("--view", choices=sorted(VIEWS), required=True)
    parser.add_argument("--subset", action="store_true", help="--a is a partial file of --b: pair only the episodes of --a (adds futility_stop)")
    return parser


def main(argv: Sequence[str] | None) -> int:
    args = build_parser().parse_args(argv)
    cutoff = VIEWS[args.view]
    run = compare_subset if args.subset else compare
    report = run(load_outcomes(args.a, cutoff), load_outcomes(args.b, cutoff))
    print(json.dumps({"a": args.names[0], "b": args.names[1], "view": args.view, **report}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(None))
