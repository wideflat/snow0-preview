"""Compare two evaluation runs on the fixed 700-task LIBERO-plus subset, task by task (paired).

The subset is `data/s700_seed0.json` (7 perturbation dimensions x 100 tasks, seed 0; sha256 pinned below).
Each input is a per-episode file (one JSON line per task: `suite`, `task_index`, `success`, `success_step`, `done_step`), for example
`results/b80_s700_by_checkpoint/episodes_040000.jsonl`. The key of a task is (suite, task_index).
**Each file must contain exactly the 700 listed tasks** (a missing, extra or duplicated task fails).

A task counts as solved when `success` is true and `success_step` is within the step limit of the OpenVLA-OFT evaluation script
(spatial 220, object 280, goal 300, libero_10 520). This is the main counting of every table in this repository.

For the total and for each of the 7 dimensions it reports: tasks only A solved, only B solved, both, neither; the rates of A and B;
the difference A - B in points with its paired standard error; and an exact two-sided sign test.
Reading, fixed before the results were looked at: difference > 1.96 x SE -> `a_higher`; difference < -1.96 x SE -> `b_higher`;
otherwise `not_separable` (a difference exactly on the boundary is not separable).
The total is the plain mean over the 700 tasks (not weighted by the benchmark's perturbation mix); because every dimension has 100 tasks it equals the
mean of the seven dimension rates. The per-dimension readings are secondary: seven are made, so one of them can pass 1.96 SE by chance.

The dimension of each task is taken from LIBERO-plus's `task_classification.json` (commit `4976dc3`, sha256 pinned in `tools/eval_libero_plus.py`).
That file is not part of this repository (the benchmark repository has no licence file); pass its path.
The standard errors come from the sampling of tasks only: **they do not include the variation between training seeds.**
No defaults. No `try` / `except`. An existing output file is an error.

  python3 -m tools.paired_s700_runs --a <rows of run A> --b <rows of run B> --names <name A> <name B> \
      --task-list data/s700_seed0.json --classification <task_classification.json> --out <json>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
from typing import Mapping, Sequence

from tools import eval_libero_plus as liberoplus

S700_SHA256 = "c1e500f2808007e3abd499775317f66b900983d1e6aa48db0a27a0b4e9accf9d"     # data/s700_seed0.json
S700_SIZE = 700
PER_DIMENSION = 100
Z = 1.96
Key = tuple[str, int]


class S700PairMismatch(ValueError):
    pass


def load_task_list(path: pathlib.Path, expected_sha256: str) -> list[Key]:
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected_sha256:
        raise S700PairMismatch(f"{path} has sha256 {actual}, expected {expected_sha256}")
    tasks = [(suite, int(index)) for suite, index in json.loads(path.read_text(encoding="utf-8"))["plan"]["tasks"]]
    if len(tasks) != S700_SIZE or len(set(tasks)) != S700_SIZE:
        raise S700PairMismatch(f"the task list must hold {S700_SIZE} distinct tasks, got {len(tasks)} ({len(set(tasks))} distinct)")
    return tasks


def dimension_map(classification: Sequence[Mapping], tasks: Sequence[Key]) -> dict[Key, str]:
    known = {(task["suite"], task["task_index"]): task["dimension"] for task in classification}
    missing = [task for task in tasks if task not in known]
    if missing:
        raise S700PairMismatch(f"{len(missing)} listed tasks are not in the classification, e.g. {missing[:3]}")
    out = {task: known[task] for task in tasks}
    counts = {dimension: sum(1 for value in out.values() if value == dimension) for dimension in liberoplus.DIMENSION_COUNTS}
    if set(counts.values()) != {PER_DIMENSION}:
        raise S700PairMismatch(f"each dimension must hold {PER_DIMENSION} listed tasks, got {counts}")
    return out


def load_outcomes(path: pathlib.Path, tasks: Sequence[Key]) -> dict[Key, bool]:
    out: dict[Key, bool] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row["success"], bool):
            raise S700PairMismatch(f"success is not a bool: {row['success']!r}")
        key = (row["suite"], int(row["task_index"]))
        if key in out:
            raise S700PairMismatch(f"the task {key} appears twice in {path}")
        if row["success"] and (not isinstance(row["success_step"], int) or isinstance(row["success_step"], bool)):
            raise S700PairMismatch(f"a success without an integer success_step: {key}")
        out[key] = row["success"] and row["success_step"] <= liberoplus.OFT_LIMITS[row["suite"]]
    if set(out) != set(tasks):
        raise S700PairMismatch(f"{path} is not the {len(tasks)} listed tasks ({len(out)} rows; {len(set(out) ^ set(tasks))} differ)")
    return out


def tally(left: Mapping[Key, bool], right: Mapping[Key, bool], keys: Sequence[Key]) -> dict[str, int]:
    return {
        "only_a": sum(1 for k in keys if left[k] and not right[k]),
        "only_b": sum(1 for k in keys if right[k] and not left[k]),
        "both": sum(1 for k in keys if left[k] and right[k]),
        "neither": sum(1 for k in keys if not left[k] and not right[k]),
    }


def sign_test_p(only_a: int, only_b: int) -> float:
    n = only_a + only_b
    tail = sum(math.comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2**n
    return min(1.0, 2 * tail)


def paired_summary(counts: Mapping[str, int]) -> dict:
    n = counts["only_a"] + counts["only_b"] + counts["both"] + counts["neither"]
    if n == 0:
        raise S700PairMismatch("no episodes")
    mean = (counts["only_a"] - counts["only_b"]) / n
    variance = (counts["only_a"] + counts["only_b"]) / n - mean**2
    return {
        "n": n,
        **dict(counts),
        "difference_points": 100 * mean,
        "standard_error_points": 100 * math.sqrt(variance / n),
        "sign_test_p": sign_test_p(counts["only_a"], counts["only_b"]),
    }


def read(difference: float, error: float) -> str:
    if difference > Z * error:
        return "a_higher"
    if difference < -Z * error:
        return "b_higher"
    return "not_separable"


def summary(a: Mapping[Key, bool], b: Mapping[Key, bool], keys: Sequence[Key]) -> dict:
    counts = tally(a, b, keys)
    row = paired_summary(counts)
    n = row["n"]
    return {**row, "a_rate": 100.0 * (counts["only_a"] + counts["both"]) / n, "b_rate": 100.0 * (counts["only_b"] + counts["both"]) / n,
            "reading": read(row["difference_points"], row["standard_error_points"])}


def compare(a: Mapping[Key, bool], b: Mapping[Key, bool], dimension_of: Mapping[Key, str]) -> dict:
    if not (set(a) == set(b) == set(dimension_of)):
        raise S700PairMismatch("the two runs and the dimension map are not the same tasks")
    keys = sorted(a)
    per_dimension = {dimension: summary(a, b, [k for k in keys if dimension_of[k] == dimension]) for dimension in liberoplus.DIMENSION_COUNTS}
    sizes = {dimension: row["n"] for dimension, row in per_dimension.items()}
    if set(sizes.values()) != {PER_DIMENSION}:
        raise S700PairMismatch(f"each dimension must hold {PER_DIMENSION} tasks, got {sizes}")
    return {"total": summary(a, b, keys), "per_dimension": per_dimension}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--a", type=pathlib.Path, required=True)
    parser.add_argument("--b", type=pathlib.Path, required=True)
    parser.add_argument("--names", nargs=2, required=True)
    parser.add_argument("--task-list", type=pathlib.Path, required=True)
    parser.add_argument("--classification", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    return parser


def main(argv: Sequence[str] | None) -> int:
    args = build_parser().parse_args(argv)
    tasks = load_task_list(args.task_list, S700_SHA256)
    classification = liberoplus.load_classification(args.classification, liberoplus.CLASSIFICATION_SHA256, liberoplus.SUITE_COUNTS, liberoplus.DIMENSION_COUNTS)
    result = compare(load_outcomes(args.a, tasks), load_outcomes(args.b, tasks), dimension_map(classification, tasks))
    record = {"a": {"name": args.names[0], "path": str(args.a), "sha256": hashlib.sha256(args.a.read_bytes()).hexdigest()},
              "b": {"name": args.names[1], "path": str(args.b), "sha256": hashlib.sha256(args.b.read_bytes()).hexdigest()},
              "limits": dict(liberoplus.OFT_LIMITS), "z": Z, **result}
    with args.out.open("x", encoding="utf-8") as handle:      # FileExistsError if it already exists
        json.dump(record, handle, indent=1)
    total = result["total"]
    print(f"{args.names[0]} {total['a_rate']:.1f} vs {args.names[1]} {total['b_rate']:.1f}: difference {total['difference_points']:+.2f} "
          f"(paired SE {total['standard_error_points']:.2f}) -> {total['reading']}")
    return 0


if __name__ == "__main__":
    import sys

    raise SystemExit(main(sys.argv[1:]))
