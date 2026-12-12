"""Paired comparison of two runs (for example the no-pretraining version at 80k and OFT+), matched task by task on the same S700 set (700 tasks). The result is not to be used for any claim about unseen embodiments.
(`tools/paired_s700_runs.py` is the tool behind the paired records of the README; this older one also reports the total weighted by the benchmark's perturbation mix.)

  `python -m tools.paired_s700 --classification <task_classification.json> --a <rows jsonl of run A> --b <OFT+ rows jsonl> --out paired.json [--table oft_limit|run_limit]`

Input rows carry suite, task_index, success, success_step (same validation as `tools/merge_eval_shards.read_rows`). **The two inputs must cover the same set of tasks** (missing, extra or duplicate tasks fail).
Success is counted as in the main table of the LIBERO-plus evaluation: with `oft_limit` (no default; chosen with `--table`) a task counts if success holds and success_step is within the upstream limit (spatial 220, object 280, goal 300, libero_10 520);
with `run_limit` it counts if success holds (the run's own step limit already applies to the result rows).

For each dimension (and overall) it reports a 2x2 table (both succeed, only A succeeds, only B succeeds, both fail), the **paired difference** (A - B, in points) and a 95% interval.
The variance of the difference is `(b + c - (b - c)^2 / n) / n^2` (b = only A, c = only B). The interval is +/-1.96 SE (normal approximation). **It is coarse for dimensions where b and c are small** (`discordant` is reported alongside).
The overall figure comes in two forms: a total weighted by the dimension counts over all 10,030 tasks, and the plain unweighted rate over the 700 tasks.
**Only an interval that excludes 0 is labelled `differs`; otherwise `undetermined`. It never says which one is better.**

No defaults. No `try` / `except`. Fails if the output path already exists.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
from collections.abc import Mapping, Sequence

from tools.eval_libero_plus import (
    CLASSIFICATION_SHA256,
    DIMENSION_COUNTS,
    OFT_LIMITS,
    SUITE_COUNTS,
    LiberoPlusEvalUnusable,
    load_classification,
)
from tools.merge_eval_shards import read_rows

Z95 = 1.96


def counted_success(row: Mapping, table: str) -> bool:
    if table == "oft_limit":
        return bool(row["success"]) and row["success_step"] <= OFT_LIMITS[row["suite"]]
    if table == "run_limit":
        return bool(row["success"])
    raise LiberoPlusEvalUnusable(f"table must be oft_limit or run_limit, got {table!r}")


def _cell(a_only: int, b_only: int, both: int, neither: int) -> dict:
    n = a_only + b_only + both + neither
    if n < 1:
        raise LiberoPlusEvalUnusable("a cell with no tasks")
    diff = (a_only - b_only) / n
    variance = (a_only + b_only - (a_only - b_only) ** 2 / n) / (n * n)      # b+c <= n, so this is non-negative (exactly 0 when b = n or c = n)
    return {"n": n, "both": both, "a_only": a_only, "b_only": b_only, "neither": neither, "discordant": a_only + b_only,
            "a_rate": 100.0 * (both + a_only) / n, "b_rate": 100.0 * (both + b_only) / n,
            "diff": 100.0 * diff, "se": 100.0 * math.sqrt(variance)}


def _read_difference(diff: float, se: float) -> dict:
    low, high = diff - Z95 * se, diff + Z95 * se
    return {"ci95": [low, high], "reading": "differs" if (low > 0 or high < 0) else "undetermined"}


def paired(rows_a: Sequence[Mapping], rows_b: Sequence[Mapping], tasks: Sequence[Mapping], table: str) -> dict:
    """Pair the rows of A and B per task and return the per-dimension and overall 2x2 tables and paired differences."""
    dimension_of = {(task["suite"], task["task_index"]): task["dimension"] for task in tasks}
    by_key = []
    for name, rows in (("a", rows_a), ("b", rows_b)):
        mapping = {}
        for row in rows:
            key = (row["suite"], row["task_index"])
            if key not in dimension_of:
                raise LiberoPlusEvalUnusable(f"{name}: unknown task {list(key)}")
            if key in mapping:
                raise LiberoPlusEvalUnusable(f"{name}: duplicate task {list(key)}")
            mapping[key] = counted_success(row, table)
        by_key.append(mapping)
    first, second = by_key
    if set(first) != set(second):
        raise LiberoPlusEvalUnusable(f"A and B cover different tasks: only A {len(set(first) - set(second))}, only B {len(set(second) - set(first))}")
    counts = {dimension: [0, 0, 0, 0] for dimension in DIMENSION_COUNTS}      # a_only, b_only, both, neither
    for key, a_ok in first.items():
        b_ok = second[key]
        counts[dimension_of[key]][(0 if a_ok and not b_ok else 1 if b_ok and not a_ok else 2 if a_ok else 3)] += 1
    dimensions = {dimension: _cell(*cell) for dimension, cell in counts.items()}
    for dimension, cell in dimensions.items():
        cell.update(_read_difference(cell["diff"], cell["se"]))
    population = sum(DIMENSION_COUNTS.values())
    weights = {dimension: DIMENSION_COUNTS[dimension] / population for dimension in DIMENSION_COUNTS}
    weighted_diff = sum(weights[d] * dimensions[d]["diff"] for d in dimensions)
    weighted_se = math.sqrt(sum((weights[d] * dimensions[d]["se"]) ** 2 for d in dimensions))
    weighted = {"a_rate": sum(weights[d] * dimensions[d]["a_rate"] for d in dimensions), "b_rate": sum(weights[d] * dimensions[d]["b_rate"] for d in dimensions),
                "diff": weighted_diff, "se": weighted_se, **_read_difference(weighted_diff, weighted_se)}
    totals = [sum(counts[d][i] for d in counts) for i in range(4)]
    plain = _cell(*totals)
    plain.update(_read_difference(plain["diff"], plain["se"]))
    return {"table": table, "z": Z95, "dimensions": dimensions, "weighted_total": weighted, "plain_total": plain}


def main(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--classification", type=pathlib.Path, required=True)
    parser.add_argument("--a", type=pathlib.Path, required=True)
    parser.add_argument("--b", type=pathlib.Path, required=True)
    parser.add_argument("--table", choices=("oft_limit", "run_limit"), required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    args = parser.parse_args(list(argv))
    tasks = load_classification(args.classification, CLASSIFICATION_SHA256, SUITE_COUNTS, DIMENSION_COUNTS)
    result = paired(read_rows(args.a, "A"), read_rows(args.b, "B"), tasks, args.table)
    with args.out.open("x", encoding="utf-8") as handle:      # FileExistsError if it already exists
        handle.write(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    import sys

    raise SystemExit(main(sys.argv[1:]))
