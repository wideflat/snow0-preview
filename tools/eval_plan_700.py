"""List for comparing OFT+ and M1 on the same 700 tasks (7 dimensions x 100 each), and the weighted overall figure.

**Why a separate tool.** The `plan_subset` of the LIBERO-plus evaluation tooling distributes tasks to (suite x dimension) cells in proportion to the full set,
so the number of tasks per dimension varies (about 107 to 160). The comparison wanted is a per-dimension table, so here **every dimension gets the same count**, and only the distribution
over suites within a dimension uses `allocate` (largest remainder method; ties broken by cell name). The other tool is not modified (its mutation record pins it by SHA).

Guarantees:
- The list is uniquely determined by (seed, per_dimension, the input table). The same input gives the same list.
- Every dimension has exactly `per_dimension` tasks. A request larger than a dimension, or a missing dimension, fails.
- The overall figure is weighted by **the dimension counts over all tasks** (not by the sample sizes). The standard error uses the stratified-sample formula
  `sqrt(sum(w^2 p(1-p)/n))`. Per-dimension successes above the episode count, mismatched dimensions and a count of 0 fail.

No defaults. No `try` / `except`. Fails if the output path already exists.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import random
from collections.abc import Mapping, Sequence

from tools.eval_libero_plus import (
    CLASSIFICATION_SHA256,
    DIMENSION_COUNTS,
    SUITE_COUNTS,
    LiberoPlusEvalUnusable,
    allocate,
    load_classification,
)


def plan_equal_per_dimension(tasks: Sequence[Mapping], per_dimension: int, seed: int) -> dict:
    """`per_dimension` tasks per dimension. Within a dimension they are allocated to suites proportionally, and within a suite they are chosen from the seed."""
    by_dimension: dict[str, dict[str, list[Mapping]]] = {}
    for task in tasks:
        by_dimension.setdefault(task["dimension"], {}).setdefault(task["suite"], []).append(task)
    if set(by_dimension) != set(DIMENSION_COUNTS):
        raise LiberoPlusEvalUnusable(f"dimensions {sorted(by_dimension)} differ from {sorted(DIMENSION_COUNTS)}")
    allocation: dict[str, int] = {}
    chosen: list[list] = []
    for dimension in sorted(by_dimension):
        suites = by_dimension[dimension]
        shares = allocate({(suite, dimension): len(members) for suite, members in suites.items()}, per_dimension)
        for (suite, _), count in sorted(shares.items()):
            rng = random.Random(f"{seed}:{suite}:{dimension}")
            picked = rng.sample(sorted(task["task_index"] for task in suites[suite]), count)
            chosen.extend([suite, index] for index in picked)
            allocation[f"{suite}/{dimension}"] = count
    chosen.sort(key=lambda item: (list(SUITE_COUNTS).index(item[0]), item[1]))
    return {"seed": seed, "per_dimension": per_dimension, "allocation": allocation, "tasks": chosen}


def weighted_total(successes: Mapping[str, int], n: Mapping[str, int], population: Mapping[str, int]) -> dict:
    """From per-dimension success counts, the overall success rate `p` weighted by the dimension counts over all tasks and its standard error `se` (both in %)."""
    if not (set(successes) == set(n) == set(population)):
        raise LiberoPlusEvalUnusable("successes, n and population must have the same dimensions")
    total = sum(population.values())
    p = 0.0
    variance = 0.0
    for dimension in sorted(population):
        if n[dimension] < 1:
            raise LiberoPlusEvalUnusable(f"dimension {dimension} has no episodes")
        if successes[dimension] > n[dimension] or successes[dimension] < 0:
            raise LiberoPlusEvalUnusable(f"dimension {dimension} has more successes ({successes[dimension]}) than episodes ({n[dimension]})")
        rate = successes[dimension] / n[dimension]
        weight = population[dimension] / total
        p += weight * rate
        variance += weight * weight * rate * (1.0 - rate) / n[dimension]
    return {"p": 100.0 * p, "se": 100.0 * math.sqrt(variance)}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    plan = sub.add_parser("plan")
    plan.add_argument("--classification", type=pathlib.Path, required=True)
    plan.add_argument("--per-dimension", type=int, required=True)
    plan.add_argument("--seed", type=int, required=True)
    plan.add_argument("--out", type=pathlib.Path, required=True)
    return parser


def main(argv: Sequence[str]) -> int:
    args = build_parser().parse_args(argv)
    tasks = load_classification(args.classification, CLASSIFICATION_SHA256, SUITE_COUNTS, DIMENSION_COUNTS)
    plan = plan_equal_per_dimension(tasks, args.per_dimension, args.seed)
    body = json.dumps(plan, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    payload = {"plan": plan, "plan_sha256": hashlib.sha256(body.encode("utf-8")).hexdigest(), "classification_sha256": CLASSIFICATION_SHA256}
    with args.out.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    import sys

    raise SystemExit(main(sys.argv[1:]))
