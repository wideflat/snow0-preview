"""Tool that combines results measured under different plans (the shards of a first full evaluation and the shards that filled the gaps afterwards) into a single set of rows.
No GPU, standard library only. Run it **before** `summarize` in `tools/eval_libero_plus.py`. The result is not to be used for any claim about unseen embodiments.

  `python -m tools.combine_eval_phases --plan <plan.json|all> --inputs <episodes_<step>.jsonl>... --out combined.jsonl --meta combined.meta.json`

`merge` in `tools/merge_eval_shards.py` combines only "shards of the same plan and the same n". This tool combines **inputs from different plans** (for example 5,839 tasks from shards 0-3 of a 7-way split of the 10,030 tasks,
and the remaining 4,191 tasks split 4 ways into shards 0-3). What it checks:
  - the type of each row, and the correspondence success <=> success_step (same check as `merge_eval_shards.check_row`)
  - **no (suite, task_index) appears twice across the inputs** (a duplicate fails)
  - **the union of the rows is exactly equal to the plan's task set** (missing or extra tasks fail)
It then sorts by suite order and ascending task_index into one jsonl, and `--meta` records each input's sha256 and row count and the total (so one can later trace what came from which input).

No defaults. No `try` / `except`. Fails if the output path already exists.
Whether the inputs were "measured under the same conditions" (checkpoint, image, seed, env step limits) is checked outside this tool by comparing the conditions.json files (the rows carry no conditions).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
from typing import Sequence

from tools.eval_jobs import SUITE_ORDER, read_tasks
from tools.merge_eval_shards import MergeUnusable, read_rows


def _sort_key(row: dict) -> tuple[int, int]:
    return SUITE_ORDER.index(row["suite"]), row["task_index"]


def combine(inputs: Sequence[pathlib.Path], plan: str) -> tuple[list[dict], dict]:
    """Validate the input rows and combine them. Returns the rows and a per-input record."""
    if not inputs:
        raise MergeUnusable("no inputs")
    expected = {(suite, index) for suite, index in read_tasks(plan)}
    origin: dict[tuple[str, int], str] = {}
    rows: list[dict] = []
    records = []
    for path in inputs:
        part = read_rows(path, f"input {path}")
        if not part:
            raise MergeUnusable(f"input {path}: no rows")
        for row in part:
            key = (row["suite"], row["task_index"])
            if key in origin:
                raise MergeUnusable(f"duplicate episode {list(key)}: in {origin[key]} and in {path}")
            origin[key] = str(path)
        rows.extend(part)
        records.append({"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "rows": len(part)})
    extra = set(origin) - expected
    if extra:
        raise MergeUnusable(f"episodes outside the plan: {len(extra)} (first {sorted(extra)[:3]})")
    absent = expected - set(origin)
    if absent:
        raise MergeUnusable(f"episodes missing from the inputs: {len(absent)} (first {sorted(absent)[:3]})")
    rows.sort(key=_sort_key)
    return rows, {"plan": plan, "inputs": records, "rows": len(rows)}


def main(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--plan", required=True, help="plan.json, or the string all meaning every task")
    parser.add_argument("--inputs", type=pathlib.Path, nargs="+", required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--meta", type=pathlib.Path, required=True)
    args = parser.parse_args(list(argv))
    for out in (args.out, args.meta):
        if out.exists():
            raise MergeUnusable(f"refusing to overwrite {out}")
    rows, meta = combine(args.inputs, args.plan)
    args.out.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")
    args.meta.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    import sys

    raise SystemExit(main(sys.argv[1:]))
