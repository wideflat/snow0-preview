"""A tool that **gives the list of tasks to evaluate as a file** (no GPU, standard library only).

Used by mode `list` of the evaluation chain script (not part of this release). Instead of `plan_subset` (stratified, 1,200 tasks) or `all` (all 10,030 tasks), it makes a list committed to the repo
(the same form as the output of `tools/eval_plan_700.py plan`: `{"plan": {"tasks": [[suite, task_index], ...], ...}, "plan_sha256": ..., "classification_sha256": ...}`) the evaluation target.
The existing tools (eval_jobs, summarize, merge) read the `plan.json` written here as it is (the existing form that has `subset.tasks`).

  prepare --root <repo root> --list <path relative to the root> --sha256 <sha256 of the list file> --out <plan.json>
      Check, write plan.json newly, and print the number of tasks on one line of standard output.
  derive  --root ... --list ... --sha256 ... --exclude-jsonl <episodes jsonl> ... --out <new list>
      Write the list without the tasks already measured (suite and task_index of the episode rows) in **the same form** (with plan_sha256). It refuses if an excluded task is not in the original list, or if nothing remains.

Checks (if any one differs, `TaskListRefused`; nothing is skipped silently):
  - The path is relative, uses only `[A-Za-z0-9._/-]`, has no `..`, no empty parts, no `.` parts, and does not start with `-`. It is a regular file inside the root (it does not escape through a symlink)
  - The expected sha256 (64 lowercase hex digits; no default) equals the sha256 of the file. If not, both are put in the message
  - The JSON keys are exactly plan, plan_sha256 and classification_sha256. plan_sha256 = the sha256 of the canonical JSON of the plan (keys sorted, separators compact). classification_sha256 = a frozen value
  - The tasks are a sequence of [suite, task_index]. suite is one of the 4; index is an integer from 0 up to (not including) the number of tasks in that suite (bool, float and string are refused); no duplicates; at least one task
No default values. No `try` / `except`. It fails if the output path already exists. Do not use the result to make claims beyond this benchmark evaluation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
from typing import Sequence

from tools.eval_libero_plus import CLASSIFICATION_SHA256, DIMENSION_COUNTS, SUITE_COUNTS

LIST_KEYS = ["plan", "plan_sha256", "classification_sha256"]
HEX64 = re.compile(r"^[0-9a-f]{64}\Z")
PATH_CHARS = re.compile(r"^[A-Za-z0-9._/-]+\Z")


class TaskListRefused(RuntimeError):
    """The list file does not have the shape this tool requires (the path, sha256, keys or tasks differ)."""


def body_sha256(plan: dict) -> str:
    return hashlib.sha256(json.dumps(plan, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()


def checked_path(root: pathlib.Path, relative: str) -> pathlib.Path:
    parts = relative.split("/")
    if not PATH_CHARS.match(relative) or relative.startswith("-") or any(part in ("", ".", "..") for part in parts):
        raise TaskListRefused(f"the list path {relative!r} must be a relative path of [A-Za-z0-9._/-] without '..', '.' or empty parts")
    path = (root / relative).resolve()
    resolved_root = root.resolve()
    if resolved_root not in path.parents:
        raise TaskListRefused(f"the list path {relative!r} leaves the root {resolved_root}")
    if not path.is_file():
        raise TaskListRefused(f"the list path {relative!r} is not a file under {resolved_root}")
    return path


def check_tasks(tasks: object) -> list[list]:
    if not isinstance(tasks, list):
        raise TaskListRefused(f"plan.tasks must be a list, got {type(tasks).__name__}")
    if not tasks:
        raise TaskListRefused("the list has no tasks")
    seen = set()
    for task in tasks:
        if not isinstance(task, list) or len(task) != 2:
            raise TaskListRefused(f"every task must be [suite, task_index], got {task!r}")
        suite, index = task
        if not isinstance(suite, str) or suite not in SUITE_COUNTS:
            raise TaskListRefused(f"unknown suite {suite!r} in the list")
        if type(index) is not int:
            raise TaskListRefused(f"task_index of {suite} must be an integer, got {index!r}")
        if not 0 <= index < SUITE_COUNTS[suite]:
            raise TaskListRefused(f"task_index out of range for {suite} (0..{SUITE_COUNTS[suite] - 1}): {index}")
        if (suite, index) in seen:
            raise TaskListRefused(f"duplicate task in the list: {[suite, index]}")
        seen.add((suite, index))
    return [list(task) for task in tasks]


def load_task_list(root: pathlib.Path, relative: str, expected_sha256: str) -> dict:
    """Check and return `{path, sha256, plan_sha256, classification_sha256, plan, tasks}`."""
    if not HEX64.match(expected_sha256):
        raise TaskListRefused(f"the expected list sha256 must be 64 lowercase hex characters, got {expected_sha256!r}")
    path = checked_path(root, relative)
    data = path.read_bytes()
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected_sha256:
        raise TaskListRefused(f"{relative} has sha256 {actual}, expected {expected_sha256}")
    payload = json.loads(data.decode("utf-8"))
    if not isinstance(payload, dict):
        raise TaskListRefused(f"{relative} must be a JSON object")
    if sorted(payload) != sorted(LIST_KEYS):
        raise TaskListRefused(f"{relative} must have the keys {LIST_KEYS}, got {sorted(payload)}")
    plan = payload["plan"]
    if not isinstance(plan, dict):
        raise TaskListRefused(f"plan of {relative} must be an object")
    if payload["plan_sha256"] != body_sha256(plan):
        raise TaskListRefused(f"plan_sha256 of {relative} is {payload['plan_sha256']!r}, the plan body has {body_sha256(plan)}")
    if payload["classification_sha256"] != CLASSIFICATION_SHA256:
        raise TaskListRefused(f"classification_sha256 of {relative} is {payload['classification_sha256']!r}, expected {CLASSIFICATION_SHA256}")
    if "tasks" not in plan:
        raise TaskListRefused(f"plan of {relative} has no tasks")
    return {"path": relative, "sha256": actual, "plan_sha256": payload["plan_sha256"], "classification_sha256": payload["classification_sha256"], "plan": plan,
            "tasks": check_tasks(plan["tasks"])}


def build_plan_json(listing: dict) -> dict:
    """The plan.json that the existing tools read (`subset.tasks`). It carries the origin of the list (path, sha256, plan_sha256), so a different list gives a different plan.json (a different sha256)."""
    tasks = listing["tasks"]
    return {"spec": "snow0-libero-plus", "classification_sha256": CLASSIFICATION_SHA256, "suite_counts": SUITE_COUNTS, "dimension_counts": DIMENSION_COUNTS,
            "task_list": {"path": listing["path"], "sha256": listing["sha256"], "plan_sha256": listing["plan_sha256"], "n_tasks": len(tasks)},
            "subset": {"size": len(tasks), "allocation": {}, "tasks": tasks}}


def read_covered(paths: Sequence[pathlib.Path]) -> set[tuple[str, int]]:
    covered: set[tuple[str, int]] = set()
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict) or "suite" not in row or "task_index" not in row:
                raise TaskListRefused(f"{path}: every row must be an object with suite and task_index, got {line[:80]!r}")
            if type(row["task_index"]) is not int:
                raise TaskListRefused(f"{path}: task_index must be an integer, got {row['task_index']!r}")
            covered.add((row["suite"], row["task_index"]))
    return covered


def derive(listing: dict, covered: set[tuple[str, int]]) -> dict:
    base = {(suite, index) for suite, index in listing["tasks"]}
    stray = sorted(covered - base)
    if stray:
        raise TaskListRefused(f"{len(stray)} covered tasks are not in the base list (first {stray[:3]})")
    left = [task for task in listing["tasks"] if (task[0], task[1]) not in covered]
    if not left:
        raise TaskListRefused("nothing left: every task of the base list is covered")
    plan = {"derived_from": {"path": listing["path"], "sha256": listing["sha256"], "plan_sha256": listing["plan_sha256"], "excluded": len(covered)}, "tasks": left}
    return {"plan": plan, "plan_sha256": body_sha256(plan), "classification_sha256": CLASSIFICATION_SHA256}


def _write_new(path: pathlib.Path, text: str) -> None:
    with open(path, "x", encoding="utf-8") as handle:
        handle.write(text)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "derive"):
        command = sub.add_parser(name)
        command.add_argument("--root", type=pathlib.Path, required=True)
        command.add_argument("--list", required=True)
        command.add_argument("--sha256", required=True)
        command.add_argument("--out", type=pathlib.Path, required=True)
        if name == "derive":
            command.add_argument("--exclude-jsonl", type=pathlib.Path, nargs="+", required=True)
    return parser


def main(argv: Sequence[str]) -> int:
    args = build_parser().parse_args(list(argv))
    if args.out.exists():
        raise FileExistsError(f"{args.out} already exists")
    listing = load_task_list(args.root, args.list, args.sha256)
    if args.command == "prepare":
        _write_new(args.out, json.dumps(build_plan_json(listing), sort_keys=True, indent=1) + "\n")
        print(len(listing["tasks"]))
        return 0
    payload = derive(listing, read_covered(args.exclude_jsonl))
    _write_new(args.out, json.dumps(payload, ensure_ascii=False, indent=1) + "\n")
    print(len(payload["plan"]["tasks"]))
    return 0


if __name__ == "__main__":
    import sys

    raise SystemExit(main(sys.argv[1:]))
