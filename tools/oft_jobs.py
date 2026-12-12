"""Tool for the job list, the merging of results and the P1 gate of the OFT+ evaluation (the evaluation chain is not part of this release). No GPU; standard library only.

Subcommands:
  p1-jobs    Make one P1 job (tasks 0..9 of the standard LIBERO `libero_spatial`, 10 unperturbed tasks).
  list-jobs  Check a task-list file (the same form as the output of `tools/eval_plan_700.py plan`) and turn it into jobs of chunks of at most `--max-tasks` tasks per suite.
             Writes to `--plan-out` a `plan.json` (`subset.tasks`) that the existing `eval_libero_plus summarize` reads.
  collect    Merge the `episodes.jsonl` of each job into one file, after checking that it matches the job's tasks **exactly**.
  gate       The P1 gate. Pass if the successes within the upstream limit (220 steps for libero_spatial) are at least `GATE_PASS_MIN` (7), stop if below `GATE_STOP_BELOW` (5), ask in between.
  check-conditions  Compare the `conditions.json` of each job (written by tools.oft_plus_eval) with the expectation that the chain built separately from its own constants, by key, value, type and tasks (fails if any one differs).
  weighted   From the summary of `eval_libero_plus summarize`, compute the overall success rate and standard error weighted by the counts of the full set's dimensions (`weighted_total`), for the two tables of the upstream limit and the run limit.

List check (a minimal version of the check in `tools/eval_task_list.py`; **this check should be consolidated there**):
  the path is relative and uses only `[A-Za-z0-9._/-]`, has no `..`, empty or `.` parts and does not start with `-`, and is a regular file inside the root / the expected sha256 equals the sha256 of the file /
  the JSON keys are exactly plan, plan_sha256, classification_sha256 / plan_sha256 = the sha256 of the canonical JSON of the plan / classification_sha256 = the frozen value / the tasks are [suite, task_index] (integers, in range, no duplicates, at least one).

A job = up to `max_tasks` consecutive tasks of one suite (one call of `oft_plus_eval`). **Deterministic order** (longest suite first: libero_10 -> spatial -> goal -> object).
Standard output has one line per job (`name|suite|[id,id,...]|n_tasks`, no spaces). It fails if the output file already exists.

No default values. No `try` / `except`. Do not use the result for the unseen-embodiment judgement of the original project."""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
from typing import Mapping, Sequence

from tools.eval_jobs import SUITE_ORDER, chunk_sizes
from tools.eval_plan_700 import weighted_total
from tools.eval_libero_plus import CLASSIFICATION_SHA256, DIMENSION_COUNTS, OFT_LIMITS, RUN_LIMITS, SUITE_COUNTS

P1_SUITE = "libero_spatial"
P1_TASK_IDS = tuple(range(10))
GATE_N = 10
GATE_PASS_MIN = 7
GATE_STOP_BELOW = 5
LIST_KEYS = ["plan", "plan_sha256", "classification_sha256"]
ROW_KEYS = ["done_step", "success", "success_step", "suite", "task_index"]
HEX64 = re.compile(r"^[0-9a-f]{64}\Z")
PATH_CHARS = re.compile(r"^[A-Za-z0-9._/-]+\Z")


class OftJobsUnusable(RuntimeError):
    """The list, a job or a result row is not in the form this tool expects."""


# ---------- the list file ----------

def body_sha256(plan: Mapping) -> str:
    return hashlib.sha256(json.dumps(plan, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()


def checked_path(root: pathlib.Path, relative: str) -> pathlib.Path:
    parts = relative.split("/")
    if not PATH_CHARS.match(relative) or relative.startswith("-") or any(part in ("", ".", "..") for part in parts):
        raise OftJobsUnusable(f"the list path {relative!r} must be a relative path of [A-Za-z0-9._/-] without '..', '.' or empty parts")
    path = (root / relative).resolve()
    resolved_root = root.resolve()
    if resolved_root not in path.parents:
        raise OftJobsUnusable(f"the list path {relative!r} leaves the root {resolved_root}")
    if not path.is_file():
        raise OftJobsUnusable(f"the list path {relative!r} is not a file under {resolved_root}")
    return path


def check_tasks(tasks: object) -> list[list]:
    if not isinstance(tasks, list):
        raise OftJobsUnusable(f"the tasks must be a list, got {type(tasks).__name__}")
    if not tasks:
        raise OftJobsUnusable("the list has no tasks")
    seen = set()
    for task in tasks:
        if not isinstance(task, list) or len(task) != 2:
            raise OftJobsUnusable(f"every task must be [suite, task_index], got {task!r}")
        suite, index = task
        if not isinstance(suite, str) or suite not in SUITE_COUNTS:
            raise OftJobsUnusable(f"unknown suite {suite!r} in the list")
        if type(index) is not int:
            raise OftJobsUnusable(f"task_index of {suite} must be an integer, got {index!r}")
        if not 0 <= index < SUITE_COUNTS[suite]:
            raise OftJobsUnusable(f"task_index out of range for {suite} (0..{SUITE_COUNTS[suite] - 1}): {index}")
        if (suite, index) in seen:
            raise OftJobsUnusable(f"duplicate task in the list: {[suite, index]}")
        seen.add((suite, index))
    return [list(task) for task in tasks]


def load_task_list(root: pathlib.Path, relative: str, expected_sha256: str) -> dict:
    """Check and return `{path, sha256, plan_sha256, plan, tasks}`."""
    if not HEX64.match(expected_sha256):
        raise OftJobsUnusable(f"the expected list sha256 must be 64 lowercase hex characters, got {expected_sha256!r}")
    path = checked_path(root, relative)
    data = path.read_bytes()
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected_sha256:
        raise OftJobsUnusable(f"{relative} has sha256 {actual}, expected {expected_sha256}")
    payload = json.loads(data.decode("utf-8"))
    if not isinstance(payload, dict):
        raise OftJobsUnusable(f"{relative} must be a JSON object")
    if sorted(payload) != sorted(LIST_KEYS):
        raise OftJobsUnusable(f"{relative} must have the keys {LIST_KEYS}, got {sorted(payload)}")
    plan = payload["plan"]
    if not isinstance(plan, dict):
        raise OftJobsUnusable(f"plan of {relative} must be an object")
    if payload["plan_sha256"] != body_sha256(plan):
        raise OftJobsUnusable(f"plan_sha256 of {relative} is {payload['plan_sha256']!r}, the plan body has {body_sha256(plan)}")
    if payload["classification_sha256"] != CLASSIFICATION_SHA256:
        raise OftJobsUnusable(f"classification_sha256 of {relative} is {payload['classification_sha256']!r}, expected {CLASSIFICATION_SHA256}")
    if "tasks" not in plan:
        raise OftJobsUnusable(f"plan of {relative} has no tasks")
    return {"path": relative, "sha256": actual, "plan_sha256": payload["plan_sha256"], "plan": plan, "tasks": check_tasks(plan["tasks"])}


def build_plan_json(listing: Mapping) -> dict:
    """The plan.json (`subset.tasks`) that the existing tool (`eval_libero_plus summarize`) reads. It carries the origin of the list, so a different list gives a different plan.json."""
    tasks = listing["tasks"]
    return {"spec": "snow0-libero-plus", "classification_sha256": CLASSIFICATION_SHA256, "suite_counts": SUITE_COUNTS, "dimension_counts": DIMENSION_COUNTS,
            "task_list": {"path": listing["path"], "sha256": listing["sha256"], "plan_sha256": listing["plan_sha256"], "n_tasks": len(tasks)},
            "subset": {"size": len(tasks), "allocation": {}, "tasks": tasks}}


# ---------- jobs ----------

def p1_tasks() -> list[list]:
    return [[P1_SUITE, index] for index in P1_TASK_IDS]


def build_jobs(tasks: Sequence[Sequence], max_tasks: int) -> list[dict]:
    if type(max_tasks) is not int or max_tasks < 1:
        raise OftJobsUnusable(f"max_tasks must be a positive int, got {max_tasks!r}")
    checked = check_tasks([list(task) for task in tasks])
    by_suite: dict[str, list[int]] = {}
    for suite, index in checked:
        by_suite.setdefault(suite, []).append(index)
    built: list[dict] = []
    for suite in SUITE_ORDER:
        if suite not in by_suite:
            continue
        ids = sorted(by_suite[suite])
        start = 0
        for number, size in enumerate(chunk_sizes(len(ids), max_tasks)):
            built.append({"name": f"oft_{suite}_c{number:03d}", "suite": suite, "task_ids": ids[start:start + size], "n_tasks": size})
            start += size
    return [{**job, "index": index} for index, job in enumerate(built)]


def job_line(job: Mapping) -> str:
    return f"{job['name']}|{job['suite']}|[{','.join(str(i) for i in job['task_ids'])}]|{job['n_tasks']}"


# ---------- result rows ----------

def check_row(row: object, where: str) -> Mapping:
    """Shape, types, consistency of success with success_step, and the run limit. The form that `summarize` reads (suite, task_index, success, success_step, done_step)."""
    if not isinstance(row, dict) or sorted(row) != ROW_KEYS:
        raise OftJobsUnusable(f"{where}: a result row must have exactly the keys {ROW_KEYS}, got {sorted(row) if isinstance(row, dict) else type(row).__name__}")
    suite, index, success, step, done = row["suite"], row["task_index"], row["success"], row["success_step"], row["done_step"]
    if not isinstance(suite, str) or suite not in RUN_LIMITS:
        raise OftJobsUnusable(f"{where}: unknown suite {suite!r}")
    if type(index) is not int:
        raise OftJobsUnusable(f"{where}: task_index must be an int, got {index!r}")
    if type(success) is not bool:
        raise OftJobsUnusable(f"{where}: success must be a bool, got {success!r}")
    if success:
        if type(step) is not int or step < 1:
            raise OftJobsUnusable(f"{where}: a success needs success_step to be a positive int, got {step!r}")
        if step > RUN_LIMITS[suite]:
            raise OftJobsUnusable(f"{where}: success_step {step} is over the run limit {RUN_LIMITS[suite]} of {suite}")
        if done != step:
            raise OftJobsUnusable(f"{where}: done_step {done!r} must equal success_step {step} for a success")
    else:
        if step is not None:
            raise OftJobsUnusable(f"{where}: a failure must have success_step null, got {step!r}")
        if done != RUN_LIMITS[suite]:
            raise OftJobsUnusable(f"{where}: done_step {done!r} must be the run limit {RUN_LIMITS[suite]} for a failure")
    return row


def read_rows(path: pathlib.Path) -> list[dict]:
    if not path.is_file():
        raise OftJobsUnusable(f"{path} does not exist")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def collect(record: Mapping, root: pathlib.Path) -> list[dict]:
    merged: list[dict] = []
    for job in record["jobs"]:
        path = root / job["name"] / "episodes.jsonl"
        rows = read_rows(path)
        if len(rows) != job["n_tasks"]:
            raise OftJobsUnusable(f"{job['name']}: {len(rows)} rows, expected {job['n_tasks']} ({path})")
        seen = set()
        for row in rows:
            checked = check_row(row, job["name"])
            if checked["suite"] != job["suite"]:
                raise OftJobsUnusable(f"{job['name']}: a row has suite {checked['suite']!r}, the job is {job['suite']!r}")
            if checked["task_index"] not in job["task_ids"]:
                raise OftJobsUnusable(f"{job['name']}: task_index {checked['task_index']} is not in the job {job['task_ids']}")
            if checked["task_index"] in seen:
                raise OftJobsUnusable(f"{job['name']}: duplicate row for task_index {checked['task_index']}")
            seen.add(checked["task_index"])
        merged.extend(rows)
    return merged


# ---------- the P1 gate ----------

def gate(rows: Sequence[Mapping]) -> dict:
    if len(rows) != GATE_N:
        raise OftJobsUnusable(f"the gate needs exactly the {GATE_N} plain {P1_SUITE} tasks, got {len(rows)} rows")
    for row in rows:
        check_row(row, "gate")
    if sorted((row["suite"], row["task_index"]) for row in rows) != sorted((P1_SUITE, index) for index in P1_TASK_IDS):
        raise OftJobsUnusable(f"the gate needs exactly the tasks {P1_SUITE}:0..{GATE_N - 1} once each")
    within = sum(1 for row in rows if row["success"] and row["success_step"] <= OFT_LIMITS[row["suite"]])
    run = sum(1 for row in rows if row["success"])
    if within >= GATE_PASS_MIN:
        verdict = "pass"
    elif within < GATE_STOP_BELOW:
        verdict = "stop"
    else:
        verdict = "ask"
    return {"spec": "snow0-libero-plus", "n": len(rows), "passes_oft_limit": within, "passes_run_limit": run, "oft_limit_steps": OFT_LIMITS[P1_SUITE], "run_limit_steps": RUN_LIMITS[P1_SUITE],
            "pass_min": GATE_PASS_MIN, "stop_below": GATE_STOP_BELOW, "verdict": verdict}


# ---------- matching the conditions ----------

CONDITION_KEYS = ["checkpoint", "dataset_statistics_sha256", "device", "dtype", "env_resolution", "env_seed", "num_open_loop_steps", "num_steps_wait", "preproc_variant", "run_limits", "spec",
                  "upstream_commit"]


def same_value(a: object, b: object) -> bool:
    """Equal including the type (`7.0` and `7`, and `True` and `1`, are not treated as equal). A dict is compared recursively key by key."""
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        return sorted(a) == sorted(b) and all(same_value(a[key], b[key]) for key in a)
    return type(a) is type(b) and a == b


def check_conditions(jobs_record: Mapping, root: pathlib.Path, expected: Mapping) -> None:
    """The `<root>/<name>/conditions.json` of each job must equal `expected` (all keys other than `tasks`), and its `tasks` must equal the job's tasks including the order."""
    if sorted(expected) != CONDITION_KEYS:
        raise OftJobsUnusable(f"the expected conditions must have exactly the keys {CONDITION_KEYS}, got {sorted(expected)}")
    for job in jobs_record["jobs"]:
        path = root / job["name"] / "conditions.json"
        if not path.is_file():
            raise OftJobsUnusable(f"{job['name']}: {path} (conditions.json) does not exist")
        record = json.loads(path.read_text(encoding="utf-8"))
        if sorted(record) != sorted([*CONDITION_KEYS, "tasks"]):
            raise OftJobsUnusable(f"{job['name']}: conditions.json has the keys {sorted(record)}, expected {sorted([*CONDITION_KEYS, 'tasks'])}")
        for key in CONDITION_KEYS:
            if not same_value(record[key], expected[key]):
                raise OftJobsUnusable(f"{job['name']}: {key} is {record[key]!r}, expected {expected[key]!r}")
        want_tasks = [[job["suite"], index] for index in job["task_ids"]]
        if record["tasks"] != want_tasks:
            raise OftJobsUnusable(f"{job['name']}: tasks in conditions.json differ from the job's tasks ({len(record['tasks'])} vs {len(want_tasks)})")


# ---------- weighted overall value ----------

def weighted(summary: Mapping) -> dict:
    result = {}
    for table in ("oft_limit", "run_limit"):
        if table not in summary or "dimension" not in summary[table]:
            raise OftJobsUnusable(f"the summary has no {table}.dimension table")
        dimension = summary[table]["dimension"]
        successes = {name: entry["successes"] for name, entry in dimension.items()}
        sizes = {name: entry["n"] for name, entry in dimension.items()}
        got = weighted_total(successes, sizes, DIMENSION_COUNTS)
        result[table] = {**got, "n": sum(sizes.values()), "successes": sum(successes.values())}
    return {"spec": "snow0-libero-plus", **result}


# ---------- entry point ----------

def write_new(path: pathlib.Path, text: str) -> None:
    if path.exists():
        raise OftJobsUnusable(f"{path} already exists")
    path.write_text(text, encoding="utf-8")


def jobs_record(mode: str, listing: Mapping | None, max_tasks: int, tasks: Sequence[Sequence]) -> dict:
    built = build_jobs(tasks, max_tasks)
    summary = None if listing is None else {"path": listing["path"], "sha256": listing["sha256"], "plan_sha256": listing["plan_sha256"], "n_tasks": len(listing["tasks"])}
    return {"spec": "snow0-libero-plus", "mode": mode, "list": summary, "max_tasks": max_tasks, "n_tasks_total": len(tasks), "n_jobs": len(built), "jobs": built}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p1 = sub.add_parser("p1-jobs")
    p1.add_argument("--max-tasks", type=int, required=True)
    p1.add_argument("--out", type=pathlib.Path, required=True)
    lst = sub.add_parser("list-jobs")
    lst.add_argument("--root", type=pathlib.Path, required=True)
    lst.add_argument("--list", required=True, help="path relative to the root")
    lst.add_argument("--sha256", required=True, help="sha256 of the list file (64 lowercase hex digits)")
    lst.add_argument("--max-tasks", type=int, required=True)
    lst.add_argument("--out", type=pathlib.Path, required=True)
    lst.add_argument("--plan-out", type=pathlib.Path, required=True)
    col = sub.add_parser("collect")
    col.add_argument("--jobs", type=pathlib.Path, required=True)
    col.add_argument("--root", type=pathlib.Path, required=True)
    col.add_argument("--out", type=pathlib.Path, required=True)
    gat = sub.add_parser("gate")
    gat.add_argument("--episodes", type=pathlib.Path, required=True)
    gat.add_argument("--out", type=pathlib.Path, required=True)
    cond = sub.add_parser("check-conditions")
    cond.add_argument("--jobs", type=pathlib.Path, required=True)
    cond.add_argument("--root", type=pathlib.Path, required=True)
    cond.add_argument("--expected", type=pathlib.Path, required=True)
    wei = sub.add_parser("weighted")
    wei.add_argument("--summary", type=pathlib.Path, required=True)
    wei.add_argument("--out", type=pathlib.Path, required=True)
    return parser


def main(argv: Sequence[str]) -> int:
    args = build_parser().parse_args(list(argv))
    if args.command == "p1-jobs":
        if args.out.exists():
            raise OftJobsUnusable(f"{args.out} already exists")
        record = jobs_record("p1", None, args.max_tasks, p1_tasks())
        write_new(args.out, json.dumps(record, indent=1) + "\n")
        for job in record["jobs"]:
            print(job_line(job))
    elif args.command == "list-jobs":
        for path in (args.out, args.plan_out):
            if path.exists():
                raise OftJobsUnusable(f"{path} already exists")
        listing = load_task_list(args.root, args.list, args.sha256)
        record = jobs_record("list", listing, args.max_tasks, listing["tasks"])
        write_new(args.out, json.dumps(record, indent=1) + "\n")
        write_new(args.plan_out, json.dumps(build_plan_json(listing), indent=1) + "\n")
        for job in record["jobs"]:
            print(job_line(job))
    elif args.command == "collect":
        if args.out.exists():
            raise OftJobsUnusable(f"{args.out} already exists")
        merged = collect(json.loads(args.jobs.read_text(encoding="utf-8")), args.root)
        write_new(args.out, "".join(json.dumps(row) + "\n" for row in merged))
    elif args.command == "check-conditions":
        check_conditions(json.loads(args.jobs.read_text(encoding="utf-8")), args.root, json.loads(args.expected.read_text(encoding="utf-8")))
    elif args.command == "weighted":
        if args.out.exists():
            raise OftJobsUnusable(f"{args.out} already exists")
        write_new(args.out, json.dumps(weighted(json.loads(args.summary.read_text(encoding="utf-8"))), indent=1) + "\n")
    else:
        if args.out.exists():
            raise OftJobsUnusable(f"{args.out} already exists")
        verdict = gate(read_rows(args.episodes))
        write_new(args.out, json.dumps(verdict, indent=1) + "\n")
        print(verdict["verdict"])
    return 0


if __name__ == "__main__":
    import sys

    raise SystemExit(main(sys.argv[1:]))
