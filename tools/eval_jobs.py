"""Tool that builds the job list for a LIBERO-plus evaluation (no GPU, standard library only).

It decides the jobs handed to the evaluation queue. **One job = one checkpoint x one suite x up to `--max-tasks` consecutive tasks**
(one lerobot-eval invocation. The environment is created and closed per task inside a job, so only one environment is held at a time however many tasks there are).

  - `--plan` is a `plan.json` (the output of `plan` in `tools/eval_libero_plus.py`, a stratified subset) or the string `all`, meaning all 10,030 tasks.
  - Jobs are laid out in a **deterministic order** (longest suite first: libero_10 -> spatial -> goal -> object, then checkpoint, then chunk number) and numbered from 0.
  - `--shard i/n` (0 <= i < n) keeps **only the jobs whose number % n == i**. It is how several machines share the same list: the union of all shards equals the whole list, and they do not overlap.
  - Standard output gets one line per job (`name|step|suite|[id,id,...]|n_tasks`, no spaces). `--out` receives everything as JSON (fails if it already exists).

No defaults. No `try` / `except`. Out-of-range, duplicate, unknown-suite, invalid-step and invalid-shard inputs fail. The result is not to be used for any claim about unseen embodiments.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
from typing import Sequence

from tools.eval_libero_plus import SUITE_COUNTS

SUITE_ORDER = ("libero_10", "libero_spatial", "libero_goal", "libero_object")      # Submission order (longest first; same as the evaluation queue script)
STEP_PATTERN = re.compile(r"^[0-9]{6}$")
SHARD_PATTERN = re.compile(r"^(0|[1-9][0-9]*)/([1-9][0-9]*)$")


class EvalJobsUnusable(RuntimeError):
    """The plan, step, shard or chunk size does not have the form this tool expects."""


def plan_identity(plan: str) -> str:
    """`all` is returned as is; for a file, its sha256 (the merge step cross-checks it)."""
    if plan == "all":
        return "all"
    return hashlib.sha256(pathlib.Path(plan).read_bytes()).hexdigest()


def read_tasks(plan: str) -> list[list]:
    """Read the list of `[suite, task_index]` from the plan and validate it (duplicates, out of range, unknown suite, empty)."""
    if plan == "all":
        return [[suite, index] for suite in SUITE_ORDER for index in range(SUITE_COUNTS[suite])]
    tasks = json.loads(pathlib.Path(plan).read_text(encoding="utf-8"))["subset"]["tasks"]
    if not tasks:
        raise EvalJobsUnusable("the plan has no tasks")
    seen = set()
    for suite, index in tasks:
        if suite not in SUITE_COUNTS:
            raise EvalJobsUnusable(f"unknown suite {suite!r} in the plan")
        if type(index) is not int or not 0 <= index < SUITE_COUNTS[suite]:
            raise EvalJobsUnusable(f"task index out of range for {suite}: {index!r}")
        if (suite, index) in seen:
            raise EvalJobsUnusable(f"duplicate task in the plan: {[suite, index]}")
        seen.add((suite, index))
    return [list(task) for task in tasks]


def chunk_sizes(n: int, max_tasks: int) -> list[int]:
    """Split n items into chunks of at most max_tasks items, with sizes differing by at most 1."""
    if max_tasks < 1:
        raise EvalJobsUnusable(f"max_tasks must be at least 1, got {max_tasks}")
    if n < 1:
        raise EvalJobsUnusable("nothing to split")
    chunks = -(-n // max_tasks)
    base, extra = divmod(n, chunks)
    return [base + 1 if i < extra else base for i in range(chunks)]


def build_jobs(tasks: Sequence[Sequence], steps: Sequence[str], max_tasks: int) -> list[dict]:
    if not steps:
        raise EvalJobsUnusable("no steps")
    if len(set(steps)) != len(steps) or any(not STEP_PATTERN.match(step) for step in steps):
        raise EvalJobsUnusable(f"steps must be unique 6-digit strings, got {list(steps)}")
    if max_tasks < 1:
        raise EvalJobsUnusable(f"max_tasks must be at least 1, got {max_tasks}")
    by_suite: dict[str, list[int]] = {}
    for suite, index in tasks:
        by_suite.setdefault(suite, []).append(index)
    jobs: list[dict] = []
    for suite in SUITE_ORDER:
        if suite not in by_suite:
            continue
        ids = sorted(by_suite[suite])
        chunks = []
        start = 0
        for size in chunk_sizes(len(ids), max_tasks):
            chunks.append(ids[start:start + size])
            start += size
        for step in steps:
            for number, chunk in enumerate(chunks):
                jobs.append({"name": f"s{step}_{suite}_c{number:03d}", "step": step, "suite": suite, "task_ids": chunk, "n_tasks": len(chunk)})
    return [{**job, "index": index} for index, job in enumerate(jobs)]


def parse_shard(text: str) -> tuple[int, int]:
    match = SHARD_PATTERN.match(text)
    if not match:
        raise EvalJobsUnusable(f"--shard must be i/n with 0 <= i < n, got {text!r}")
    i, n = int(match.group(1)), int(match.group(2))
    if i >= n:
        raise EvalJobsUnusable(f"--shard i must be below n, got {text!r}")
    return i, n


def select_shard(jobs: Sequence[dict], i: int, n: int) -> list[dict]:
    return [job for job in jobs if job["index"] % n == i]


def job_line(job: dict) -> str:
    return f"{job['name']}|{job['step']}|{job['suite']}|[{','.join(str(i) for i in job['task_ids'])}]|{job['n_tasks']}"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--plan", required=True, help="plan.json or all")
    parser.add_argument("--steps", nargs="+", required=True)
    parser.add_argument("--max-tasks", type=int, required=True)
    parser.add_argument("--shard", required=True, help="i/n (0/1 when not splitting)")
    parser.add_argument("--out", type=pathlib.Path, required=True)
    return parser


def main(argv: Sequence[str]) -> int:
    args = build_parser().parse_args(list(argv))
    if args.out.exists():
        raise EvalJobsUnusable(f"{args.out} already exists")
    i, n = parse_shard(args.shard)
    tasks = read_tasks(args.plan)
    everything = build_jobs(tasks, args.steps, args.max_tasks)
    mine = select_shard(everything, i, n)
    if not mine:
        raise EvalJobsUnusable(f"shard {i}/{n} has no jobs (the list has {len(everything)})")
    record = {"spec": "snow0-libero-plus", "plan": plan_identity(args.plan), "steps": list(args.steps), "max_tasks": args.max_tasks, "shard": [i, n],
              "n_jobs_total": len(everything), "n_tasks_total": len(tasks), "jobs": mine}
    args.out.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    for job in mine:
        print(job_line(job))
    return 0


if __name__ == "__main__":
    import sys

    raise SystemExit(main(sys.argv[1:]))
