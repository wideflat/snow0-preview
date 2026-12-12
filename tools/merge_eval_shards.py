"""A tool that checks the results of a LIBERO-plus evaluation job by job and gathers them into one checkpoint on one machine (`collect`), and merges several machines (shards) into one (`merge`).
No GPU, standard library only. Run it **before** `tools/eval_libero_plus.py summarize`. Do not use the result to make claims beyond this benchmark evaluation.

  `collect --jobs jobs.json --root <root of the evaluation output> --out-dir <new directory>` (the chain runs it on each machine)
      jobs.json is the output of tools/eval_jobs.py. It reads each job's `<root>/<name>/episodes.jsonl` (one line per episode, from tools.eval_libero_plus_entry) and
      `<root>/<name>/lerobot_eval/eval_info.json` (the output of lerobot-eval), and checks that they **exactly match the job's task set** (no excess or shortage, no duplicates, no other suite, types,
      no disagreement between success and success_step, and the eval_info total and the per_task flags agree with the rows). For each checkpoint it writes `episodes_<step>.jsonl` (in suite order, task_index ascending) and `meta.json`.
      A checkpoint that has **no job at all in this shard** (this legitimately happens when there are many shards, because jobs are split by index % n) gets no `episodes_<step>.jsonl` and is listed in the
        `steps_without_jobs` of `meta.json` (it is not put in `steps`). **A checkpoint that has jobs but 0 rows still fails, as before.** A shard that has no job at all also fails.
  `merge --plan <plan.json|all> --step <6 digits> --shard-dirs <outputs of collect> ... --out merged.jsonl` (across machines, run locally)
      It checks that the shard indexes are exactly 0..n-1 once each with the same n, the same plan, the count in meta equals the number of rows, and that **the union of the rows is exactly equal to the plan's task set** (a shortage, an excess or a duplicate fails),
      and writes one jsonl. A shard that has no job for the needed checkpoint (listed in `steps_without_jobs`) counts as 0 rows (the union check fails if something is then missing). A checkpoint in neither `steps` nor `steps_without_jobs` fails.
      A meta without the `steps_without_jobs` key is read as the form from before this marker was introduced (every checkpoint has rows). Then pass the result to `summarize --plan <same plan> --results merged.jsonl`.

No default values. No `try` / `except`. It fails if the output path already exists.
"""

from __future__ import annotations

import argparse
import json
import pathlib
from typing import Sequence

from tools.eval_jobs import SUITE_ORDER, plan_identity, read_tasks

REQUIRED = {"suite": str, "task_index": int, "success": bool}


class MergeUnusable(RuntimeError):
    """The job output, shard or plan does not have the shape this tool requires."""


def _sort_key(row: dict) -> tuple[int, int]:
    return SUITE_ORDER.index(row["suite"]), row["task_index"]


def check_row(row: dict, where: str) -> dict:
    """Check the types of one row and the correspondence success <=> success_step."""
    for field, kind in REQUIRED.items():
        if field not in row:
            raise MergeUnusable(f"{where}: the row has no {field}: {row}")
        if type(row[field]) is not kind:
            raise MergeUnusable(f"{where}: {field} must be {kind.__name__}, got {row[field]!r}")
    if "success_step" not in row:
        raise MergeUnusable(f"{where}: the row has no success_step: {row}")
    step = row["success_step"]
    if row["success"]:
        if type(step) is not int or step < 1:
            raise MergeUnusable(f"{where}: a success needs success_step >= 1 (an int), got {step!r}")
    elif step is not None:
        raise MergeUnusable(f"{where}: a failure must have success_step null (no success), got {step!r}")
    if row["suite"] not in SUITE_ORDER:
        raise MergeUnusable(f"{where}: unknown suite {row['suite']!r}")
    return row


def read_rows(path: pathlib.Path, where: str) -> list[dict]:
    if not path.is_file():
        raise MergeUnusable(f"{where}: no episodes file {path}")
    return [check_row(json.loads(line), where) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def check_job(job: dict, root: pathlib.Path) -> tuple[list[dict], dict]:
    """Check the output of one job and return the rows and the timing record."""
    where = f"job {job['name']}"
    rows = read_rows(root / job["name"] / "episodes.jsonl", where)
    expected = {(job["suite"], index) for index in job["task_ids"]}
    keys = [(row["suite"], row["task_index"]) for row in rows]
    if len(keys) != len(set(keys)):
        raise MergeUnusable(f"{where}: duplicate episodes: {sorted({k for k in keys if keys.count(k) > 1})[:3]}")
    extra = set(keys) - expected
    if extra:
        raise MergeUnusable(f"{where}: unexpected episodes: {sorted(extra)[:3]}")
    absent = expected - set(keys)
    if absent:
        raise MergeUnusable(f"{where}: missing episodes: {len(absent)} (first {sorted(absent)[:3]})")
    info_path = root / job["name"] / "lerobot_eval" / "eval_info.json"
    if not info_path.is_file():
        raise MergeUnusable(f"{where}: no eval_info.json at {info_path}")
    info = json.loads(info_path.read_text(encoding="utf-8"))
    overall = info["overall"]
    n_success = sum(row["success"] for row in rows)
    if overall["n_episodes"] != len(rows):
        raise MergeUnusable(f"{where}: eval_info n_episodes {overall['n_episodes']} differs from the {len(rows)} rows")
    if overall["n_success"] != n_success:
        raise MergeUnusable(f"{where}: eval_info n_success {overall['n_success']} differs from the {n_success} successes in the rows")
    by_key = {(row["suite"], row["task_index"]): row["success"] for row in rows}
    seen = {}
    for entry in info["per_task"]:
        flags = entry["metrics"]["successes"]
        if len(flags) != 1 or type(flags[0]) is not bool:
            raise MergeUnusable(f"{where}: per_task entry {entry['task_group']}/{entry['task_id']} has {flags!r}, expected one bool")
        seen[(entry["task_group"], entry["task_id"])] = flags[0]
    if seen != by_key:
        differing = sorted(set(seen) ^ set(by_key))[:3] or sorted(k for k in seen if seen[k] != by_key[k])[:3]
        raise MergeUnusable(f"{where}: eval_info per_task differs from the rows (first {differing})")
    return rows, {"name": job["name"], "step": job["step"], "suite": job["suite"], "n_tasks": job["n_tasks"], "successes": n_success,
                  "eval_s": overall["eval_s"], "eval_ep_s": overall["eval_ep_s"]}


def _write_new(path: pathlib.Path, text: str) -> None:
    if path.exists():
        raise MergeUnusable(f"{path} already exists")
    path.write_text(text, encoding="utf-8")


def collect(jobs_path: pathlib.Path, root: pathlib.Path, out_dir: pathlib.Path) -> dict:
    record = json.loads(jobs_path.read_text(encoding="utf-8"))
    if out_dir.exists():
        raise MergeUnusable(f"{out_dir} already exists")
    if not record["jobs"]:
        raise MergeUnusable(f"this shard has no job at all (shard {record['shard']} of {record['n_jobs_total']} jobs)")
    undeclared = sorted({job["step"] for job in record["jobs"]} - set(record["steps"]))
    if undeclared:
        raise MergeUnusable(f"jobs for steps {undeclared} that jobs.json does not declare (steps {record['steps']})")
    per_step: dict[str, list[dict]] = {step: [] for step in record["steps"] if any(job["step"] == step for job in record["jobs"])}
    steps_without_jobs = [step for step in record["steps"] if step not in per_step]
    timings = []
    for job in record["jobs"]:
        rows, timing = check_job(job, root)
        per_step[job["step"]].extend(rows)
        timings.append(timing)
    out_dir.mkdir(parents=True)
    steps_meta = {}
    for step, rows in per_step.items():
        if not rows:
            raise MergeUnusable(f"step {step} has jobs but no rows in this shard (shard {record['shard']} of {record['n_jobs_total']} jobs)")
        rows = sorted(rows, key=_sort_key)
        _write_new(out_dir / f"episodes_{step}.jsonl", "".join(json.dumps(row) + "\n" for row in rows))
        steps_meta[step] = {"episodes": len(rows), "file": f"episodes_{step}.jsonl", "jobs": sum(1 for job in record["jobs"] if job["step"] == step)}
    meta = {"spec": "snow0-libero-plus", "plan": record["plan"], "shard": record["shard"], "n_jobs_total": record["n_jobs_total"], "steps": steps_meta,
            "steps_without_jobs": steps_without_jobs, "jobs": timings}
    _write_new(out_dir / "meta.json", json.dumps(meta, indent=1) + "\n")
    return meta


def _without_jobs(meta: dict) -> list[str]:
    """The checkpoints for which this shard has no job. A meta without the `steps_without_jobs` key is the form from before that marker was introduced; collect at that time failed unless every checkpoint had rows, so the list is empty."""
    if "steps_without_jobs" in meta:
        return meta["steps_without_jobs"]
    return []


def merge(plan: str, step: str, shard_dirs: Sequence[pathlib.Path], out: pathlib.Path) -> int:
    if out.exists():
        raise MergeUnusable(f"{out} already exists")
    identity = plan_identity(plan)
    metas = [json.loads((folder / "meta.json").read_text(encoding="utf-8")) for folder in shard_dirs]
    ns = {meta["shard"][1] for meta in metas}
    indexes = sorted(meta["shard"][0] for meta in metas)
    if len(ns) != 1 or indexes != list(range(next(iter(ns)))):
        raise MergeUnusable(f"the shards must be 0..n-1 exactly once with one n, got indexes {indexes} and n {sorted(ns)}")
    for folder, meta in zip(shard_dirs, metas, strict=True):
        if meta["plan"] != identity:
            raise MergeUnusable(f"{folder}: the shard was run for plan {meta['plan']}, not {identity}")
        both = sorted(set(meta["steps"]) & set(_without_jobs(meta)))
        if both:
            raise MergeUnusable(f"{folder}: steps {both} are both collected and listed as without jobs")
        if step not in meta["steps"] and step not in _without_jobs(meta):
            raise MergeUnusable(f"{folder}: the shard has no step {step} (it has {sorted(meta['steps'])}, without jobs {_without_jobs(meta)})")
    rows: list[dict] = []
    for folder, meta in zip(shard_dirs, metas, strict=True):
        if step in _without_jobs(meta):
            continue
        part = read_rows(folder / meta["steps"][step]["file"], str(folder))
        if len(part) != meta["steps"][step]["episodes"]:
            raise MergeUnusable(f"{folder}: meta says {meta['steps'][step]['episodes']} episodes for step {step} but the file has {len(part)}")
        rows.extend(part)
    keys = [(row["suite"], row["task_index"]) for row in rows]
    if len(keys) != len(set(keys)):
        raise MergeUnusable(f"duplicate episodes across shards: {sorted({k for k in keys if keys.count(k) > 1})[:3]}")
    expected = {(suite, index) for suite, index in read_tasks(plan)}
    extra = set(keys) - expected
    if extra:
        raise MergeUnusable(f"unexpected episodes: {len(extra)} (first {sorted(extra)[:3]})")
    absent = expected - set(keys)
    if absent:
        raise MergeUnusable(f"missing: {len(absent)} episodes of {len(expected)} (first {sorted(absent)[:3]})")
    _write_new(out, "".join(json.dumps(row) + "\n" for row in sorted(rows, key=_sort_key)))
    return len(rows)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p_collect = sub.add_parser("collect")
    p_collect.add_argument("--jobs", type=pathlib.Path, required=True)
    p_collect.add_argument("--root", type=pathlib.Path, required=True)
    p_collect.add_argument("--out-dir", type=pathlib.Path, required=True)
    p_merge = sub.add_parser("merge")
    p_merge.add_argument("--plan", required=True, help="plan.json or all")
    p_merge.add_argument("--step", required=True)
    p_merge.add_argument("--shard-dirs", type=pathlib.Path, nargs="+", required=True)
    p_merge.add_argument("--out", type=pathlib.Path, required=True)
    return parser


def main(argv: Sequence[str]) -> int:
    args = build_parser().parse_args(list(argv))
    if args.command == "collect":
        meta = collect(args.jobs, args.root, args.out_dir)
        print(json.dumps({"collected": {step: info["episodes"] for step, info in meta["steps"].items()}, "jobs": len(meta["jobs"])}))
        return 0
    count = merge(args.plan, args.step, args.shard_dirs, args.out)
    print(json.dumps({"merged": count, "step": args.step, "shards": len(args.shard_dirs)}))
    return 0


if __name__ == "__main__":
    import sys

    raise SystemExit(main(sys.argv[1:]))
