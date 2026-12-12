"""Import **only the finished jobs** of an evaluation whose machine was taken away by a Spot interruption (the previous attempt) into the current attempt (no GPU, standard library only).

Used by `--resume-from <k>` of the evaluation chain script (not part of this release). The chain downloads the previous attempt's `run/live/` (in S3; it is uploaded each time a job finishes) to a local `--prev-live`, this tool checks it,
and copies the directories of the completed jobs to `--dest` (the current attempt's `eval/`). Copied jobs are not handed to the work queue (only the lines of `--remaining` enter the queue), so they do not run twice.

  import --prev-live <copy of the previous attempt's run/live> --prev-attempt <k> --source-prefix <S3 location> --jobs <current jobs.json> --conditions <current conditions (the version before the resume record)>
         --ckpt-sha <6-digit step>=<sha256.txt just fetched from S3> ... (one per checkpoint) --dest <eval directory> --out <resume.json> --remaining <lines of the remaining jobs>

Checks (if any one differs, `ResumeRefused`; nothing is skipped silently):
  - The previous attempt's jobs.json is **byte-identical** to the current jobs.json (both sha256 values are put in the message). It is identical only for the same plan, checkpoints, shard and chunk size.
  - The previous attempt's conditions.json is the same as the current conditions in everything **except the attempt number and the resume record (resumed_from_attempt, resume_source, imported_jobs)** (commit, concurrency, dtype and image too).
    The previous `attempt` equals `--prev-attempt` and is smaller than the current attempt.
  - The checkpoint sha256.txt is the same as the one the previous attempt recorded (if the checkpoint differs, the job results belong to a different policy). The set of checkpoints is exactly the steps of jobs.json.
  - The previous attempt's `eval/` has no job directory that is not in jobs.json.
Classification of jobs (per job):
  - No directory, or `end_epoch.txt` or `lerobot_eval/eval_info.json` is missing -> **in progress**. Not imported (it is redone from the start). end_epoch.txt is also written for failed jobs, so eval_info.json is required too.
  - Both exist -> **looks complete**. It is passed through tools.merge_eval_shards.check_job (the same check as collect: the rows exactly match the job's task set, no duplicates, and the eval_info total, success count and per_task agree with the rows),
    and the number of lines in episodes.jsonl (blank lines included) must equal n_tasks. If it does not pass, it is refused (this is a mismatch, not "in progress"; a transfer cut off midway is also suspected. Look at the previous attempt's run/live to see what happened).
Record: `{resumed_from_attempt, resume_source, imported_jobs}` (which the chain adds to the current conditions.json) is newly written to `--out`. Standard output gets the whole outcome, including the names of the jobs to be redone.
No default values. No `try` / `except`. It fails if the output path or the copy destination already exists. Copying is done only after all checks pass (nothing is copied when refused). Do not use the result to make claims beyond this benchmark evaluation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import shutil
from typing import Sequence

from tools.eval_jobs import job_line
from tools.merge_eval_shards import check_job

NOT_COMPARED = ("attempt", "resumed_from_attempt", "resume_source", "imported_jobs")
RECORD_KEYS = ("resumed_from_attempt", "resume_source", "imported_jobs")


class ResumeRefused(RuntimeError):
    """The previous attempt's directory cannot be used as a continuation of the current attempt (the jobs.json, conditions, checkpoints or job contents differ)."""


def _file(path: pathlib.Path, what: str) -> pathlib.Path:
    if not path.is_file():
        raise ResumeRefused(f"{what}: {path} is missing from the previous attempt's live place")
    return path


def _check_jobs_json(prev_live: pathlib.Path, jobs_path: pathlib.Path, prev_attempt: int) -> None:
    previous = hashlib.sha256(_file(prev_live / "jobs.json", "jobs.json").read_bytes()).hexdigest()
    current = hashlib.sha256(jobs_path.read_bytes()).hexdigest()
    if previous != current:
        raise ResumeRefused(f"jobs.json of attempt {prev_attempt} differs from the current one (sha256 {previous} vs {current}): not the same plan, steps, shard or job size")


def _check_conditions(prev_live: pathlib.Path, conditions_path: pathlib.Path, prev_attempt: int) -> None:
    previous = json.loads(_file(prev_live / "conditions.json", "conditions.json").read_text(encoding="utf-8"))
    current = json.loads(conditions_path.read_text(encoding="utf-8"))
    if previous["attempt"] != prev_attempt:
        raise ResumeRefused(f"the previous conditions.json says attempt {previous['attempt']!r}, not {prev_attempt} (is this the place of attempt {prev_attempt}?)")
    if not prev_attempt < current["attempt"]:
        raise ResumeRefused(f"the previous attempt {prev_attempt} must be below the current attempt {current['attempt']}")
    kept_previous = {key: value for key, value in previous.items() if key not in NOT_COMPARED}
    kept_current = {key: value for key, value in current.items() if key not in NOT_COMPARED}
    differing = sorted(key for key in set(kept_previous) | set(kept_current) if _side(kept_previous, key) != _side(kept_current, key))
    if differing:
        detail = "; ".join(f"{key}: {_side(kept_previous, key)!r} vs {_side(kept_current, key)!r}" for key in differing)
        raise ResumeRefused(f"conditions.json of attempt {prev_attempt} differs from the current one in {differing} ({detail})")


def _side(conditions: dict, key: str) -> tuple:
    """(present, value), to distinguish a key that is missing on only one side from a key whose value is empty."""
    return (key in conditions, conditions[key] if key in conditions else None)


def _check_checkpoints(prev_live: pathlib.Path, ckpt_marks: dict[str, pathlib.Path], steps: Sequence[str], prev_attempt: int) -> None:
    if sorted(ckpt_marks) != sorted(steps):
        raise ResumeRefused(f"the checkpoint marks cover steps {sorted(ckpt_marks)}, the job list has steps {sorted(steps)}")
    for step in steps:
        previous = _file(prev_live / f"sha256_ckpt_{step}.txt", f"sha256_ckpt_{step}.txt").read_bytes()
        if previous != ckpt_marks[step].read_bytes():
            raise ResumeRefused(f"checkpoint {step} differs from the one attempt {prev_attempt} measured (sha256.txt {previous!r} vs {ckpt_marks[step].read_bytes()!r})")


def _is_finished(folder: pathlib.Path) -> bool:
    return (folder / "end_epoch.txt").is_file() and (folder / "lerobot_eval" / "eval_info.json").is_file()


def import_complete_jobs(prev_live: pathlib.Path, jobs_path: pathlib.Path, conditions_path: pathlib.Path, ckpt_marks: dict[str, pathlib.Path],
                         prev_attempt: int, source_prefix: str, dest: pathlib.Path) -> dict:
    """Check, copy the directories of the completed jobs to dest, and return the record (imported jobs, jobs to redo)."""
    record = json.loads(jobs_path.read_text(encoding="utf-8"))
    _check_jobs_json(prev_live, jobs_path, prev_attempt)
    _check_conditions(prev_live, conditions_path, prev_attempt)
    _check_checkpoints(prev_live, ckpt_marks, record["steps"], prev_attempt)
    root = prev_live / "eval"
    names = [job["name"] for job in record["jobs"]]
    if root.is_dir():
        unknown = sorted(path.name for path in root.iterdir() if path.name not in names)
        if unknown:
            raise ResumeRefused(f"the previous attempt has job directories that are not in the job list: {unknown[:3]}")
    imported, rerun = [], []
    for job in record["jobs"]:
        folder = root / job["name"]
        if not _is_finished(folder):
            rerun.append(job["name"])
            continue
        check_job(job, root)
        lines = len((folder / "episodes.jsonl").read_text(encoding="utf-8").splitlines())
        if lines != job["n_tasks"]:
            raise ResumeRefused(f"job {job['name']}: episodes.jsonl has {lines} lines, the job has {job['n_tasks']} tasks")
        imported.append(job["name"])
    clashes = [name for name in imported if (dest / name).exists()]
    if clashes:
        raise FileExistsError(f"{dest / clashes[0]} already exists ({len(clashes)} imported jobs would overwrite a job directory)")
    for name in imported:
        shutil.copytree(root / name, dest / name)
    return {"resumed_from_attempt": prev_attempt, "resume_source": source_prefix, "imported_jobs": imported, "rerun_jobs": rerun}


def _parse_marks(items: Sequence[str]) -> dict[str, pathlib.Path]:
    marks = {}
    for item in items:
        step, separator, path = item.partition("=")
        if not separator or not step or not path:
            raise ResumeRefused(f"--ckpt-sha must be <step>=<path>, got {item!r}")
        marks[step] = pathlib.Path(path)
    return marks


def _write_new(path: pathlib.Path, text: str) -> None:
    with open(path, "x", encoding="utf-8") as handle:
        handle.write(text)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p_import = sub.add_parser("import")
    p_import.add_argument("--prev-live", type=pathlib.Path, required=True)
    p_import.add_argument("--prev-attempt", type=int, required=True)
    p_import.add_argument("--source-prefix", required=True)
    p_import.add_argument("--jobs", type=pathlib.Path, required=True)
    p_import.add_argument("--conditions", type=pathlib.Path, required=True)
    p_import.add_argument("--ckpt-sha", action="append", required=True)
    p_import.add_argument("--dest", type=pathlib.Path, required=True)
    p_import.add_argument("--out", type=pathlib.Path, required=True)
    p_import.add_argument("--remaining", type=pathlib.Path, required=True)
    return parser


def main(argv: Sequence[str]) -> int:
    args = build_parser().parse_args(list(argv))
    for output in (args.out, args.remaining):
        if output.exists():
            raise FileExistsError(f"{output} already exists")
    outcome = import_complete_jobs(args.prev_live, args.jobs, args.conditions, _parse_marks(args.ckpt_sha), args.prev_attempt, args.source_prefix, args.dest)
    record = json.loads(args.jobs.read_text(encoding="utf-8"))
    remaining = [job for job in record["jobs"] if job["name"] in outcome["rerun_jobs"]]
    _write_new(args.out, json.dumps({key: outcome[key] for key in RECORD_KEYS}, indent=1) + "\n")
    _write_new(args.remaining, "".join(job_line(job) + "\n" for job in remaining))
    print(json.dumps(outcome))
    return 0


if __name__ == "__main__":
    import sys

    raise SystemExit(main(sys.argv[1:]))
