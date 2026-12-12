"""Summary of the `measure` pass of the evaluation chain (the same small job run with 1, 2 and 3 concurrent processes in turn). No GPU, standard library only. The result is not to be used for any claim about unseen embodiments.

Input (under `--root`, one `pass_s<slots>/` per concurrency level):
  `start_epoch.txt` and `end_epoch.txt` (start and end of the pass), `collect/meta.json` (output of `collect` in tools/merge_eval_shards.py; per-job n_tasks and eval_s),
  `eval/<job>/start_epoch.txt` and `end_epoch.txt` (start and end of each job). `--sampler` is a sample every 5 to 10 seconds (`<epoch> <MemAvailable KB> <cpu busy jiffies> <cpu total jiffies> <GPU memory MiB>`).
Output, per pass: number of slots, wall-clock time, episodes per hour, in-process seconds per episode (sum of eval_s / episodes), mean startup seconds (job wall time - eval_s), minimum MemAvailable (KB), mean and maximum CPU utilisation, and maximum GPU memory.

The recommendation rule is frozen here before measuring. **It is advice, not a substitute for the user's decision**:
  A pass with s slots is "feasible" if the minimum MemAvailable is at least MIN_MEM_KB (3,000,000 KB; twice the 1,500,000 KB floor below which the memory monitor kills) and the mean CPU utilisation is below MAX_CPU_PERCENT (95).
  Recommendation = if the smallest slot count is feasible, the largest s reached by increasing the slot count as long as the next count s is feasible and its episodes per hour are at least MIN_GAIN (1.15) times those of the previous count. If the smallest slot count is not feasible, null.
No defaults. No `try` / `except`. Fails if the output path already exists.
"""

from __future__ import annotations

import argparse
import json
import pathlib
from typing import Sequence

MIN_MEM_KB = 3_000_000
MAX_CPU_PERCENT = 95.0
MIN_GAIN = 1.15


class MeasureUnusable(RuntimeError):
    """The measure records do not have the form this tool expects."""


def _int_file(path: pathlib.Path) -> int:
    if not path.is_file():
        raise MeasureUnusable(f"{path} is missing")
    return int(path.read_text(encoding="utf-8").strip())


def read_samples(path: pathlib.Path) -> list[tuple[int, int, int, int, int]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            fields = line.split()
            if len(fields) != 5:
                raise MeasureUnusable(f"{path}: a sample must have 5 fields, got {line!r}")
            rows.append(tuple(int(field) for field in fields))
    return rows


def summarize_pass(folder: pathlib.Path, samples: Sequence[tuple[int, int, int, int, int]]) -> dict:
    start, end = _int_file(folder / "start_epoch.txt"), _int_file(folder / "end_epoch.txt")
    if end <= start:
        raise MeasureUnusable(f"{folder}: the pass ends ({end}) before it starts ({start})")
    if not (folder / "collect" / "meta.json").is_file():
        raise MeasureUnusable(f"{folder}: collect/meta.json is missing (collect did not run)")
    meta = json.loads((folder / "collect" / "meta.json").read_text(encoding="utf-8"))
    episodes = sum(job["n_tasks"] for job in meta["jobs"])
    in_window = [row for row in samples if start <= row[0] <= end]
    if len(in_window) < 2:
        raise MeasureUnusable(f"{folder}: fewer than 2 samples in the pass window [{start}, {end}]")
    cpu = []
    for (_, _, busy_a, total_a, _), (_, _, busy_b, total_b, _) in zip(in_window, in_window[1:]):
        if total_b > total_a:
            cpu.append(100.0 * (busy_b - busy_a) / (total_b - total_a))
    if not cpu:
        raise MeasureUnusable(f"{folder}: no CPU interval could be computed")
    startups = []
    for job in meta["jobs"]:
        wall = _int_file(folder / "eval" / job["name"] / "end_epoch.txt") - _int_file(folder / "eval" / job["name"] / "start_epoch.txt")
        startups.append(wall - job["eval_s"])
    wall_s = end - start
    return {"episodes": episodes, "jobs": len(meta["jobs"]), "wall_s": wall_s, "episodes_per_hour": episodes / wall_s * 3600.0,
            "seconds_per_episode_in_process": sum(job["eval_s"] for job in meta["jobs"]) / episodes, "startup_s_mean": sum(startups) / len(startups),
            "min_mem_available_kb": min(row[1] for row in in_window), "cpu_percent_mean": sum(cpu) / len(cpu), "cpu_percent_max": max(cpu),
            "gpu_mem_mib_max": max(row[4] for row in in_window), "samples": len(in_window)}


def recommend(passes: dict[int, dict]) -> int | None:
    def feasible(info: dict) -> bool:
        return info["min_mem_available_kb"] >= MIN_MEM_KB and info["cpu_percent_mean"] < MAX_CPU_PERCENT

    slots = sorted(passes)
    if not feasible(passes[slots[0]]):
        return None
    chosen = slots[0]
    for previous, current in zip(slots, slots[1:]):
        if feasible(passes[current]) and passes[current]["episodes_per_hour"] >= MIN_GAIN * passes[previous]["episodes_per_hour"]:
            chosen = current
        else:
            break
    return chosen


def summarize(root: pathlib.Path, sampler: pathlib.Path) -> dict:
    samples = read_samples(sampler)
    folders = sorted(root.glob("pass_s[0-9]*"))
    if not folders:
        raise MeasureUnusable(f"no pass_s<slots> directory under {root}")
    passes = {int(folder.name.removeprefix("pass_s")): summarize_pass(folder, samples) for folder in folders}
    return {"spec": "snow0-libero-plus", "rule": {"min_mem_kb": MIN_MEM_KB, "max_cpu_percent": MAX_CPU_PERCENT, "min_gain": MIN_GAIN},
            "passes": {str(slots): info for slots, info in sorted(passes.items())}, "recommended_slots": recommend(passes)}


def table(summary: dict) -> str:
    lines = ["slots  episodes  wall_s  episodes/h  s/episode(in process)  startup_s  min MemAvail(KB)  cpu% mean/max  gpu MiB max"]
    for slots, info in summary["passes"].items():
        lines.append(f"{slots:>5}  {info['episodes']:>8}  {info['wall_s']:>6}  {info['episodes_per_hour']:>10.1f}  {info['seconds_per_episode_in_process']:>21.1f}  {info['startup_s_mean']:>9.1f}  "
                     f"{info['min_mem_available_kb']:>16}  {info['cpu_percent_mean']:>5.1f}/{info['cpu_percent_max']:<5.1f}  {info['gpu_mem_mib_max']:>11}")
    lines.append(f"recommended_slots (advisory; the rule is frozen in tools/eval_measure.py): {summary['recommended_slots']}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=pathlib.Path, required=True)
    parser.add_argument("--sampler", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    return parser


def main(argv: Sequence[str]) -> int:
    args = build_parser().parse_args(list(argv))
    if args.out.exists():
        raise MeasureUnusable(f"{args.out} already exists")
    summary = summarize(args.root, args.sampler)
    args.out.write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(table(summary))
    return 0


if __name__ == "__main__":
    import sys

    raise SystemExit(main(sys.argv[1:]))
