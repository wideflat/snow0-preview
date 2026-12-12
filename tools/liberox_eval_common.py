"""Tools for subsampling and aggregating the LIBERO-X evaluation.

`eval_template.py` (the LIBERO-X evaluation client; **never modified**) runs every bddl file under `--bddl-root/LEVELn/`. All of them are about 30,000 episodes, so
**the subsampling builds roots that contain only the bddl files to be run** (nothing is added to the template).

  `subsample`: choose from the original bddl files (`LEVEL1` to `LEVEL4`) by seed, and split them into `shards` roots so that several clients can run in parallel on one machine.
    L1 to L3 use the tasks at the same positions in natural order (this reduces the noise in the differences between levels) / L4 is a separate draw / L5 is a subset of the tasks chosen for L4 x the 5 paraphrases (the template picks the paraphrase with `(episode number // 2) % 5`, so 10 trials = 5 paraphrases x 2 times).
    Output: `manifest.json` (the seed, the bddl names chosen for each level, the number of trials), and `shardK/LEVELn/*.bddl` and `l5_shardK/LEVEL4/*.bddl` (copies of the originals).
  `aggregate`: collect the `results_LEVELn.jsonl` that each client wrote and check them against the manifest (missing, extra or duplicate episodes fail). It reports the success rate per level, the standard error from the spread between tasks, the mean M over the 5 levels, and
    the reading band. A `scene_init` failure (the environment could not be built) counts as a failure, and the tool fails if they exceed 1% of the total.
  `curve`: from M at 20k, 40k and 80k, report `still_improving` (M(80k) - M(40k) >= 4.0 points).

No default values. No `try` / `except`. Fails if the output path already exists. The results must not be used for any claim about unseen embodiments.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import random
import re
import shutil
import statistics
from typing import Mapping, Sequence

LEVELS = ("LEVEL1", "LEVEL2", "LEVEL3", "LEVEL4")
ALL_LEVELS = (*LEVELS, "LEVEL5")
TRIALS = {"LEVEL1": 2, "LEVEL2": 2, "LEVEL3": 2, "LEVEL4": 2, "LEVEL5": 10}
SCENE_INIT_LIMIT = 0.01
BAND_EDGES = (("pi05_class", 36.3), ("between", 20.6), ("pi0_class", 12.0))        # the reading bands: the reported pi0.5 39.3, GR00T 1.5 23.6 and pi0 15.0, each minus a margin of 3.0
NEAR_BOUNDARY = 3.0
STILL_IMPROVING = 4.0


class LiberoXEvalUnusable(RuntimeError):
    """The subsampling plan or the results do not have the expected form."""


def natural_key(name: str) -> list:
    return [int(token) if token.isdigit() else token for token in re.split(r"(\d+)", name)]


def plan(files: Mapping[str, Sequence[str]], seed: int, per_level: int, level5_tasks: int) -> dict:
    """The bddl names chosen for each level (in natural order) and the number of trials. The same seed gives the same result."""
    if set(files) != set(LEVELS):
        raise LiberoXEvalUnusable(f"the source must have exactly {LEVELS}, got {sorted(files)}")
    ordered = {level: sorted(files[level], key=natural_key) for level in LEVELS}
    counts = {level: len(names) for level, names in ordered.items()}
    if len({counts["LEVEL1"], counts["LEVEL2"], counts["LEVEL3"]}) != 1:
        raise LiberoXEvalUnusable(f"LEVEL1-3 must have the same number of tasks (same task positions are shared), got {counts}")
    if min(counts.values()) < per_level:
        raise LiberoXEvalUnusable(f"a level has fewer tasks than per_level={per_level}: {counts}")
    if level5_tasks > per_level:
        raise LiberoXEvalUnusable(f"level5_tasks={level5_tasks} exceeds per_level={per_level}")
    shared = sorted(random.Random(seed).sample(range(counts["LEVEL1"]), per_level))
    level4 = sorted(random.Random(seed + 1).sample(range(counts["LEVEL4"]), per_level))
    selected = {level: [ordered[level][i] for i in shared] for level in ("LEVEL1", "LEVEL2", "LEVEL3")}
    selected["LEVEL4"] = [ordered["LEVEL4"][i] for i in level4]
    level5 = [selected["LEVEL4"][i] for i in sorted(random.Random(seed + 2).sample(range(per_level), level5_tasks))]
    return {"seed": seed, "per_level": per_level, "level5_tasks": level5_tasks, "trials": dict(TRIALS), "levels": selected, "level5": level5}


def write_roots(source: pathlib.Path, out: pathlib.Path, manifest: Mapping, shards: int) -> dict[str, list[pathlib.Path]]:
    """Copy the chosen bddl files from the originals into `shards` roots (round-robin within each level)."""
    if out.exists():
        raise LiberoXEvalUnusable(f"{out} already exists")
    for level in LEVELS:
        for name in manifest["levels"][level]:
            if not (source / level / name).is_file():
                raise LiberoXEvalUnusable(f"missing in the source: {source / level / name}")
    main = [out / f"shard{k}" for k in range(shards)]
    level5 = [out / f"l5_shard{k}" for k in range(shards)]
    for k in range(shards):
        for level in LEVELS:
            (main[k] / level).mkdir(parents=True)
            for name in manifest["levels"][level][k::shards]:
                shutil.copyfile(source / level / name, main[k] / level / name)
        (level5[k] / "LEVEL4").mkdir(parents=True)
        for name in manifest["level5"][k::shards]:
            shutil.copyfile(source / "LEVEL4" / name, level5[k] / "LEVEL4" / name)
    return {"main": main, "level5": level5}


def read_band(mean: float) -> dict:
    """The reading of M (the mean success rate over the 5 levels, in %). `near_boundary` if it is within 3 points of an edge."""
    band = "below_all"
    for name, edge in BAND_EDGES:
        if mean >= edge:
            band = name
            break
    near = any(round(abs(mean - edge), 9) <= NEAR_BOUNDARY for _, edge in BAND_EDGES)
    return {"band": band, "near_boundary": near}


def expected_episodes(manifest: Mapping) -> dict[str, set[tuple[str, int]]]:
    names = {**manifest["levels"], "LEVEL5": manifest["level5"]}
    return {level: {(name, ep) for name in names[level] for ep in range(manifest["trials"][level])} for level in ALL_LEVELS}


def summarize(results: Mapping[str, Sequence[Mapping]], manifest: Mapping) -> dict:
    if set(results) != set(ALL_LEVELS):
        raise LiberoXEvalUnusable(f"the results must cover exactly the levels {ALL_LEVELS}, got {sorted(results)}")
    expected = expected_episodes(manifest)
    levels: dict[str, dict] = {}
    init_failures = 0
    total = 0
    for level in ALL_LEVELS:
        keys = [(pathlib.Path(row["task_file"]).name, row["episode_index"]) for row in results[level]]
        if len(keys) != len(set(keys)):
            raise LiberoXEvalUnusable(f"duplicate episodes in {level}: {sorted({k for k in keys if keys.count(k) > 1})[:3]}")
        extra = set(keys) - expected[level]
        if extra:
            raise LiberoXEvalUnusable(f"unexpected episodes in {level}: {sorted(extra)[:3]}")
        absent = expected[level] - set(keys)
        if absent:
            raise LiberoXEvalUnusable(f"missing episodes in {level}: {len(absent)} (first {sorted(absent)[:3]})")
        per_task: dict[str, list[bool]] = {}
        for row in results[level]:
            per_task.setdefault(pathlib.Path(row["task_file"]).name, []).append(bool(row["success"]))
            init_failures += 1 if row.get("failure_stage") == "scene_init" else 0
        task_rates = [100.0 * sum(v) / len(v) for v in per_task.values()]
        episodes = len(results[level])
        total += episodes
        successes = sum(1 for row in results[level] if row["success"])
        levels[level] = {"episodes": episodes, "successes": successes, "success_rate": 100.0 * successes / episodes, "tasks": len(per_task),
                         "standard_error": statistics.stdev(task_rates) / math.sqrt(len(task_rates))}
    if init_failures > SCENE_INIT_LIMIT * total:
        raise LiberoXEvalUnusable(f"scene_init failures {init_failures} of {total} episodes exceed {SCENE_INIT_LIMIT:.0%}")
    mean = statistics.fmean(levels[level]["success_rate"] for level in ALL_LEVELS)
    standard_error = math.sqrt(sum(levels[level]["standard_error"] ** 2 for level in ALL_LEVELS)) / len(ALL_LEVELS)
    return {"tool": "liberox_eval_common", "levels": levels, "mean_success_rate": mean, "mean_standard_error_approx": standard_error, "scene_init_failures": init_failures,
            "total_episodes": total, "reading": read_band(mean)}


def curve(means: Mapping[str, float]) -> dict:
    for step in ("040000", "080000"):
        if step not in means:
            raise LiberoXEvalUnusable(f"the curve needs the step {step}, got {sorted(means)}")
    return {"points": dict(means), "still_improving": round(means["080000"] - means["040000"], 9) >= STILL_IMPROVING}


def load_results(directory: pathlib.Path) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for path in sorted(directory.rglob("results_*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                out.setdefault(row["scene_group"], []).append(row)
    return out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("subsample")
    for flag in ("--source", "--out"):
        s.add_argument(flag, required=True)
    for flag in ("--seed", "--shards", "--per-level", "--level5-tasks"):
        s.add_argument(flag, type=int, required=True)
    a = sub.add_parser("aggregate")
    for flag in ("--manifest", "--results", "--output"):
        a.add_argument(flag, required=True)
    c = sub.add_parser("curve")
    c.add_argument("--summaries", nargs="+", required=True, help="STEP=summary.json (for example 040000=...)")
    c.add_argument("--output", required=True)
    return parser


def main(argv: Sequence[str] | None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "subsample":
        source, out = pathlib.Path(args.source), pathlib.Path(args.out)
        files = {level: [p.name for p in (source / level).glob("*.bddl")] for level in LEVELS}
        manifest = plan(files, seed=args.seed, per_level=args.per_level, level5_tasks=args.level5_tasks)
        write_roots(source, out, manifest, args.shards)
        with open(out / "manifest.json", "x", encoding="utf-8") as handle:
            handle.write(json.dumps({**manifest, "shards": args.shards}, indent=2) + "\n")
        print(json.dumps({level: len(names) for level, names in manifest["levels"].items()} | {"LEVEL5_tasks": len(manifest["level5"])}))
        return 0
    if args.command == "aggregate":
        manifest = json.loads(pathlib.Path(args.manifest).read_text(encoding="utf-8"))
        summary = summarize(load_results(pathlib.Path(args.results)), manifest)
        with open(args.output, "x", encoding="utf-8") as handle:
            handle.write(json.dumps({**summary, "manifest": args.manifest}, indent=2) + "\n")
        print(json.dumps({"mean": summary["mean_success_rate"], "reading": summary["reading"]}))
        return 0
    means = {}
    for item in args.summaries:
        step, path = item.split("=", 1)
        means[step] = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))["mean_success_rate"]
    result = curve(means)
    with open(args.output, "x", encoding="utf-8") as handle:
        handle.write(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(None))
