"""Planning and aggregation tool for the LIBERO-plus evaluation (no GPU).

The main subcommands (the CLI also has `identity`, `suite-ids` and `task-arg`):

  `plan`:      Check the public LIBERO-plus `task_classification.json` (sha256, counts per suite, counts per dimension, ids 1..n, unique names) and
               decide from a seed a **stratified subset allocated proportionally per cell of (suite x perturbation dimension)** (about 1,200 items, for measuring intermediate checkpoints).
               The id is 1-based and follows the benchmark's task order (checked against the benchmark's own suite-to-task map), so the LeRobot `task_ids` (0-based) is `id - 1`.
  `summarize`: Match one-row-per-episode results (suite, task_index, success, success_step) against the planned set (fails on anything missing, extra or duplicated),
               and report the success rate and the binomial standard error overall, per dimension, per suite and per difficulty level.
               **For papers whose step limit is unknown, two numbers are produced from the same run:** the value counted with the run's limit (spatial 280), and the value counting
               only successes within the limits of the upstream OpenVLA-OFT evaluation script (220, 280, 300, 520).
  `peak`:      From the overall success rate at each checkpoint, apply the peak rule (among the points whose gap to the maximum is within 2 x SE_d, take the earliest;
               if the maximum is only the final point and its gap to the previous point exceeds 2 x SE_d, the result is "has not plateaued").
  `overlap`:   Apply the rules for the train/eval overlap fraction `f` (null if it cannot be audited): f=0, 0<f<=5%, f>5%, cannot audit.

`success_step` = the number of times the policy advanced the env (the initial 10 waiting steps are not counted) at the moment success first held.
**A successful episode has `success_step` of at least 1 and at most the run limit of its suite; a failed episode has null** (a mismatch fails).
Whether the LeRobot env counts this way is to be checked in a dry run (until then, do not use the numbers within 220 steps).

No default values. No `try` / `except`. It fails if the output file already exists. The public `task_classification.json` is not stored in the repo
(the code repo has no LICENSE; only its sha256 and counts are kept). Do not use the result for the unseen-embodiment judgement of the original project."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import random
from typing import Mapping, Sequence

CLASSIFICATION_SHA256 = "faa87cce3e3ba434da01df7c77523a391b5f2912e4774330b0aa1be5f6a999e6"
SUITE_COUNTS = {"libero_spatial": 2402, "libero_object": 2518, "libero_goal": 2591, "libero_10": 2519}
DIMENSION_COUNTS = {"camera": 1599, "robot": 1550, "language": 1537, "light": 1142, "background": 1076, "noise": 1601, "layout": 1525}
DIMENSION_OF = {"Camera Viewpoints": "camera", "Robot Initial States": "robot", "Language Instructions": "language", "Light Conditions": "light",
                "Background Textures": "background", "Sensor Noise": "noise", "Objects Layout": "layout"}
OFT_LIMITS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520}
RUN_LIMITS = {"libero_spatial": 280, "libero_object": 280, "libero_goal": 300, "libero_10": 520}
DIFFICULTY_LEVELS = (1, 2, 3, 4, 5, None)
# Identity check. The reference is an earlier result (80k steps, the 40 standard LIBERO tasks x 10 runs, 389/400). With the same old settings (seed 1000, n_action_steps 10), measure the first 5 runs of each task (200 episodes) in the new environment.
# Frozen before measuring: 190 or more of 200 (95.0%) reads as 'reproduced' (2.3 SE below the reference's 97.3%, SE about 1.15 points). The control (a variant with the camera assignment swapped, 50 episodes of libero_object) reads as 'the check has power' if it gets 40 (80%) or fewer.
IDENTITY_REFERENCE = (389, 400)
IDENTITY_N = 200
IDENTITY_MIN = 190
CONTROL_N = 50
CONTROL_MAX = 40
PEAK_SIGMAS = 2.0
SMALL_OVERLAP = 0.05


class LiberoPlusEvalUnusable(RuntimeError):
    """The input of a plan, a result or a judgement is not in the expected form."""


def file_sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_classification(path: pathlib.Path, expected_sha256: str, suite_counts: Mapping[str, int], dimension_counts: Mapping[str, int]) -> list[dict]:
    """Check the table and turn it into a list of `{suite, task_index, id, name, dimension, difficulty}`. task_index = id - 1."""
    actual = file_sha256(path)
    if actual != expected_sha256:
        raise LiberoPlusEvalUnusable(f"{path} has sha256 {actual}, expected {expected_sha256}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if list(raw) != list(suite_counts):
        raise LiberoPlusEvalUnusable(f"the suites must be exactly {list(suite_counts)} in this order, got {list(raw)}")
    tasks: list[dict] = []
    for suite, expected in suite_counts.items():
        entries = raw[suite]
        if len(entries) != expected:
            raise LiberoPlusEvalUnusable(f"{suite} has {len(entries)} tasks, expected {expected}")
        if [entry["id"] for entry in entries] != list(range(1, expected + 1)):
            raise LiberoPlusEvalUnusable(f"{suite} ids must be 1..{expected} in order")
        for entry in entries:
            if entry["category"] not in DIMENSION_OF:
                raise LiberoPlusEvalUnusable(f"unknown category {entry['category']!r} in {suite} id {entry['id']}")
            if entry["difficulty_level"] not in DIFFICULTY_LEVELS:
                raise LiberoPlusEvalUnusable(f"unknown difficulty {entry['difficulty_level']!r} in {suite} id {entry['id']}")
            tasks.append({"suite": suite, "task_index": entry["id"] - 1, "id": entry["id"], "name": entry["name"],
                          "dimension": DIMENSION_OF[entry["category"]], "difficulty": entry["difficulty_level"]})
    names = [task["name"] for task in tasks]
    if len(names) != len(set(names)):
        raise LiberoPlusEvalUnusable("task names are not unique")
    counted = {dimension: sum(1 for task in tasks if task["dimension"] == dimension) for dimension in dimension_counts}
    if counted != dict(dimension_counts):
        raise LiberoPlusEvalUnusable(f"dimension counts {counted} differ from {dict(dimension_counts)}")
    return tasks


def allocate(cells: Mapping[tuple[str, str], int], size: int) -> dict[tuple[str, str], int]:
    """Distribute `size` in proportion to the cell sizes (largest-remainder method; ties broken by cell name). Never gives a cell more than its size."""
    total = sum(cells.values())
    if size < 1 or size > total:
        raise LiberoPlusEvalUnusable(f"size must be in 1..{total}, got {size}")
    quotas = {cell: size * count / total for cell, count in cells.items()}
    base = {cell: math.floor(quota) for cell, quota in quotas.items()}
    leftover = size - sum(base.values())
    order = sorted(cells, key=lambda cell: (-(quotas[cell] - base[cell]), cell))
    for cell in order[:leftover]:
        base[cell] += 1
    for cell, count in base.items():
        if count > cells[cell]:
            raise LiberoPlusEvalUnusable(f"cell {cell} was given {count} of {cells[cell]}")
    return base


def plan_subset(tasks: Sequence[Mapping], size: int, seed: int) -> dict:
    """Allocate proportionally per (suite x dimension) cell and choose within each cell from the seed. The same seed gives the same result."""
    cells: dict[tuple[str, str], list[Mapping]] = {}
    for task in tasks:
        cells.setdefault((task["suite"], task["dimension"]), []).append(task)
    allocation = allocate({cell: len(members) for cell, members in cells.items()}, size)
    chosen: list[list] = []
    for cell in sorted(cells):
        rng = random.Random(f"{seed}:{cell[0]}:{cell[1]}")
        picked = rng.sample(sorted(task["task_index"] for task in cells[cell]), allocation[cell])
        chosen.extend([cell[0], index] for index in picked)
    chosen.sort(key=lambda item: (list(SUITE_COUNTS).index(item[0]), item[1]))
    return {"seed": seed, "size": size, "allocation": {f"{suite}/{dimension}": count for (suite, dimension), count in sorted(allocation.items())},
            "tasks": chosen}


def standard_error(successes: int, n: int) -> float:
    if n < 1:
        raise LiberoPlusEvalUnusable("a group has no episodes")
    p = successes / n
    return 100.0 * math.sqrt(p * (1.0 - p) / n)


def _group(rows: Sequence[Mapping]) -> dict:
    n = len(rows)
    successes = sum(1 for row in rows if row["counted"])
    return {"n": n, "successes": successes, "rate": 100.0 * successes / n, "se": standard_error(successes, n)}


def summarize(results: Sequence[Mapping], tasks: Sequence[Mapping], selected: Sequence[Sequence] | None, run_limits: Mapping[str, int],
              oft_limits: Mapping[str, int]) -> dict:
    """If `selected` is None, expect all 10,030 items; otherwise expect exactly that set of (suite, task_index)."""
    by_key = {(task["suite"], task["task_index"]): task for task in tasks}
    expected = set(by_key) if selected is None else {(suite, index) for suite, index in selected}
    if not expected <= set(by_key):
        raise LiberoPlusEvalUnusable(f"the selection has tasks outside the classification: {sorted(expected - set(by_key))[:3]}")
    keys = [(row["suite"], row["task_index"]) for row in results]
    if len(keys) != len(set(keys)):
        raise LiberoPlusEvalUnusable(f"duplicate episodes: {sorted({k for k in keys if keys.count(k) > 1})[:3]}")
    extra = set(keys) - expected
    if extra:
        raise LiberoPlusEvalUnusable(f"unexpected episodes: {sorted(extra)[:3]}")
    absent = expected - set(keys)
    if absent:
        raise LiberoPlusEvalUnusable(f"missing episodes: {len(absent)} (first {sorted(absent)[:3]})")
    rows_run: list[dict] = []
    rows_oft: list[dict] = []
    for row in results:
        suite = row["suite"]
        task = by_key[(suite, row["task_index"])]
        if type(row["success"]) is not bool:
            raise LiberoPlusEvalUnusable(f"success must be a bool: {row}")
        step = row["success_step"]
        if row["success"]:
            if type(step) is not int or step < 1 or step > run_limits[suite]:
                raise LiberoPlusEvalUnusable(f"a success needs 1 <= success_step <= {run_limits[suite]} for {suite}: {row}")
        elif step is not None:
            raise LiberoPlusEvalUnusable(f"a failure must have success_step null: {row}")
        base = {"suite": suite, "dimension": task["dimension"], "difficulty": task["difficulty"]}
        rows_run.append({**base, "counted": row["success"]})
        rows_oft.append({**base, "counted": row["success"] and step <= oft_limits[suite]})

    def table(rows: Sequence[Mapping]) -> dict:
        out = {"total": _group(rows), "dimension": {}, "suite": {}, "difficulty": {}}
        for dimension in DIMENSION_COUNTS:
            members = [row for row in rows if row["dimension"] == dimension]
            if members:
                out["dimension"][dimension] = _group(members)
        for suite in SUITE_COUNTS:
            members = [row for row in rows if row["suite"] == suite]
            if members:
                out["suite"][suite] = _group(members)
        for level in DIFFICULTY_LEVELS:
            members = [row for row in rows if row["difficulty"] == level]
            if members:
                out["difficulty"]["none" if level is None else f"L{level}"] = _group(members)
        return out

    return {"spec": "snow0-libero-plus", "episodes": len(results), "run_limits": dict(run_limits), "oft_limits": dict(oft_limits),
            "run_limit": table(rows_run), "oft_limit": table(rows_oft)}


def read_peak(totals: Mapping[str, Mapping]) -> dict:
    """Apply the peak rule to `{n, successes, rate, se}` (overall, the same subset) for each checkpoint (keyed by a 6-digit step string)."""
    steps = sorted(totals)
    if len(steps) < 2:
        raise LiberoPlusEvalUnusable(f"the peak rule needs at least two checkpoints, got {steps}")
    top = max(steps, key=lambda step: (totals[step]["rate"], step))

    def within(step: str) -> bool:
        gap = totals[top]["rate"] - totals[step]["rate"]
        se_d = math.sqrt(totals[top]["se"] ** 2 + totals[step]["se"] ** 2)
        return gap <= PEAK_SIGMAS * se_d

    close = [step for step in steps if within(step)]
    final = steps[-1]
    previous = steps[-2]
    if top == final and previous not in close:
        return {"status": "not_plateaued", "peak_step": None, "max_step": top, "within_two_se": close}
    return {"status": "plateaued", "peak_step": close[0], "max_step": top, "within_two_se": close}


def task_arg(tasks: Sequence[Sequence]) -> str:
    """Turn the plan's `subset.tasks` (a list of [suite, task_index]) into the form of the `--tasks` option of the image-check tool (`suite:id,...`). Rejects an empty list, an unknown suite and a negative index."""
    if not tasks:
        raise LiberoPlusEvalUnusable("the plan has no tasks")
    parts = []
    for suite, index in tasks:
        if suite not in SUITE_COUNTS or type(index) is not int or not 0 <= index < SUITE_COUNTS[suite]:
            raise LiberoPlusEvalUnusable(f"bad task in the plan: {[suite, index]}")
        parts.append(f"{suite}:{index}")
    return ",".join(parts)


def count_successes(eval_info: Mapping, expected_episodes: int) -> int:
    """Count the successes from the eval_info.json of lerobot-eval (`per_task[].metrics.successes`). Rejects it if the number of episodes differs from the expectation."""
    per_task = eval_info["per_task"]
    flags = [flag for task in per_task for flag in task["metrics"]["successes"]]
    if any(type(flag) is not bool for flag in flags):
        raise LiberoPlusEvalUnusable("eval_info has a non-bool success flag")
    if len(flags) != expected_episodes:
        raise LiberoPlusEvalUnusable(f"eval_info has {len(flags)} episodes, expected {expected_episodes}")
    return sum(flags)


def read_identity(successes: int, control_successes: int) -> dict:
    """Reading of the identity check. If `successes` (out of 200) is at least IDENTITY_MIN it is reproduced. If the control (out of 50) is at most CONTROL_MAX the check has power."""
    if not 0 <= successes <= IDENTITY_N or not 0 <= control_successes <= CONTROL_N:
        raise LiberoPlusEvalUnusable(f"successes out of range: {successes}/{IDENTITY_N}, control {control_successes}/{CONTROL_N}")
    reproduced = successes >= IDENTITY_MIN
    powered = control_successes <= CONTROL_MAX
    if reproduced and powered:
        reading = "reproduced_and_check_has_power"
    elif reproduced:
        reading = "reproduced_but_check_has_no_power"
    else:
        reading = "not_reproduced"
    return {"reading": reading, "successes": successes, "n": IDENTITY_N, "min": IDENTITY_MIN, "reference": list(IDENTITY_REFERENCE),
            "control_successes": control_successes, "control_n": CONTROL_N, "control_max": CONTROL_MAX}


def suite_ids(tasks: Sequence[Sequence], suite: str) -> str:
    """From the plan's `subset.tasks`, list the task_index values of one suite in ascending order as `[1,2,3]` (to pass to `--env.task_ids` of lerobot-eval). Rejects it if the suite is absent."""
    if suite not in SUITE_COUNTS:
        raise LiberoPlusEvalUnusable(f"unknown suite {suite!r}")
    ids = sorted(index for name, index in tasks if name == suite)
    if not ids:
        raise LiberoPlusEvalUnusable(f"the plan has no task of {suite}")
    if len(ids) != len(set(ids)) or any(type(i) is not int or not 0 <= i < SUITE_COUNTS[suite] for i in ids):
        raise LiberoPlusEvalUnusable(f"bad task indices for {suite}: {ids[:5]}")
    return "[" + ",".join(str(i) for i in ids) + "]"


def read_overlap(f: float | None) -> dict:
    """The overlap table. `f` is the fraction (0..1) of the 10,030 evaluation items for which a training episode with the same identifier exists. None if it cannot be audited."""
    if f is None:
        return {"reading": "cannot_audit", "headline": "non_overlapping_subset_or_flagged", "wording": "Could not be audited. State that the all-items number may include contamination"}
    if type(f) is not float or not 0.0 <= f <= 1.0:
        raise LiberoPlusEvalUnusable(f"f must be a float in [0, 1] or null, got {f!r}")
    if f == 0.0:
        return {"reading": "disjoint", "headline": "all_tasks", "wording": "The perturbation instances do not overlap (confirmed by matching identifiers). Do not describe the tasks as unseen"}
    if f <= SMALL_OVERLAP:
        return {"reading": "small_overlap", "headline": "all_tasks_with_non_overlapping_subset", "wording": "Report the all-items number alongside the number for the non-overlapping subset, and state the number of overlapping items"}
    return {"reading": "large_overlap", "headline": "non_overlapping_subset", "wording": "The headline is the non-overlapping subset only. The all-items number is given as secondary"}


def _write_new(path: pathlib.Path, payload: Mapping) -> None:
    if path.exists():
        raise LiberoPlusEvalUnusable(f"{path} already exists")
    path.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def _read_jsonl(path: pathlib.Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p_plan = sub.add_parser("plan")
    p_plan.add_argument("--classification", type=pathlib.Path, required=True)
    p_plan.add_argument("--size", type=int, required=True)
    p_plan.add_argument("--seed", type=int, required=True)
    p_plan.add_argument("--out", type=pathlib.Path, required=True)
    p_sum = sub.add_parser("summarize")
    p_sum.add_argument("--classification", type=pathlib.Path, required=True)
    p_sum.add_argument("--results", type=pathlib.Path, required=True)
    p_sum.add_argument("--plan", type=pathlib.Path, required=True, help="plan.json, or the string all meaning every item")
    p_sum.add_argument("--out", type=pathlib.Path, required=True)
    p_peak = sub.add_parser("peak")
    p_peak.add_argument("--summaries", type=pathlib.Path, nargs="+", required=True, help="the summarize output for each checkpoint; the file name is <6-digit step>.json")
    p_peak.add_argument("--table", choices=("oft_limit", "run_limit"), required=True, help="which step-limit table's overall value to read the peak from (the primary number is oft_limit; no default is set)")
    p_peak.add_argument("--out", type=pathlib.Path, required=True)
    p_id = sub.add_parser("identity")
    p_id.add_argument("--infos", type=pathlib.Path, nargs="+", required=True, help="eval_info.json of the 4 standard LIBERO suites (200 episodes in total)")
    p_id.add_argument("--control-info", type=pathlib.Path, required=True, help="eval_info.json of the control (libero_object with the camera assignment swapped; 50 episodes)")
    p_id.add_argument("--out", type=pathlib.Path, required=True)
    p_ids = sub.add_parser("suite-ids")
    p_ids.add_argument("--plan", type=pathlib.Path, required=True)
    p_ids.add_argument("--suite", required=True)
    p_arg = sub.add_parser("task-arg")
    p_arg.add_argument("--plan", type=pathlib.Path, required=True)
    p_over = sub.add_parser("overlap")
    p_over.add_argument("--f", required=True, help="a fraction in 0..1, or none when it cannot be audited")
    p_over.add_argument("--out", type=pathlib.Path, required=True)
    return parser


def dispatch(args: argparse.Namespace, constants: Mapping) -> int:
    """Run a subcommand. `constants` holds the frozen values (sha256, counts, limits)."""
    if args.command == "plan":
        tasks = load_classification(args.classification, constants["sha256"], constants["suite_counts"], constants["dimension_counts"])
        subset = plan_subset(tasks, args.size, args.seed)
        _write_new(args.out, {"spec": "snow0-libero-plus", "classification_sha256": constants["sha256"], "suite_counts": constants["suite_counts"],
                              "dimension_counts": constants["dimension_counts"], "subset": subset})
        return 0
    if args.command == "summarize":
        tasks = load_classification(args.classification, constants["sha256"], constants["suite_counts"], constants["dimension_counts"])
        selected = None if str(args.plan) == "all" else json.loads(args.plan.read_text(encoding="utf-8"))["subset"]["tasks"]
        _write_new(args.out, summarize(_read_jsonl(args.results), tasks, selected, constants["run_limits"], constants["oft_limits"]))
        return 0
    if args.command == "identity":
        if len(args.infos) != len(SUITE_COUNTS):
            raise LiberoPlusEvalUnusable(f"identity needs one eval_info per suite ({len(SUITE_COUNTS)}), got {len(args.infos)}")
        main_successes = sum(count_successes(json.loads(path.read_text(encoding="utf-8")), IDENTITY_N // len(SUITE_COUNTS)) for path in args.infos)
        control_successes = count_successes(json.loads(args.control_info.read_text(encoding="utf-8")), CONTROL_N)
        _write_new(args.out, read_identity(main_successes, control_successes))
        return 0
    if args.command == "suite-ids":
        print(suite_ids(json.loads(args.plan.read_text(encoding="utf-8"))["subset"]["tasks"], args.suite))
        return 0
    if args.command == "task-arg":
        print(task_arg(json.loads(args.plan.read_text(encoding="utf-8"))["subset"]["tasks"]))
        return 0
    if args.command == "peak":
        totals = {}
        for path in args.summaries:
            step = path.stem
            if len(step) != 6 or not step.isdigit():
                raise LiberoPlusEvalUnusable(f"the summary file name must be <6-digit step>.json, got {path.name}")
            totals[step] = json.loads(path.read_text(encoding="utf-8"))[args.table]["total"]
        _write_new(args.out, read_peak(totals))
        return 0
    _write_new(args.out, read_overlap(None if args.f == "none" else float(args.f)))
    return 0


def main(argv: Sequence[str]) -> int:
    constants = {"sha256": CLASSIFICATION_SHA256, "suite_counts": SUITE_COUNTS, "dimension_counts": DIMENSION_COUNTS,
                 "run_limits": RUN_LIMITS, "oft_limits": OFT_LIMITS}
    return dispatch(build_parser().parse_args(list(argv)), constants)


if __name__ == "__main__":
    import sys

    raise SystemExit(main(sys.argv[1:]))
