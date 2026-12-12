"""Planning and aggregation tools for the LIBERO-X "all tasks x 1 trial" evaluation (standard library only).

A subsampled evaluation (50 tasks x 2 trials per level, 10 tasks x 10 trials for L5, 500 episodes in total) has a large error. To measure the final point only, evaluate all tasks once:
600 tasks each for L1, L2 and L3, 826 tasks for L4, and for L5 the same 826 tasks as L4 (with paraphrases added). One trial per task, 3,452 episodes in total.

The evaluation client (`eval_template.py`) is **never modified**. `--load-mode init` runs **every one of the `range(len(states_tensor))` rows (10 trials)** of the recorded initial states (each `.init` is a (10, D) tensor)
and ignores `--num-trials-per-task`. L5's paraphrase is chosen by `prompt_order[(episode number // 2) % 5]`, so with one trial every task would get L5-1. **Both are reduced to one trial by data alone:**
  - Initial state: write into a separate root a `(1, D)` `.init` that holds only row `i % 10` for the task at position i in the order (natural order within each level) (`tools/liberox_init_cut.py`, the side that needs torch). The 10 recorded states are used evenly.
  - Paraphrase: the task group g = `i % 5`. For each group, make a prompt root (`l5_prompts/g<g>/L5-1..5.jsonl`) in which the content of `L5-<j+1>` is the original `L5-<(g+j) % 5 + 1>`. The client runs with a different `--level5-prompt-root` for each group.
    The `prompt_tag` in a result is always `L5-1`, so `original_tag` turns it back into the original tag (`L5-<g+1>`). The manifest records the groups, the rotation, and the sentence each L5 task must see, and these are checked against `task_desc` in the results (a mismatch fails).
  - Parallelism: for L1 to L4, `shards` clients per level (i % shards); for L5, `shards` clients per group (rank within the group % shards). One wave is `shards` clients. The waves are the 4 of L1 to L4 plus the 5 L5 groups = 9.

Quarters: all tasks are split into 4 quarters (0 to 3), and `plan --quarters <digits>` (required, no default; `0123` = everything, `01` = the first half, `0` = one quarter) selects the quarters whose tasks are evaluated.
  `quarter(index) = (index + index // 10) % 4` (index = the position in each level's natural order; for L5 it is the index of the original L4 task). **The initial-state number (index % 10), the L5 paraphrase group (index % 5) and the client assignment
  (index % shards; for L5, rank within the group % shards) are computed from the original index**, so each episode of a quarter is identical to the same episode of the full evaluation. The manifest holds the names of all tasks (`levels`),
  and adds the chosen quarters (`quarters`) and the names chosen for each level (`selected`; for L5, the chosen L4 tasks). `jobs`, `write_roots`, `aggregate` (the missing / duplicate check) and the cutting of the initial states (liberox_init_cut) look only at the chosen tasks.
  A split that would leave a client with 0 tasks fails instead of silently producing an empty job.

Output (`plan`): `<out>/manifest.json`, `<out>/jobs.tsv` (wave, level, name, bddl_root, prompt_root; read by the driver script), `<out>/shard<s>/LEVELn/*.bddl`, `<out>/l5_g<g>_s<s>/LEVEL4/*.bddl`, `<out>/l5_prompts/g<g>/L5-*.jsonl`.
`aggregate`: check the `results_*.jsonl` that the clients wrote against the manifest (missing, duplicate, episode_index != 0, a paraphrase mismatch, or an inconsistent steps value fails).
  **Run with a cutoff of 800 and derive the outcome under a shorter cutoff (640) from the number of steps at success (the `steps` that the patched template writes: 1-based = the number of executed steps including the successful one)** (with `steps <= 640` the episode also succeeds under 640).
  It reports the views "800" and "640": the success rate per level, the standard error from the spread between tasks, the mean M over the 5 levels, the reading band (the same values as `tools/liberox_eval_common.py`), and L5's success rate by original paraphrase.
  A `scene_init` failure counts as a failure, and the tool fails if they exceed 1% of the total.

No default values. No `try` / `except`. Fails if the output path already exists. The results must not be used for any claim about unseen embodiments. It also runs on Python 3.9 (in case `plan` is run inside the evaluation container).

Estimated evaluation time (an estimate, not measured; a formula extrapolated from an earlier subsampled run):
  The earlier run: 500 episodes took about 10,900 seconds (3.03 hours) in total at a 39% success rate, a cutoff of 640 and 3 clients in parallel (about 0.45 hours more for start-up and loading).
  Wall-clock time per episode (whole machine) T = 10,900 / 500 = 21.8 seconds. Divide it by the number of executed steps per episode:
    A failure runs to the cutoff and a success ends partway. Assuming the mean step count of the successes s_succ = 300 (from the median of the human demonstrations, 297), the earlier run averaged about 0.39 x 300 + 0.61 x 640 = 507 steps per episode.
    Wall-clock time per step c = 21.8 / 507 = 0.043 seconds (the whole machine with 3 clients in parallel).
  For the all-task run (cutoff 800, success rate assumed to be 39% as before): about 0.39 x 300 + 0.61 x 800 = 605 steps per episode -> 605 x 0.043 = about 26.0 seconds per episode.
    3,452 episodes x 26.0 seconds = about 89,800 seconds = about 24.9 hours; adding the fixed start-up / loading time (following the 0.45 hours above) gives about 25.4 hours.
  Formula: hours = 0.45 + 3,452 x (p x s_succ + (1 - p) x 800) x c / 3,600  (c = 0.043; p = the success rate; s_succ = the mean steps of the successes).
  Sensitivity: p = 0.30 gives (0.30 x 300 + 0.70 x 800) x 0.043 = about 28.0 seconds per episode -> about 27.3 hours. p = 0.50 gives (150 + 400) x 0.043 = about 23.7 seconds -> about 23.1 hours.
  Three assumptions are unconfirmed: (1) the wall-clock time of one step does not depend on the cutoff (the server's inference runs once per 10 steps and the environment's step is assumed to dominate); (2) s_succ = 300; (3) the efficiency of running 3 clients in parallel is the same as before.
    The real time may deviate from this formula by +-30%.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import re
import shutil
import statistics
from typing import Mapping, Sequence

from tools.liberox_eval_common import SCENE_INIT_LIMIT, natural_key, read_band

LEVELS = ("LEVEL1", "LEVEL2", "LEVEL3", "LEVEL4")
ALL_LEVELS = (*LEVELS, "LEVEL5")
EXPECTED_TASKS = {"LEVEL1": 600, "LEVEL2": 600, "LEVEL3": 600, "LEVEL4": 826}
LEVEL5_TAGS = ("L5-1", "L5-2", "L5-3", "L5-4", "L5-5")
INIT_CYCLE = 10
QUARTER_COUNT = 4
LEVEL5_GROUPS = 5
MAX_STEPS = 800
CUTOFFS = (640, 800)
SHOWN_TAG = "L5-1"                                  # with one episode (episode_index 0), the template only ever picks `prompt_order[0]` = L5-1
KEY_PATTERN = re.compile(r"__T(\d+)(?:__A(\d+))?")  # the same as the template's `_parse_bddl_task_key`


class LiberoXAllUnusable(RuntimeError):
    """The all-tasks x 1 trial plan or results do not have the expected form."""


# ---------------------------------------------------------------- rules (pure functions)

def init_slot(index: int, cycle: int) -> int:
    """The number of the recorded initial state that the task at position `index` uses."""
    return index % cycle


def level5_group(index: int, groups: int) -> int:
    return index % groups


def quarter(index: int) -> int:
    """The quarter (0 to 3) that the task at position `index` belongs to. It shifts by 1 every 10 so that it does not share a period with index % 10 (initial state), index % 5 (L5 group) and index % 3 (client)."""
    return (index + index // INIT_CYCLE) % QUARTER_COUNT


def parse_quarters(text: str) -> tuple[int, ...]:
    """The string of `--quarters` (distinct digits from 0 to 3 in ascending order; `0123` = everything). A different ordering (`10`) is not accepted, so that each selection has exactly one spelling."""
    if re.fullmatch(r"[0-3]{1,4}", text) is None:
        raise LiberoXAllUnusable(f"--quarters must be 1 to 4 digits from 0-3, got {text!r}")
    digits = tuple(int(char) for char in text)
    if digits != tuple(sorted(set(digits))):
        raise LiberoXAllUnusable(f"--quarters must be distinct digits in ascending order, got {text!r}")
    return digits


def selected_pairs(manifest: Mapping, level: str) -> list[tuple[int, str]]:
    """(original index, name) of the tasks in the chosen quarters. For L5 these are the chosen L4 tasks. The index stays the position in the full order (the initial state, group and client are determined from it).
    Fails if the `selected` written in the manifest disagrees with the value derived from `quarters`."""
    base = "LEVEL4" if level == "LEVEL5" else level
    pairs = [(index, name) for index, name in enumerate(manifest["levels"][base]) if quarter(index) in manifest["quarters"]]
    if [name for _, name in pairs] != manifest["selected"][base]:
        raise LiberoXAllUnusable(f"the manifest's selected tasks of {base} disagree with its quarters {manifest['quarters']}")
    return pairs


def rotated_tags(group: int, tags: Sequence[str]) -> list[str]:
    """In the prompt root of group g, the original tag that becomes the content of L5-(j+1) (the j-th)."""
    return [tags[(group + j) % len(tags)] for j in range(len(tags))]


def original_tag(group: int, shown_tag: str, tags: Sequence[str]) -> str:
    """Turn the `prompt_tag` of a result (the tag inside the root that was run) back into the original paraphrase tag."""
    if shown_tag not in tags:
        raise LiberoXAllUnusable(f"the shown tag {shown_tag!r} is not one of {list(tags)}")
    return rotated_tags(group, tags)[list(tags).index(shown_tag)]


def prompt_key(task_id: str, variant: str) -> str:
    return f"{str(task_id).zfill(3)}/{variant}"


def bddl_prompt_key(name: str) -> str:
    found = KEY_PATTERN.search(name)
    if found is None:
        raise LiberoXAllUnusable(f"could not parse the task id from the BDDL name {name}")
    return prompt_key(found.group(1), f"A{found.group(2)}" if found.group(2) else "")


def parse_expected_tasks(text: str) -> dict[str, int]:
    pairs = [item.split("=") for item in text.split(",")]
    if any(len(pair) != 2 or not pair[1].isdigit() for pair in pairs) or sorted(pair[0] for pair in pairs) != sorted(LEVELS):
        raise LiberoXAllUnusable(f"--expected-tasks must be exactly {','.join(level + '=<int>' for level in LEVELS)}, got {text!r}")
    return {pair[0]: int(pair[1]) for pair in pairs}


# ---------------------------------------------------------------- plan

def plan_all(files: Mapping[str, Sequence[str]], prompts: Mapping[str, Mapping[str, str]], shards: int, expected_tasks: Mapping[str, int], quarters: str) -> dict:
    """The plan for all tasks (the manifest). No randomness is used (the order is natural order and the assignment is by remainder). quarters = the quarters to evaluate (`0123` = everything)."""
    chosen = parse_quarters(quarters)
    if set(files) != set(LEVELS):
        raise LiberoXAllUnusable(f"the source must have exactly {LEVELS}, got {sorted(files)}")
    if shards < 1:
        raise LiberoXAllUnusable(f"shards must be at least 1, got {shards}")
    levels: dict[str, list[str]] = {}
    for level in LEVELS:
        names = sorted(files[level], key=natural_key)
        if len(names) != len(set(names)):
            raise LiberoXAllUnusable(f"duplicate BDDL names in {level}")
        if len(names) != expected_tasks[level]:
            raise LiberoXAllUnusable(f"{level} has {len(names)} tasks, expected {expected_tasks[level]}")
        levels[level] = names
    if tuple(sorted(prompts)) != LEVEL5_TAGS:
        raise LiberoXAllUnusable(f"the level 5 prompts must have exactly the tags {LEVEL5_TAGS}, got {sorted(prompts)}")
    keys = {name: bddl_prompt_key(name) for name in levels["LEVEL4"]}
    if len(set(keys.values())) != len(keys):
        raise LiberoXAllUnusable("two LEVEL4 tasks share one prompt key (the level 5 prompts cannot tell them apart)")
    for tag in LEVEL5_TAGS:
        empty = [key for key, text in prompts[tag].items() if not text]
        if empty:
            raise LiberoXAllUnusable(f"{tag} has empty prompts: {sorted(empty)[:3]}")
        absent = sorted(set(keys.values()) - set(prompts[tag]))
        if absent:
            raise LiberoXAllUnusable(f"{tag} has no prompt for {len(absent)} LEVEL4 tasks (first {absent[:3]})")
        extra = sorted(set(prompts[tag]) - set(keys.values()))
        if extra:
            raise LiberoXAllUnusable(f"{tag} has {len(extra)} extra prompts that no LEVEL4 task uses (first {extra[:3]})")
    shown = {name: prompts[original_tag(level5_group(index, LEVEL5_GROUPS), SHOWN_TAG, LEVEL5_TAGS)][keys[name]] for index, name in enumerate(levels["LEVEL4"])}
    manifest = {"tool": "liberox_eval_plan", "kind": "all_tasks_once", "max_steps": MAX_STEPS, "shards": shards, "init_cycle": INIT_CYCLE, "level5_groups": LEVEL5_GROUPS, "level5_tags": list(LEVEL5_TAGS),
                "levels": levels, "quarters": list(chosen), "selected": {level: [name for index, name in enumerate(levels[level]) if quarter(index) in chosen] for level in LEVELS},
                "level5_rotation": {str(g): rotated_tags(g, LEVEL5_TAGS) for g in range(LEVEL5_GROUPS)}, "level5_prompts": shown}
    jobs(manifest)                                  # a split that would produce an empty client fails already at planning time
    return manifest


def jobs(manifest: Mapping) -> list[dict]:
    """The table of client jobs, `shards` clients per wave. The driver script reads `jobs.tsv` (written by write_roots)."""
    shards = manifest["shards"]
    out: list[dict] = []
    for wave, level in enumerate(LEVELS, start=1):
        for shard in range(shards):
            tasks = [name for index, name in selected_pairs(manifest, level) if index % shards == shard]
            if not tasks:
                raise LiberoXAllUnusable(f"{level} shard {shard} has no tasks (quarters {manifest['quarters']}, shards {shards})")
            out.append({"wave": wave, "level": level, "name": f"shard{shard}", "shard": shard, "group": None, "bddl_root": f"shard{shard}", "prompt_root": "-", "tasks": tasks})
    groups = manifest["level5_groups"]
    for group in range(groups):
        for shard in range(shards):
            tasks = [name for index, name in selected_pairs(manifest, "LEVEL5") if level5_group(index, groups) == group and (index // groups) % shards == shard]
            if not tasks:
                raise LiberoXAllUnusable(f"LEVEL5 group {group} shard {shard} has no tasks (quarters {manifest['quarters']}, shards {shards})")
            out.append({"wave": len(LEVELS) + 1 + group, "level": "LEVEL5", "name": f"l5_g{group}_s{shard}", "shard": shard, "group": group, "bddl_root": f"l5_g{group}_s{shard}",
                        "prompt_root": f"l5_prompts/g{group}", "tasks": tasks})
    return out


def load_prompts(directory: pathlib.Path) -> dict[str, dict[str, str]]:
    """Read `L5-*.jsonl` (task_id, variant, task_desc) into {tag: {key: sentence}}. Unlike the template, a missing line fails instead of being skipped silently."""
    out: dict[str, dict[str, str]] = {}
    for tag in LEVEL5_TAGS:
        path = directory / f"{tag}.jsonl"
        if not path.is_file():
            raise LiberoXAllUnusable(f"missing level 5 prompt file {path}")
        per_tag: dict[str, str] = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                key = prompt_key(row["task_id"], row["variant"])
                if key in per_tag:
                    raise LiberoXAllUnusable(f"{tag} has the key {key} twice")
                per_tag[key] = row["task_desc"]
        out[tag] = per_tag
    return out


def write_roots(source: pathlib.Path, out: pathlib.Path, manifest: Mapping) -> None:
    """source = `<...>/libero/libero_x` (`bddl/LEVELn` and `LEVEL5/L5-*.jsonl`). Write the bddl files of the chosen quarters and the rotated prompt roots into `out` (missing files of unchosen tasks are not an error)."""
    if out.exists():
        raise LiberoXAllUnusable(f"{out} already exists")
    for level in LEVELS:
        for _, name in selected_pairs(manifest, level):
            if not (source / "bddl" / level / name).is_file():
                raise LiberoXAllUnusable(f"missing in the source: {source / 'bddl' / level / name}")
    for tag in manifest["level5_tags"]:
        if not (source / "LEVEL5" / f"{tag}.jsonl").is_file():
            raise LiberoXAllUnusable(f"missing in the source: {source / 'LEVEL5' / f'{tag}.jsonl'}")
    out.mkdir(parents=True)
    table = []
    for job in jobs(manifest):
        folder = out / job["bddl_root"] / ("LEVEL4" if job["level"] == "LEVEL5" else job["level"])
        folder.mkdir(parents=True)
        for name in job["tasks"]:
            shutil.copyfile(source / "bddl" / ("LEVEL4" if job["level"] == "LEVEL5" else job["level"]) / name, folder / name)
        table.append("\t".join([str(job["wave"]), job["level"], job["name"], job["bddl_root"], job["prompt_root"]]))
    for group in range(manifest["level5_groups"]):
        (out / "l5_prompts" / f"g{group}").mkdir(parents=True)
        for shown, original in zip(manifest["level5_tags"], manifest["level5_rotation"][str(group)]):
            shutil.copyfile(source / "LEVEL5" / f"{original}.jsonl", out / "l5_prompts" / f"g{group}" / f"{shown}.jsonl")
    with open(out / "jobs.tsv", "x", encoding="utf-8") as handle:
        handle.write("\n".join(table) + "\n")
    with open(out / "manifest.json", "x", encoding="utf-8") as handle:
        handle.write(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------- aggregation

def _restore(level: str, row: Mapping, manifest: Mapping, index_of: Mapping[str, int]) -> dict:
    name = pathlib.Path(row["task_file"]).name
    restored = {**row, "level": level, "task_name": name, "task_index": index_of[name], "init_slot": init_slot(index_of[name], manifest["init_cycle"])}
    if level == "LEVEL5":
        group = level5_group(index_of[name], manifest["level5_groups"])
        if row["prompt_tag"] != SHOWN_TAG:
            raise LiberoXAllUnusable(f"LEVEL5 {name}: prompt_tag is {row['prompt_tag']!r}; one episode can only show {SHOWN_TAG}")
        if row["task_desc"] != manifest["level5_prompts"][name]:
            raise LiberoXAllUnusable(f"LEVEL5 {name}: task_desc {row['task_desc']!r} is not the prompt this task must see ({manifest['level5_prompts'][name]!r}); wrong prompt root for group {group}")
        restored = {**restored, "prompt_tag": original_tag(group, row["prompt_tag"], manifest["level5_tags"]), "prompt_tag_as_run": row["prompt_tag"], "level5_group": group}
    elif row["prompt_tag"] != "":
        raise LiberoXAllUnusable(f"{level} {name}: prompt_tag must be empty outside LEVEL5, got {row['prompt_tag']!r}")
    return restored


def _check_rows(level: str, rows: Sequence[Mapping], manifest: Mapping) -> list[dict]:
    index_of = {name: index for index, name in enumerate(manifest["levels"]["LEVEL4" if level == "LEVEL5" else level])}       # the original index (the initial state and group are determined from it)
    names = [name for _, name in selected_pairs(manifest, level)]
    keys = [pathlib.Path(row["task_file"]).name for row in rows]
    if len(keys) != len(set(keys)):
        raise LiberoXAllUnusable(f"duplicate episodes in {level}: {sorted({k for k in keys if keys.count(k) > 1})[:3]}")
    extra = set(keys) - set(names)
    if extra:
        raise LiberoXAllUnusable(f"unexpected episodes in {level}: {sorted(extra)[:3]}")
    absent = set(names) - set(keys)
    if absent:
        raise LiberoXAllUnusable(f"missing episodes in {level}: {len(absent)} (first {sorted(absent)[:3]})")
    restored = []
    for row in rows:
        name = pathlib.Path(row["task_file"]).name
        if row["episode_index"] != 0:
            raise LiberoXAllUnusable(f"{level} {name}: episode_index is {row['episode_index']}; a one-state init file can only produce episode 0")
        if row["success"]:
            if "steps" not in row or not isinstance(row["steps"], int) or isinstance(row["steps"], bool) or not 1 <= row["steps"] <= manifest["max_steps"]:
                raise LiberoXAllUnusable(f"{level} {name}: a success needs an integer steps in [1, {manifest['max_steps']}], got {row['steps'] if 'steps' in row else 'no steps'}")
        elif "steps" in row:
            raise LiberoXAllUnusable(f"{level} {name}: a failure must not carry steps (got {row['steps']})")
        restored.append(_restore(level, row, manifest, index_of))
    return restored


def _view(restored: Sequence[Mapping], cutoff: int) -> dict:
    levels: dict[str, dict] = {}
    for level in ALL_LEVELS:
        rows = [row for row in restored if row["level"] == level]
        wins = [bool(row["success"]) and row["steps"] <= cutoff for row in rows]
        outcomes = [100.0 if win else 0.0 for win in wins]
        levels[level] = {"episodes": len(rows), "successes": sum(wins), "success_rate": 100.0 * sum(wins) / len(rows), "standard_error": statistics.stdev(outcomes) / math.sqrt(len(outcomes))}
    mean = statistics.fmean(levels[level]["success_rate"] for level in ALL_LEVELS)
    error = math.sqrt(sum(levels[level]["standard_error"] ** 2 for level in ALL_LEVELS)) / len(ALL_LEVELS)
    return {"cutoff_steps": cutoff, "levels": levels, "mean_success_rate": mean, "mean_standard_error_approx": error, "reading": read_band(mean)}


def aggregate(results: Mapping[str, Sequence[Mapping]], manifest: Mapping) -> tuple[dict, list[dict]]:
    """(summary, the rows with the original paraphrase tag restored)."""
    if set(results) != set(ALL_LEVELS):
        raise LiberoXAllUnusable(f"the results must cover exactly the levels {ALL_LEVELS}, got {sorted(results)}")
    restored: list[dict] = []
    for level in ALL_LEVELS:
        restored.extend(_check_rows(level, results[level], manifest))
    init_failures = sum(1 for row in restored if "failure_stage" in row and row["failure_stage"] == "scene_init")
    if init_failures > SCENE_INIT_LIMIT * len(restored):
        raise LiberoXAllUnusable(f"scene_init failures {init_failures} of {len(restored)} episodes exceed {SCENE_INIT_LIMIT:.0%}")
    level5 = [row for row in restored if row["level"] == "LEVEL5"]
    by_tag = {tag: {"episodes": len([r for r in level5 if r["prompt_tag"] == tag]), "successes": len([r for r in level5 if r["prompt_tag"] == tag and r["success"]])} for tag in manifest["level5_tags"]}
    empty_tags = [tag for tag, v in by_tag.items() if v["episodes"] == 0]
    if empty_tags:
        raise LiberoXAllUnusable(f"no LEVEL5 episode shows the original tag(s) {empty_tags}; the selection {manifest['quarters']} leaves a prompt group empty")
    summary = {"tool": "liberox_eval_plan", "kind": manifest["kind"], "quarters": manifest["quarters"], "max_steps": manifest["max_steps"], "total_episodes": len(restored), "scene_init_failures": init_failures,
               "views": {str(cutoff): _view(restored, cutoff) for cutoff in CUTOFFS}, "level5_by_original_tag": {tag: {**v, "success_rate": 100.0 * v["successes"] / v["episodes"]} for tag, v in by_tag.items()}}
    return summary, restored


def load_results(directory: pathlib.Path) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for path in sorted(directory.rglob("results_*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                out.setdefault(row["scene_group"], []).append(row)
    return out


# ---------------------------------------------------------------- CLI

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("plan")
    for flag in ("--source", "--out", "--expected-tasks"):
        p.add_argument(flag, required=True)
    p.add_argument("--shards", type=int, required=True)
    p.add_argument("--quarters", required=True)
    a = sub.add_parser("aggregate")
    for flag in ("--manifest", "--results", "--output", "--rows-output"):
        a.add_argument(flag, required=True)
    return parser


def main(argv: Sequence[str] | None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "plan":
        source, out = pathlib.Path(args.source), pathlib.Path(args.out)
        files = {level: [p.name for p in (source / "bddl" / level).glob("*.bddl")] for level in LEVELS}
        manifest = plan_all(files, load_prompts(source / "LEVEL5"), shards=args.shards, expected_tasks=parse_expected_tasks(args.expected_tasks), quarters=args.quarters)
        write_roots(source, out, manifest)
        print(json.dumps({level: len(names) for level, names in manifest["selected"].items()} | {"jobs": len(jobs(manifest)), "waves": len({j["wave"] for j in jobs(manifest)}), "quarters": args.quarters}))
        return 0
    manifest = json.loads(pathlib.Path(args.manifest).read_text(encoding="utf-8"))
    summary, restored = aggregate(load_results(pathlib.Path(args.results)), manifest)
    with open(args.output, "x", encoding="utf-8") as handle:
        handle.write(json.dumps({**summary, "manifest": args.manifest}, indent=2, ensure_ascii=False) + "\n")
    with open(args.rows_output, "x", encoding="utf-8") as handle:
        handle.write("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in restored))
    print(json.dumps({cutoff: {"mean": view["mean_success_rate"], "reading": view["reading"]} for cutoff, view in summary["views"].items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(None))
