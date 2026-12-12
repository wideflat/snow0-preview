"""OFT+ evaluation entry point: run OFT+ on the given LIBERO-plus tasks one at a time and write one result line (JSONL) per episode.

Each result line has the form read by `tools/eval_libero_plus.py summarize`: `{suite, task_index, success, success_step, done_step}`.
`success_step` is the number of times the policy advanced the env (the 10 initial wait steps are not counted), at the moment done first becomes true (1-based). It is null for a failure. `done_step` is `success_step` for a success and the run limit for a failure.
The episode runs up to the per-suite run limit (`RUN_LIMITS` = spatial 280, object 280, goal 300, 10 520); summarize counts successes that fall within the upstream limit (OFT_LIMITS). The main table uses the upstream limit (decided by the user).

Correspondence with, and differences from, upstream `run_libero_eval.run_episode`:
  - Same: `env.reset()` -> `set_init_state(init[0])` -> 10 wait steps (no-op `[0,0,0,0,0,0,-1]`; done is not looked at during the wait) -> the policy is called only when the chunk (8) is empty (open loop) -> `env.step(post-processed action.tolist())` -> done means success.
  - Different (with reasons): (1) The env seed is 7 (upstream uses 0), to match the earlier evaluation and give a paired comparison. (2) Upstream catches exceptions and only logs them. Here they are not caught (counting a crashed episode as a "failure" would silently distort the measurement).
    (3) It fails if the chunk length is not 8 (upstream only warns). (4) One call runs several tasks, one episode per task (initial state `[0]`).
  - The initial state is `get_task_init_states(task_index)[0]` (the evaluation uses one environment, `init_state_id = episode_index = 0`).

Guarantees: if the output path or the conditions record already exists, it fails before running anything. Duplicate tasks, an unknown suite, an out-of-range index or an empty task list fail before running. Lines are appended and flushed one at a time (rows already written survive a crash).
The environment is created and closed per task. The conditions (upstream commit, seed, limits, preprocessing variant, sha256 of the statistics) are saved to a JSON file.
What can only be checked on real hardware (libero, GPU, real weights): that `make_libero_env` fetches the right task for the LIBERO-plus suite and task_index, and `real_runtime` (loading the weights).

No default values. No `try` / `except`. Do not use the result to make claims beyond this benchmark evaluation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from tools import oft_plus_policy as policy
from tools import oft_preproc_pil as pil
from tools.eval_libero_plus import RUN_LIMITS, SUITE_COUNTS

UPSTREAM_COMMIT = "e4287e94541f459edc4feabc4e181f537cd569a8"
ENV_SEED = 7
NUM_STEPS_WAIT = 10
NUM_OPEN_LOOP_STEPS = policy.NUM_ACTIONS_CHUNK
ENV_RESOLUTION = 256
DUMMY_ACTION = [0, 0, 0, 0, 0, 0, -1]
TASK_PATTERN = re.compile(r"^(libero_spatial|libero_object|libero_goal|libero_10):(0|[1-9][0-9]*)$")
DTYPE_NAMES = ("bfloat16", "float32")


class OftEvalUnusable(RuntimeError):
    """The task, the limit, the output path or the chunk returned by the policy does not have the shape this evaluation requires."""


def run_episode(env: Any, initial_state: Any, query: Callable[[Mapping], Sequence[np.ndarray]], run_limit: int) -> dict:
    """One episode. `query(obs)` returns a chunk of actions (length 8). Returns `{success, success_step, done_step, env_steps}`."""
    if type(run_limit) is not int or run_limit < 1:
        raise OftEvalUnusable(f"run_limit must be a positive int, got {run_limit!r}")
    env.reset()
    obs = env.set_init_state(initial_state)
    queue: deque = deque(maxlen=NUM_OPEN_LOOP_STEPS)
    env_steps = 0
    for _ in range(NUM_STEPS_WAIT):
        obs, _, _, _ = env.step(list(DUMMY_ACTION))
        env_steps += 1
    for policy_step in range(1, run_limit + 1):
        if len(queue) == 0:
            chunk = query(obs)
            if len(chunk) != NUM_OPEN_LOOP_STEPS:
                raise OftEvalUnusable(f"the policy returned a chunk of {len(chunk)} actions, expected {NUM_OPEN_LOOP_STEPS}")
            queue.extend(chunk)
        action = policy.process_action(queue.popleft())
        obs, _, done, _ = env.step(action.tolist())
        env_steps += 1
        if done:
            return {"success": True, "success_step": policy_step, "done_step": policy_step, "env_steps": env_steps}
    return {"success": False, "success_step": None, "done_step": run_limit, "env_steps": env_steps}


@dataclass(frozen=True)
class Runtime:
    """How to build the policy and the environment. Real runs use `real_runtime`; a fake can be passed for dry runs."""

    policy: Any
    make_env: Callable[[str, int, int], tuple[Any, str, Any]]      # (suite, task_index, env_seed) -> (env, instruction text, initial state)


def check_tasks(tasks: Sequence[tuple[str, int]]) -> None:
    if not tasks:
        raise OftEvalUnusable("no tasks to run")
    if len(set(tasks)) != len(tasks):
        raise OftEvalUnusable(f"duplicate tasks: {sorted({t for t in tasks if list(tasks).count(t) > 1})[:3]}")
    for suite, index in tasks:
        if suite not in RUN_LIMITS:
            raise OftEvalUnusable(f"unknown suite {suite!r}; expected one of {sorted(RUN_LIMITS)}")
        if type(index) is not int or not 0 <= index < SUITE_COUNTS[suite]:
            raise OftEvalUnusable(f"task_index out of range for {suite}: {index!r}")


def run_task(runtime: Runtime, suite: str, task_index: int, out: pathlib.Path) -> None:
    """One task = one episode. Build the environment, run it, close it, and append one result line."""
    env, label, initial_state = runtime.make_env(suite, task_index, ENV_SEED)
    outcome = run_episode(env, initial_state, lambda obs: runtime.policy.query(obs, label, suite), RUN_LIMITS[suite])
    env.close()
    row = {"suite": suite, "task_index": task_index, "success": outcome["success"], "success_step": outcome["success_step"], "done_step": outcome["done_step"]}
    with out.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")
        handle.flush()
    print(f"[oft] {suite}:{task_index} success={outcome['success']} success_step={outcome['success_step']} env_steps={outcome['env_steps']}", flush=True)


def run_tasks(tasks: Sequence[tuple[str, int]], runtime: Runtime, out: pathlib.Path) -> None:
    check_tasks(tasks)
    if out.exists():
        raise OftEvalUnusable(f"{out} already exists")
    out.write_text("", encoding="utf-8")
    for suite, task_index in tasks:
        run_task(runtime, suite, task_index, out)


def parse_tasks(text: str) -> list[tuple[str, int]]:
    tasks = []
    for item in text.split(","):
        match = TASK_PATTERN.match(item)
        if match is None:
            raise OftEvalUnusable(f"a task must be <suite>:<task_index> (no leading zeros), got {item!r}")
        tasks.append((match.group(1), int(match.group(2))))
    return tasks


def file_sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def conditions_record(args: argparse.Namespace, tasks: Sequence[tuple[str, int]]) -> dict:
    stats = args.checkpoint / "dataset_statistics.json"
    if not stats.is_file():
        raise OftEvalUnusable(f"{stats} does not exist")
    return {"spec": "snow0-libero-plus", "upstream_commit": UPSTREAM_COMMIT, "env_seed": ENV_SEED, "num_steps_wait": NUM_STEPS_WAIT, "num_open_loop_steps": NUM_OPEN_LOOP_STEPS,
            "run_limits": dict(RUN_LIMITS), "preproc_variant": args.preproc, "checkpoint": str(args.checkpoint), "dataset_statistics_sha256": file_sha256(stats),
            "device": args.device, "dtype": args.dtype, "env_resolution": ENV_RESOLUTION, "tasks": [list(task) for task in tasks]}


def make_libero_env(suite: str, task_index: int, env_seed: int) -> tuple[Any, str, Any]:
    """Same as upstream `libero_utils.get_libero_env` (resolution 256, `env.seed`). The LIBERO-plus suite fetches the perturbed task by `task_index`. libero is imported here for the first time."""
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    suite_object = benchmark.get_benchmark_dict()[suite]()
    task = suite_object.get_task(task_index)
    bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=ENV_RESOLUTION, camera_widths=ENV_RESOLUTION)
    env.seed(env_seed)
    return env, task.language, suite_object.get_task_init_states(task_index)[0]


def real_runtime(args: argparse.Namespace) -> Runtime:
    import torch

    dtypes = {"bfloat16": torch.bfloat16, "float32": torch.float32}
    loaded = policy.load_oft_plus(args.checkpoint, torch.device(args.device), dtypes[args.dtype], args.preproc, policy.real_loader_deps())
    return Runtime(policy=loaded, make_env=make_libero_env)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=pathlib.Path, required=True, help="directory of the OFT+ weights (contains dataset_statistics.json, action_head and proprio_projector)")
    parser.add_argument("--tasks", required=True, help="<suite>:<task_index>,... (e.g. libero_spatial:0,libero_10:5)")
    parser.add_argument("--preproc", choices=sorted(pil.VARIANTS), required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--dtype", choices=DTYPE_NAMES, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True, help="result JSONL (fails if it already exists)")
    parser.add_argument("--conditions-out", type=pathlib.Path, required=True, help="conditions record JSON (fails if it already exists)")
    return parser


def main(argv: Sequence[str], runtime_factory: Callable[[argparse.Namespace], Runtime]) -> int:
    args = build_parser().parse_args(list(argv))
    tasks = parse_tasks(args.tasks)
    check_tasks(tasks)
    for path in (args.out, args.conditions_out):
        if path.exists():
            raise OftEvalUnusable(f"{path} already exists")
    record = conditions_record(args, tasks)
    runtime = runtime_factory(args)
    args.conditions_out.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    run_tasks(tasks, runtime, args.out)
    return 0


if __name__ == "__main__":
    import sys

    raise SystemExit(main(sys.argv[1:], real_runtime))
