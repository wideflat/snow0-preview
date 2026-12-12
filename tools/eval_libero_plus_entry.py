"""Entry point for `lerobot-eval`. Registers our own policy, then calls lerobot-eval while **writing the success step of each episode as one JSONL line**.

Why it is needed: lerobot-eval's eval_info.json keeps only whether each episode succeeded (a boolean), **not at which step it succeeded**.
In the LIBERO-plus evaluation the step limit for spatial differs between the upstream evaluation script (220) and LeRobot (280), and it is unclear which one the paper used.
If the success step is kept, the counts under both limits can be derived from a single run (`summarize` in tools/eval_libero_plus.py).

Guarantees:
  - Records are taken from the raw tensors (`success`, `done`) returned by `lerobot.scripts.lerobot_eval.rollout`. The inside of the env is not touched.
  - Which task an episode belongs to is taken from the arguments of `run_one(task_group, task_id, env, ...)`. **If two run_one calls run at the same time (max_parallel_tasks > 1) it fails**: with parallelism a rollout could be attributed to the wrong task.
  - The output path comes from the environment variable LIBERO_PLUS_EPISODES_JSONL (no default; KeyError if unset; fails if the file already exists). One line = `{suite, task_index, success, success_step, done_step}`.
    `success_step` is the first step (1-based) at which success was set, and null for an episode that did not succeed. `done_step` is the first step (1-based) at which done was set.
  - The policy registration is done by imports that are kept for their side effects. Do not remove them.
"""

from __future__ import annotations

import json
import os
import pathlib
import threading

import numpy as np

RECORDS_ENV = "LIBERO_PLUS_EPISODES_JSONL"


def episode_records(success: np.ndarray, done: np.ndarray, suite: str, task_index: int) -> list[dict]:
    """Build a record for each episode in the batch from the (batch, seq) `success` and `done` returned by `rollout`. Checks shape, dtype and emptiness."""
    if success.ndim != 2 or success.shape != done.shape:
        raise ValueError(f"success and done must be 2-D arrays of the same shape, got {success.shape} and {done.shape}")
    if success.shape[0] < 1 or success.shape[1] < 1:
        raise ValueError(f"empty rollout: {success.shape}")
    if success.dtype != np.bool_ or done.dtype != np.bool_:
        raise ValueError(f"success and done must be bool arrays, got {success.dtype} and {done.dtype}")
    out = []
    for flags, stops in zip(success, done, strict=True):
        if not stops.any():
            raise ValueError("a rollout ended without any done flag")
        first_done = int(np.argmax(stops)) + 1
        first_success = int(np.argmax(flags)) + 1 if flags.any() else None
        if first_success is not None and first_success > first_done:
            raise ValueError(f"success at step {first_success} is after done at step {first_done}")
        out.append({"suite": suite, "task_index": task_index, "success": first_success is not None, "success_step": first_success, "done_step": first_done})
    return out


class Recorder:
    """Wrap run_one and rollout and write one line per episode."""

    def __init__(self, path: pathlib.Path) -> None:
        if path.exists():
            raise FileExistsError(f"{path} already exists")
        self.path = path
        self.current: tuple[str, int] | None = None
        self.lock = threading.Lock()
        self.written = 0

    def wrap_run_one(self, original):
        def run_one(task_group, task_id, env, *args, **kwargs):
            if not self.lock.acquire(blocking=False):
                raise RuntimeError("two run_one calls overlap: max_parallel_tasks must be 1 so that each rollout belongs to one task")
            self.current = (task_group, int(task_id))
            result = original(task_group, task_id, env, *args, **kwargs)      # If this fails, the exception propagates and the whole evaluation stops (no cleanup is done: swallowing it would make the next rollout be recorded as belonging to the previous task)
            self.current = None
            self.lock.release()
            return result

        return run_one

    def wrap_rollout(self, original):
        def rollout(*args, **kwargs):
            result = original(*args, **kwargs)
            if self.current is None:
                raise RuntimeError("a rollout ran outside run_one")
            suite, task_index = self.current
            records = episode_records(result["success"].detach().cpu().numpy(), result["done"].detach().cpu().numpy(), suite, task_index)
            with self.path.open("a", encoding="utf-8") as handle:
                for record in records:
                    handle.write(json.dumps(record) + "\n")
            self.written += len(records)
            return result

        return rollout


def install(module, recorder: Recorder) -> None:
    """Replace `run_one` and `rollout` in the lerobot_eval module (both are called by their names inside the module)."""
    module.run_one = recorder.wrap_run_one(module.run_one)
    module.rollout = recorder.wrap_rollout(module.rollout)


def main() -> None:
    recorder = Recorder(pathlib.Path(os.environ[RECORDS_ENV]))      # Check the output path before the heavy imports (KeyError if unset, FileExistsError if it exists)
    # These imports are for their side effects (policy registration). Do not remove them.
    import snow0.policies.configuration_florence_flow  # noqa: F401
    import snow0.policies.configuration_flower_flow  # noqa: F401
    import snow0.policies.modeling_flower_flow  # noqa: F401
    import snow0.policies.processor_flower_flow  # noqa: F401
    from lerobot.scripts import lerobot_eval

    install(lerobot_eval, recorder)
    lerobot_eval.main()


if __name__ == "__main__":
    main()
