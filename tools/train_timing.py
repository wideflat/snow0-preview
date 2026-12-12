"""Read the elapsed-time axis of a LeRobot training run from its log.

Input: the training log written by the trainer (LeRobot style: INFO lines plus the tqdm progress bar).
Output (JSON on standard output): set-up times (dataset load, policy set-up), the steady time per step and samples per second,
the training elapsed time at every saved checkpoint and the save time, the parameter counts, the batch size.

Definitions (fixed here):
  * Elapsed time at checkpoint k = the progress-bar elapsed time at step k+1 minus one steady step (so the pause for saving is included).
    For the last checkpoint it is the elapsed time on the last progress line.
  * Steady seconds per step = the median slope between the heads (100m+1) of consecutive 100-step blocks after step 100
    (the first 100 steps and the pauses for saving do not pull it).
  * Elapsed time on the progress bar has 1-second resolution; the save time is the difference of two INFO timestamps (also 1 second).
    Evaluation and model loading are not included.

No defaults. No `try` / `except`. A missing line, a malformed line or an elapsed time that goes backwards fails with `LogUnusable`.

  python3 -m tools.train_timing --log <finetune.log>
"""

from __future__ import annotations

import argparse
import datetime
import json
import re
import statistics
from dataclasses import dataclass
from typing import Sequence


class LogUnusable(ValueError):
    """The training log does not allow an elapsed-time axis to be built."""


_INFO = re.compile(r"^INFO (\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) \S+ (.*)$", re.MULTILINE)
_PROGRESS = re.compile(r"Training:\s*\d+%\|[^|]*\|\s*(\d+)/(\d+) \[(\d+(?::\d+){1,2})<")
_BATCH = re.compile(r"Effective batch size: .* = (\d+) \(")


@dataclass(frozen=True)
class Facts:
    steps: int
    effective_batch: int
    learnable_params: int
    total_params: int
    dataset_frames: int
    t_dataset: datetime.datetime
    t_policy: datetime.datetime
    t_optimizer: datetime.datetime
    progress: tuple[tuple[int, int], ...]          # (step, elapsed seconds)
    checkpoints: tuple[tuple[int, datetime.datetime, datetime.datetime], ...]    # (step, save start, save end)


def parse_elapsed(text: str) -> int:
    parts = text.split(":")
    if len(parts) not in (2, 3):
        raise LogUnusable(f"elapsed '{text}' is not MM:SS or H:MM:SS")
    numbers = [int(p) for p in parts]
    seconds = 0
    for n in numbers:
        seconds = seconds * 60 + n
    return seconds


def _stamp(text: str) -> datetime.datetime:
    return datetime.datetime.strptime(text, "%Y-%m-%d %H:%M:%S")


def _single(infos: Sequence[tuple[datetime.datetime, str]], pattern: str, what: str) -> tuple[datetime.datetime, re.Match]:
    hits = [(t, m) for t, line in infos for m in [re.search(pattern, line)] if m]
    if len(hits) != 1:
        raise LogUnusable(f"expected exactly one '{what}' line, found {len(hits)}")
    return hits[0]


def parse_log(text: str) -> Facts:
    infos = [(_stamp(m.group(1)), m.group(2)) for m in _INFO.finditer(text)]
    t_dataset, _ = _single(infos, r"^Creating dataset$", "Creating dataset")
    t_policy, _ = _single(infos, r"^Creating policy$", "Creating policy")
    t_optimizer, _ = _single(infos, r"^Creating optimizer and scheduler$", "Creating optimizer and scheduler")
    _, steps = _single(infos, r"^cfg\.steps=(\d+)", "cfg.steps")
    _, frames = _single(infos, r"^dataset\.num_frames=(\d+)", "dataset.num_frames")
    _, learnable = _single(infos, r"^num_learnable_params=(\d+)", "num_learnable_params")
    _, total = _single(infos, r"^num_total_params=(\d+)", "num_total_params")
    batch_hits = [m for _, line in infos for m in [_BATCH.search(line)] if m]
    if len(batch_hits) != 1:
        raise LogUnusable(f"expected exactly one 'Effective batch size' line, found {len(batch_hits)}")

    progress: dict[int, int] = {}
    last_elapsed = -1
    for m in _PROGRESS.finditer(text):
        step, elapsed = int(m.group(1)), parse_elapsed(m.group(3))
        if elapsed < last_elapsed:
            raise LogUnusable(f"elapsed goes backwards at step {step} ({elapsed}s after {last_elapsed}s)")
        last_elapsed = elapsed
        progress[step] = elapsed

    checkpoints = []
    for t_start, line in infos:
        m = re.match(r"^Checkpoint policy after step (\d+)$", line)
        if not m:
            continue
        saved = [t for t, other in infos if t >= t_start and other.startswith("Model weights successfully saved")]
        if not saved:
            raise LogUnusable(f"checkpoint at step {m.group(1)} has no 'Model weights successfully saved' line after it")
        checkpoints.append((int(m.group(1)), t_start, saved[0]))
    return Facts(
        steps=int(steps.group(1)), effective_batch=int(batch_hits[0].group(1)), learnable_params=int(learnable.group(1)),
        total_params=int(total.group(1)), dataset_frames=int(frames.group(1)), t_dataset=t_dataset, t_policy=t_policy,
        t_optimizer=t_optimizer, progress=tuple(sorted(progress.items())), checkpoints=tuple(checkpoints),
    )


def _steady_s_per_step(progress: dict[int, int]) -> float:
    slopes = []
    for step in sorted(progress):
        if step < 101 or (step - 1) % 100 != 0:
            continue
        nxt = step + 100
        if nxt in progress:
            slopes.append((progress[nxt] - progress[step]) / 100)
    if len(slopes) < 2:
        raise LogUnusable(f"need at least 2 consecutive 100-step blocks after step 100 for the steady state, found {len(slopes)}")
    return statistics.median(slopes)


def summarize(facts: Facts) -> dict:
    progress = dict(facts.progress)
    sps = _steady_s_per_step(progress)
    if facts.steps not in progress:
        raise LogUnusable(f"no progress sample at the final step {facts.steps}")
    rows = []
    for step, t_start, t_saved in facts.checkpoints:
        save_s = int((t_saved - t_start).total_seconds())
        if step == facts.steps:
            elapsed = float(progress[step])
        else:
            if step + 1 not in progress:
                raise LogUnusable(f"checkpoint at step {step}: no progress sample at step {step + 1} to measure the elapsed time through the save")
            elapsed = progress[step + 1] - sps
        rows.append({"step": step, "train_elapsed_s": elapsed, "save_s": save_s})
    return {
        "steps": facts.steps, "effective_batch": facts.effective_batch, "learnable_params": facts.learnable_params,
        "total_params": facts.total_params, "dataset_frames": facts.dataset_frames,
        "dataset_load_s": int((facts.t_policy - facts.t_dataset).total_seconds()),
        "policy_init_s": int((facts.t_optimizer - facts.t_policy).total_seconds()),
        "final_elapsed_s": progress[facts.steps], "steady_s_per_step": sps,
        "samples_per_s": facts.effective_batch / sps, "checkpoints": rows,
    }


def main(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--log", required=True, help="a LeRobot training log")
    args = parser.parse_args(argv)
    with open(args.log, encoding="utf-8", errors="strict") as handle:
        print(json.dumps(summarize(parse_log(handle.read())), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    import sys
    raise SystemExit(main(sys.argv[1:]))
