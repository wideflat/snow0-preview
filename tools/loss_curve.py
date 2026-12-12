"""Extract the per-window loss curve from a lerobot training log (`finetune.log`) and write it as CSV.

**Why it is needed:** an earlier write-up said "the training log has no loss (only the tqdm progress)", but **the loss was there**.
A finetune.log of 1.6 MB and 420 lines had all 200 window lines, one per 100 steps (`step:... loss:0.578 ... loss:0.144`).
It was not visible for two reasons, both about **how the log is written**.
  1. The lerobot INFO line (`INFO <datetime> ot_train.py:769 step:... loss:...`) **follows, with no newline,** the last frame of the tqdm progress bar that was rewritten with `\r`
     (`...| 100/20000 [01:35<4:04:17, 1.36step/s]INFO 2026-... step:100 ... loss:0.578 ...`). With `tail`, `head` or a search for a leading `^INFO`, it looks like part of the progress bar and not like a loss line.
  2. lerobot rounds `step:` inside the line to forms such as `1K` and `5K` (both 5,100 and 5,200 become `5K`). From the log alone, step is not unique above 1,000.
**This tool decides step by counting the windows in order (the n-th window = n x log_freq), and fails if the rounded label contradicts it.** It does not rely on the `N/total` of the progress bar (so that no line is missed).

Usage (from the repo root):
  At the end (after training has finished; requires that all windows are present):
    `python3 -m tools.loss_curve --log <finetune.log> --log-freq 100 --steps 20000 --output <loss_curve.csv>` (a summary `loss_curve.json` is written next to it)
  During a run (heartbeat, or the record of a failed run; a prefix of the windows is accepted, non-finite values are written as they are, and no summary is written):
    `python3 -m tools.loss_curve --log <finetune.log> --log-freq 100 --partial --output <loss_curve.csv>`
CSV columns: `step,loss,grdn,lr` (as the strings in the log). Standard library only. No default values. No `try` / `except`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import re
import sys
from typing import Sequence

WINDOW = re.compile(r"INFO \S+ \S+ \S+ step:(?P<step>\S+) smpl:\S+ ep:\S+ epch:\S+ loss:(?P<loss>\S+) grdn:(?P<grdn>\S+) lr:(?P<lr>\S+) ")
ROUNDED = re.compile(r"^(?P<number>\d+)(?P<unit>K?)$")
KILO = 1000
COLUMNS = ("step", "loss", "grdn", "lr")


class LossCurveError(ValueError):
    """The log is not the sequence of windows that was expected."""


def _rounded_matches(label: str, exact: int) -> bool:
    """The step label rounded by lerobot (such as `5K`) does not contradict the step decided from the window (within the rounding width of +-500)."""
    match = ROUNDED.match(label)
    if match is None:
        raise LossCurveError(f"an unexpected step label {label!r} (expected digits, optionally followed by K)")
    number = int(match["number"])
    if match["unit"] == "":
        return number == exact
    return abs(number * KILO - exact) <= KILO // 2


def parse_windows(text: str, *, log_freq: int) -> list[dict]:
    """From the whole log, take out the line of each window in order. The step of the n-th window is n x log_freq (it fails if the rounded label disagrees). Lines inside a `\\r` block of the progress bar are also picked up."""
    if type(log_freq) is not int or log_freq < 1:
        raise LossCurveError(f"log_freq must be a positive int, got {log_freq!r}")
    rows = []
    for number, match in enumerate(WINDOW.finditer(text), 1):
        exact = number * log_freq
        if not _rounded_matches(match["step"], exact):
            raise LossCurveError(f"window {number}: the log says step:{match['step']} but window {number} of log_freq {log_freq} is step {exact}; a window is missing or the log_freq is wrong")
        rows.append({"step": exact, "loss": match["loss"], "grdn": match["grdn"], "lr": match["lr"]})
    return rows


def _finite(row: dict) -> bool:
    return all(math.isfinite(float(row[key])) for key in ("loss", "grdn", "lr"))


def check_complete(rows: Sequence[dict], *, steps: int, log_freq: int) -> None:
    """Requirement after training has finished: steps / log_freq windows are present and all are finite."""
    if type(steps) is not int or steps < log_freq or steps % log_freq != 0:
        raise LossCurveError(f"steps {steps!r} must be a multiple of log_freq {log_freq}")
    want = steps // log_freq
    if len(rows) != want:
        raise LossCurveError(f"the log has {len(rows)} windows, expected {want} (steps {steps} / log_freq {log_freq})")
    bad = [row["step"] for row in rows if not _finite(row)]
    if bad:
        raise LossCurveError(f"non-finite values in the windows at steps {bad[:5]}")


def to_csv(rows: Sequence[dict]) -> str:
    return "".join([",".join(COLUMNS) + "\n", *(",".join(str(row[key]) for key in COLUMNS) + "\n" for row in rows)])


def summary(rows: Sequence[dict], *, steps: int, log_freq: int) -> dict:
    losses = [float(row["loss"]) for row in rows]
    return {"steps": steps, "log_freq": log_freq, "windows": len(rows), "first_step": rows[0]["step"], "last_step": rows[-1]["step"],
            "first_loss": losses[0], "last_loss": losses[-1], "min_loss": min(losses), "max_loss": max(losses)}


def _write_atomically(path: str, content: str) -> None:
    temporary = f"{path}.tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        handle.write(content)
    os.replace(temporary, path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--log", required=True)
    parser.add_argument("--log-freq", type=int, required=True)
    parser.add_argument("--output", required=True, help="output path of the CSV (the completion summary JSON has the same name with .json)")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--steps", type=int, help="number of training steps. Requires that all windows are present and finite, and writes the summary JSON")
    mode.add_argument("--partial", action="store_true", help="record during a run. A prefix of the windows is accepted, non-finite values are written as they are, and no summary is written")
    return parser


def main(argv: Sequence[str]) -> int:
    args = build_parser().parse_args(list(argv))
    rows = parse_windows(pathlib.Path(args.log).read_text(encoding="utf-8"), log_freq=args.log_freq)
    if not args.partial:
        check_complete(rows, steps=args.steps, log_freq=args.log_freq)
    _write_atomically(args.output, to_csv(rows))
    if not args.partial:      # The summary (the completion marker) is written after the CSV. The chain reads its presence as "all windows are present"
        _write_atomically(str(pathlib.Path(args.output).with_suffix(".json")), json.dumps(summary(rows, steps=args.steps, log_freq=args.log_freq), indent=2, sort_keys=True) + "\n")
    print(f"loss curve: {len(rows)} windows" + ("" if args.partial else f" (complete: {args.steps} steps)"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
