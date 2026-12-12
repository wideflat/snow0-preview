"""Cut out exactly one row per task from the LIBERO-X initial states (`.init`, each a (10, D) tensor). This is the side that needs torch.

The init mode of `eval_template.py` (never modified) runs every one of the `range(len(states_tensor))` rows. Writing a `(1, D)` `.init` into a separate root and passing it with `--init-root` makes it one trial per task.
Which row is used is given by `tools.liberox_eval_plan.init_slot` (the position of the task in the order % 10. **Even in an evaluation of selected quarters, this is the original index in the full order, not the position within the selection**, so each episode is identical to the same episode of the full evaluation).
Only the manifest's `selected` tasks (the chosen tasks derived from `quarters`; `tools.liberox_eval_plan.selected_pairs` checks for a mismatch) are cut, and the original `.init` of unchosen tasks is not read. The template reads `init_root/LEVEL4` for LEVEL5, so the LEVEL4 cut is reused as it is (only LEVEL1 to LEVEL4 are cut).

Guarantees:
  - The output is `torch.save(states[k:k+1].clone())` (without `.clone()` a view would save the whole of the original storage). Fails if the output path already exists.
  - Fails unless the source is a 2-D tensor of `init_cycle` rows (10), all finite, with shape (10, D). A missing source also fails.
  - `verify` reads with the same call as the template (`torch.load(path)`) and checks, **with values read separately from the source**, that the output has one row, matches the source's slot row, and has neither missing nor extra files.
  - Loading is the single call `torch.load(path)` (it works in the torch 1.11 evaluation container and in torch 2.6 and later, where the default is weights_only=True). The source is data at the pinned revision of LIBERO-X (f528726421c7211d8eb05fe48e9e5e2535ccc813).
No default values. No `try` / `except`. It also runs on Python 3.9.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
from typing import Mapping, Sequence

import torch

from tools.liberox_eval_plan import LEVELS, init_slot, selected_pairs


class LiberoXInitUnusable(RuntimeError):
    """The source of the initial states or the cut does not have the expected form."""


def _stem(name: str) -> str:
    if not name.endswith(".bddl"):
        raise LiberoXInitUnusable(f"not a bddl name: {name}")
    return name[: -len(".bddl")]


def _sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_source(path: pathlib.Path, cycle: int) -> torch.Tensor:
    if not path.is_file():
        raise LiberoXInitUnusable(f"missing init file: {path}")
    states = torch.load(path)
    if not isinstance(states, torch.Tensor) or states.ndim != 2:
        raise LiberoXInitUnusable(f"{path} is not a 2-D tensor")
    if states.shape[0] != cycle:
        raise LiberoXInitUnusable(f"{path} has {states.shape[0]} rows, expected {cycle}")
    if not bool(torch.isfinite(states).all()):
        raise LiberoXInitUnusable(f"{path} has values that are not finite")
    return states


def cut_all(manifest: Mapping, init_src: pathlib.Path, init_out: pathlib.Path) -> dict:
    """For the chosen tasks of LEVEL1 to LEVEL4, write the slot row (original index % 10) of `init_src/LEVELn/<stem>.init` to `init_out/LEVELn/<stem>.init` (shape (1, D))."""
    if init_out.exists():
        raise LiberoXInitUnusable(f"{init_out} already exists")
    cycle = manifest["init_cycle"]
    selection = {level: selected_pairs(manifest, level) for level in LEVELS}            # before writing anything, check that the manifest's selection is consistent
    entries: list[dict] = []
    for level in LEVELS:
        (init_out / level).mkdir(parents=True)
        for index, name in selection[level]:
            source, target = init_src / level / (_stem(name) + ".init"), init_out / level / (_stem(name) + ".init")
            states = _load_source(source, cycle)
            slot = init_slot(index, cycle)
            torch.save(states[slot: slot + 1].clone(), target)
            entries.append({"level": level, "name": name, "slot": slot, "dim": int(states.shape[1]), "src_sha256": _sha256(source), "out_sha256": _sha256(target)})
    slot_counts = {str(k): len([e for e in entries if e["slot"] == k]) for k in range(cycle) if any(e["slot"] == k for e in entries)}
    return {"files": len(entries), "levels": {level: len([e for e in entries if e["level"] == level]) for level in LEVELS}, "slot_counts": slot_counts, "entries": entries}


def verify_all(manifest: Mapping, init_src: pathlib.Path, init_out: pathlib.Path) -> dict:
    """Check that the output consists of exactly the one-row `.init` files that match the source's slot rows, with none missing or extra (read with the same `torch.load(path)` as the template)."""
    cycle = manifest["init_cycle"]
    verified = 0
    for level in LEVELS:
        expected = {_stem(name) + ".init": index for index, name in selected_pairs(manifest, level)}
        present = {p.name for p in (init_out / level).glob("*.init")}
        if present - set(expected):
            raise LiberoXInitUnusable(f"{level}: extra init files {sorted(present - set(expected))[:3]}")
        if set(expected) - present:
            raise LiberoXInitUnusable(f"{level}: missing init files {sorted(set(expected) - present)[:3]}")
        for file_name, index in expected.items():
            source = _load_source(init_src / level / file_name, cycle)
            one = torch.load(init_out / level / file_name)
            if one.ndim != 2 or one.shape[0] != 1:
                raise LiberoXInitUnusable(f"{level}/{file_name}: expected one row, got shape {tuple(one.shape)}")
            if tuple(one.shape) != (1, source.shape[1]) or not torch.equal(one[0], source[init_slot(index, cycle)]):
                raise LiberoXInitUnusable(f"{level}/{file_name}: the row is not the recorded state number {init_slot(index, cycle)}")
            verified += 1
    return {"verified": verified}


def main(argv: Sequence[str] | None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("cut", "verify"))
    for flag in ("--manifest", "--init-src", "--init-out", "--report"):
        parser.add_argument(flag, required=True)
    args = parser.parse_args(argv)
    manifest = json.loads(pathlib.Path(args.manifest).read_text(encoding="utf-8"))
    run = cut_all if args.command == "cut" else verify_all
    report = run(manifest, pathlib.Path(args.init_src), pathlib.Path(args.init_out))
    with open(args.report, "x", encoding="utf-8") as handle:
        handle.write(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "entries"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(None))
