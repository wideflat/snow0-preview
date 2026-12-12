"""A tool that saves, as lossless .npy files, the **raw frames** returned by the environment (before preprocessing) and the **final model inputs** obtained by passing them through the two preprocessing variants (pil_basic and pil_jpeg).

Why it is needed: an earlier pixel-difference measurement (original TF vs PIL) used frames of the dataset's re-compressed AV1 videos, not the raw frames the environment produces (a known limitation).
The machine that runs this tool runs the real environment (LIBERO, MuJoCo), so it saves the raw frames there, and the same comparison can be measured again on a Mac that has TF installed.

Outputs (`--out` must be a new directory; it fails if it already exists):
  raw_<stage>_<camera>.npy               (n_tasks, 256, 256, 3) uint8 -- the image of the observation exactly as the environment returned it (not rotated, not resized).
  final_<variant>_<stage>_<camera>.npy   (n_tasks, 224, 224, 3) uint8 -- the output of `tools.oft_preproc_pil.preprocess` (180 deg rotation, lanczos shrink, center crop enlarged). It is the uint8 **before normalisation** (/255, mean, standard deviation).
  frames_index.json                      the tasks, seed, wait steps, and the sha256, size, shape and dtype of each file.
  stage: `reset` = the observation returned by `env.set_init_state(initial state)` after `env.reset()` (the first observation run_episode holds); `after_wait` = the observation after 10 further no-op actions (the first observation the policy sees).
  camera: agentview_image (front), robot0_eye_in_hand_image (wrist). The environment uses seed 7, as in the evaluation, and is created and closed per task.

Subcommands:
  `capture`  build the above with the real environment (`tools.oft_plus_eval.make_libero_env`). **Needs libero, numpy, PIL and torch** (inside the image).
  `verify`   check an output directory with **the standard library only** (works in a process without numpy). It compares the tasks, seed and wait steps passed by the caller against the index, the actual files, the .npy headers (shape, dtype), sha256 and sizes.

Guarantees: an existing output path or an invalid task list fails before any environment is created. A wrong observation type, shape or key fails before anything is written. No default values. No `try` / `except`.
The procedure for comparing with TF on a Mac is not part of this release. Do not use the result to make claims beyond this benchmark evaluation.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import pathlib
import re
import struct
import sys
from typing import Any, Callable, Sequence

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
SUITE = "libero_spatial"
STAGES = ("reset", "after_wait")
CAMERAS = ("agentview_image", "robot0_eye_in_hand_image")
VARIANTS = ("pil_basic", "pil_jpeg")
RAW_SHAPE = (256, 256, 3)
FINAL_SHAPE = (224, 224, 3)
INDEX_NAME = "frames_index.json"
TASK_PATTERN = re.compile(r"^(libero_spatial|libero_object|libero_goal|libero_10):(0|[1-9][0-9]*)\Z")
NPY_MAGIC = b"\x93NUMPY"
FINAL_NOTE = ("uint8 after rotate180 + lanczos resize (+ JPEG round trip for pil_jpeg) + center crop-resize (tools.oft_preproc_pil.preprocess), "
              "before any normalisation (no /255, no mean/std)")


class OftFramesUnusable(RuntimeError):
    """The task list, the observation or the output directory does not have the shape this tool requires."""


def raw_name(stage: str, camera: str) -> str:
    return f"raw_{stage}_{camera}.npy"


def final_name(variant: str, stage: str, camera: str) -> str:
    return f"final_{variant}_{stage}_{camera}.npy"


def expected_npy_names() -> list[str]:
    raw = [raw_name(stage, camera) for stage in STAGES for camera in CAMERAS]
    final = [final_name(variant, stage, camera) for variant in VARIANTS for stage in STAGES for camera in CAMERAS]
    return sorted([*raw, *final])


def check_tasks(tasks: Sequence[tuple[str, int]]) -> None:
    if not tasks:
        raise OftFramesUnusable("no tasks")
    if len(set(tasks)) != len(tasks):
        raise OftFramesUnusable(f"duplicate tasks: {list(tasks)}")
    for suite, index in tasks:
        if suite not in SUITES:
            raise OftFramesUnusable(f"unknown suite {suite!r}; expected one of {list(SUITES)}")
        if type(index) is not int or index < 0:
            raise OftFramesUnusable(f"task_index must be a non-negative int, got {index!r}")


def parse_tasks(text: str) -> list[tuple[str, int]]:
    tasks = []
    for item in text.split(","):
        match = TASK_PATTERN.match(item)
        if match is None:
            raise OftFramesUnusable(f"a task must be <suite>:<task_index> (no leading zeros), got {item!r}")
        tasks.append((match.group(1), int(match.group(2))))
    return tasks


# ---------- capture (needs numpy and PIL; they are imported here for the first time) ----------

def check_observation(obs: Any, where: str) -> dict:
    import numpy as np

    images = {}
    for camera in CAMERAS:
        if not isinstance(obs, dict) or camera not in obs:
            raise OftFramesUnusable(f"{where}: the observation has no {camera!r}")
        image = np.asarray(obs[camera])
        if image.dtype != np.uint8 or tuple(image.shape) != RAW_SHAPE:
            raise OftFramesUnusable(f"{where}: {camera} must be uint8 {RAW_SHAPE}, got {image.dtype} {tuple(image.shape)}")
        images[camera] = image.copy()
    return images


def capture(tasks: Sequence[tuple[str, int]], make_env: Callable[[str, int, int], tuple[Any, str, Any]], out: pathlib.Path) -> dict:
    import numpy as np

    from tools import oft_plus_eval as ev
    from tools import oft_preproc_pil as pil

    check_tasks(tasks)
    if out.exists():
        raise OftFramesUnusable(f"{out} already exists")
    raw: dict[tuple[str, str], list] = {(stage, camera): [] for stage in STAGES for camera in CAMERAS}
    for suite, index in tasks:
        env, _, initial_state = make_env(suite, index, ev.ENV_SEED)
        env.reset()
        obs = env.set_init_state(initial_state)
        seen = {"reset": check_observation(obs, f"{suite}:{index} after set_init_state")}
        for _ in range(ev.NUM_STEPS_WAIT):
            obs, _, _, _ = env.step(list(ev.DUMMY_ACTION))
        seen["after_wait"] = check_observation(obs, f"{suite}:{index} after {ev.NUM_STEPS_WAIT} no-op steps")
        env.close()
        for stage in STAGES:
            for camera in CAMERAS:
                raw[(stage, camera)].append(seen[stage][camera])
    arrays = {raw_name(stage, camera): np.stack(raw[(stage, camera)]) for stage in STAGES for camera in CAMERAS}
    for variant in VARIANTS:
        for stage in STAGES:
            for camera in CAMERAS:
                final = np.stack([pil.preprocess(frame, variant) for frame in raw[(stage, camera)]])
                if final.dtype != np.uint8 or tuple(final.shape[1:]) != FINAL_SHAPE:
                    raise OftFramesUnusable(f"the final image of {variant} must be uint8 {FINAL_SHAPE}, got {final.dtype} {tuple(final.shape[1:])}")
                arrays[final_name(variant, stage, camera)] = final
    out.mkdir(parents=True)
    files = {}
    for name in sorted(arrays):
        np.save(out / name, arrays[name], allow_pickle=False)
        data = (out / name).read_bytes()
        files[name] = {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data), "shape": list(arrays[name].shape), "dtype": "uint8"}
    index = {"spec": "snow0-libero-plus", "tasks": [[suite, i] for suite, i in tasks], "env_seed": ev.ENV_SEED, "wait_steps": ev.NUM_STEPS_WAIT, "stages": list(STAGES), "cameras": list(CAMERAS),
             "variants": list(VARIANTS), "raw_frame_shape": list(RAW_SHAPE), "final_frame_shape": list(FINAL_SHAPE), "final_note": FINAL_NOTE, "files": files}
    (out / INDEX_NAME).write_text(json.dumps(index, indent=1) + "\n", encoding="utf-8")
    return index


# ---------- verify (standard library only) ----------

def read_npy_header(path: pathlib.Path) -> tuple[dict, int]:
    """Read the header of a `.npy` file (versions 1 and 2) and return (dict, position of the end of the header). Does not use numpy."""
    with path.open("rb") as handle:
        head = handle.read(10)
        if head[:6] != NPY_MAGIC:
            raise OftFramesUnusable(f"{path.name}: not an .npy file")
        major = head[6]
        if major == 1:
            length, start = struct.unpack("<H", head[8:10])[0], 10
        elif major in (2, 3):
            length, start = struct.unpack("<I", head[8:10] + handle.read(2))[0], 12
        else:
            raise OftFramesUnusable(f"{path.name}: unsupported .npy version {major}")
        header = ast.literal_eval(handle.read(length).decode("latin1"))
    if not isinstance(header, dict) or sorted(header) != ["descr", "fortran_order", "shape"]:
        raise OftFramesUnusable(f"{path.name}: unexpected .npy header {header!r}")
    return header, start + length


def verify_dir(directory: pathlib.Path, tasks: Sequence[tuple[str, int]], env_seed: int, wait_steps: int) -> dict:
    check_tasks(tasks)
    index_path = directory / INDEX_NAME
    if not index_path.is_file():
        raise OftFramesUnusable(f"{index_path} does not exist")
    index = json.loads(index_path.read_text(encoding="utf-8"))
    if index["tasks"] != [[suite, i] for suite, i in tasks]:
        raise OftFramesUnusable(f"tasks in the index {index['tasks']} differ from the expected {[[s, i] for s, i in tasks]}")
    if index["env_seed"] != env_seed or type(index["env_seed"]) is not int:
        raise OftFramesUnusable(f"env_seed in the index is {index['env_seed']!r}, expected {env_seed}")
    if index["wait_steps"] != wait_steps or type(index["wait_steps"]) is not int:
        raise OftFramesUnusable(f"wait_steps in the index is {index['wait_steps']!r}, expected {wait_steps}")
    present = sorted(path.name for path in directory.iterdir())
    if present != sorted([*expected_npy_names(), INDEX_NAME]) or sorted(index["files"]) != expected_npy_names():
        raise OftFramesUnusable(f"files in {directory} are {present}, expected the 12 .npy files and {INDEX_NAME}")
    n = len(tasks)
    for name in expected_npy_names():
        row = index["files"][name]
        path = directory / name
        data = path.read_bytes()
        if row["bytes"] != len(data) or row["sha256"] != hashlib.sha256(data).hexdigest():
            raise OftFramesUnusable(f"{name}: the size or sha256 differs from the index")
        header, data_start = read_npy_header(path)
        frame_shape = RAW_SHAPE if name.startswith("raw_") else FINAL_SHAPE
        want_shape = (n, *frame_shape)
        if tuple(header["shape"]) != want_shape or row["shape"] != list(want_shape):
            raise OftFramesUnusable(f"{name}: shape in the header {tuple(header['shape'])} / index {row['shape']}, expected {want_shape}")
        if header["descr"] != "|u1" or header["fortran_order"] is not False or row["dtype"] != "uint8":
            raise OftFramesUnusable(f"{name}: dtype must be uint8 (|u1, C order), got {header['descr']!r} / {row['dtype']!r}")
        if len(data) != data_start + math.prod(want_shape):
            raise OftFramesUnusable(f"{name}: the data size {len(data) - data_start} does not match the shape {want_shape}")
    return {"n_tasks": n, "n_files": len(expected_npy_names()), "bytes": sum(index["files"][name]["bytes"] for name in expected_npy_names())}


# ---------- entry point ----------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    cap = sub.add_parser("capture")
    cap.add_argument("--tasks", required=True, help="<suite>:<task_index>,…")
    cap.add_argument("--out", type=pathlib.Path, required=True, help="a new directory (fails if it already exists)")
    ver = sub.add_parser("verify")
    ver.add_argument("--dir", type=pathlib.Path, required=True)
    ver.add_argument("--tasks", required=True)
    ver.add_argument("--env-seed", type=int, required=True)
    ver.add_argument("--wait-steps", type=int, required=True)
    return parser


def main(argv: Sequence[str]) -> int:
    args = build_parser().parse_args(list(argv))
    tasks = parse_tasks(args.tasks)
    if args.command == "verify":
        print(json.dumps(verify_dir(args.dir, tasks, args.env_seed, args.wait_steps)))
        return 0
    from tools import oft_plus_eval as ev

    index = capture(tasks, ev.make_libero_env, args.out)
    print(json.dumps({"captured": len(index["tasks"]), "files": len(index["files"])}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
