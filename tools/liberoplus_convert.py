"""Convert the public LIBERO-plus training data (`Sylvest/libero_plus_lerobot`, LeRobot v2.1, AV1 video) to LeRobot v3.0 so that the M1 training can read it, check it, and write a sha256 record.

**What it does (`fetch` -> `check-source` -> `convert` -> `verify` -> `record`; each is a separate command):**

1. `fetch`: download at a pinned revision (about 7.85 GB, 43,048 files).
2. `check-source`: check the downloaded v2.1 data as it is. **Before converting, look at whether the input is what was promised** (the features in `info.json`, the counts, the parquet of every episode, the number and length of the videos).
   **Stop if even one frame has an action outside [-1, 1], NaN or infinity. Never clip silently** (for the LIBERO-X conversion the user decided to clip, but no such decision has been made here; if the data falls outside the range, ask the user).
3. `convert`: **copy the downloaded root to a new work directory** (`shutil.copytree`; the downloaded root is not modified) and run lerobot's official `convert_dataset_v21_to_v30.py` on the copy
   (the official script makes the root v3.0 and moves the original to `<root>_old`, so `<work>/v30` is v3.0 and `<work>/v30_old` is a copy of the original v2.1). **Names are not changed** (the cameras stay `observation.images.front` and `observation.images.wrist`; write the same names in the training `camera_slots`).
4. `verify`: check the converted v3.0 **by a path different from the conversion**: the counts (14,347 / 2,238,036 / 40), the action range, the statistics (`meta/stats.json`) and **the video pixels**.
   For a fixed number of episodes, compare the original v2.1 mp4 decoded directly with PyAV against the v3.0 data read through `LeRobotDataset` (lerobot's decoding), and **stop if the difference exceeds the thresholds (max 3/255, mean 0.5/255)**.
   The thresholds were set before measuring (a width that tolerates colour-conversion rounding; a real mix-up, such as a different frame or episode, is orders of magnitude larger; a test that is not part of this release shows that shifting by one frame exceeds the thresholds).
5. `record`: write the sha256 of every v3.0 file as `<sha256>  ./<relative path>` (the form a data-verification script checks before training).

**Guarantees:** a violation stops with an exception (`LiberoPlusConvertUnusable`). No default values (every argument is required). No `try` / `except`. The input root is not modified; output goes only to a new location (it fails if one already exists).
**Environment:** `check-source`, `record` and the pure functions run with the system python (pyarrow, numpy). `convert` and `verify` need an environment with lerobot 0.6.2.
Do not use the result of this tool for the unseen-embodiment judgement of the original project."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import sys
from collections.abc import Mapping, Sequence

REPO_ID = "Sylvest/libero_plus_lerobot"
REVISION = "22c57433fef692b5b9ecc0795344daac7fa867a5"          # last updated 2026-01-28
EXPECTED = {"episodes": 14347, "frames": 2238036, "tasks": 40, "videos": 28694}
CAMERAS = ("observation.images.front", "observation.images.wrist")
IMAGE_SHAPE = [256, 256, 3]
STATE_DIM = 8
ACTION_DIM = 7
FPS = 20
CHUNK_SIZE = 1000
SAMPLE_EPISODES = 40          # number of episodes whose pixels verify compares (taken evenly, including the first and the last)
FRAME_STEP = 10               # frames to compare (every 10th from the start of the episode, plus the last frame)
MAX_ABS_DIFF = 3.0 / 255.0    # upper bound on the pixel difference (set before measuring; tolerates colour-conversion rounding)
MAX_MEAN_DIFF = 0.5 / 255.0
TIMESTAMP_TOLERANCE = 1e-4


class LiberoPlusConvertUnusable(RuntimeError):
    """The input or the result is not in the promised form."""


# --- checking the input (v2.1) ---------------------------------------------------------------------------------------

def expected_features() -> dict:
    video = {"dtype": "video", "shape": IMAGE_SHAPE, "names": ["height", "width", "channel"]}
    return {
        CAMERAS[0]: video, CAMERAS[1]: video,
        "observation.state": {"dtype": "float32", "shape": [STATE_DIM]},
        "action": {"dtype": "float32", "shape": [ACTION_DIM]},
    }


def check_info(info: Mapping) -> None:
    """Is `info.json` in the promised form? Features are checked by dtype and shape only (accompanying descriptions such as the list of names are not checked)."""
    wants = {"codebase_version": "v2.1", "robot_type": "panda", "fps": FPS, "chunks_size": CHUNK_SIZE, "total_episodes": EXPECTED["episodes"],
             "total_frames": EXPECTED["frames"], "total_tasks": EXPECTED["tasks"], "total_videos": EXPECTED["videos"]}
    bad = {key: (info.get(key, "<absent>"), value) for key, value in wants.items() if info.get(key, "<absent>") != value}
    if bad:
        raise LiberoPlusConvertUnusable(f"info.json differs from the pinned dataset (got, expected): {bad}")
    features = info["features"]
    for name, want in expected_features().items():
        if name not in features:
            raise LiberoPlusConvertUnusable(f"info.json lacks the feature {name!r}")
        got = features[name]
        if got["dtype"] != want["dtype"] or list(got["shape"]) != list(want["shape"]):
            raise LiberoPlusConvertUnusable(f"feature {name!r}: got dtype {got['dtype']!r} shape {got['shape']!r}, expected {want['dtype']!r} {want['shape']!r}")


def check_episode_table(lengths: Sequence[int], expected_episodes: int, expected_frames: int) -> None:
    """Does the list of lengths in `episodes.jsonl` match the episode count and the total number of frames?"""
    if len(lengths) != expected_episodes:
        raise LiberoPlusConvertUnusable(f"episodes.jsonl has {len(lengths)} episodes, expected {expected_episodes}")
    if sum(lengths) != expected_frames:
        raise LiberoPlusConvertUnusable(f"episodes.jsonl sums to {sum(lengths)} frames, expected {expected_frames}")
    if min(lengths) < 1:
        raise LiberoPlusConvertUnusable("an episode has no frames")


def check_episode_arrays(episode: int, length: int, frame_index, timestamp, episode_index, state, action) -> dict:
    """Check the arrays of one episode (takes numpy arrays). Returns {action_min, action_max} (7 dimensions each)."""
    import numpy as np
    if not (len(frame_index) == len(timestamp) == len(episode_index) == len(state) == len(action) == length):
        raise LiberoPlusConvertUnusable(f"episode {episode}: the columns have different lengths (expected {length})")
    if not (np.asarray(episode_index) == episode).all():
        raise LiberoPlusConvertUnusable(f"episode {episode}: episode_index is not constant {episode}")
    if not (np.asarray(frame_index) == np.arange(length)).all():
        raise LiberoPlusConvertUnusable(f"episode {episode}: frame_index is not 0..{length - 1}")
    if np.abs(np.asarray(timestamp, dtype=np.float64) - np.arange(length) / FPS).max() > TIMESTAMP_TOLERANCE:
        raise LiberoPlusConvertUnusable(f"episode {episode}: timestamp is not frame_index / {FPS}")
    state, action = np.asarray(state), np.asarray(action)
    if state.shape != (length, STATE_DIM) or action.shape != (length, ACTION_DIM):
        raise LiberoPlusConvertUnusable(f"episode {episode}: state {state.shape} / action {action.shape}, expected ({length}, {STATE_DIM}) / ({length}, {ACTION_DIM})")
    if state.dtype.kind != "f" or action.dtype.kind != "f" or not np.isfinite(state).all() or not np.isfinite(action).all():
        raise LiberoPlusConvertUnusable(f"episode {episode}: state and action must be finite floats")
    low, high = action.min(axis=0), action.max(axis=0)
    if (low < -1.0).any() or (high > 1.0).any():
        raise LiberoPlusConvertUnusable(f"episode {episode}: action leaves [-1, 1] (min {low.tolist()}, max {high.tolist()}); not clipped here — ask the user")
    return {"action_min": low.tolist(), "action_max": high.tolist()}


def check_source(root: pathlib.Path) -> dict:
    """Check every item of the downloaded v2.1 data as it is."""
    import numpy as np
    import pyarrow.parquet as pq
    info = json.loads((root / "meta/info.json").read_text(encoding="utf-8"))
    check_info(info)
    episodes = [json.loads(line) for line in (root / "meta/episodes.jsonl").read_text(encoding="utf-8").splitlines()]
    if [row["episode_index"] for row in episodes] != list(range(len(episodes))):
        raise LiberoPlusConvertUnusable("episodes.jsonl: episode_index is not 0..N-1 in order")
    lengths = [int(row["length"]) for row in episodes]
    check_episode_table(lengths, EXPECTED["episodes"], EXPECTED["frames"])
    tasks = [json.loads(line) for line in (root / "meta/tasks.jsonl").read_text(encoding="utf-8").splitlines()]
    if [row["task_index"] for row in tasks] != list(range(EXPECTED["tasks"])):
        raise LiberoPlusConvertUnusable(f"tasks.jsonl: task_index is not 0..{EXPECTED['tasks'] - 1} in order")
    data_files = sorted((root / "data").glob("chunk-*/episode_*.parquet"))
    if len(data_files) != EXPECTED["episodes"]:
        raise LiberoPlusConvertUnusable(f"found {len(data_files)} data files, expected {EXPECTED['episodes']}")
    low, high = np.full(ACTION_DIM, np.inf), np.full(ACTION_DIM, -np.inf)
    for episode, length in enumerate(lengths):
        path = root / "data" / f"chunk-{episode // CHUNK_SIZE:03d}" / f"episode_{episode:06d}.parquet"
        table = pq.read_table(path, columns=["frame_index", "timestamp", "episode_index", "observation.state", "action"])
        result = check_episode_arrays(episode, length, table.column("frame_index").to_numpy(), table.column("timestamp").to_numpy(), table.column("episode_index").to_numpy(),
                                      np.stack(table.column("observation.state").to_pylist()), np.stack(table.column("action").to_pylist()))
        low, high = np.minimum(low, result["action_min"]), np.maximum(high, result["action_max"])
    videos = sorted((root / "videos").glob("chunk-*/*/episode_*.mp4"))
    wanted = {root / "videos" / f"chunk-{e // CHUNK_SIZE:03d}" / camera / f"episode_{e:06d}.mp4" for e in range(len(lengths)) for camera in CAMERAS}
    if set(videos) != wanted:
        raise LiberoPlusConvertUnusable(f"the video files differ from the expected set: {len(videos)} found, {len(wanted)} expected, {len(wanted - set(videos))} missing, {len(set(videos) - wanted)} extra")
    return {"episodes": len(lengths), "frames": sum(lengths), "tasks": len(tasks), "videos": len(videos), "action_min": low.tolist(), "action_max": high.tolist()}


# --- conversion ------------------------------------------------------------------------------------------------------

def official_script() -> pathlib.Path:
    import lerobot.scripts.convert_dataset_v21_to_v30 as official
    return pathlib.Path(official.__file__)


def _link_or_copy(source: pathlib.Path, src: str, dst: str) -> None:
    """Copy everything under the root except `meta/` as hard links (so that 16 GB of video is not held twice). The official conversion only renames the original location to `_old` and writes to the new one,
    so it does not rewrite the original files. `meta/` may be overwritten by the conversion, so it is copied as real files (a link would rewrite the meta of the original data)."""
    if pathlib.Path(src).relative_to(source).parts[0] == "meta":
        shutil.copy2(src, dst)
    else:
        os.link(src, dst)


def convert(source: pathlib.Path, work: pathlib.Path) -> dict:
    """Copy the downloaded root to `<work>/v30` and run the official conversion on the copy. A copy of v2.1 is left at `<work>/v30_old`."""
    if work.exists():
        raise LiberoPlusConvertUnusable(f"{work} already exists; the work directory must be new")
    work.mkdir(parents=True)
    root = work / "v30"
    shutil.copytree(source, root, ignore=shutil.ignore_patterns(".cache"), copy_function=lambda src, dst: _link_or_copy(source, src, dst))
    subprocess.run([sys.executable, str(official_script()), "--repo-id=local/libero_plus", f"--root={root}", "--push-to-hub=false"], check=True)
    if not (work / "v30_old/meta/info.json").is_file():
        raise LiberoPlusConvertUnusable("the official conversion did not leave the v2.1 copy at v30_old")
    return {"v30": str(root), "v21_copy": str(work / "v30_old")}


# --- verification (a path different from the conversion) -------------------------------------------------------------

def sample_episodes(total: int, count: int) -> list[int]:
    """Episode numbers taken evenly, including the first and the last (no duplicates, ascending)."""
    if count < 2 or total < count:
        raise LiberoPlusConvertUnusable(f"cannot sample {count} of {total} episodes")
    return sorted({round(i * (total - 1) / (count - 1)) for i in range(count)})


def frame_picks(length: int) -> list[int]:
    """Frame numbers to compare (every FRAME_STEP from the start, plus the last)."""
    return sorted(set(range(0, length, FRAME_STEP)) | {length - 1})


def compare_frames(reference, decoded) -> dict:
    """Look at the difference between two arrays of the same shape (fractions in 0..1). Stops if a threshold is exceeded. Returns {max_abs, mean_abs}."""
    import numpy as np
    reference, decoded = np.asarray(reference, dtype=np.float64), np.asarray(decoded, dtype=np.float64)
    if reference.shape != decoded.shape:
        raise LiberoPlusConvertUnusable(f"the frames differ in shape: {reference.shape} vs {decoded.shape}")
    diff = np.abs(reference - decoded)
    result = {"max_abs": float(diff.max()), "mean_abs": float(diff.mean())}
    if result["max_abs"] > MAX_ABS_DIFF or result["mean_abs"] > MAX_MEAN_DIFF:
        raise LiberoPlusConvertUnusable(f"the decoded frames differ from the source video beyond the threshold: {result} (limits {MAX_ABS_DIFF}, {MAX_MEAN_DIFF})")
    return result


def decode_source_frames(path: pathlib.Path, picks: Sequence[int]):
    """Decode the original mp4 directly with PyAV and return the requested frames (0-based) as a (count, height, width, 3) array in 0..1. Also returns the length of the video."""
    import av
    import numpy as np
    wanted, frames = set(picks), {}
    with av.open(str(path)) as container:
        total = 0
        for index, frame in enumerate(container.decode(video=0)):
            total = index + 1
            if index in wanted:
                frames[index] = frame.to_ndarray(format="rgb24")
    missing = [pick for pick in picks if pick not in frames]
    if missing:
        raise LiberoPlusConvertUnusable(f"{path}: the video has {total} frames; frames {missing} are not in it")
    return np.stack([frames[pick] for pick in picks]).astype(np.float64) / 255.0, total


def check_v30_meta(info: Mapping, stats: Mapping) -> dict:
    """Look at the v3.0 `info.json` and `stats.json`."""
    wants = {"codebase_version": "v3.0", "total_episodes": EXPECTED["episodes"], "total_frames": EXPECTED["frames"], "total_tasks": EXPECTED["tasks"], "fps": FPS}
    bad = {key: (info.get(key, "<absent>"), value) for key, value in wants.items() if info.get(key, "<absent>") != value}
    if bad:
        raise LiberoPlusConvertUnusable(f"the v3.0 info.json differs (got, expected): {bad}")
    action = stats["action"]
    if min(action["min"]) < -1.0 or max(action["max"]) > 1.0:
        raise LiberoPlusConvertUnusable(f"stats.json: the action range leaves [-1, 1]: {action['min']} {action['max']}")
    if min(action["std"]) <= 0.0:
        raise LiberoPlusConvertUnusable(f"stats.json: an action dimension has no spread: std {action['std']}")
    return {"action_min": action["min"], "action_max": action["max"], "action_mean": action["mean"], "action_std": action["std"]}


def verify(v30: pathlib.Path, v21_copy: pathlib.Path) -> dict:
    """Open v3.0 with lerobot and check the counts, the meta and the video pixels (compared against the original v2.1 mp4 decoded with PyAV)."""
    import numpy as np
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    dataset = LeRobotDataset("local/libero_plus", root=v30)
    found = {"episodes": dataset.num_episodes, "frames": dataset.num_frames, "tasks": len(dataset.meta.tasks)}
    if found != {key: EXPECTED[key] for key in found}:
        raise LiberoPlusConvertUnusable(f"counts differ (got, expected): {found} vs {EXPECTED}")
    meta = check_v30_meta(json.loads((v30 / "meta/info.json").read_text(encoding="utf-8")), json.loads((v30 / "meta/stats.json").read_text(encoding="utf-8")))
    episodes = [json.loads(line) for line in (v21_copy / "meta/episodes.jsonl").read_text(encoding="utf-8").splitlines()]
    worst = {"max_abs": 0.0, "mean_abs": 0.0}
    compared = 0
    for episode in sample_episodes(len(episodes), SAMPLE_EPISODES):
        length = int(episodes[episode]["length"])
        picks = frame_picks(length)
        start = int(dataset.meta.episodes[episode]["dataset_from_index"])
        for camera in CAMERAS:
            source, total = decode_source_frames(v21_copy / "videos" / f"chunk-{episode // CHUNK_SIZE:03d}" / camera / f"episode_{episode:06d}.mp4", picks)
            if total != length:
                raise LiberoPlusConvertUnusable(f"episode {episode} {camera}: the source video has {total} frames, the table says {length}")
            decoded = np.stack([dataset[start + pick][camera].permute(1, 2, 0).numpy() for pick in picks])
            if decoded.shape != source.shape or list(decoded.shape[1:]) != IMAGE_SHAPE:
                raise LiberoPlusConvertUnusable(f"episode {episode} {camera}: decoded {decoded.shape}, source {source.shape}, expected (n, {IMAGE_SHAPE})")
            result = compare_frames(source, decoded)
            worst = {"max_abs": max(worst["max_abs"], result["max_abs"]), "mean_abs": max(worst["mean_abs"], result["mean_abs"])}
            compared += len(picks)
    sample = dataset[0]
    return {"counts": found, "meta": meta, "pixels": {"episodes": SAMPLE_EPISODES, "frames_compared": compared, "worst_max_abs": worst["max_abs"], "worst_mean_abs": worst["mean_abs"],
                                                      "limits": {"max_abs": MAX_ABS_DIFF, "mean_abs": MAX_MEAN_DIFF}},
            "sample_keys": sorted(sample), "image_shape": list(sample[CAMERAS[0]].shape)}


# --- record ----------------------------------------------------------------------------------------------------------

def sha256_of(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def record(root: pathlib.Path) -> tuple[list[str], int]:
    """Turn every file under root into a line `<sha256>  ./<relative path>` (ascending by path). Returns (lines, total bytes). Fails if there is anything other than a regular file."""
    lines, total = [], 0
    for path in sorted(root.rglob("*")):
        if path.is_dir():
            continue
        if path.is_symlink() or not path.is_file():
            raise LiberoPlusConvertUnusable(f"{path} is not a regular file")
        if ".cache" in path.relative_to(root).parts:
            raise LiberoPlusConvertUnusable(f"{path} is a cache file; remove the cache before recording")
        lines.append(f"{sha256_of(path)}  ./{path.relative_to(root).as_posix()}")
        total += path.stat().st_size
    if not lines:
        raise LiberoPlusConvertUnusable(f"{root} has no files")
    return lines, total


# --- running ---------------------------------------------------------------------------------------------------------

def fetch(destination: pathlib.Path) -> None:
    from huggingface_hub import snapshot_download
    snapshot_download(REPO_ID, repo_type="dataset", revision=REVISION, local_dir=destination, max_workers=8)


def write_new(path: pathlib.Path, text: str) -> None:
    with open(path, "x", encoding="utf-8") as handle:
        handle.write(text)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    f = sub.add_parser("fetch", help="download at a pinned revision")
    f.add_argument("--destination", required=True)
    c = sub.add_parser("check-source", help="check every item of the downloaded v2.1 data as it is")
    c.add_argument("--root", required=True)
    c.add_argument("--report", required=True)
    v = sub.add_parser("convert", help="run the official v3.0 conversion on a copy")
    v.add_argument("--source", required=True)
    v.add_argument("--work", required=True)
    y = sub.add_parser("verify", help="check v3.0 by a different path")
    y.add_argument("--v30", required=True)
    y.add_argument("--v21-copy", required=True)
    y.add_argument("--report", required=True)
    r = sub.add_parser("record", help="write a sha256 record of every v3.0 file")
    r.add_argument("--root", required=True)
    r.add_argument("--out", required=True)
    return parser


def main(argv: Sequence[str] | None) -> int:
    arguments = sys.argv[1:] if argv is None else list(argv)
    args = build_parser().parse_args(arguments)
    if args.command == "fetch":
        fetch(pathlib.Path(args.destination))
    elif args.command == "check-source":
        result = check_source(pathlib.Path(args.root))
        write_new(pathlib.Path(args.report), json.dumps({"revision": REVISION, **result, "argv": ["tools/liberoplus_convert.py", *arguments]}, indent=2) + "\n")
        print(json.dumps(result))
    elif args.command == "convert":
        print(json.dumps(convert(pathlib.Path(args.source), pathlib.Path(args.work))))
    elif args.command == "verify":
        result = verify(pathlib.Path(args.v30), pathlib.Path(args.v21_copy))
        write_new(pathlib.Path(args.report), json.dumps({"revision": REVISION, **result, "argv": ["tools/liberoplus_convert.py", *arguments]}, indent=2) + "\n")
        print(json.dumps({key: result[key] for key in ("counts", "pixels")}))
    else:
        lines, total = record(pathlib.Path(args.root))
        write_new(pathlib.Path(args.out), "\n".join(lines) + "\n")
        print(json.dumps({"files": len(lines), "bytes": total}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(None))
