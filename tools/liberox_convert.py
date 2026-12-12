"""Convert the LIBERO-X training data (LeRobot v2.1, images kept as PNG inside parquet) to LeRobot v3.0 so that M1 can read it.

**What it does:**

1. **Rename (done here; image bytes are never touched):** `image` -> `observation.images.image`, `wrist_image` -> `observation.images.wrist_image`, `state` -> `observation.state`, `actions` -> `action`.
   M1 orders its cameras by the config's `camera_slots` (external first, wrist second; the names `...image` and `...wrist_image` sort in the same order alphabetically, which is how earlier versions ordered them).
   The renaming covers `meta/info.json`, `meta/episodes_stats.jsonl` and the parquet of every episode (the column names, and the feature names in the `huggingface` metadata of the schema).
2. **v2.1 -> v3.0:** left to lerobot's official `convert_dataset_v21_to_v30.py` (it handles image datasets and converts a local root in place).
3. **Checks:** episode count, frame count, task count, **the action minimum and maximum lie inside [-1, 1]**, and images are 256x256 PNG. The tool fails on any mismatch.

**Actions are clipped to [-1, 1] in the renaming step** (a deliberate decision). In the real LIBERO-X, about 1% of the frames (the 3 translation axes) lie outside [-1, 1] (down to -20),
so judged by the per-episode statistics alone 77% of the episodes appear to be outside. robosuite 1.4.0's `Controller.scale_action` (`base_controller.py:120`) executes `np.clip(action, input_min, input_max)` on its input,
so clipping does not change the motion the environment executes, and it also matches M1's clamp at inference time. The number of clipped values and frames is kept in the report. The per-episode action statistics are recomputed after clipping and replace the originals.
NaN and missing values would not be hidden by clipping, so they fail on the spot.

Fetching (`fetch`) is a `snapshot_download` at a pinned revision. It is about 90-110 GB, so **run it on a CPU machine with a 500 GB disk** (not on the training machine).
No default arguments. No `try` / `except`. The input root is never rewritten (the renamed copy goes to a new root).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
from typing import Mapping, Sequence

REPO_ID = "meituan/LIBERO-X"
REVISION = "73053111f932d4dbaee995e3f06c2f42b3ad4adc"          # pinned dataset revision (see NOTICE)
RENAMES: Mapping[str, str] = {
    "image": "observation.images.image",
    "wrist_image": "observation.images.wrist_image",
    "state": "observation.state",
    "actions": "action",
}
EXPECTED = {"episodes": 2520, "frames": 889277, "tasks": 428}
IMAGE_SHAPE = [256, 256, 3]


class LiberoXConvertUnusable(RuntimeError):
    """The input or the result does not have the form this tool expects."""


# --- renaming (the part that does not import torch / lerobot) --------------------------------------------------------

def renamed(name: str) -> str:
    return RENAMES.get(name, name)


def rename_keys(mapping: Mapping) -> dict:
    """Rename only the keys of a dict (values are untouched). Fails if the renaming makes two keys collide."""
    out = {renamed(key): value for key, value in mapping.items()}
    if len(out) != len(mapping):
        raise LiberoXConvertUnusable(f"renaming collides: {sorted(mapping)} -> {sorted(out)}")
    return out


def rename_info(info: Mapping) -> dict:
    missing = [key for key in RENAMES if key not in info["features"]]
    if missing:
        raise LiberoXConvertUnusable(f"info.json lacks the features {missing}")
    return {**info, "features": rename_keys(info["features"])}


FLOAT_STATS = ("min", "max", "mean", "std")


def as_floats(value):
    """Turn every leaf of a nested list of numbers into a float."""
    if isinstance(value, list):
        return [as_floats(item) for item in value]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise LiberoXConvertUnusable(f"a statistic must be a number or a list of numbers, got {value!r}")
    return float(value)


def normalize_stats(stats: Mapping) -> dict:
    """Make min / max / mean / std floats (`count` stays an integer).

    In the real `episodes_stats.jsonl`, the min / max of `episode_index`, `index` and `task_index` are integers in some episodes and floats in others. The official conversion
    gathers them into a single Arrow column, so it fails at the last stage (the episode metadata) with `ArrowInvalid: arrays to be concatenated must be identically typed, but int64 and double`
    (it was observed after 20 minutes of running on the conversion machine)."""
    return {feature: {**values, **{key: as_floats(values[key]) for key in FLOAT_STATS if key in values}} for feature, values in stats.items()}


def rename_stats_line(line: Mapping, action: Mapping) -> dict:
    """Rename the features of a statistics line and replace only the action statistics with the post-clipping ones (`action`)."""
    stats = rename_keys(line["stats"])
    return {**line, "stats": normalize_stats({**stats, renamed("actions"): dict(action)})}


def rename_hf_metadata(metadata: Mapping[bytes, bytes]) -> dict[bytes, bytes]:
    """Rename the features in the `huggingface` metadata (the feature types) of a parquet schema."""
    if b"huggingface" not in metadata:
        raise LiberoXConvertUnusable("the parquet schema has no huggingface metadata")
    document = json.loads(metadata[b"huggingface"])
    document["info"]["features"] = rename_keys(document["info"]["features"])
    return {**metadata, b"huggingface": json.dumps(document).encode("utf-8")}


ACTION_DIM = 7


def clip_actions(actions):
    """Clip actions to [-1, 1] (the input is not modified). Returns (clipped array, number of clipped values, number of clipped frames). NaN, missing and infinite values fail (clipping would not hide them)."""
    import numpy as np
    if actions.ndim != 2 or actions.shape[1] != ACTION_DIM:
        raise LiberoXConvertUnusable(f"actions must be (frames, {ACTION_DIM}), got {actions.shape}")
    if actions.dtype.kind != "f" or not np.isfinite(actions).all():
        raise LiberoXConvertUnusable("actions must be finite floats (NaN, missing or infinite values are not clipped away)")
    outside = (actions < -1.0) | (actions > 1.0)
    return np.clip(actions, -1.0, 1.0), int(outside.sum()), int(outside.any(axis=1).sum())


def action_stats(actions) -> dict:
    """Action statistics of one episode (population standard deviation, as in lerobot)."""
    return {"min": as_floats(actions.min(axis=0).tolist()), "max": as_floats(actions.max(axis=0).tolist()),
            "mean": as_floats(actions.mean(axis=0).tolist()), "std": as_floats(actions.std(axis=0).tolist()), "count": [int(actions.shape[0])]}


def rename_episode_file(source: pathlib.Path, destination: pathlib.Path) -> dict:
    """Write one episode's parquet to a new location with the column names and metadata renamed and the actions clipped to [-1, 1] (image bytes are kept as they are).
    Returns {frames, episode_index, clipped_values, clipped_frames, action_stats}."""
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    table = pq.read_table(source)
    names = table.column_names
    if len(set(renamed(n) for n in names)) != len(names):
        raise LiberoXConvertUnusable(f"{source}: renaming collides")
    episodes = set(table.column("episode_index").to_pylist())
    if len(episodes) != 1:
        raise LiberoXConvertUnusable(f"{source}: one episode per file expected, got episode_index {sorted(episodes)}")
    action_field = table.schema.field("actions")
    clipped, values, frames = clip_actions(np.stack(table.column("actions").to_pylist()))
    columns = [pa.array(clipped.tolist(), type=action_field.type) if name == "actions" else table.column(name) for name in names]
    schema = pa.schema([field.with_name(renamed(field.name)) for field in table.schema], metadata=rename_hf_metadata(table.schema.metadata))
    destination.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_arrays(columns, schema=schema), destination)
    return {"frames": table.num_rows, "episode_index": episodes.pop(), "clipped_values": values, "clipped_frames": frames, "action_stats": action_stats(clipped)}


def rename_dataset(source: pathlib.Path, destination: pathlib.Path) -> dict:
    """Make a root that is still v2.1 but with the names renamed. Copies `meta/` and `data/` (there is no video)."""
    if destination.exists():
        raise LiberoXConvertUnusable(f"{destination} already exists; the source root is never rewritten and the destination must be new")
    info = json.loads((source / "meta/info.json").read_text(encoding="utf-8"))
    if info["codebase_version"] != "v2.1":
        raise LiberoXConvertUnusable(f"expected a v2.1 dataset, got {info['codebase_version']!r}")
    if info["total_videos"] != 0:
        raise LiberoXConvertUnusable("this converter handles image datasets only (total_videos must be 0)")
    (destination / "meta").mkdir(parents=True)
    (destination / "meta/info.json").write_text(json.dumps(rename_info(info), indent=4) + "\n", encoding="utf-8")
    for name in ("tasks.jsonl", "episodes.jsonl"):
        (destination / "meta" / name).write_bytes((source / "meta" / name).read_bytes())
    files = sorted((source / "data").glob("chunk-*/episode_*.parquet"))
    done = [rename_episode_file(path, destination / path.relative_to(source)) for path in files]
    action_by_episode = {entry["episode_index"]: entry["action_stats"] for entry in done}
    with open(source / "meta/episodes_stats.jsonl", encoding="utf-8") as reader, open(destination / "meta/episodes_stats.jsonl", "w", encoding="utf-8") as writer:
        for text in reader:
            line = json.loads(text)
            if line["episode_index"] not in action_by_episode:
                raise LiberoXConvertUnusable(f"the stats lines name episode {line['episode_index']}, which has no episode file")
            writer.write(json.dumps(rename_stats_line(line, action_by_episode[line["episode_index"]])) + "\n")
    return {"episodes": len(files), "frames": sum(entry["frames"] for entry in done),
            "clipped_values": sum(entry["clipped_values"] for entry in done), "clipped_frames": sum(entry["clipped_frames"] for entry in done)}


# --- checks ----------------------------------------------------------------------------------------------------------

def check_counts(found: Mapping[str, int], expected: Mapping[str, int]) -> None:
    wrong = {key: (found[key], expected[key]) for key in expected if found[key] != expected[key]}
    if wrong:
        raise LiberoXConvertUnusable(f"counts differ (found, expected): {wrong}")


def check_action_range(minimum: Sequence[float], maximum: Sequence[float]) -> dict:
    """M1's inference clamps to [-1, 1]. If the training actions lie outside that range, the clamp does not match training."""
    if len(minimum) != 7 or len(maximum) != 7:
        raise LiberoXConvertUnusable(f"actions must have 7 dimensions, got {len(minimum)} / {len(maximum)}")
    if not all(-1.0 <= value <= 1.0 for value in list(minimum) + list(maximum)):
        raise LiberoXConvertUnusable(f"actions leave [-1, 1]: min {list(minimum)} max {list(maximum)}")
    return {"min": list(minimum), "max": list(maximum)}


def inspect_v30(root: pathlib.Path, repo_id: str) -> dict:
    """Read the converted v3.0 with lerobot and check the counts, the action range and the image shape."""
    import numpy as np
    import pyarrow.parquet as pq
    from lerobot.datasets import LeRobotDataset
    dataset = LeRobotDataset(repo_id, root=root)
    found = {"episodes": dataset.num_episodes, "frames": dataset.num_frames, "tasks": len(dataset.meta.tasks)}
    minimum, maximum = np.full(7, np.inf), np.full(7, -np.inf)
    for path in sorted((root / "data").glob("chunk-*/file-*.parquet")):
        actions = np.stack(pq.read_table(path, columns=["action"]).column("action").to_pylist())
        minimum, maximum = np.minimum(minimum, actions.min(0)), np.maximum(maximum, actions.max(0))
    features = dataset.meta.features
    for key in ("observation.images.image", "observation.images.wrist_image"):
        if features[key]["dtype"] != "image" or list(features[key]["shape"]) != IMAGE_SHAPE:
            raise LiberoXConvertUnusable(f"{key}: {features[key]}")
    sample = dataset[0]
    return {"counts": found, "action_range": check_action_range(minimum.tolist(), maximum.tolist()), "sample_keys": sorted(sample),
            "image_shape": list(sample["observation.images.image"].shape)}


# --- running ---------------------------------------------------------------------------------------------------------

def fetch(destination: pathlib.Path) -> None:
    from huggingface_hub import snapshot_download
    snapshot_download(REPO_ID, repo_type="dataset", revision=REVISION, local_dir=destination)


def official_convert(root: pathlib.Path, repo_id: str) -> None:
    """lerobot's official conversion (turns the local root into v3.0 in place)."""
    import lerobot.scripts.convert_dataset_v21_to_v30 as official
    script = pathlib.Path(official.__file__)
    subprocess.run([sys.executable, str(script), f"--repo-id={repo_id}", f"--root={root}", "--push-to-hub=false"], check=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    f = sub.add_parser("fetch", help="download at the pinned revision")
    f.add_argument("--destination", required=True)
    r = sub.add_parser("convert", help="rename -> official v3.0 conversion -> checks")
    r.add_argument("--source", required=True, help="the downloaded v2.1 root (never rewritten)")
    r.add_argument("--destination", required=True, help="a new root (becomes v3.0; fails if it already exists)")
    r.add_argument("--repo-id", required=True)
    r.add_argument("--expect", choices=("full", "none"), required=True, help="full = require 2,520 / 889,277 / 428. none = do not check the counts (for a small sample)")
    r.add_argument("--report", required=True)
    return parser


def main(argv: Sequence[str] | None) -> int:
    arguments = sys.argv[1:] if argv is None else list(argv)
    args = build_parser().parse_args(arguments)
    if args.command == "fetch":
        fetch(pathlib.Path(args.destination))
        return 0
    source, destination = pathlib.Path(args.source), pathlib.Path(args.destination)
    renamed_counts = rename_dataset(source, destination)
    official_convert(destination, args.repo_id)
    report = {"tool": "liberox_convert", "revision": REVISION, "renamed": renamed_counts, **inspect_v30(destination, args.repo_id)}
    if args.expect == "full":
        check_counts(report["counts"], EXPECTED)
    with open(args.report, "x", encoding="utf-8") as handle:
        handle.write(json.dumps({**report, "argv": ["tools/liberox_convert.py", *arguments]}, indent=2) + "\n")
    print(json.dumps({key: report[key] for key in ("counts", "action_range")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(None))
