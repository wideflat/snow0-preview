"""A tool that measures whether the OFT+ preprocessing (the upstream TensorFlow version and the version replaced with PIL) returns the same pixels.

Why it is needed: the upstream image preprocessing depends on TensorFlow (JPEG round trip, lanczos3, crop_and_resize), and loading it in the same process as LIBERO (MuJoCo) causes a segfault.
It was replaced with PIL (`tools/oft_preproc_pil.py`), but **there is no guarantee that the pixels are the same**. If the difference is large, the preprocessing difference becomes a candidate explanation for a change in OFT+ results and goes into the reading of the later results.

Three subcommands (TensorFlow is imported only inside `make --engine tf`. **Run it in a separate process and a separate venv**, never in the MuJoCo process):
  `pack-frames`  line up PNGs (real 256x256 frames of the environment) into frames.npz.
  `make`         from frames.npz, write the output of an engine (`tf` or a PIL variant) (`resized` = right after the shrink, `final` = after the crop) to an npz. It fails explicitly if TF is missing.
  `compare`      compare the npz of a reference (normally `tf`) with the npz of the candidates (PIL variants), and write to JSON the distribution of differences, the worst pixel, border versus interior, and which one is closer. Works without TF.

**Decision rule (fixed before measuring; not changed after seeing the result):** on the final image that goes into the model (`final`), if the maximum absolute pixel difference (uint8) over all images is at most `THRESHOLD_MAX_ABS_DIFF` = 2, the verdict is `equivalent` (practically the same).
Otherwise it is `not_equivalent`, and only the list of images over the threshold and the distribution are reported (reading the effect on the success rate is done later). `resized` is for reference and is not used in the decision.

Guarantees:
  - The two npz files being compared were made from the same frames (it fails if `frames_sha256` differs). It also fails on wrong shape or dtype (uint8), duplicate engine names, and overlap with the reference.
  - It fails if the output path already exists. No default values. No `try` / `except`. The absence of TF is checked with `find_spec` and causes an explicit failure.
  - Importing this module does not import TensorFlow.
Do not use the result to make claims beyond this benchmark evaluation.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import json
import math
import pathlib
from typing import Callable, Mapping, Sequence

import numpy as np
from PIL import Image

from tools import oft_preproc_pil as pil

THRESHOLD_MAX_ABS_DIFF = 2
BORDER_PIXELS = 8
PERCENTILES = (50, 90, 99, 100)
STAGES = ("resized", "final")
ENGINES = ("tf", *pil.VARIANTS)


class PreprocDiffUnusable(RuntimeError):
    """The input or output npz, or the environment, does not have the shape this tool requires."""


def check_frames(frames: np.ndarray) -> None:
    if not isinstance(frames, np.ndarray) or frames.ndim != 4 or frames.shape[3] != 3:
        raise PreprocDiffUnusable(f"frames must be an ndarray of shape (N, 256, 256, 3), got {getattr(frames, 'shape', type(frames))}")
    if frames.dtype != np.uint8:
        raise PreprocDiffUnusable(f"frames must be uint8, got {frames.dtype}")
    if frames.shape[0] < 1:
        raise PreprocDiffUnusable("frames needs at least one image")
    if frames.shape[1] != pil.ENV_IMAGE_SIZE or frames.shape[2] != pil.ENV_IMAGE_SIZE:
        raise PreprocDiffUnusable(f"frames must be {pil.ENV_IMAGE_SIZE}x{pil.ENV_IMAGE_SIZE} (the environment's resolution), got {frames.shape[1]}x{frames.shape[2]}")


def frames_sha256(frames: np.ndarray) -> str:
    digest = hashlib.sha256()
    digest.update(json.dumps(list(frames.shape)).encode("ascii"))
    digest.update(np.ascontiguousarray(frames).tobytes())
    return digest.hexdigest()


def _require_new_npz(path: pathlib.Path) -> None:
    if path.suffix != ".npz":
        raise PreprocDiffUnusable(f"{path} must end with .npz")
    if path.exists():
        raise PreprocDiffUnusable(f"{path} already exists")


def write_frames(path: pathlib.Path, frames: np.ndarray) -> None:
    check_frames(frames)
    _require_new_npz(path)
    np.savez_compressed(path, frames=frames)


def read_frames(path: pathlib.Path) -> np.ndarray:
    with np.load(path, allow_pickle=False) as data:
        frames = data["frames"]
    check_frames(frames)
    return frames


def write_outputs(path: pathlib.Path, engine: str, source_sha: str, resized: np.ndarray, final: np.ndarray) -> None:
    _require_new_npz(path)
    np.savez_compressed(path, engine=np.array(engine), frames_sha256=np.array(source_sha), resized=resized, final=final)


def read_outputs(path: pathlib.Path) -> dict:
    with np.load(path, allow_pickle=False) as data:
        return {"engine": str(data["engine"]), "frames_sha256": str(data["frames_sha256"]), "resized": data["resized"], "final": data["final"]}


def load_tensorflow(find_spec: Callable[[str], object], import_module: Callable[[str], object]):
    """Import TensorFlow only when it is installed. Fail if it is not (never silently switch to the PIL side)."""
    if find_spec("tensorflow") is None:
        raise PreprocDiffUnusable("tensorflow is not installed in this environment: run `make --engine tf` in a separate venv that has it (never in the LIBERO/MuJoCo process)")
    return import_module("tensorflow")


def tf_stages(tf, frame: np.ndarray) -> dict[str, np.ndarray]:
    """Mirror the upstream calls in this order and with these arguments (`libero_utils.get_libero_image` -> `openvla_utils.resize_image_for_policy` -> `center_crop_image`)."""
    rotated = pil.rotate180(frame)
    encoded = tf.image.encode_jpeg(rotated)
    decoded = tf.io.decode_image(encoded, expand_animations=False, dtype=tf.uint8)
    resized = tf.image.resize(decoded, (pil.OPENVLA_IMAGE_SIZE, pil.OPENVLA_IMAGE_SIZE), method="lanczos3", antialias=True)
    resized = np.asarray(tf.cast(tf.clip_by_value(tf.round(resized), 0, 255), tf.uint8))
    as_float = np.asarray(tf.image.convert_image_dtype(tf.convert_to_tensor(resized), tf.float32))[None]
    new = np.float32(math.sqrt(pil.CROP_SCALE))
    offset = (np.float32(1.0) - new) / np.float32(2.0)
    boxes = np.array([[offset, offset, offset + new, offset + new]], dtype=np.float32)
    cropped = tf.image.crop_and_resize(as_float, boxes, tf.range(1), (pil.OPENVLA_IMAGE_SIZE, pil.OPENVLA_IMAGE_SIZE))
    final = tf.image.convert_image_dtype(tf.clip_by_value(cropped, 0, 1), tf.uint8, saturate=True)
    return {"resized": resized, "final": np.asarray(final)[0]}


def make_outputs(engine: str, frames_path: pathlib.Path, out_path: pathlib.Path, tf_loader: Callable[[], object]) -> None:
    if engine not in ENGINES:
        raise PreprocDiffUnusable(f"unknown engine {engine!r}; expected one of {list(ENGINES)}")
    frames = read_frames(frames_path)
    if engine == "tf":
        tf = tf_loader()
        stages = [tf_stages(tf, frame) for frame in frames]
    else:
        stages = [pil.preprocess_stages(frame, engine) for frame in frames]
    write_outputs(out_path, engine, frames_sha256(frames), np.stack([s["resized"] for s in stages]), np.stack([s["final"] for s in stages]))


def _check_output(row: Mapping, expected_shape: tuple[int, ...] | None, expected_sha: str | None) -> tuple[int, ...]:
    for stage in STAGES:
        array = row[stage]
        if array.dtype != np.uint8:
            raise PreprocDiffUnusable(f"{row['engine']}: {stage} must be uint8, got {array.dtype}")
        if array.ndim != 4 or array.shape[0] < 1 or array.shape[1:] != (pil.OPENVLA_IMAGE_SIZE, pil.OPENVLA_IMAGE_SIZE, 3):
            raise PreprocDiffUnusable(f"{row['engine']}: {stage} must have shape (N, 224, 224, 3), got {array.shape}")
        if expected_shape is not None and array.shape != expected_shape:
            raise PreprocDiffUnusable(f"{row['engine']}: {stage} has shape {array.shape}, the reference has {expected_shape}")
    if expected_sha is not None and row["frames_sha256"] != expected_sha:
        raise PreprocDiffUnusable(f"{row['engine']}: frames_sha256 {row['frames_sha256']} differs from the reference's {expected_sha} (different input frames)")
    return row["final"].shape


def stage_report(reference: np.ndarray, candidate: np.ndarray) -> dict:
    delta = np.abs(reference.astype(np.int16) - candidate.astype(np.int16))
    per_image_max = delta.reshape(delta.shape[0], -1).max(axis=1)
    worst_image = int(np.argmax(per_image_max))
    y, x, channel = (int(i) for i in np.unravel_index(int(np.argmax(delta[worst_image])), delta[worst_image].shape))
    side = delta.shape[1]
    inside = np.zeros((side, side), dtype=bool)
    inside[BORDER_PIXELS:side - BORDER_PIXELS, BORDER_PIXELS:side - BORDER_PIXELS] = True
    return {
        "max_abs_diff": int(per_image_max.max()),
        "mean_abs_diff": float(delta.mean()),
        "per_image_max": [int(v) for v in per_image_max],
        "per_image_max_percentiles": {f"p{q}": int(np.percentile(per_image_max, q, method="higher")) for q in PERCENTILES},
        "images_over_threshold": [int(i) for i in np.flatnonzero(per_image_max > THRESHOLD_MAX_ABS_DIFF)],
        "worst": {"image": worst_image, "y": y, "x": x, "channel": channel, "abs_diff": int(delta[worst_image, y, x, channel])},
        "border_mean_abs_diff": float(delta[:, ~inside].mean()),
        "interior_mean_abs_diff": float(delta[:, inside].mean()),
    }


def compare(reference: Mapping, candidates: Sequence[Mapping]) -> dict:
    shape = _check_output(reference, None, None)
    if not candidates:
        raise PreprocDiffUnusable("no candidates to compare")
    engines = [row["engine"] for row in candidates]
    if len(set(engines)) != len(engines):
        raise PreprocDiffUnusable(f"duplicate engine among the candidates: {engines}")
    if reference["engine"] in engines:
        raise PreprocDiffUnusable(f"the reference engine {reference['engine']!r} is also a candidate")
    rows = []
    for row in candidates:
        _check_output(row, shape, reference["frames_sha256"])
        report = {stage: stage_report(reference[stage], row[stage]) for stage in STAGES}
        report["engine"] = row["engine"]
        report["verdict"] = "equivalent" if not report["final"]["images_over_threshold"] else "not_equivalent"
        rows.append(report)
    ranking = sorted(({"engine": r["engine"], "mean_abs_diff": r["final"]["mean_abs_diff"]} for r in rows), key=lambda r: (r["mean_abs_diff"], r["engine"]))
    tied = len(ranking) > 1 and ranking[0]["mean_abs_diff"] == ranking[1]["mean_abs_diff"]
    return {"spec": "snow0-libero-plus", "reference": reference["engine"], "frames_sha256": reference["frames_sha256"], "n_images": shape[0],
            "threshold_max_abs_diff": THRESHOLD_MAX_ABS_DIFF, "border_pixels": BORDER_PIXELS, "candidates": rows,
            "ranking_by_final_mean_abs_diff": ranking, "closest": None if tied else ranking[0]["engine"]}


def pack_frames(images: Sequence[pathlib.Path]) -> np.ndarray:
    arrays = []
    for path in images:
        with Image.open(path) as opened:
            arrays.append(np.asarray(opened.convert("RGB"), dtype=np.uint8).copy())
    frames = np.stack(arrays)
    check_frames(frames)
    return frames


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p_pack = sub.add_parser("pack-frames")
    p_pack.add_argument("--images", type=pathlib.Path, nargs="+", required=True, help="256x256 PNGs (they become the frames in the order given)")
    p_pack.add_argument("--out", type=pathlib.Path, required=True)
    p_make = sub.add_parser("make")
    p_make.add_argument("--engine", choices=ENGINES, required=True)
    p_make.add_argument("--frames", type=pathlib.Path, required=True)
    p_make.add_argument("--out", type=pathlib.Path, required=True)
    p_cmp = sub.add_parser("compare")
    p_cmp.add_argument("--reference", type=pathlib.Path, required=True)
    p_cmp.add_argument("--candidates", type=pathlib.Path, nargs="+", required=True)
    p_cmp.add_argument("--out", type=pathlib.Path, required=True)
    return parser


def main(argv: Sequence[str]) -> int:
    args = build_parser().parse_args(list(argv))
    if args.command == "pack-frames":
        write_frames(args.out, pack_frames(args.images))
        return 0
    if args.command == "make":
        make_outputs(args.engine, args.frames, args.out, lambda: load_tensorflow(importlib.util.find_spec, importlib.import_module))
        return 0
    if args.out.exists():
        raise PreprocDiffUnusable(f"{args.out} already exists")
    report = compare(read_outputs(args.reference), [read_outputs(path) for path in args.candidates])
    args.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    import sys

    raise SystemExit(main(sys.argv[1:]))
