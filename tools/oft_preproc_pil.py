"""Image preprocessing for OpenVLA-OFT+ using PIL and numpy only, without TensorFlow (so it can run in the same process as MuJoCo).

Upstream path (moojink/openvla-oft: `libero_utils.get_libero_image`, `openvla_utils.resize_image_for_policy`, `center_crop_image`):

    rotate 180 deg -> [tf] JPEG round trip -> lanczos3 + antialias to 224 -> round/clip -> uint8 -> [tf] center crop (area 0.9) -> bilinear back to 224

TensorFlow segfaults when it is loaded in the same process as the LIBERO environment (MuJoCo), so it is replaced by PIL.
There is no guarantee that the replacement returns the same pixels (JPEG round trip, lanczos3 implementation differences, crop sampling differences). `tools/oft_preproc_diff.py` measures the difference against TF running in a separate process.

Variants (`VARIANTS`):
  - `pil_basic`: the form used in an earlier internal gate script. No JPEG round trip; PIL LANCZOS to 224; the crop is an integer crop of `round(224 * sqrt(0.9))` pixels, then PIL BILINEAR to 224.
  - `pil_jpeg`: the same, but with a PIL JPEG round trip (quality 95, the same as the TF `encode_jpeg` default) before shrinking.

Guarantees:
  - The input (H = W = 256, uint8, (H, W, 3)) is not modified. The output is uint8 (224, 224, 3). Deterministic (no randomness).
  - It fails if the variant name, shape or dtype is wrong (no default values).
  - Only numpy and PIL are used. tensorflow is not imported.
"""

from __future__ import annotations

import io
import math

import numpy as np
from PIL import Image

OPENVLA_IMAGE_SIZE = 224
ENV_IMAGE_SIZE = 256
CROP_SCALE = 0.9
JPEG_QUALITY = 95
VARIANTS = {"pil_basic": False, "pil_jpeg": True}      # name -> whether to do the JPEG round trip


class PreprocUnusable(RuntimeError):
    """The input image or the variant name does not have the shape this preprocessing requires."""


def check_frame(image: np.ndarray, size: int) -> None:
    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3:
        raise PreprocUnusable(f"the image must be an ndarray of shape (H, W, 3), got {getattr(image, 'shape', type(image))}")
    if image.dtype != np.uint8:
        raise PreprocUnusable(f"the image must be uint8, got {image.dtype}")
    if image.shape[0] != size or image.shape[1] != size:
        raise PreprocUnusable(f"the image must be {size}x{size}, got {image.shape[0]}x{image.shape[1]}")


def check_variant(variant: str) -> None:
    if variant not in VARIANTS:
        raise PreprocUnusable(f"unknown variant {variant!r}; expected one of {sorted(VARIANTS)}")


def rotate180(image: np.ndarray) -> np.ndarray:
    """`img[::-1, ::-1]` (upstream `get_libero_image`). Returns a copy."""
    return np.ascontiguousarray(image[::-1, ::-1])


def jpeg_roundtrip(image: np.ndarray) -> np.ndarray:
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="JPEG", quality=JPEG_QUALITY)
    buffer.seek(0)
    with Image.open(buffer) as decoded:
        return np.asarray(decoded.convert("RGB"), dtype=np.uint8).copy()


def resize_lanczos(image: np.ndarray, with_jpeg: bool) -> np.ndarray:
    source = jpeg_roundtrip(image) if with_jpeg else image
    resized = Image.fromarray(source).resize((OPENVLA_IMAGE_SIZE, OPENVLA_IMAGE_SIZE), Image.LANCZOS)
    return np.asarray(resized, dtype=np.uint8).copy()


def center_crop_resize(image: np.ndarray) -> np.ndarray:
    """Take a center crop of area `CROP_SCALE` (an integer crop of `round(H * sqrt(scale))` pixels) and resize it back to 224 bilinearly. This is the form used in the earlier internal gate script."""
    check_frame(image, OPENVLA_IMAGE_SIZE)
    side = int(round(OPENVLA_IMAGE_SIZE * math.sqrt(CROP_SCALE)))
    top = (OPENVLA_IMAGE_SIZE - side) // 2
    cropped = image[top:top + side, top:top + side]
    resized = Image.fromarray(np.ascontiguousarray(cropped)).resize((OPENVLA_IMAGE_SIZE, OPENVLA_IMAGE_SIZE), Image.BILINEAR)
    return np.asarray(resized.convert("RGB"), dtype=np.uint8).copy()


def preprocess_stages(frame: np.ndarray, variant: str) -> dict[str, np.ndarray]:
    """From the environment's 256x256 frame, return `resized` (right after the shrink) and `final` (after the crop; the image that goes into the model)."""
    check_variant(variant)
    check_frame(frame, ENV_IMAGE_SIZE)
    resized = resize_lanczos(rotate180(frame), VARIANTS[variant])
    return {"resized": resized, "final": center_crop_resize(resized)}


def preprocess(frame: np.ndarray, variant: str) -> np.ndarray:
    return preprocess_stages(frame, variant)["final"]
