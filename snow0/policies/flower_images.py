"""Image preprocessing for the FLOWER LIBERO setting.

**The order follows the original (`conf/datamodule/transforms/libero_transforms.yaml`): resize (the original is 112x112, antialias) -> random shift (training only) -> /255 -> normalize.**
The size and the padding are decided by the caller (`FlowerNetwork`): per-slot padding, and staged 112 / 224 resolution. This module holds no constants.
This module has only "resize" and "shift". **Normalization is left to `FlorenceBackbone.normalize_pixels` (the pixel mean and standard deviation in the spec)**, so
to use the CLIP values as FLOWER does, put them on the backbone spec side (`CLIP_MEAN`, `CLIP_STD`).
The input is a float in [0, 1] (LeRobot images). The original resizes 0-255 pixels, so rounding enters at the resize; the resulting difference is small (it is only recorded).

**Shift (DrQ style):** pad each side by `pad` pixels with the edge values and draw a uniform integer translation with `grid_sample`. The padding is passed by the caller (in the original: 10 for the third-person view, 4 for the wrist view).
Random numbers are drawn from the caller's `torch.Generator`. No default arguments are given.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def resize_images(images: torch.Tensor, size: int) -> torch.Tensor:
    """(N, 3, H, W) -> (N, 3, size, size). Bilinear, antialias (same as torchvision `Resize(size, antialias=True)`)."""
    if images.ndim != 4 or images.shape[1] != 3:
        raise ValueError(f"images must be (N, 3, H, W), got {tuple(images.shape)}.")
    return F.interpolate(images, size=(size, size), mode="bilinear", antialias=True, align_corners=False)


def random_shift(images: torch.Tensor, pad: int, generator: torch.Generator) -> torch.Tensor:
    """Randomly translate (N, C, H, H). Same computation as the original `RandomShiftsAug`."""
    n, _, h, w = images.size()
    if h != w:
        raise ValueError(f"images must be square, got {h}x{w}.")
    images = F.pad(images.float(), (pad,) * 4, "replicate")
    eps = 1.0 / (h + 2 * pad)
    arange = torch.linspace(-1.0 + eps, 1.0 - eps, h + 2 * pad, device=images.device, dtype=images.dtype)[:h]
    arange = arange.unsqueeze(0).repeat(h, 1).unsqueeze(2)
    base_grid = torch.cat([arange, arange.transpose(1, 0)], dim=2).unsqueeze(0).repeat(n, 1, 1, 1)
    shift = torch.randint(0, 2 * pad + 1, size=(n, 1, 1, 2), generator=generator, dtype=images.dtype).to(images.device)     # draw with the generator (CPU) and move to the device
    shift *= 2.0 / (h + 2 * pad)
    return F.grid_sample(images, base_grid + shift, padding_mode="zeros", align_corners=False)
