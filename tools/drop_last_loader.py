"""Make the DataLoader of lerobot training drop the leftover partial batch (`drop_last=True`).

Why it is needed: lerobot hard-codes `drop_last=False`. After one full pass over the data, a last **partial batch smaller than the batch size** arrives.
The compile of M1 is used only for fixed shapes, and the partial batch goes through the non-compiled path, but that path needs
new memory outside the CUDA graph pool (about 32 GiB). In a fine-tune that trains everything (36.7 GiB reserved), it may not fit in a 44 GiB GPU: **the run p224pk3 (k=3, leftover 8) crashed
with CUDA out of memory at the end of the first pass (step 14,355)** (the k=1 run p224pk1, with a leftover of 6, got through; it is right at the edge).
The leftover is at most 31 samples per pass (8 frames out of the 459,368 frames for k=3), so the effect on training is negligible. It has no effect on a fine-tune over all the data (20k steps do not reach one pass).

Usage: call `install()` once before calling lerobot's `main()` (`tools/lerobot_train_pretrained.py`). Do not give it default arguments.
"""

from __future__ import annotations

import torch


class DropLastDataLoader(torch.utils.data.DataLoader):
    """Requires `drop_last` to be passed explicitly and forces it to True. If the caller passes True, it simply passes through rather than being overridden."""

    def __init__(self, *args, drop_last: bool, **kwargs) -> None:
        super().__init__(*args, drop_last=True, **kwargs)


def install() -> None:
    """Replace `torch.utils.data.DataLoader`. Calling it twice is an error (prevents stacked replacement)."""
    if torch.utils.data.DataLoader is DropLastDataLoader:
        raise RuntimeError("DropLastDataLoader is already installed")
    torch.utils.data.DataLoader = DropLastDataLoader
