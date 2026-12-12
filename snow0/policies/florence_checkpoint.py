"""Read the pinned Florence-2 checkpoint.

The path used by check 1b and the path used to load weights for training are the same one.
If they were written separately, "the check passed but training did not load the weights" would
be possible. Check 1b runs twice (right after construction and on the final checkpoint), and if
the loading used between those two runs were a different implementation, 1b would only be
looking at its own implementation.

Do not use `torch.load`. Read safetensors only (do not load, from an untrusted source, a format
that can execute code).

The dtype is chosen by the caller. F16 -> float32 is lossless, but there is no default so that
which one was used can be recorded.
"""

from __future__ import annotations

import pathlib

import numpy as np
from huggingface_hub import hf_hub_download
from safetensors import safe_open

WEIGHTS_FILE = "model.safetensors"
"""The legacy `pytorch_model.bin` is also distributed but is not used (it is a code-executing format)."""

NUMPY_DTYPES = {"float32": np.float32, "float16": np.float16}
"""String -> dtype is confined to one place. An unknown name fails with KeyError."""


class CheckpointUnusable(RuntimeError):
    """The pinned checkpoint disagrees with the declared set."""


def download(repo_id: str, revision: str) -> pathlib.Path:
    """Fetch the weights file of the pinned revision and return its local path.

    `revision` has no default. The same `repo_id` at a different revision is a different set of weights.
    """
    return pathlib.Path(hf_hub_download(repo_id, WEIGHTS_FILE, revision=revision))


def read_tensors(
    checkpoint: pathlib.Path, names: list[str], dtype: str
) -> dict[str, np.ndarray]:
    """Read only the declared names. Fail if even one is missing.

    Do not take an intersection. The declared set is the reference.
    """
    target = NUMPY_DTYPES[dtype]
    with safe_open(checkpoint, framework="np") as handle:
        available = set(handle.keys())
        missing = [name for name in names if name not in available]
        if missing:
            raise CheckpointUnusable(
                f"the pinned checkpoint does not contain {missing}."
                " The declared set and the weights revision disagree."
            )
        return {name: handle.get_tensor(name).astype(target) for name in names}


def tensor_names(checkpoint: pathlib.Path) -> list[str]:
    """List the tensor names contained in the checkpoint.

    A checkpoint saved after training uses a different namespace from the names we declared
    (the policy's attribute names become the prefix). This is needed to see what is there
    before the prefix is stripped.
    """
    with safe_open(checkpoint, framework="np") as handle:
        return sorted(handle.keys())
