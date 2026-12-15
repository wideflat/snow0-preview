"""A guarded `torch.compile` to speed up M1 training.

**Why it is needed:** one M1 step is bound by launch latency (CPU), and the GPU is busy only 34% of the time. Compile with CUDA graphs (`mode="reduce-overhead"`) was 1.46 times faster, with identical maths (relative loss difference 3e-4).
But compile **recompiles whenever the input shape changes** (166 seconds for the ragged last batch at the end of an epoch; in another project this crashed on a different GPU). Hence:

| Guard | Content |
|---|---|
| **Inference is off unless asked** | Inference (`train(False)`) takes the non-compiled path, unless the guard is built with `inference=True` (`config.compile_model`). Then it calls the compiled path and **copies the output**, because CUDA graphs reuse the same memory at the next call. The "same shape" rule below is for training only |
| **Compile only for the same shape as the first training batch** | Everything else (ragged batches) takes the non-compiled path. **No recompilation happens.** The maths is the same. **"Shape" means the whole input shape** (not only the batch size, but also e.g. the sequence length that changes with image resolution) |
| **Call `reset()` when the shape changes** | When the input shape changes with staged resolution (112 -> 224), the policy calls `reset()`. The shape of the next training batch becomes the new "satisfied shape" and **it is compiled exactly once for the new shape** (`shapes_seen` counts them). `dynamic=False` prevents switching to dynamic shapes at the second shape |
| Fixed-length instructions | `pad_language_to="max_length"` (on the config side). If the length varied per batch, it would recompile every time |

**Weight names do not change.** The return value of `torch.compile(module)` (which carries `_orig_mod.`) is not registered as a module and is kept only inside this guard. `state_dict` is the same as without compile.
No default arguments are given. `counts` counts how many times the compiled path and the non-compiled path were taken (for checks and logs).
"""

from __future__ import annotations

from typing import Callable

import torch

COMPILE_MODES = ("none", "reduce-overhead")


def copied(output):
    """A copy of the output of a compiled part (a tensor, or an encoder output with `last_hidden_state`). Other types are refused."""
    if isinstance(output, torch.Tensor):
        return output.clone()
    if hasattr(output, "last_hidden_state"):
        output.last_hidden_state = output.last_hidden_state.clone()
        return output
    raise TypeError(f"cannot copy a compiled output of type {type(output).__name__}")


class GuardedCompiled:
    """Holds `eager` (as is) and `compiled` (after `torch.compile`), and calls `compiled` only when the conditions are met."""

    def __init__(self, eager: Callable, compiled: Callable, signature_of: Callable[..., tuple], is_training: Callable[[], bool], inference: bool) -> None:
        self._eager = eager
        self._compiled = compiled
        self._signature_of = signature_of
        self._is_training = is_training
        self._inference = inference
        self.expected_signature: tuple | None = None
        self.shapes_seen = 0
        """Number of times a "satisfied shape" was fixed (= number of shapes compiled)."""
        self.counts = {"compiled": 0, "eager": 0}

    def __call__(self, *args, **kwargs):
        if not self._is_training():
            if not self._inference:
                self.counts["eager"] += 1
                return self._eager(*args, **kwargs)
            self.counts["compiled"] += 1
            return copied(self._compiled(*args, **kwargs))
        signature = self._signature_of(*args, **kwargs)
        if self.expected_signature is None:
            self.expected_signature = signature            # the shape of the first training batch is the "satisfied shape"
            self.shapes_seen += 1
        if signature != self.expected_signature:
            self.counts["eager"] += 1
            return self._eager(*args, **kwargs)
        self.counts["compiled"] += 1
        return self._compiled(*args, **kwargs)


    def reset(self) -> None:
        """Forget the "satisfied shape". The shape of the next training batch becomes the new one (switching staged resolution)."""
        self.expected_signature = None


def guarded(eager: Callable, mode: str, signature_of: Callable[..., tuple], is_training: Callable[[], bool], inference: bool) -> GuardedCompiled:
    """Compile `eager` (a module or a function) with `mode` and wrap it in the guard."""
    if mode not in COMPILE_MODES or mode == "none":
        raise ValueError(f"compile mode must be one of {[m for m in COMPILE_MODES if m != 'none']} here, got {mode!r}.")
    return GuardedCompiled(eager, torch.compile(eager, mode=mode, dynamic=False), signature_of, is_training, inference)
