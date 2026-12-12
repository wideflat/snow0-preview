"""FLOWER learning-rate curve (TriStage) and EMA decay.

**TriStage (`flower/utils/lr_schedulers/tri_stage_scheduler.py`):** with `phase_ratio` over the total steps (the FLOWER LIBERO setting is (0.05, 0.1, 0.85)):
warmup (linear from `init_scale` times to 1 times) -> constant -> **cosine decay down to `final_scale` times** -> `final_scale` times afterwards.
The original says exponential decay, but the implementation is cosine (`final + 0.5*(peak - final)*(1 + cos(pi*s/decay_steps))`).
**What is returned is a "multiplier relative to the peak".** It is multiplied onto each group's peak (VLM 2e-5, action side 1e-4).

**How the original counts steps:** the learning rate used for the k-th optimizer update (0-based) is the value of the `max(k - 1, 0)`-th `step()`
(`init_lr` is set at construction and `step()` is called after each update). `factor_for_update(k)` returns it.

**EMA decay (`flower/callbacks/ema.py`):** `decay(step) = clamp(1 - (1 + step)^(-2/3), 0, max_decay)`, `step = max(0, update number - 1)`.
The original config has `decay: 0.999` and an upper limit of 0.9999. The path without apex uses the ramp-up formula and the path with apex uses the constant 0.999 (it is unknown which one was run), so
**this implementation uses the ramp-up formula capped at 0.999** (up to 40k steps it is almost the same as both paths).

No default arguments are given. No dependency on torch.
"""

from __future__ import annotations

import math


def tri_stage_factor(step: int, total_steps: int, phase_ratio: tuple[float, float, float], init_scale: float, final_scale: float) -> float:
    """The learning rate the original `step()` returns for `update_step = step`, divided by the peak."""
    if abs(sum(phase_ratio) - 1.0) > 1e-9:
        raise ValueError(f"phase_ratio must sum to 1, got {phase_ratio}.")
    warmup = int(total_steps * phase_ratio[0])
    hold = int(total_steps * phase_ratio[1])
    decay = int(total_steps * phase_ratio[2])
    if step < warmup:
        return init_scale + (1.0 - init_scale) / warmup * step
    offset = warmup
    if step < offset + hold:
        return 1.0
    offset += hold
    if step <= offset + decay:
        return final_scale + 0.5 * (1.0 - final_scale) * (1 + math.cos((step - offset) / decay * math.pi))
    return final_scale


def factor_for_update(update_index: int, total_steps: int, phase_ratio: tuple[float, float, float], init_scale: float, final_scale: float) -> float:
    """The multiplier used for the `update_index`-th optimizer update (0-based)."""
    return tri_stage_factor(max(update_index - 1, 0), total_steps, phase_ratio, init_scale, final_scale)


def ema_decay(update_number: int, max_decay: float) -> float:
    """The EMA decay used after the `update_number`-th update (1-based)."""
    step = max(0, update_number - 1)
    value = 1 - (1 + step) ** (-2 / 3)
    return max(min(value, max_decay), 0.0)
