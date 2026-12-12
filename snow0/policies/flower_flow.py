"""FLOWER-style rectified flow loss and sampling.

**The formulas are the same as FLOWER's public code (MIT; `rf_loss` and `sample_actions` in `flower/models/flower.py`).**

| | Formula |
|---|---|
| Interpolation | `z_t = (1 - t)*a + t*eps` (a = action, eps = noise. t=0 is the action, t=1 is noise) |
| Training target | velocity `eps - a`. Loss = `mean(((eps - a) - v)^2)` |
| How time is drawn | stratified uniform: `t = (u + i/B) mod (1 - 1e-5)` (u is one uniform random number in [0,1), i = index within the batch) |
| Inference | Euler from t=1 to 0: `z <- z - (1/steps)*v(z, i/steps)` (i = steps, ..., 1). Finally clamp to [-1, 1] |

Random numbers are drawn from the caller's `torch.Generator` (the global RNG is not touched). No default arguments are given.
"""

from __future__ import annotations

from typing import Callable

import torch

TIME_EPS = 1e-5


def stratified_uniform_times(batch: int, generator: torch.Generator, device: torch.device) -> torch.Tensor:
    """Stratified uniform times (batch,). The original `sampling_type: uniform`."""
    offset = torch.rand(1, generator=generator).to(device)          # Draw the random number with the generator (CPU) and move it to the device (CPU and CUDA give different sequences for the same seed)
    return (offset + torch.arange(batch, device=device) / batch) % (1 - TIME_EPS)


def interpolate(actions: torch.Tensor, noise: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """`z_t = (1 - t)*a + t*eps`. The shape of t is (batch,)."""
    texp = t.view([actions.size(0)] + [1] * (actions.dim() - 1))
    return (1 - texp) * actions + texp * noise


def rectified_flow_loss(velocity: torch.Tensor, actions: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
    """`mean(((eps - a) - v)^2)` (mean over all elements)."""
    return (((noise - actions) - velocity) ** 2).mean()


def euler_sample(velocity_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor], noise: torch.Tensor, steps: int) -> torch.Tensor:
    """Descend from noise eps to the action in `steps` Euler steps. The output is clamped to [-1, 1]."""
    if type(steps) is not int or steps < 1:
        raise ValueError(f"steps must be a positive int, got {steps!r}.")
    batch = noise.size(0)
    dt = 1.0 / steps
    z = noise
    for i in range(steps, 0, -1):
        t = torch.full((batch,), i / steps, device=noise.device)
        z = z - dt * velocity_fn(z, t)
    return z.clamp(-1, 1)
