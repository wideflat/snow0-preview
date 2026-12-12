"""Flow-matching schedule.

**Draw a straight line from noise x0 to action x1 and learn its velocity field.**

    x_t = (1 - t) * x0 + t * x1
    v   = x1 - x0            (independent of t)

At inference, start from x0 and integrate v. This is what the design note means by
"the action head is a flow-matching Transformer with chunk 50; **discrete tokens are 17 times slower**".

Warning: do not rely on broadcasting. Fail when the shapes differ.
  PyTorch can silently broadcast (B,) and (B, T, D) into a different meaning,
  and the loss still goes down, but what is being learned is something else
  (the project's zero-fallback rule: never continue from an invalid state).

Warning: random numbers are drawn only from a generator that the caller passes in.
  Touching the global RNG makes pinning the seed meaningless.
"""

from __future__ import annotations

from typing import Callable

import torch


class FlowScheduleError(RuntimeError):
    """A shape or value passed to the flow-matching schedule does not meet the computation's assumptions."""


def sample_time(batch_size: int, generator: torch.Generator) -> torch.Tensor:
    """Draw times from the uniform distribution on [0, 1]. The shape is (batch_size,).

    Warning: no default for the generator. A default would fall back to the global RNG and break reproducibility.
    """
    if batch_size <= 0:
        raise FlowScheduleError(f"batch_size must be positive, got {batch_size}.")
    return torch.rand(batch_size, generator=generator)


def _check_pair(noise: torch.Tensor, actions: torch.Tensor) -> None:
    if noise.shape != actions.shape:
        raise FlowScheduleError(
            f"shape mismatch: noise {tuple(noise.shape)} vs actions {tuple(actions.shape)}."
        )
    if noise.ndim != 3:
        raise FlowScheduleError(
            f"expected (batch, chunk, action_dim), got {tuple(noise.shape)}."
        )


def _check_time(time: torch.Tensor, batch_size: int) -> None:
    if time.ndim != 1 or time.shape[0] != batch_size:
        raise FlowScheduleError(
            f"time must have batch shape ({batch_size},), got {tuple(time.shape)}."
            " Relying on broadcasting would silently compute something different."
        )
    if float(time.min()) < 0.0 or float(time.max()) > 1.0:
        raise FlowScheduleError(
            f"time must lie in the unit interval, got [{float(time.min())}, {float(time.max())}]."
        )


def interpolate(
    noise: torch.Tensor, actions: torch.Tensor, time: torch.Tensor
) -> torch.Tensor:
    """x_t = (1 - t) * noise + t * actions. The shape is the same as noise."""
    _check_pair(noise, actions)
    _check_time(time, noise.shape[0])
    t = time.reshape(-1, 1, 1).to(dtype=noise.dtype, device=noise.device)
    return (1.0 - t) * noise + t * actions


def target_velocity(noise: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
    """The training target v = actions - noise. Warning: independent of time."""
    _check_pair(noise, actions)
    return actions - noise


def sample_noise(
    shape: tuple[int, int, int], generator: torch.Generator
) -> torch.Tensor:
    """Draw the starting point x0 from a standard normal of shape (batch, chunk, action_dim).

    Warning: the same discipline as `sample_time`: no default for the generator.
      A default would fall back to the global RNG and break reproducibility.

    Warning: the device follows the generator's. If the caller passes a CUDA generator,
      the result is on CUDA. **Do not take the device as a separate argument**, because two of them can disagree.
    """
    if len(shape) != 3:
        raise FlowScheduleError(f"expected (batch, chunk, action_dim), got {shape}.")
    if min(shape) <= 0:
        raise FlowScheduleError(f"every dimension must be positive, got {shape}.")
    return torch.randn(shape, generator=generator, device=generator.device)


def integrate(
    velocity: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    noise: torch.Tensor,
    steps: int,
) -> torch.Tensor:
    """Integrate the velocity field from noise x0 to action x1 with the Euler method.

    **The training target v = x1 - x0 does not depend on time**, so if the field is reproduced exactly
    **one step reaches the target.** Increasing the number of steps compensates for the part of the learned field that came to depend on time.

    Warning: the times are **evenly spaced over [0, 1).** Do not pass `1.0`. Training times were
    drawn from `torch.rand` on [0, 1), so **the endpoint was never seen.**

    Warning: there is no generator here. **The caller passes the starting point x0**;
      reproducibility of inference is determined by which noise it started from.
    """
    if steps <= 0:
        raise FlowScheduleError(f"steps must be positive, got {steps}.")
    if noise.ndim != 3:
        raise FlowScheduleError(
            f"expected (batch, chunk, action_dim), got {tuple(noise.shape)}."
        )

    state = noise
    step = 1.0 / steps
    for index in range(steps):
        time = torch.full(
            (noise.shape[0],), index * step, dtype=noise.dtype, device=noise.device
        )
        state = state + step * velocity(state, time)
    return state
