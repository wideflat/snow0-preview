"""EMA (exponential moving average).

**FLOWER uses the EMA weights for evaluation** (`flower/callbacks/ema.py`, `evaluate_ema_weights_instead: True`). The update is `ema <- ema - (ema - w)*(1 - decay)`,
with `decay` from `flower_schedule.ema_decay`. **It holds only the trained (`requires_grad`) parameters**: frozen weights do not move, so their moving average is the same and would only cost memory (about 0.9B x 4 bytes).
Only inside `swapped(module)` is the `.data` of the module's weights replaced by the EMA shadow (**no copy**; it does not use an extra 3.7 GB of GPU memory), and it is restored on exit (used for evaluation and saving).

No default arguments are given. No random numbers are used.
"""

from __future__ import annotations

import contextlib
from typing import Iterator

import torch
from torch import nn

from snow0.policies.flower_schedule import ema_decay


class ModuleEma:
    def __init__(self, module: nn.Module, max_decay: float) -> None:
        self.max_decay = max_decay
        self.shadow: dict[str, torch.Tensor] = {
            name: parameter.detach().clone() for name, parameter in module.named_parameters() if parameter.requires_grad
        }
        if not self.shadow:
            raise ValueError("the module has no trainable parameter to average.")
        self.updates = 0

    def update(self, module: nn.Module) -> float:
        """Call after each training update. Returns the decay that was used."""
        self.updates += 1
        decay = ema_decay(self.updates, self.max_decay)
        parameters = dict(module.named_parameters())
        names = list(self.shadow)
        with torch.no_grad():
            # shadow <- shadow + (1 - decay)*(param - shadow) (= shadow - (shadow - param)*(1 - decay)). The whole thing in one call, without creating temporary tensors
            torch._foreach_lerp_([self.shadow[name] for name in names], [parameters[name].detach() for name in names], 1.0 - decay)
        return decay

    @contextlib.contextmanager
    def swapped(self, module: nn.Module) -> Iterator[None]:
        """Swap `.data` (no copy). Used for saving and evaluation only while the EMA shadow itself is visible as the module's weights."""
        parameters = dict(module.named_parameters())
        backup = {name: parameters[name].data for name in self.shadow}
        for name, shadow in self.shadow.items():
            parameters[name].data = shadow
        try:
            yield
        finally:
            for name, saved in backup.items():
                parameters[name].data = saved

    def state_dict(self) -> dict:
        return {"updates": self.updates, "max_decay": self.max_decay, "shadow": self.shadow}

    def load_state_dict(self, state: dict) -> None:
        if set(state["shadow"]) != set(self.shadow):
            raise ValueError("the EMA state has different parameter names.")
        self.updates, self.max_decay = state["updates"], state["max_decay"]
        for name, tensor in state["shadow"].items():
            self.shadow[name].copy_(tensor)
