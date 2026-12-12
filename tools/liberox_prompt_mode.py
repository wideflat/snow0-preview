"""Replace the instruction text that the evaluation server receives, as a diagnostic (measures whether the policy uses the instruction).

**Modes (`--prompt-mode`):**
  - `as_is`      pass the instruction through unchanged (the baseline).
  - `generic`    replace every instruction with the same sentence that says nothing about the task (`do the task`).
  - `mismatched` replace the instruction with the instruction of a different task from the training data. The choice is determined by the sha256 of the instruction (independent of the order and number of calls). If the choice equals the original sentence, the next element of the pool is used.

**Guarantees:** the input observation is not modified (a modified shallow copy is passed on). An invalid mode, an empty instruction, an empty pool, or a pool that offers nothing but the instruction itself fails loudly.
No default values. No `try` / `except`. The result of this diagnostic must not be used for any claim about unseen embodiments.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping, Sequence

PROMPT_KEY = "prompt"
MODES = ("as_is", "generic", "mismatched")
GENERIC_PROMPT = "do the task"


class PromptModeError(ValueError):
    """The mode, the instruction or the pool is not in a usable form."""


def _checked_prompt(prompt: Any) -> str:
    if type(prompt) is not str or not prompt.strip():
        raise PromptModeError(f"prompt must be a non-empty str, got {prompt!r}")
    return prompt


def apply(mode: Any, prompt: Any, pool: Sequence[str]) -> str:
    """Replace one instruction according to the mode."""
    if mode not in MODES:
        raise PromptModeError(f"mode must be one of {MODES}, got {mode!r}")
    text = _checked_prompt(prompt)
    if mode == "as_is":
        return text
    if mode == "generic":
        return GENERIC_PROMPT
    if len(pool) == 0:
        raise PromptModeError("mismatched needs a non-empty instruction pool")
    if all(candidate == text for candidate in pool):
        raise PromptModeError(f"the pool only contains the prompt itself ({text!r}); mismatched has nothing else to choose")
    index = int(hashlib.sha256(text.encode("utf-8")).hexdigest(), 16) % len(pool)
    while pool[index] == text:
        index = (index + 1) % len(pool)
    return pool[index]


def load_pool(path: str) -> tuple[str, ...]:
    """Read the `instructions` of an instruction-pool JSON file (a fixed file that carries its provenance and sha256)."""
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    pool = data["instructions"]
    if not isinstance(pool, list) or not pool or not all(type(item) is str and item.strip() for item in pool):
        raise PromptModeError(f"{path}: instructions must be a non-empty list of non-empty str")
    return tuple(pool)


class PromptModeServed:
    """Wrap the server's `served` (`infer`, `chunk_len`, `action_dim`) and replace only the instruction before `infer`."""

    def __init__(self, served: Any, mode: str, pool: Sequence[str]) -> None:
        if mode not in MODES:
            raise PromptModeError(f"mode must be one of {MODES}, got {mode!r}")
        self._served = served
        self._mode = mode
        self._pool = tuple(pool)
        self.chunk_len = served.chunk_len
        self.action_dim = served.action_dim

    def infer(self, obs: Mapping[str, Any]) -> Any:
        if not isinstance(obs, Mapping) or PROMPT_KEY not in obs:
            raise PromptModeError(f"the observation needs a {PROMPT_KEY!r} key")
        replaced = dict(obs)
        replaced[PROMPT_KEY] = apply(self._mode, obs[PROMPT_KEY], self._pool)
        return self._served.infer(replaced)
