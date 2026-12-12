"""Prompt for the FLOWER LIBERO setting.

Returns the same string as `generate_policy_prompt(robot_name="Franka Panda", action_space="Delta End-Effector", num_arms="1", prompt_style="minimal")`.
**Identical to the original down to the number of spaces** (the trailing ", " of the meta part and " Task Instruction" put two spaces side by side).
The tokenizer truncates at 77 tokens (the original `_get_text_embeddings`).
"""

from __future__ import annotations

MAX_TEXT_TOKENS = 77
ROBOT_NAME = "Franka Panda"
ACTION_SPACE = "Delta End-Effector"
NUM_ARMS = "1"


def policy_prompt(instruction: str) -> str:
    if type(instruction) is not str or not instruction.strip():
        raise ValueError(f"instruction must be a non-empty str, got {instruction!r}.")
    meta = f"Agent Type: {NUM_ARMS}-arm {ROBOT_NAME}, Action Space: {ACTION_SPACE}, "
    return f"{meta} Task Instruction: {instruction}".strip()


HUMAN_META = "Agent Type: human, 2 hands, Action Space: Delta Wrist Pose, "
"""Prefix for batches of human video. The Franka template is not attached to human actions. The spacing is the same as `policy_prompt` (the trailing ", " and " Task Instruction" put two spaces side by side)."""


def human_policy_prompt(instruction: str) -> str:
    if type(instruction) is not str or not instruction.strip():
        raise ValueError(f"instruction must be a non-empty str, got {instruction!r}.")
    return f"{HUMAN_META} Task Instruction: {instruction}".strip()
