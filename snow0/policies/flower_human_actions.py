"""A source that attaches the human action y (wrist motion) to batches of human pairs. It extends `HumanPairSource`.

Differences (only two):
  1. **The instruction prefix is the human one** (`flower_prompt.human_policy_prompt`: "Agent Type: human, 2 hands, Action Space: Delta Wrist Pose"). It goes through the same `TokenizerProcessorStep` as the robot side (fixed `max_length`, right padding, truncation).
  2. **The batch gets an extra `actions` (B, 10, D) float32**: the rows at `pair_index` of the table `actions-<split>.npy` (split is `train` or `holdout`), built by a tool that is not part of this release. The whole table is checked at start-up:
     `<split>_pairs`, `dimensions` and `<split>_pairs_sha256` (the sha256 of pairs.jsonl) in `actions-meta.json` must match the manifest's pairs; the table must be float32 with the expected row count and dimension, finite, and within [-1, 1].

Guarantee: any mismatch raises `HumanActionError` (nothing is filled with defaults). It contains no try/except and no default arguments.
"""

from __future__ import annotations

import json
import pathlib
from typing import Any, Iterator, Sequence

import numpy as np
import torch
from lerobot.processor import TokenizerProcessorStep, TransitionKey
from lerobot.processor.converters import create_transition
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

from snow0.policies import flower_human_pairs, processor_flower_flow
from snow0.policies.flower_prompt import human_policy_prompt

CHUNK_STEPS = 10
SPLITS = ("train", "holdout")


class HumanActionError(RuntimeError):
    """The input contradicts an assumption (never passed through silently)."""


def tokenize_human_instructions(instructions: Sequence[str], tokenizer_dir: str, max_length: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Human prefix -> the same `TokenizerProcessorStep` as the robot side (`max_length`, right padding). Returns (input_ids int64 (U, L), attention_mask bool (U, L))."""
    step = TokenizerProcessorStep(tokenizer_name=tokenizer_dir, padding=flower_human_pairs.PAD_LANGUAGE_TO, padding_side="right", max_length=max_length)
    transition = create_transition(observation={}, complementary_data={"task": [human_policy_prompt(t) for t in instructions]})
    observation = step(transition)[TransitionKey.OBSERVATION]
    tokens, mask = observation[OBS_LANGUAGE_TOKENS], observation[OBS_LANGUAGE_ATTENTION_MASK]
    expected = (len(instructions), max_length)
    if tokens.dtype != torch.int64 or mask.dtype != torch.bool or tuple(tokens.shape) != expected or tuple(mask.shape) != expected:
        raise HumanActionError(f"the tokenizer step returned {tokens.dtype}{tuple(tokens.shape)} / {mask.dtype}{tuple(mask.shape)}, expected int64/bool {expected}")
    return tokens, mask


def load_actions_table(actions_dir: pathlib.Path, split: str, pairs: int, dimension: int, pairs_sha256: str) -> torch.Tensor:
    """Read the table, check metadata, shape, dtype and values, and return a `(pairs, 10, dimension)` float32 tensor."""
    if split not in SPLITS:
        raise HumanActionError(f"split must be one of {SPLITS}, got {split!r}")
    table_path, meta_path = actions_dir / f"actions-{split}.npy", actions_dir / "actions-meta.json"
    if not actions_dir.is_dir() or not table_path.is_file() or not meta_path.is_file():
        raise HumanActionError(f"the actions directory {actions_dir} does not exist or lacks actions-{split}.npy / actions-meta.json")
    meta = json.loads(meta_path.read_text())
    if meta[f"{split}_pairs"] != pairs:
        raise HumanActionError(f"actions-meta {split}_pairs {meta[f'{split}_pairs']} differs from the pairs of the manifest {pairs}")
    if meta["dimensions"] != dimension:
        raise HumanActionError(f"actions-meta dimension {meta['dimensions']} differs from the requested {dimension}")
    if meta[f"{split}_pairs_sha256"] != pairs_sha256:
        raise HumanActionError(f"actions-meta {split}_pairs_sha256 {meta[f'{split}_pairs_sha256']} differs from the sha256 of the pairs file {pairs_sha256}")
    table = np.load(table_path)
    if table.dtype != np.float32:
        raise HumanActionError(f"the actions table must be float32, got {table.dtype}")
    if table.shape != (pairs, CHUNK_STEPS, dimension):
        raise HumanActionError(f"the actions table has {table.shape[0] if table.ndim else '?'} rows of shape {table.shape[1:]}, expected rows={pairs}, shape ({CHUNK_STEPS}, {dimension})")
    if not np.isfinite(table).all():
        raise HumanActionError("the actions table must be finite")
    if np.abs(table).max() > 1.0:
        raise HumanActionError(f"the actions table must be in the range [-1, 1], got max |value| {float(np.abs(table).max())}")
    return torch.from_numpy(table)


class HumanActionSource(flower_human_pairs.HumanPairSource):
    """`HumanPairSource` + the human prefix + `actions` in the batch. The arguments are the parent's 8 plus `actions_dir`, `action_dim` and `split` (`train` / `holdout`)."""

    def __init__(self, directory: pathlib.Path, tag: str, batch_size: int, seed: int, tokenizer_dir: str, tokenizer_max_length: int, verify_sha256: bool, num_workers: int,
                 actions_dir: pathlib.Path, action_dim: int, split: str) -> None:
        super().__init__(directory, tag, batch_size, seed, tokenizer_dir, tokenizer_max_length, verify_sha256, num_workers)
        manifest = flower_human_pairs.read_manifest(pathlib.Path(directory), tag)
        pairs_sha256 = flower_human_pairs.sha256_of(pathlib.Path(directory) / manifest["pairs_file"])
        self.actions = load_actions_table(pathlib.Path(actions_dir), split, self.num_pairs, action_dim, pairs_sha256)
        self.action_dim = action_dim

    def _tokenize(self, instructions: Sequence[str], tokenizer_dir: str, max_length: int) -> tuple[torch.Tensor, torch.Tensor]:
        return tokenize_human_instructions(instructions, tokenizer_dir, max_length)

    def __iter__(self) -> Iterator[dict[str, Any]]:
        for batch in super().__iter__():
            batch["actions"] = self.actions[batch["pair_index"]]
            yield batch


def make_action_source(config) -> HumanActionSource:
    """Build from the policy config (called by `FlowerFlowPolicy._make_human_source`). Fails unless `pad_language_to` is `max_length` (to fix the shape of the human batch)."""
    if config.pad_language_to != flower_human_pairs.PAD_LANGUAGE_TO:
        raise HumanActionError(f"the human-action source needs pad_language_to={flower_human_pairs.PAD_LANGUAGE_TO!r} (a fixed batch shape), got {config.pad_language_to!r}")
    if config.human_pairs_dir is None or config.human_actions_dir is None:
        raise HumanActionError("human_pairs_dir and human_actions_dir must both be set")
    return HumanActionSource(
        pathlib.Path(config.human_pairs_dir), config.human_pairs_tag, config.human_batch_size, config.human_seed,
        processor_flower_flow.tokenizer_directory(config), config.tokenizer_max_length, config.human_verify_sha256, config.human_num_workers,
        pathlib.Path(config.human_actions_dir), config.human_action_dim, "train",
    )
