"""LeRobot pre- and post-processing (FLOWER style).

**Naming convention:** `lerobot.policies.factory` resolves it through `make_{config.type}_pre_post_processors` (here `make_flower_flow_pre_post_processors`).

**Tokenization happens here.** The instruction is wrapped in the FLOWER template (`Agent Type: 1-arm Franka Panda, Action Space: Delta End-Effector,  Task Instruction: <instruction>`),
then tokenized with the Florence-2 tokenizer (**a snapshot pinned to a revision**) to at most 77 tokens, right-padded to the longest in the batch.
Image resizing, shifting and normalization are done inside the policy (passed through with `IDENTITY`).
"""

from __future__ import annotations

import pathlib
from typing import Any

import torch
from huggingface_hub import snapshot_download
from lerobot.configs import PipelineFeatureType, PolicyFeature
from lerobot.processor import (
    ComplementaryDataProcessorStep,
    PolicyAction,
    PolicyProcessorPipeline,
    ProcessorStepRegistry,
    TokenizerProcessorStep,
    make_default_policy_processor_steps,
    make_policy_processor_pipelines,
)

from snow0.policies.configuration_flower_flow import FlowerFlowConfig
from snow0.policies.florence_spec import spec_by_name
from snow0.policies.flower_prompt import policy_prompt

TOKENIZER_FILES = ["config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json"]
"""Only the files the tokenizer needs (weights are not fetched). `trust_remote_code` is not used.
`config.json` is required: without it `AutoTokenizer` becomes a generic `TokenizersBackend` instead of `RobertaTokenizer`, and **there is no pad token** (`<pad>` is not added).
  Then `padding="max_length"` fails with "no padding token" (found in a real training run on 2026-10-16; `padding="longest"` had passed one sentence at a time by accident)."""


@ProcessorStepRegistry.register(name="flower_flow_prompt")
class FlowerPromptProcessorStep(ComplementaryDataProcessorStep):
    """Wrap `task` (a string or a list of strings) in the FLOWER template."""

    def complementary_data(self, complementary_data):
        if "task" not in complementary_data or complementary_data["task"] is None:
            raise KeyError("complementary_data has no task; FLOWER input requires a task sentence.")
        task = complementary_data["task"]
        new = dict(complementary_data)
        if isinstance(task, str):
            new["task"] = policy_prompt(task)
        elif isinstance(task, list) and all(isinstance(t, str) for t in task):
            new["task"] = [policy_prompt(t) for t in task]
        else:
            raise TypeError(f"task must be str or list[str], got {type(task).__name__}.")
        return new

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        return features


def tokenizer_directory(config: FlowerFlowConfig) -> str:
    """Path of the tokenizer-only snapshot, pinned to the revision in the spec."""
    spec = spec_by_name(config.florence_variant)
    directory = snapshot_download(spec.repo_id, revision=spec.revision, allow_patterns=TOKENIZER_FILES)
    # `snapshot_download` succeeds even when none of the matching files exist. Passing the path on as is
    # would silently build a tokenizer with an empty vocabulary and the tokens would be only [BOS, EOS]
    # (measured on 2026-10-15). Check that all the required files are present.
    missing = [name for name in TOKENIZER_FILES if not (pathlib.Path(directory) / name).is_file()]
    if missing:
        raise FileNotFoundError(f"the tokenizer snapshot {directory} lacks {missing}. Fetch it beforehand.")
    return directory


def make_flower_flow_pre_post_processors(
    config: FlowerFlowConfig,
    dataset_stats: dict[str, dict[str, torch.Tensor]] | None,
) -> tuple[
    PolicyProcessorPipeline[dict[str, Any], dict[str, Any]],
    PolicyProcessorPipeline[PolicyAction, PolicyAction],
]:
    """No default is given for `dataset_stats` (`lerobot.policies.factory` always passes it)."""
    steps = make_default_policy_processor_steps(config, dataset_stats)
    input_steps = [
        steps.rename_observations,
        steps.add_batch_dim,
        FlowerPromptProcessorStep(),
        TokenizerProcessorStep(
            tokenizer_name=tokenizer_directory(config),
            padding=config.pad_language_to,
            padding_side="right",
            max_length=config.tokenizer_max_length,
        ),
        steps.to_device,
        steps.normalize,
    ]
    output_steps = [steps.unnormalize, steps.to_cpu]
    return make_policy_processor_pipelines(input_steps=input_steps, output_steps=output_steps)
