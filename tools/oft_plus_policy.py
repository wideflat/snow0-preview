"""Policy side of the OpenVLA-OFT+ evaluation: the path from an observation to a chunk of 8 actions with the public OpenVLA-OFT+ weights. Only the **evaluation path** of upstream moojink/openvla-oft (commit e4287e94541f459edc4feabc4e181f537cd569a8)
`run_libero_eval.py`, `libero_utils.py`, `openvla_utils.py` and `robot_utils.py` is reproduced here, with the same meaning.

What was reproduced (upstream function -> here):
  proprio: eef position 3, axis-angle 3, gripper 2 -> `build_state`, `quat2axisangle`, `normalize_proprio` (q01/q99, clipped to [-1, 1])
  images: rotate 180 degrees -> resize to 224 -> centre crop 0.9, for the two images front and wrist -> `tools/oft_preproc_pil.py` (PIL in place of TensorFlow)
  call: `processor(prompt, image)` twice -> concatenate pixel_values in the order front, wrist along dim=1 -> `vla.predict_action(..., unnorm_key, do_sample=False, proprio, proprio_projector, action_head)`
  action post-processing: map the gripper from [0,1] to [-1,+1] and binarise it, and invert the sign for OpenVLA -> `process_action`
  loading the components: find one each of `action_head--*_checkpoint.pt` and `proprio_projector--*_checkpoint.pt`, strip the DDP `module.` prefix and load strictly -> `find_single_checkpoint`, `build_component`

Differences from upstream (with reasons):
  - Failures are not swallowed. Upstream proceeds with only a warning when dataset_statistics.json is missing, and searches with `_no_noops` appended to `unnorm_key`. Here it fails if the file is missing (unnorm_key is the suite name itself).
  - Observations and actions are not modified in place (upstream `quat2axisangle` modifies its argument).
  - **A check of the fork was added** (`assert_bidirectional_attention`). The plain transformers 4.40.1 also runs, but it runs the LLM through a different function with a causal mask, and the success rate drops
    (earlier measurement in the original project: 1/10 versus 7/10 on the 10 unperturbed spatial tasks).
    Two inputs that differ only in the last position are passed through the loaded LLM, and the check looks at **whether the output at position 0 changes**. If it does not change, it fails.

What can only be checked on the real machine (GPU, real weights, the fork, prismatic): the import path of `real_loader_deps`, that the threshold of `check_vla_bidirectional` works for the 7B model in bf16, and that `prismatic.vla.constants` becomes the LIBERO constants
(upstream decides by whether `libero` appears in the command line; `assert_libero_constants` fails on it). What a fake model can show is the wiring of this file and its numeric parts.

No default values. No `try` / `except`. Do not use the result for the unseen-embodiment judgement of the original project."""

from __future__ import annotations

import json
import math
import pathlib
from dataclasses import dataclass
from typing import Any, Callable, Mapping

import numpy as np
import torch
from PIL import Image

from tools import oft_preproc_pil as pil

NUM_ACTIONS_CHUNK = 8
ACTION_DIM = 7
PROPRIO_DIM = 8
NUM_IMAGES_IN_INPUT = 2
EXPECTED_TRANSFORMERS_VERSION = "4.40.1"      # the fork is exactly 4.40.1 (its `__version__` is also 4.40.1); from an earlier record of the original project
IMAGE_KEYS = ("agentview_image", "robot0_eye_in_hand_image")      # front, then wrist (the order of concatenation)
BIDIRECTIONAL_SEQUENCE_LENGTH = 6
BIDIRECTIONAL_MIN_RELATIVE_CHANGE = 1e-3      # if the change of the output at position 0 is at least 0.1% of the mean absolute value of the output, it 'sees the later positions'. Whether this works for the 7B model in bf16 must be checked on the real machine


class OftPolicyUnusable(RuntimeError):
    """The observation, statistics, weights or model are not in the form of the OFT+ evaluation."""


# ---------- numeric parts ----------

def quat2axisangle(quat: np.ndarray) -> np.ndarray:
    """(x, y, z, w) -> axis-angle (unit vector x angle). A copy of the robosuite function. w is clipped to [-1, 1]. The argument is not modified."""
    quat = np.asarray(quat, dtype=np.float64)
    if quat.shape != (4,):
        raise OftPolicyUnusable(f"a quaternion must have shape (4,), got {quat.shape}")
    w = min(1.0, max(-1.0, float(quat[3])))
    den = math.sqrt(1.0 - w * w)
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(w)) / den


def build_state(obs: Mapping[str, Any]) -> np.ndarray:
    pos = np.asarray(obs["robot0_eef_pos"], dtype=np.float64)
    gripper = np.asarray(obs["robot0_gripper_qpos"], dtype=np.float64)
    if pos.shape != (3,) or gripper.shape != (2,):
        raise OftPolicyUnusable(f"eef_pos must be (3,) and gripper_qpos (2,), got {pos.shape} and {gripper.shape}")
    return np.concatenate((pos, quat2axisangle(obs["robot0_eef_quat"]), gripper))


def normalize_proprio(proprio: np.ndarray, stats: Mapping[str, Any]) -> np.ndarray:
    """`bounds_q99`: clip `2 (x - q01) / (q99 - q01 + 1e-8) - 1` to [-1, 1]. If the statistics have a `mask`, dimensions that are False keep the raw value (same as upstream; without a mask every dimension is normalised)."""
    proprio = np.asarray(proprio, dtype=np.float64)
    if proprio.shape != (PROPRIO_DIM,):
        raise OftPolicyUnusable(f"proprio must have shape ({PROPRIO_DIM},), got {proprio.shape}")
    low = np.asarray(stats["q01"], dtype=np.float64)
    high = np.asarray(stats["q99"], dtype=np.float64)
    for name, array in (("q01", low), ("q99", high)):
        if array.shape != (PROPRIO_DIM,):
            raise OftPolicyUnusable(f"the proprio statistic {name} must have shape ({PROPRIO_DIM},), got {array.shape}")
    mask = np.asarray(stats["mask"], dtype=bool) if "mask" in stats else np.ones(PROPRIO_DIM, dtype=bool)
    if mask.shape != (PROPRIO_DIM,):
        raise OftPolicyUnusable(f"the proprio statistic mask must have shape ({PROPRIO_DIM},), got {mask.shape}")
    return np.clip(np.where(mask, 2.0 * (proprio - low) / (high - low + 1e-8) - 1.0, proprio), -1.0, 1.0)


def normalize_gripper_action(action: np.ndarray) -> np.ndarray:
    """Map the last dimension from [0, 1] to [-1, +1] and binarise it by sign. Returns a copy."""
    out = np.array(action, dtype=np.float64)
    out[..., -1] = np.sign(2.0 * out[..., -1] - 1.0)
    return out


def invert_gripper_action(action: np.ndarray) -> np.ndarray:
    out = np.array(action, dtype=np.float64)
    out[..., -1] *= -1.0
    return out


def process_action(action: np.ndarray) -> np.ndarray:
    """Post-processing before passing the action to the environment. After binarising the gripper, convert the OpenVLA sign convention (0 = closed, 1 = open) to the environment's (-1 = open, +1 = closed)."""
    return invert_gripper_action(normalize_gripper_action(action))


def build_prompt(task_label: str) -> str:
    return f"In: What action should the robot take to {task_label.lower()}?\nOut:"


def check_chunk(action: Any) -> np.ndarray:
    chunk = np.asarray(action, dtype=np.float64)
    if chunk.shape != (NUM_ACTIONS_CHUNK, ACTION_DIM) or not np.isfinite(chunk).all():
        raise OftPolicyUnusable(f"the action chunk must be finite with shape ({NUM_ACTIONS_CHUNK}, {ACTION_DIM}), got shape {chunk.shape}")
    return chunk


# ---------- policy ----------

class OftPlusPolicy:
    """Holds the loaded components and returns a chunk of actions from one observation through `query`."""

    def __init__(self, vla: Any, processor: Any, action_head: Any, proprio_projector: Any, norm_stats: Mapping[str, Any], device: torch.device,
                 dtype: torch.dtype, preproc_variant: str) -> None:
        pil.check_variant(preproc_variant)
        self.vla = vla
        self.processor = processor
        self.action_head = action_head
        self.proprio_projector = proprio_projector
        self.norm_stats = norm_stats
        self.device = device
        self.dtype = dtype
        self.preproc_variant = preproc_variant

    def query(self, obs: Mapping[str, Any], task_label: str, unnorm_key: str) -> list[np.ndarray]:
        if unnorm_key not in self.norm_stats:
            raise OftPolicyUnusable(f"unnorm_key {unnorm_key!r} (the suite name) is not in dataset_statistics.json: {sorted(self.norm_stats)}")
        proprio = normalize_proprio(build_state(obs), self.norm_stats[unnorm_key]["proprio"])
        images = [Image.fromarray(pil.preprocess(np.asarray(obs[key]), self.preproc_variant)).convert("RGB") for key in IMAGE_KEYS]
        prompt = build_prompt(task_label)
        inputs = self.processor(prompt, images[0]).to(self.device, dtype=self.dtype)
        wrist = self.processor(prompt, images[1]).to(self.device, dtype=self.dtype)
        inputs["pixel_values"] = torch.cat([inputs["pixel_values"], wrist["pixel_values"]], dim=1)
        with torch.inference_mode():
            action, _ = self.vla.predict_action(**inputs, unnorm_key=unnorm_key, do_sample=False, proprio=proprio, proprio_projector=self.proprio_projector,
                                                noisy_action_projector=None, action_head=self.action_head, use_film=False)
        chunk = check_chunk(action)
        return [chunk[i] for i in range(NUM_ACTIONS_CHUNK)]


# ---------- checks of the fork and the constants ----------

def assert_bidirectional_attention(run: Callable[[torch.Tensor], torch.Tensor], hidden_size: int, device: torch.device, dtype: torch.dtype) -> None:
    """Check whether `run` (input embeddings (1, T, H) -> output (1, T, H)) **sees the later positions**.
    Pass two inputs that differ only in the last position; if the output at position 0 does not change, the attention is causal (plain attention). If even the output at the last position does not change, the check is meaningless, so it fails.
    Only a local random generator is used; the global state is not touched."""
    generator = torch.Generator().manual_seed(0)
    first = torch.randn(1, BIDIRECTIONAL_SEQUENCE_LENGTH, hidden_size, generator=generator).to(device=device, dtype=dtype)
    second = first.clone()
    second[:, -1] = torch.randn(hidden_size, generator=generator).to(device=device, dtype=dtype)
    out_first, out_second = run(first).float(), run(second).float()
    scale = float(out_first.abs().mean())
    seen_at_last = float((out_first[:, -1] - out_second[:, -1]).abs().max())
    if scale == 0.0 or seen_at_last <= BIDIRECTIONAL_MIN_RELATIVE_CHANGE * scale:
        raise OftPolicyUnusable("the check is void: a perturbation of the last input position does not change the output at that position")
    seen_at_first = float((out_first[:, 0] - out_second[:, 0]).abs().max())
    if seen_at_first <= BIDIRECTIONAL_MIN_RELATIVE_CHANGE * scale:
        raise OftPolicyUnusable("the language model's attention is not bidirectional (position 0 does not see the last position): the transformers fork "
                                "(moojink/transformers-openvla-oft, LlamaSdpaAttention.forward) is not installed, or the model does not use sdpa attention")


def check_vla_bidirectional(vla: Any, device: torch.device, dtype: torch.dtype) -> None:
    llm = vla.language_model.model

    def run(embeds: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return llm(inputs_embeds=embeds).last_hidden_state

    assert_bidirectional_attention(run, int(vla.llm_dim), device, dtype)


def assert_libero_constants(constants: Any) -> None:
    """The prismatic constants must be the LIBERO ones (chunk 8, action 7 dimensions, proprio 8 dimensions). Upstream switches on whether libero appears in `sys.argv`."""
    for name, expected in (("NUM_ACTIONS_CHUNK", NUM_ACTIONS_CHUNK), ("ACTION_DIM", ACTION_DIM), ("PROPRIO_DIM", PROPRIO_DIM)):
        if getattr(constants, name) != expected:
            raise OftPolicyUnusable(f"prismatic.vla.constants.{name} is {getattr(constants, name)}, expected {expected} (not the LIBERO configuration)")


# ---------- loading the weights ----------

def find_single_checkpoint(directory: pathlib.Path, pattern: str) -> pathlib.Path:
    """Find exactly one file whose name contains both `pattern` and `checkpoint` (upstream `find_checkpoint_file`)."""
    if not directory.is_dir():
        raise OftPolicyUnusable(f"the checkpoint path must be a directory: {directory}")
    found = sorted(path for path in directory.iterdir() if pattern in path.name and "checkpoint" in path.name)
    if len(found) != 1:
        raise OftPolicyUnusable(f"expected exactly 1 {pattern} checkpoint in {directory}, found {len(found)}: {[p.name for p in found]}")
    return found[0]


def build_component(cls: type, kwargs: Mapping[str, Any], path: pathlib.Path, device: torch.device, dtype: torch.dtype) -> torch.nn.Module:
    component = cls(**kwargs)
    state_dict = torch.load(path, map_location="cpu", weights_only=True)
    component.load_state_dict({(key[len("module."):] if key.startswith("module.") else key): value for key, value in state_dict.items()})
    component = component.to(dtype).to(device)
    component.train(False)
    return component


@dataclass(frozen=True)
class LoaderDeps:
    """The entry point for injecting the heavy, environment-dependent parts (the transformers fork, prismatic). Fakes can exercise the wiring; on the real machine pass `real_loader_deps()`."""

    load_vla: Callable[[str], Any]
    load_processor: Callable[[str], Any]
    action_head_factory: Callable[[int], tuple[type, Mapping[str, Any]]]
    proprio_projector_factory: Callable[[int], tuple[type, Mapping[str, Any]]]
    constants: Any
    bidirectional_check: Callable[[Any, torch.device, torch.dtype], None]


def load_oft_plus(checkpoint: pathlib.Path, device: torch.device, dtype: torch.dtype, preproc_variant: str, deps: LoaderDeps) -> OftPlusPolicy:
    assert_libero_constants(deps.constants)
    stats_path = checkpoint / "dataset_statistics.json"
    if not stats_path.is_file():
        raise OftPolicyUnusable(f"{stats_path} does not exist (dataset_statistics.json holds the unnorm_key statistics; there is no fallback)")
    norm_stats = json.loads(stats_path.read_text(encoding="utf-8"))
    vla = deps.load_vla(str(checkpoint))
    vla.vision_backbone.set_num_images_in_input(NUM_IMAGES_IN_INPUT)
    vla.train(False)
    vla = vla.to(device)
    head_cls, head_kwargs = deps.action_head_factory(int(vla.llm_dim))
    projector_cls, projector_kwargs = deps.proprio_projector_factory(int(vla.llm_dim))
    action_head = build_component(head_cls, head_kwargs, find_single_checkpoint(checkpoint, "action_head"), device, dtype)
    proprio_projector = build_component(projector_cls, projector_kwargs, find_single_checkpoint(checkpoint, "proprio_projector"), device, dtype)
    deps.bidirectional_check(vla, device, dtype)
    return OftPlusPolicy(vla, deps.load_processor(str(checkpoint)), action_head, proprio_projector, norm_stats, device, dtype, preproc_variant)


def real_loader_deps() -> LoaderDeps:
    """For the real machine. Imports transformers (fork, 4.40.1) and prismatic (openvla-oft's `prismatic.models.{action_heads,projectors}` and `prismatic.vla.constants`) here for the first time."""
    import transformers
    from prismatic.models.action_heads import L1RegressionActionHead
    from prismatic.models.projectors import ProprioProjector
    from prismatic.vla import constants
    from transformers import AutoModelForVision2Seq, AutoProcessor

    if transformers.__version__ != EXPECTED_TRANSFORMERS_VERSION:
        raise OftPolicyUnusable(f"transformers is {transformers.__version__}, the OFT fork is {EXPECTED_TRANSFORMERS_VERSION}")

    def load_vla(path: str) -> Any:
        return AutoModelForVision2Seq.from_pretrained(path, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, trust_remote_code=True)

    def load_processor(path: str) -> Any:
        return AutoProcessor.from_pretrained(path, trust_remote_code=True)

    return LoaderDeps(load_vla=load_vla, load_processor=load_processor,
                      action_head_factory=lambda llm_dim: (L1RegressionActionHead, {"input_dim": llm_dim, "hidden_dim": llm_dim, "action_dim": ACTION_DIM}),
                      proprio_projector_factory=lambda llm_dim: (ProprioProjector, {"llm_dim": llm_dim, "proprio_dim": PROPRIO_DIM}),
                      constants=constants, bidirectional_check=check_vla_bidirectional)
