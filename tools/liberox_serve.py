"""A websocket server that presents M1 (`FlowerFlowPolicy`) to the LIBERO-X evaluation client (`eval_template.py`), following the openpi conventions.

**Protocol (the same as openpi_client's `WebsocketClientPolicy`):**

1. When a client connects to `ws://host:port`, the server sends **exactly one** metadata dict (msgpack) first.
2. After that, for each request the client sends an obs dict packed with msgpack_numpy, and the server returns a packed response dict.
3. If the server fails, it sends the traceback in a **text (str) frame** and closes the connection (the client turns a str response into an exception).

**Input (the 4 keys that the client's `eval_template.py` sends; anything else, or a missing key, fails):**

| key | content |
|---|---|
| `observation/image` | uint8 H x W x 3 (third-person view; the client resizes it to 256x256 with `--resize-size 256`) |
| `observation/wrist_image` | the same (wrist camera) |
| `observation/state` | 8 floats. **M1 does not use it**, but its shape is checked |
| `prompt` | the instruction (a raw string; the FLOWER template sentence is added by the preprocessing) |

**No flipping is done in the server.** Flipping up-down / left-right is decided by the client's `--flip-images` flag. The server only does (uint8 HWC -> float32 CHW, divided by 255),
which has the same dtype, value range and layout as lerobot's `preprocess_observation` (the path used when evaluating LIBERO) and as the images the training dataset returns (float32 CHW in [0, 1]).
The camera assignment follows the policy's declaration (the order of `config.camera_slots` with the empty slot `-` removed; **the third-person view first, the wrist camera second**, the same convention as `FlowerFlowPolicy._observation`).

**Response:** `{"actions": float32 (chunk_size, 7), "server_timing": {"infer_ms": float}}`. The chunk length is the policy's `config.chunk_size` (10).
The whole chunk is returned (the client's `--replan-steps` decides how many steps from the start it uses). The policy's sampler already clamps the output to [-1, 1], but the server also checks that it is finite and inside [-1, 1] and fails otherwise.

**Preprocessing, postprocessing and loading (the same path as `lerobot-eval`):** `FlowerFlowPolicy.from_pretrained(checkpoint, config=...)` and
`make_pre_post_processors(policy_cfg, pretrained_path=checkpoint, preprocessor_overrides={device_processor: {device}})`.
It reads as they are the `policy_preprocessor.json` / `policy_postprocessor.json` (and the bundled tokenizer) that the checkpoint (the `pretrained_model/` that `lerobot-train` saves) carries. If they are missing, it fails
(it does not build new ones to stand in). After reading, only `device` and `inference_seed` of the config are replaced (`dataclasses.replace`).
**Exception:** only when `--num-inference-steps N` is passed, the flow's inference step count `num_inference_steps` is also replaced by N (the weights are the same; if omitted, the saved value is used).
`load_vlm_weights` stays as saved (the same as `lerobot-eval`), so the pinned Florence-2-large weights must be in the HF cache (the checkpoint's weights are loaded on top of them).

**Randomness:** the policy holds one CPU generator. It is **created once from the launch-time `--seed`** and not recreated per request
(resetting to the seed for every episode would make the i-th chunk of every episode start from the same noise). With the same seed and the same request order, the returned chunks are deterministic.
The policy runs in evaluation mode (`policy.train(False)`) inside `torch.inference_mode`. A checkpoint with `use_amp` is refused (evaluation is in fp32).

**Failure handling:** no `try` / `except` is written. Server-side exceptions have to be reported to the peer, so that is confined to an async context manager
(`ReportsFailureToPeer.__aexit__`): **exceptions are not swallowed** (the traceback goes to the peer in a text frame, the exception is re-raised so websockets logs it, and websockets closes the connection with 1011).
The only exception is **the peer closing the connection** (`ConnectionClosed`; the client closes by exiting the process and sends no close frame); that is not a failure, so it is logged and handling ends.
Inference is synchronous, one request at a time (the same as openpi; the client connects one at a time).

**Usage:** `python -m tools.liberox_serve --checkpoint <.../pretrained_model> --host 0.0.0.0 --port 8000 --device cuda --seed 0`. All arguments except `--prompt-mode` and `--num-inference-steps` are required and have no defaults (those two, if omitted, take the unmodified path).
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import functools
import json
import logging
import pathlib
import sys
import time
import traceback
import types
from typing import Any, Awaitable, Callable, Mapping, Sequence

import msgpack
import numpy as np
import torch
from websockets.asyncio.server import ServerConnection, serve
from websockets.exceptions import ConnectionClosed

from tools import liberox_prompt_mode as prompt_mode

# lerobot and snow0 (the policy package) are imported **only inside the M1 loading (`load_served_policy`)**. This module's protocol, observation checks, response checks and `serve_forever`
#   are shared by servers for other policies (SmolVLA, pi0.5, GR00T) too. The dedicated GR00T image has neither lerobot nor the policy package, so importing them at the top of the module
#   would make such a server impossible to import there (an environment that has lerobot would not show it).
OBS_STATE = "observation.state"        # the same value as `lerobot.utils.constants.OBS_STATE` (copied so that lerobot is not imported)
IMAGE_KEY = "observation/image"
WRIST_KEY = "observation/wrist_image"
STATE_KEY = "observation/state"
PROMPT_KEY = "prompt"
OBSERVATION_KEYS = (IMAGE_KEY, WRIST_KEY, STATE_KEY, PROMPT_KEY)
TASK_KEY = "task"
CHECKPOINT_FILES = ("config.json", "model.safetensors", "policy_preprocessor.json", "policy_postprocessor.json")
LOGGER = logging.getLogger("liberox_serve")


class ObservationRejected(ValueError):
    """The observation the client sent does not have the expected form."""


class ResponseRejected(ValueError):
    """The chunk the policy returned is not in a form that may be returned."""


class CheckpointUnusable(RuntimeError):
    """The checkpoint or the launch arguments do not meet the server's assumptions."""


class ProtocolRejected(RuntimeError):
    """The client broke the protocol (for example a frame that is not binary)."""


# --- msgpack_numpy (the same wire format as openpi_client; does not depend on openpi_client) -----------------------

def _check_dtype(obj: np.ndarray | np.generic) -> None:
    if obj.dtype.kind in ("V", "O", "c"):
        raise ValueError(f"Unsupported dtype: {obj.dtype}")


def pack_array(obj: Any) -> Any:
    """The `default` hook of `msgpack`. Turns an ndarray and a numpy scalar into a dict (object, complex and structured dtypes are refused)."""
    if isinstance(obj, (np.ndarray, np.generic)):
        _check_dtype(obj)
    if isinstance(obj, np.ndarray):
        return {b"__ndarray__": True, b"data": obj.tobytes(), b"dtype": obj.dtype.str, b"shape": obj.shape}
    if isinstance(obj, np.generic):
        return {b"__npgeneric__": True, b"data": obj.item(), b"dtype": obj.dtype.str}
    return obj


def unpack_array(obj: Any) -> Any:
    """The `object_hook` of `msgpack`; the inverse of `pack_array`. Refuses an object dtype that arrives on the wire."""
    if b"__ndarray__" in obj:
        dtype = np.dtype(obj[b"dtype"])
        if dtype.kind in ("V", "O", "c"):
            raise ValueError(f"Unsupported dtype: {dtype}")
        return np.ndarray(buffer=obj[b"data"], dtype=dtype, shape=obj[b"shape"])
    if b"__npgeneric__" in obj:
        dtype = np.dtype(obj[b"dtype"])
        if dtype.kind in ("V", "O", "c"):
            raise ValueError(f"Unsupported dtype: {dtype}")
        return dtype.type(obj[b"data"])
    return obj


def packb(obj: Any) -> bytes:
    return msgpack.packb(obj, default=pack_array)


def unpackb(data: bytes) -> Any:
    return msgpack.unpackb(data, object_hook=unpack_array)


# --- observation -> batch (pure) -------------------------------------------------------------------------------

def _checked_image(obs: Mapping, key: str, image_hw: tuple[int, int]) -> torch.Tensor:
    image = obs[key]
    if not isinstance(image, np.ndarray):
        raise ObservationRejected(f"{key} must be a numpy array, got {type(image).__name__}")
    if image.dtype != np.uint8:
        raise ObservationRejected(f"{key} must be uint8, got {image.dtype}")
    expected = (image_hw[0], image_hw[1], 3)
    if image.shape != expected:
        raise ObservationRejected(f"{key} must have shape {expected}, got {image.shape}")
    # Same as lerobot's `preprocess_observation`: uint8 HWC -> float32 CHW divided by 255. No flipping. Copy so that nothing depends on a read-only array.
    chw = torch.from_numpy(image.copy()).permute(2, 0, 1).to(torch.float32)
    return (chw / 255).contiguous()


def _checked_state(obs: Mapping, state_dim: int) -> torch.Tensor:
    state = obs[STATE_KEY]
    if not isinstance(state, np.ndarray):
        raise ObservationRejected(f"{STATE_KEY} must be a numpy array, got {type(state).__name__}")
    if state.dtype.kind != "f":
        raise ObservationRejected(f"{STATE_KEY} must be a floating dtype, got {state.dtype}")
    if state.shape != (state_dim,):
        raise ObservationRejected(f"{STATE_KEY} must have shape ({state_dim},), got {state.shape}")
    if not np.isfinite(state).all():
        raise ObservationRejected(f"{STATE_KEY} must be finite")
    return torch.from_numpy(state.astype(np.float32))


def observation_to_batch(obs: Any, camera_keys: Sequence[str], image_hw: tuple[int, int], state_dim: int) -> dict:
    """Turn the client's observation into a batch (without a batch dimension) with the same dtype, value range and layout as what the training dataset returns.

    `camera_keys[0]` = third-person view, `camera_keys[1]` = wrist camera. Returns `{camera_keys[0]: (3,H,W), camera_keys[1]: (3,H,W), "observation.state": (state_dim,), "task": str}`.
    """
    if not isinstance(obs, Mapping):
        raise ObservationRejected(f"observation must be a dict, got {type(obs).__name__}")
    if len(camera_keys) != 2:
        raise ObservationRejected(f"exactly 2 camera keys are needed, got {list(camera_keys)}")
    missing = sorted(set(OBSERVATION_KEYS) - set(obs))
    if missing:
        raise ObservationRejected(f"missing observation keys {missing}")
    unexpected = sorted(set(obs) - set(OBSERVATION_KEYS))
    if unexpected:
        raise ObservationRejected(f"unexpected observation keys {unexpected}")
    prompt = obs[PROMPT_KEY]
    if type(prompt) is not str:
        raise ObservationRejected(f"{PROMPT_KEY} must be a str, got {type(prompt).__name__}")
    if not prompt.strip():
        raise ObservationRejected(f"{PROMPT_KEY} must not be empty")
    return {
        camera_keys[0]: _checked_image(obs, IMAGE_KEY, image_hw),
        camera_keys[1]: _checked_image(obs, WRIST_KEY, image_hw),
        OBS_STATE: _checked_state(obs, state_dim),
        TASK_KEY: prompt,
    }


# --- response (pure) ---------------------------------------------------------------------------------------------

def build_response(actions: Any, infer_ms: float, chunk_len: int, action_dim: int) -> dict:
    """Check the chunk and turn it into the response dict. Fails if the shape, dtype, finiteness or the [-1, 1] range is violated (the client receives it as a text frame)."""
    if not isinstance(actions, np.ndarray):
        raise ResponseRejected(f"actions must be a numpy array, got {type(actions).__name__}")
    if actions.dtype != np.float32:
        raise ResponseRejected(f"actions must be float32, got {actions.dtype}")
    if actions.shape != (chunk_len, action_dim):
        raise ResponseRejected(f"actions must have shape ({chunk_len}, {action_dim}), got {actions.shape}")
    if not np.isfinite(actions).all():
        raise ResponseRejected("actions must be finite")
    if actions.max() > 1.0:
        raise ResponseRejected(f"actions must lie in [-1, 1], got max {float(actions.max()):.6g}")
    if actions.min() < -1.0:
        raise ResponseRejected(f"actions must lie in [-1, 1], got min {float(actions.min()):.6g}")
    return {"actions": actions, "server_timing": {"infer_ms": float(infer_ms)}}


# --- policy (loading and the inference of one request) ----------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class ServedPolicy:
    """The loaded policy with its pre/post-processing, and the values needed to check observations (taken from the config's declarations)."""

    policy: FlowerFlowPolicy
    preprocessor: Any
    postprocessor: Any
    camera_keys: list[str]
    image_hw: tuple[int, int]
    state_dim: int
    chunk_len: int
    action_dim: int

    def infer(self, obs: Any) -> np.ndarray:
        """One observation -> a float32 chunk of shape (chunk_len, action_dim)."""
        batch = observation_to_batch(obs, self.camera_keys, self.image_hw, self.state_dim)
        with torch.inference_mode():
            processed = self.preprocessor(batch)
            chunk = self.postprocessor(self.policy.predict_action_chunk(processed))
        if chunk.ndim != 3 or chunk.shape[0] != 1:
            raise ResponseRejected(f"the policy must return (1, chunk, action_dim), got {tuple(chunk.shape)}")
        return np.ascontiguousarray(chunk[0].detach().to("cpu", torch.float32).numpy())


def _checked_seed(seed: Any) -> int:
    if type(seed) is not int or seed < 0:
        raise CheckpointUnusable(f"seed must be a non-negative int, got {seed!r}")
    return seed


def _checked_steps(steps: Any) -> int | None:
    """None = use the `num_inference_steps` saved in the checkpoint as it is. An integer must be positive (bool is excluded)."""
    if steps is None:
        return None
    if type(steps) is not int or steps <= 0:
        raise CheckpointUnusable(f"num_inference_steps must be None or a positive int, got {steps!r}")
    return steps


def _m1_imports() -> types.SimpleNamespace:
    """Gather here the lerobot and snow0 imports that loading M1 needs (importing them at the top of the module would make the server impossible to import in an image that lacks them, such as the GR00T one)."""
    from lerobot.configs.parser import load_plugin
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies import make_pre_post_processors

    load_plugin("snow0.policies")      # registers the policy config `flower_flow` with lerobot (the release's package; the research code called it vla_foundry.policies)
    from snow0.policies.configuration_flower_flow import FlowerFlowConfig
    from snow0.policies.flower_network import EMPTY_SLOT, check_camera_slots
    from snow0.policies.modeling_flower_flow import FlowerFlowPolicy
    from snow0.policies.processor_flower_flow import FlowerPromptProcessorStep  # noqa: F401  The import side effect is needed: it registers `flower_flow_prompt` in the step registry (the saved policy_preprocessor.json refers to that name)

    return types.SimpleNamespace(
        PreTrainedConfig=PreTrainedConfig, make_pre_post_processors=make_pre_post_processors, FlowerFlowConfig=FlowerFlowConfig,
        EMPTY_SLOT=EMPTY_SLOT, check_camera_slots=check_camera_slots, FlowerFlowPolicy=FlowerFlowPolicy,
    )


def load_served_policy(checkpoint: str, device: str, seed: int, num_inference_steps: int | None) -> ServedPolicy:
    """Load the policy and its pre/post-processing from the `pretrained_model/` that `lerobot-train` saved (the same path as `lerobot-eval`).
    `num_inference_steps`: None = the saved value. An integer = replace the flow's inference step count with it (the weights are the same)."""
    seed = _checked_seed(seed)
    steps = _checked_steps(num_inference_steps)
    directory = pathlib.Path(checkpoint)
    missing = [name for name in CHECKPOINT_FILES if not (directory / name).is_file()]
    if missing:
        raise FileNotFoundError(f"{directory} lacks {missing}; pass the pretrained_model directory that lerobot-train saved.")
    m1 = _m1_imports()
    saved = m1.PreTrainedConfig.from_pretrained(str(directory))
    if not isinstance(saved, m1.FlowerFlowConfig):
        raise CheckpointUnusable(f"{directory}/config.json is a {type(saved).__name__}, expected FlowerFlowConfig (type flower_flow)")
    config = dataclasses.replace(saved, device=device, inference_seed=seed)
    if steps is not None:
        config = dataclasses.replace(config, num_inference_steps=steps)
    if config.device != device:
        raise CheckpointUnusable(f"device {device!r} is not available here (lerobot would have switched to {config.device!r}); the server does not silently switch to another device")
    if config.use_amp:
        raise CheckpointUnusable("the checkpoint has use_amp=True; the server evaluates in fp32")
    policy = m1.FlowerFlowPolicy.from_pretrained(directory, config=config)
    policy.train(False)
    placed = next(policy.parameters()).device.type
    if placed != torch.device(device).type:
        raise CheckpointUnusable(f"the policy is on {placed!r}, expected {torch.device(device).type!r}")
    preprocessor, postprocessor = m1.make_pre_post_processors(
        policy_cfg=config, pretrained_path=str(directory), preprocessor_overrides={"device_processor": {"device": device}},
    )
    camera_keys = [key for key in m1.check_camera_slots(config.camera_slots) if key != m1.EMPTY_SLOT]          # slot order (external, wrist). The empty slot (the third) receives nothing from the client
    if len(camera_keys) != 2:
        raise CheckpointUnusable(f"the client sends 2 cameras, but camera_slots {list(config.camera_slots)} declare {len(camera_keys)} real ones: {camera_keys}")
    shapes = {key: tuple(config.input_features[key].shape) for key in camera_keys}
    if shapes[camera_keys[0]] != shapes[camera_keys[1]] or len(shapes[camera_keys[0]]) != 3 or shapes[camera_keys[0]][0] != 3:
        raise CheckpointUnusable(f"the two cameras must both be (3, H, W), got {shapes}")
    state_feature = config.robot_state_feature
    if state_feature is None:
        raise CheckpointUnusable("the checkpoint declares no observation.state feature; the client always sends one")
    action_feature = config.action_feature
    served = ServedPolicy(
        policy=policy, preprocessor=preprocessor, postprocessor=postprocessor, camera_keys=camera_keys,
        image_hw=(shapes[camera_keys[0]][1], shapes[camera_keys[0]][2]), state_dim=state_feature.shape[0],
        chunk_len=config.chunk_size, action_dim=action_feature.shape[0],
    )
    LOGGER.info(
        "loaded %s on %s: cameras=%s image_hw=%s state_dim=%d chunk_len=%d action_dim=%d seed=%d num_inference_steps=%d",
        directory, device, camera_keys, served.image_hw, served.state_dim, served.chunk_len, served.action_dim, seed, config.num_inference_steps,
    )
    return served


def build_metadata(served: ServedPolicy, checkpoint: str, seed: int) -> dict:
    """The dict sent at the start of a connection (only types that msgpack can pack)."""
    return {
        "policy": "m1_flower_flow", "checkpoint": str(checkpoint), "seed": seed, "chunk_len": served.chunk_len,
        "action_dim": served.action_dim, "image_hw": list(served.image_hw), "state_dim": served.state_dim, "cameras": list(served.camera_keys),
    }


# --- websocket ---------------------------------------------------------------------------------------------------

class ReportsFailureToPeer:
    """A context manager that reports a failure to the peer (without using `try` / `except`).

    On a normal exit it does nothing. `ConnectionClosed` (the peer closed) is not a failure, so it is logged and handling ends. For any other exception, it sends the traceback to the peer in a **text frame** and
    **re-raises the exception** (it is not swallowed). websockets logs the re-raised exception and **closes the connection with 1011 (internal error)**.
    """

    def __init__(self, connection: ServerConnection) -> None:
        self.connection = connection

    async def __aenter__(self) -> ReportsFailureToPeer:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        if exc is None:
            return False
        if isinstance(exc, ConnectionClosed):
            LOGGER.info("the peer closed the connection: %s", exc)
            return True
        await self.connection.send("".join(traceback.format_exception(exc_type, exc, tb)))
        return False


async def handle(connection: ServerConnection, served: Any, metadata: Mapping) -> None:
    """One connection: send the metadata, then return a response for each request. `served` is an object that has `infer(obs)`, `chunk_len` and `action_dim`."""
    requests = 0
    total_ms = 0.0
    async with ReportsFailureToPeer(connection):
        LOGGER.info("connection opened from %s", connection.remote_address)
        await connection.send(packb(dict(metadata)))
        async for message in connection:
            if isinstance(message, str):
                raise ProtocolRejected("expected a binary msgpack frame, got a text frame")
            obs = unpackb(message)
            started = time.perf_counter()
            actions = served.infer(obs)
            infer_ms = (time.perf_counter() - started) * 1000.0
            response = build_response(actions, infer_ms, served.chunk_len, served.action_dim)
            await connection.send(packb(response))
            requests += 1
            total_ms += infer_ms
            LOGGER.debug("request %d: infer_ms=%.1f prompt=%r", requests, infer_ms, obs[PROMPT_KEY])
    LOGGER.info("connection finished: %d requests, total infer_ms=%.1f", requests, total_ms)


async def run(served: Any, metadata: Mapping, host: str, port: int, on_listening: Callable[[int], None], until: Awaitable) -> None:
    """Start listening, pass the actual port to `on_listening`, and run until `until` completes (with port 0 the OS chooses)."""
    handler = functools.partial(handle, served=served, metadata=metadata)
    async with serve(handler, host, port, compression=None, max_size=None) as listening:
        on_listening(listening.sockets[0].getsockname()[1])
        await until


async def serve_forever(served: Any, metadata: Mapping, host: str, port: int) -> None:
    never = asyncio.get_running_loop().create_future()
    await run(served, metadata, host, port, lambda bound: LOGGER.info("listening on %s:%d", host, bound), never)


# --- CLI ---------------------------------------------------------------------------------------------------------

def _positive_int(text: str) -> int:
    if not (text.isascii() and text.isdigit()) or int(text) <= 0:                  # no try/except is written. A sign, a decimal point or an empty string fails `isdigit`
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {text!r}")
    return int(text)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", required=True, help="the pretrained_model directory that lerobot-train saved (config.json, model.safetensors, policy_*processor.json)")
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--device", required=True, help="for example cuda / cpu")
    parser.add_argument("--seed", type=int, required=True, help="seed of the inference noise (used only once, at launch)")
    parser.add_argument("--num-inference-steps", type=_positive_int, help="replace the flow's inference step count (the weights are the same). If omitted, the value saved in the checkpoint")
    parser.add_argument("--prompt-mode", choices=prompt_mode.MODES, help="diagnostic: replace the instruction received. If omitted, the instruction is passed through unchanged (the ordinary path; this is the form taken when no diagnostic is run, not an injected default)")
    parser.add_argument("--prompt-pool", help="required only with --prompt-mode mismatched: the pool of instructions of other tasks (a JSON file with an `instructions` list)")
    return parser


def check_prompt_arguments(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.prompt_mode == "mismatched" and args.prompt_pool is None:
        parser.error("--prompt-mode mismatched needs --prompt-pool")
    if args.prompt_pool is not None and args.prompt_mode != "mismatched":
        parser.error("--prompt-pool is only used with --prompt-mode mismatched")


def main(argv: Sequence[str]) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv))
    check_prompt_arguments(parser, args)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", force=True)       # force: if the imported lerobot attached a root handler first, INFO would not be shown
    served = load_served_policy(args.checkpoint, args.device, args.seed, args.num_inference_steps)
    metadata = build_metadata(served, args.checkpoint, args.seed)
    if args.prompt_mode is not None:
        pool = prompt_mode.load_pool(args.prompt_pool) if args.prompt_mode == "mismatched" else ()
        served = prompt_mode.PromptModeServed(served, args.prompt_mode, pool)
        LOGGER.info("prompt mode: %s (pool size %d)", args.prompt_mode, len(pool))
    LOGGER.info("metadata: %s", json.dumps(metadata))
    asyncio.run(serve_forever(served, metadata, args.host, args.port))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
