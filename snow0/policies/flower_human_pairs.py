"""Data loading that feeds batches of human-video pairs (two frames about 1 second apart plus an instruction) into pretraining.

The input is the three kinds of file written by a pair-export tool that is not part of this release: `<dir>/<tag>-manifest.json`, `<tag>-pairs.jsonl`, and the shards (USTAR tars of lossless 256x256 RGB PNGs).
`HumanPairSource(...)` **checks everything at start-up** and fails with `HumanPairError` on any mismatch (nothing is used silently):
  - manifest: keys, types, `tag`, `size` (256), shard names (safe file names), and `pairs` == the number of lines in pairs.jsonl.
  - each shard file exists and its size equals the manifest `bytes`. If `verify_sha256` is true, the **sha256 of every shard** is also checked against the manifest.
  - the number of tar members equals the manifest `members`. The shard and members a pair refers to exist (both frames are in the same shard).
  - each pair: keys, types, instruction (a non-empty string), vendor (equal to the shard's), member names (they match the episode and k; second is later than first).

Order and randomness:
  - **The order is determined by the seed**: a `torch.Generator` is seeded with `manual_seed(seed)` and `randperm(num_pairs)` is drawn from the same generator for each epoch (**it loops forever**).
    One epoch is `batches_per_epoch x batch_size` pairs; **the remainder is dropped for that epoch** (`drop_last`; a batch never spans epochs; the dropped pairs differ every epoch).
    The same seed gives the same order, a different seed a different order. `iter(source)` **restarts from the seed every time** (it does not continue).
    The design fixes the order seed as "training seed + 1", so **the caller passes `seed = training seed + 1`** (nothing is added here).
  - `DataLoader(generator=..., worker_init_fn=seed_worker, drop_last=True)` is passed explicitly. The generator is also seeded with `manual_seed(seed)`.
    The workers' `random` and `numpy` are seeded by `seed_worker` from `torch.initial_seed()` (which the DataLoader derives from the generator and the worker index). No randomness is used when reading pixels.
  - **The tar is opened and closed on every read** (byte offsets are indexed at start-up). No file handle is held, so none is shared across fork/spawn.

Tokenization (the same stage as the robot side):
  The robot side runs `processor_flower_flow.make_flower_flow_pre_post_processors`, which applies `FlowerPromptProcessorStep` (`policy_prompt` prepends "Agent Type: 1-arm Franka Panda, Action Space: Delta End-Effector") and then
  lerobot's `TokenizerProcessorStep` (maximum length `tokenizer_max_length`, right padding, `pad_language_to="max_length"` for pretraining, truncation on).
  **This module calls the same two steps directly** (it has no separate implementation). `padding` is fixed to `max_length` (the batch shape never changes; a changing length would trigger recompilation under compile).
  Instructions are tokenized **once, after removing duplicates, at start-up** and looked up from a table (the workers do not hold a tokenizer).
  **Warning: human instructions can be long. The prefix uses about 25 tokens, so the tail of a long instruction is truncated** (the same rule as the robot side; in a sample of 90 instructions, 4 were truncated at 77).
  The tokenizer location is `processor_flower_flow.tokenizer_directory(config)` (a snapshot with a pinned revision). The caller passes that path.

Returned dict (one batch; `B` = batch_size, `L` = tokenizer_max_length):

  | key | dtype | shape | contents |
  |---|---|---|---|
  | `first` | float32 | (B, 3, 256, 256) | the earlier of the two frames. The PNG uint8 divided by 255 (range [0, 1]). Stays on CPU (the caller does `to(device)`) |
  | `second` | float32 | (B, 3, 256, 256) | the later frame (about 1 second after) |
  | `input_ids` | int64 | (B, L) | same as the robot side's `observation.language.tokens` |
  | `attention_mask` | bool | (B, L) | same as the robot side's `observation.language.attention_mask` (bool) |
  | `episode_id` | list[str] | length B | episode id |
  | `pair_index` | int64 | (B,) | which line of pairs.jsonl (0-based) |

Guarantee: execution stops if the input contradicts an assumption. Missing values are never filled with defaults. There is no try/except and there are no default arguments (a test that is not part of this release checks this with ast).
"""

from __future__ import annotations

import hashlib
import io
import json
import pathlib
import random
import re
import tarfile
from typing import Any, Iterator, NamedTuple, Sequence

import numpy as np
import torch
from lerobot.processor import TokenizerProcessorStep, TransitionKey
from lerobot.processor.converters import create_transition
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Sampler

from snow0.policies import processor_flower_flow
from snow0.policies.processor_flower_flow import TOKENIZER_FILES, FlowerPromptProcessorStep

IMAGE_SIZE = 256
PAD_LANGUAGE_TO = "max_length"
SAFE_NAME = re.compile(r"^[A-Za-z0-9_.-]+$")
MEMBER_NAME = re.compile(r"^([A-Za-z0-9_.-]+)/([0-9]{5})\.png$")
SHA256_HEX = re.compile(r"^[0-9a-f]{64}$")
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
MANIFEST_KEYS = frozenset({"tag", "size", "grid_seconds", "pairs", "pairs_file", "shards"})
SHARD_KEYS = frozenset({"name", "bytes", "sha256", "members", "vendor"})
PAIR_KEYS = frozenset({"shard", "first", "second", "episode_id", "k", "vendor", "scene_id", "instruction"})
HASH_CHUNK_BYTES = 1 << 20


class HumanPairError(RuntimeError):
    """The input or an argument contradicts an assumption (never passed silently)."""


class _Record(NamedTuple):
    shard_path: str
    first_offset: int
    first_size: int
    second_offset: int
    second_size: int
    episode_id: str
    instruction_row: int


def _is_int(value: Any) -> bool:
    return type(value) is int


def _is_safe_name(value: Any) -> bool:
    return type(value) is str and SAFE_NAME.match(value) is not None and set(value) != {"."}


def _check_keys(actual: Any, expected: frozenset, what: str) -> None:
    if type(actual) is not dict:
        raise HumanPairError(f"{what} must be a JSON object, got {type(actual).__name__}")
    if set(actual) != expected:
        raise HumanPairError(f"{what} keys differ: missing {sorted(expected - set(actual))}, unexpected {sorted(set(actual) - expected)}")


# --- manifest, pairs, shards --------------------------------------------------------------------------------------

def read_manifest(directory: pathlib.Path, tag: str) -> dict:
    """Read the manifest, check its keys, types, tag, size and shard names, and return it (read-only; nothing is rewritten)."""
    path = directory / f"{tag}-manifest.json"
    if not path.is_file():
        raise HumanPairError(f"manifest {path} does not exist")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    _check_keys(manifest, MANIFEST_KEYS, "manifest")
    if manifest["tag"] != tag:
        raise HumanPairError(f"manifest tag {manifest['tag']!r} differs from the requested tag {tag!r}")
    if not _is_int(manifest["size"]) or manifest["size"] != IMAGE_SIZE:
        raise HumanPairError(f"manifest size must be the int {IMAGE_SIZE}, got {manifest['size']!r}")
    if type(manifest["grid_seconds"]) not in (int, float) or manifest["grid_seconds"] <= 0:
        raise HumanPairError(f"manifest grid_seconds must be a positive number, got {manifest['grid_seconds']!r}")
    if not _is_int(manifest["pairs"]) or manifest["pairs"] < 1:
        raise HumanPairError(f"manifest pairs must be a positive int, got {manifest['pairs']!r}")
    if not _is_safe_name(manifest["pairs_file"]):
        raise HumanPairError(f"manifest pairs_file {manifest['pairs_file']!r} is not a safe file name")
    if type(manifest["shards"]) is not list or len(manifest["shards"]) == 0:
        raise HumanPairError("manifest shards must be a non-empty list")
    names = []
    for shard in manifest["shards"]:
        _check_keys(shard, SHARD_KEYS, "manifest shard")
        if not _is_safe_name(shard["name"]):
            raise HumanPairError(f"shard name {shard['name']!r} is not a safe file name")
        if not _is_int(shard["bytes"]) or shard["bytes"] < 1:
            raise HumanPairError(f"shard {shard['name']} bytes must be a positive int, got {shard['bytes']!r}")
        if not _is_int(shard["members"]) or shard["members"] < 1:
            raise HumanPairError(f"shard {shard['name']} members must be a positive int, got {shard['members']!r}")
        if type(shard["sha256"]) is not str or SHA256_HEX.match(shard["sha256"]) is None:
            raise HumanPairError(f"shard {shard['name']} sha256 must be 64 lowercase hex characters, got {shard['sha256']!r}")
        if type(shard["vendor"]) is not str or shard["vendor"] == "":
            raise HumanPairError(f"shard {shard['name']} vendor must be a non-empty str, got {shard['vendor']!r}")
        names.append(shard["name"])
    if len(set(names)) != len(names):
        raise HumanPairError("manifest lists the same shard name twice")
    return manifest


def read_pair_lines(directory: pathlib.Path, manifest: dict) -> list[dict]:
    """Read pairs.jsonl. Blank lines are not allowed. The number of lines must equal the manifest `pairs`."""
    path = directory / manifest["pairs_file"]
    if not path.is_file():
        raise HumanPairError(f"pairs_file {path} does not exist")
    pairs = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        if line.strip() == "":
            raise HumanPairError(f"{path.name} has a blank line at line {number + 1}")
        pairs.append(json.loads(line))
    if len(pairs) != manifest["pairs"]:
        raise HumanPairError(f"manifest says pairs={manifest['pairs']} but {path.name} has {len(pairs)} lines")
    return pairs


def sha256_of(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        chunk = handle.read(HASH_CHUNK_BYTES)
        while chunk:
            digest.update(chunk)
            chunk = handle.read(HASH_CHUNK_BYTES)
    return digest.hexdigest()


def check_shard_file(directory: pathlib.Path, shard: dict, verify_sha256: bool) -> pathlib.Path:
    """The shard file exists and its size equals the manifest. If `verify_sha256` is true, the sha256 is also checked (before reading inside the tar)."""
    path = directory / shard["name"]
    if not path.is_file():
        raise HumanPairError(f"shard {path} is missing")
    size = path.stat().st_size
    if size != shard["bytes"]:
        raise HumanPairError(f"shard {shard['name']} has {size} bytes, manifest says bytes={shard['bytes']}")
    if verify_sha256:
        actual = sha256_of(path)
        if actual != shard["sha256"]:
            raise HumanPairError(f"shard {shard['name']} sha256 mismatch: file {actual}, manifest {shard['sha256']}")
    return path


def index_tar(path: pathlib.Path) -> dict[str, tuple[int, int]]:
    """Map each tar member name to (byte offset of its data, size). Only regular files are allowed. Fails if a name appears twice."""
    index: dict[str, tuple[int, int]] = {}
    with tarfile.open(path, "r:") as tar:
        for info in tar:
            if not info.isfile():
                raise HumanPairError(f"{path.name}: member {info.name!r} is not a regular file")
            if info.name in index:
                raise HumanPairError(f"{path.name}: duplicate member {info.name!r}")
            index[info.name] = (info.offset_data, info.size)
    return index


def _validate_pair(number: int, pair: dict, shards: dict[str, dict], indexes: dict[str, dict[str, tuple[int, int]]]) -> tuple[str, tuple[int, int], tuple[int, int]]:
    """Check one pair and return (shard name, (offset, size) of first, (offset, size) of second)."""
    _check_keys(pair, PAIR_KEYS, f"pair {number}")
    if type(pair["shard"]) is not str or pair["shard"] not in shards:
        raise HumanPairError(f"pair {number} refers to shard {pair['shard']!r}, which is not in the manifest")
    shard = shards[pair["shard"]]
    if pair["vendor"] != shard["vendor"]:
        raise HumanPairError(f"pair {number} vendor {pair['vendor']!r} differs from its shard's vendor {shard['vendor']!r}")
    if type(pair["episode_id"]) is not str or type(pair["scene_id"]) is not str:
        raise HumanPairError(f"pair {number} episode_id and scene_id must be str")
    if type(pair["instruction"]) is not str or pair["instruction"].strip() == "":
        raise HumanPairError(f"pair {number} instruction must be a non-empty str, got {pair['instruction']!r}")
    if not _is_int(pair["k"]) or pair["k"] < 0:
        raise HumanPairError(f"pair {number} k must be a non-negative int, got {pair['k']!r}")
    numbers = []
    for key in ("first", "second"):
        if type(pair[key]) is not str:
            raise HumanPairError(f"pair {number} {key} must be a str, got {pair[key]!r}")
        match = MEMBER_NAME.match(pair[key])
        if match is None:
            raise HumanPairError(f"pair {number} {key} {pair[key]!r} is not '<episode_id>/<5 digits>.png'")
        if match.group(1) != pair["episode_id"]:
            raise HumanPairError(f"pair {number} {key} {pair[key]!r} is not under episode_id {pair['episode_id']!r}")
        numbers.append(int(match.group(2)))
    if numbers[0] != pair["k"]:
        raise HumanPairError(f"pair {number} first {pair['first']!r} does not match k={pair['k']}")
    members = indexes[pair["shard"]]
    for key in ("first", "second"):
        if pair[key] not in members:
            raise HumanPairError(f"pair {number} {key} member {pair[key]!r} is not in shard {pair['shard']}")
    if numbers[1] <= numbers[0]:
        raise HumanPairError(f"pair {number} second {pair['second']!r} must be later than first {pair['first']!r}")
    return pair["shard"], members[pair["first"]], members[pair["second"]]


# --- tokenization -----------------------------------------------------------------------------------------------------

def check_tokenizer_directory(tokenizer_dir: str) -> None:
    directory = pathlib.Path(tokenizer_dir)
    missing = [name for name in TOKENIZER_FILES if not (directory / name).is_file()]
    if missing:
        raise HumanPairError(f"the tokenizer directory {tokenizer_dir} lacks {missing} (pass the snapshot that processor_flower_flow.tokenizer_directory returns)")


def tokenize_instructions(instructions: Sequence[str], tokenizer_dir: str, max_length: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the **same two steps** as the robot-side preprocessing (prefix sentence, then TokenizerProcessorStep with `pad_language_to="max_length"`, right padding, truncation on).
    Returns (input_ids int64 (U, L), attention_mask bool (U, L))."""
    steps = [
        FlowerPromptProcessorStep(),
        TokenizerProcessorStep(tokenizer_name=tokenizer_dir, padding=PAD_LANGUAGE_TO, padding_side="right", max_length=max_length),
    ]
    transition = create_transition(observation={}, complementary_data={"task": list(instructions)})
    for step in steps:
        transition = step(transition)
    observation = transition[TransitionKey.OBSERVATION]
    tokens, mask = observation[OBS_LANGUAGE_TOKENS], observation[OBS_LANGUAGE_ATTENTION_MASK]
    expected = (len(instructions), max_length)
    if tokens.dtype != torch.int64 or mask.dtype != torch.bool or tuple(tokens.shape) != expected or tuple(mask.shape) != expected:
        raise HumanPairError(f"the tokenizer step returned {tokens.dtype}{tuple(tokens.shape)} / {mask.dtype}{tuple(mask.shape)}, expected int64/bool {expected}")
    return tokens, mask


# --- pixels -----------------------------------------------------------------------------------------------------------

def read_range(path: str, offset: int, size: int) -> bytes:
    """Read [offset, offset+size) of a file. Open, read, close (no handle is left behind)."""
    with open(path, "rb") as handle:
        handle.seek(offset)
        data = handle.read(size)
    if len(data) != size:
        raise HumanPairError(f"{path}: expected {size} bytes at {offset}, got {len(data)} (the file is shorter than the index)")
    return data


def decode_png(data: bytes, name: str) -> torch.Tensor:
    """PNG (256x256 RGB, uint8) -> float32 (3, 256, 256) in [0, 1]. Fails if the format, size or mode differs (nothing is converted to make it pass)."""
    if data[:8] != PNG_SIGNATURE:
        raise HumanPairError(f"{name}: not a PNG (bad signature)")
    with Image.open(io.BytesIO(data)) as image:
        if image.mode != "RGB":
            raise HumanPairError(f"{name}: PNG mode must be RGB, got {image.mode}")
        if image.size != (IMAGE_SIZE, IMAGE_SIZE):
            raise HumanPairError(f"{name}: PNG size must be {IMAGE_SIZE}x{IMAGE_SIZE}, got {image.size[0]}x{image.size[1]}")
        array = np.array(image)
    if array.dtype != np.uint8 or array.shape != (IMAGE_SIZE, IMAGE_SIZE, 3):
        raise HumanPairError(f"{name}: decoded {array.dtype}{array.shape}, expected uint8 ({IMAGE_SIZE}, {IMAGE_SIZE}, 3)")
    return torch.from_numpy(array).permute(2, 0, 1).contiguous().to(torch.float32).div_(255.0)


# --- dataset, order, DataLoader ---------------------------------------------------------------------------------

class _PairDataset(Dataset):
    """Pair number -> one pair (unbatched). It holds only the index and the tables, no file handles."""

    def __init__(self, records: list[_Record], input_ids: torch.Tensor, attention_mask: torch.Tensor) -> None:
        self._records = records
        self._input_ids = input_ids
        self._attention_mask = attention_mask

    def __len__(self) -> int:
        return len(self._records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        if not _is_int(index) or not 0 <= index < len(self._records):
            raise HumanPairError(f"pair index {index!r} is out of range [0, {len(self._records)})")
        record = self._records[index]
        name = pathlib.Path(record.shard_path).name
        first = decode_png(read_range(record.shard_path, record.first_offset, record.first_size), f"{name}[first of pair {index}]")
        second = decode_png(read_range(record.shard_path, record.second_offset, record.second_size), f"{name}[second of pair {index}]")
        return {
            "first": first,
            "second": second,
            "input_ids": self._input_ids[record.instruction_row].clone(),
            "attention_mask": self._attention_mask[record.instruction_row].clone(),
            "episode_id": record.episode_id,
            "pair_index": torch.tensor(index, dtype=torch.int64),
        }


class _EpochPermutationSampler(Sampler):
    """Loops forever. From a generator seeded with `manual_seed(seed)`, draws `randperm(n)` for each epoch and yields only the first `batches x batch_size` pairs (the remainder is dropped for that epoch)."""

    def __init__(self, num_pairs: int, batch_size: int, seed: int) -> None:
        super().__init__()
        self._num_pairs = num_pairs
        self._usable = (num_pairs // batch_size) * batch_size
        self._seed = seed

    def __iter__(self) -> Iterator[int]:
        generator = torch.Generator()
        generator.manual_seed(self._seed)
        while True:
            order = torch.randperm(self._num_pairs, generator=generator)
            yield from order[: self._usable].tolist()


def seed_worker(worker_id: int) -> None:
    """Seed the DataLoader worker's `random` and `numpy` from the per-worker torch seed (determined by the DataLoader's generator and the worker index)."""
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)


class HumanPairSource:
    """An endless sequence of batches of human-video pairs. See the module docstring for usage.

    Arguments (all explicit): `directory` (where the manifest, pairs and tars are), `tag`, `batch_size`, `seed` (seed of the order generator; the caller passes "training seed + 1"),
    `tokenizer_dir` (the snapshot that `tokenizer_directory(config)` returns), `tokenizer_max_length` (the same value as the robot-side config), `verify_sha256`, `num_workers`.
    Attributes: `num_pairs`, `batches_per_epoch`, `image_size`, `grid_seconds`, `shard_names` (ascending).
    """

    def __init__(
        self,
        directory: pathlib.Path,
        tag: str,
        batch_size: int,
        seed: int,
        tokenizer_dir: str,
        tokenizer_max_length: int,
        verify_sha256: bool,
        num_workers: int,
    ) -> None:
        if not _is_int(batch_size) or batch_size < 1:
            raise HumanPairError(f"batch_size must be a positive int, got {batch_size!r}")
        if not _is_int(num_workers) or num_workers < 0:
            raise HumanPairError(f"num_workers must be a non-negative int, got {num_workers!r}")
        if not _is_int(seed):
            raise HumanPairError(f"seed must be an int, got {seed!r}")
        if type(verify_sha256) is not bool:
            raise HumanPairError(f"verify_sha256 must be a bool, got {verify_sha256!r}")
        if not _is_int(tokenizer_max_length) or tokenizer_max_length < 1:
            raise HumanPairError(f"tokenizer_max_length must be a positive int, got {tokenizer_max_length!r}")
        if not _is_safe_name(tag):
            raise HumanPairError(f"tag {tag!r} is not a safe file name")
        check_tokenizer_directory(tokenizer_dir)
        root = pathlib.Path(directory)
        manifest = read_manifest(root, tag)
        pairs = read_pair_lines(root, manifest)
        if len(pairs) < batch_size:
            raise HumanPairError(f"fewer pairs ({len(pairs)}) than batch_size ({batch_size})")
        shards = {shard["name"]: shard for shard in manifest["shards"]}
        paths = {name: check_shard_file(root, shard, verify_sha256) for name, shard in shards.items()}
        indexes = {name: index_tar(path) for name, path in paths.items()}
        for name, shard in shards.items():
            if len(indexes[name]) != shard["members"]:
                raise HumanPairError(f"shard {name} has {len(indexes[name])} members, manifest says members={shard['members']}")
        rows: dict[str, int] = {}
        records: list[_Record] = []
        for number, pair in enumerate(pairs):
            shard_name, first, second = _validate_pair(number, pair, shards, indexes)
            if pair["instruction"] not in rows:
                rows[pair["instruction"]] = len(rows)
            records.append(_Record(str(paths[shard_name]), first[0], first[1], second[0], second[1], pair["episode_id"], rows[pair["instruction"]]))
        input_ids, attention_mask = self._tokenize(list(rows), tokenizer_dir, tokenizer_max_length)
        self._dataset = _PairDataset(records, input_ids, attention_mask)
        self._batch_size = batch_size
        self._seed = seed
        self._num_workers = num_workers
        self.num_pairs = len(records)
        self.batches_per_epoch = len(records) // batch_size
        self.image_size = manifest["size"]
        self.grid_seconds = float(manifest["grid_seconds"])
        self.shard_names = sorted(shards)

    def _tokenize(self, instructions: Sequence[str], tokenizer_dir: str, max_length: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Tokenize the table of instructions. **The single point where a subclass can change the prefix** (the human-action source uses a human-specific prefix). The default implementation uses the same prefix as the robot side."""
        return tokenize_instructions(instructions, tokenizer_dir, max_length)

    def pair(self, index: int) -> dict[str, Any]:
        """One pair at line `index` of pairs.jsonl (not batched). Fails if out of range."""
        return self._dataset[index]

    def loader(self) -> DataLoader:
        """Build a new DataLoader that starts from the first order for the seed (generator, worker_init_fn and drop_last are explicit)."""
        generator = torch.Generator()
        generator.manual_seed(self._seed)
        return DataLoader(
            self._dataset,
            batch_size=self._batch_size,
            sampler=_EpochPermutationSampler(self.num_pairs, self._batch_size, self._seed),
            num_workers=self._num_workers,
            worker_init_fn=seed_worker,
            generator=generator,
            drop_last=True,
        )

    def __iter__(self) -> Iterator[dict[str, Any]]:
        return iter(self.loader())


def make_source(config) -> HumanPairSource:
    """Build the source from the policy config (`FlowerFlowConfig`); `FlowerFlowPolicy._make_human_source` calls this.
    **Fails unless `pad_language_to` is `max_length`** (to fix the shape of the human batch; robot-side pretraining also uses `max_length`). Fails if `human_pairs_dir` is not set.
    The order seed is the config's `human_seed` (training seed + 1, passed as a launch argument). The tokenizer location is `processor_flower_flow.tokenizer_directory(config)`."""
    if config.pad_language_to != PAD_LANGUAGE_TO:
        raise HumanPairError(f"the human-pair source needs pad_language_to={PAD_LANGUAGE_TO!r} (a fixed batch shape), got {config.pad_language_to!r}")
    if config.human_pairs_dir is None:
        raise HumanPairError("human_pairs_dir is not set")
    return HumanPairSource(
        pathlib.Path(config.human_pairs_dir), config.human_pairs_tag, config.human_batch_size, config.human_seed,
        processor_flower_flow.tokenizer_directory(config), config.tokenizer_max_length, config.human_verify_sha256, config.human_num_workers,
    )
