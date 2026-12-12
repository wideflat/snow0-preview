"""Compare two LIBERO-X evaluations by pairing them episode by episode.

From the `results_*.jsonl` of `tools.liberox_eval_common` (`load_results`), take success / failure keyed by (level, bddl file name, episode number).
The shard directory name can differ from one evaluation run to the next, so it is not part of the key. If the key sets of the two evaluations differ, the tool fails (if the samples differ, pairing is meaningless).

Output: the counts of both succeeded / only A succeeded / only B succeeded / both failed; the difference (in points); the **paired standard error**; and a sign test (two-sided, exact).
The difference and the standard error are over all episodes pooled, and **they equal the difference of M (the mean over the 5 levels) only when every level has the same number of episodes** (otherwise the tool fails).
The standard error reflects only the sampling noise of the evaluation; **it does not include the variation between training seeds or the correlation between episodes of the same task**.

No default values. No `try` / `except`. The results must not be used for any claim about unseen embodiments.

  python3 -m tools.liberox_paired_core --a <directory of evaluation outputs> --b <directory of evaluation outputs> --names A B
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
from typing import Mapping, Sequence

from tools import liberox_eval_common as evaluation

Key = tuple[str, str, int]


class PairMismatch(ValueError):
    pass


def outcomes(results: Mapping[str, Sequence[Mapping]]) -> dict[Key, bool]:
    out: dict[Key, bool] = {}
    for level, rows in results.items():
        for row in rows:
            if not isinstance(row["success"], bool):
                raise PairMismatch(f"success is not a bool: {row['success']!r} ({level})")
            key = (level, pathlib.PurePosixPath(row["task_file"]).name, int(row["episode_index"]))
            if key in out:
                raise PairMismatch(f"the episode {key} appears twice")
            out[key] = row["success"]
    return out


def matched(a: Mapping[str, Sequence[Mapping]], b: Mapping[str, Sequence[Mapping]]) -> tuple[dict[Key, bool], dict[Key, bool]]:
    left, right = outcomes(a), outcomes(b)
    if set(left) != set(right):
        raise PairMismatch(f"the two evaluations are not the same episodes ({len(left)} vs {len(right)}; {len(set(left) ^ set(right))} differ)")
    return left, right


def tally(left: Mapping[Key, bool], right: Mapping[Key, bool], keys: Sequence[Key]) -> dict[str, int]:
    return {
        "only_a": sum(1 for k in keys if left[k] and not right[k]),
        "only_b": sum(1 for k in keys if right[k] and not left[k]),
        "both": sum(1 for k in keys if left[k] and right[k]),
        "neither": sum(1 for k in keys if not left[k] and not right[k]),
    }


def pair_counts(a: Mapping[str, Sequence[Mapping]], b: Mapping[str, Sequence[Mapping]]) -> dict[str, int]:
    left, right = matched(a, b)
    return tally(left, right, sorted(left))


def sign_test_p(only_a: int, only_b: int) -> float:
    n = only_a + only_b
    tail = sum(math.comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2**n
    return min(1.0, 2 * tail)


def summarize(counts: Mapping[str, int]) -> dict:
    n = counts["only_a"] + counts["only_b"] + counts["both"] + counts["neither"]
    if n == 0:
        raise PairMismatch("no episodes")
    mean = (counts["only_a"] - counts["only_b"]) / n
    variance = (counts["only_a"] + counts["only_b"]) / n - mean**2
    return {
        "n": n,
        **dict(counts),
        "difference_points": 100 * mean,
        "standard_error_points": 100 * math.sqrt(variance / n),
        "sign_test_p": sign_test_p(counts["only_a"], counts["only_b"]),
    }


def compare(a: Mapping[str, Sequence[Mapping]], b: Mapping[str, Sequence[Mapping]]) -> dict:
    left, right = matched(a, b)
    keys = sorted(left)
    sizes = {level: sum(1 for k in keys if k[0] == level) for level in sorted({k[0] for k in keys})}
    if len(set(sizes.values())) != 1:
        raise PairMismatch(f"the levels have different numbers of episodes {sizes}; the pooled difference is not the difference of M")
    per_level = {level: summarize(tally(left, right, [k for k in keys if k[0] == level])) for level in sizes}
    return {"pooled": summarize(tally(left, right, keys)), "per_level": per_level}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--a", type=pathlib.Path, required=True)
    parser.add_argument("--b", type=pathlib.Path, required=True)
    parser.add_argument("--names", nargs=2, required=True)
    return parser


def main(argv: Sequence[str] | None) -> int:
    args = build_parser().parse_args(argv)
    report = compare(evaluation.load_results(args.a), evaluation.load_results(args.b))
    print(json.dumps({"a": args.names[0], "b": args.names[1], **report}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(None))
