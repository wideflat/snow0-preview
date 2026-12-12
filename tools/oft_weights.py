"""Fetch the published OFT+ weights (`fetch`) and check them file by file against the manifest (`verify`). Used by the OFT+ evaluation chain. Standard library only (`fetch` imports huggingface_hub only at that point).

  fetch   Calls `snapshot_download` exactly once with the manifest's repo, revision and file names (uses the network; once, before the evaluation. The evaluation itself runs with HF_HUB_OFFLINE=1). Fails before the call if the target directory already exists.
  verify  The fetched directory must be **exactly the same** as the manifest: the set of files (none missing, none extra), byte sizes, sha256, no symbolic links. Only the `.cache/` that HF creates (its download bookkeeping) is excluded.
          Fails if even one thing differs. The output (a JSON report) is written only as a new file.

The sha256 of the manifest file itself is pinned by the chain (evidence that the manifest was not swapped). This tool compares **the contents of the manifest** against what was fetched.
No defaults. No `try` / `except`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
from typing import Any, Callable, Mapping, Sequence

MANIFEST_KEYS = ["excluded", "files", "license_in_card", "repo", "revision", "spec"]
FILE_KEYS = ["bytes", "sha256", "source"]
REVISION_RE = re.compile(r"^[0-9a-f]{40}\Z")
SHA_RE = re.compile(r"^[0-9a-f]{64}\Z")
REPO_RE = re.compile(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+\Z")
NAME_RE = re.compile(r"^[A-Za-z0-9._-]+(/[A-Za-z0-9._-]+)*\Z")
CACHE_DIR = ".cache"
CHUNK = 1 << 20


class WeightsUnusable(RuntimeError):
    """The manifest has the wrong form, or the directory of fetched weights does not match the manifest."""


def load_manifest(path: pathlib.Path) -> dict:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if sorted(manifest) != MANIFEST_KEYS:
        raise WeightsUnusable(f"the manifest must have exactly the keys {MANIFEST_KEYS}, got {sorted(manifest)}")
    if manifest["spec"] != "snow0-libero-plus":
        raise WeightsUnusable(f"the manifest is for spec {manifest['spec']!r}, expected 'snow0-libero-plus'")
    if not REPO_RE.match(manifest["repo"]) or not REVISION_RE.match(manifest["revision"]):
        raise WeightsUnusable(f"repo {manifest['repo']!r} / revision {manifest['revision']!r} are not in the expected form (revision = 40 lowercase hex)")
    files = manifest["files"]
    if not isinstance(files, dict) or not files:
        raise WeightsUnusable("the manifest has no files")
    for name, entry in files.items():
        parts = name.split("/")
        if not NAME_RE.match(name) or any(part in (".", "..") for part in parts) or parts[0] == CACHE_DIR:
            raise WeightsUnusable(f"the file name {name!r} is not a plain relative name outside {CACHE_DIR}/")
        if sorted(entry) != FILE_KEYS:
            raise WeightsUnusable(f"{name}: the entry must have exactly the keys {FILE_KEYS}, got {sorted(entry)}")
        if not isinstance(entry["sha256"], str) or not SHA_RE.match(entry["sha256"]):
            raise WeightsUnusable(f"{name}: sha256 {entry['sha256']!r} is not 64 lowercase hex")
        if type(entry["bytes"]) is not int or entry["bytes"] < 1:
            raise WeightsUnusable(f"{name}: bytes {entry['bytes']!r} is not a positive integer")
    return manifest


def file_sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def listed_files(directory: pathlib.Path) -> list[pathlib.Path]:
    """All files under `directory` (except `.cache/`). A symbolic link fails (the fetched content must not actually live outside the directory)."""
    found = []
    for path in sorted(directory.rglob("*")):
        relative = path.relative_to(directory)
        if relative.parts[0] == CACHE_DIR:
            continue
        if path.is_symlink():
            raise WeightsUnusable(f"{relative} is a symlink (the weights must be real files in the directory)")
        if path.is_file():
            found.append(path)
    return found


def verify(manifest: Mapping, directory: pathlib.Path) -> dict:
    if not directory.is_dir():
        raise WeightsUnusable(f"{directory} is not a directory")
    found = {str(path.relative_to(directory)): path for path in listed_files(directory)}
    missing = sorted(set(manifest["files"]) - set(found))
    extra = sorted(set(found) - set(manifest["files"]))
    if missing:
        raise WeightsUnusable(f"files missing from {directory}: {missing}")
    if extra:
        raise WeightsUnusable(f"files in {directory} that the manifest does not list: {extra}")
    shas = {}
    for name in sorted(manifest["files"]):
        entry = manifest["files"][name]
        size = found[name].stat().st_size
        if size != entry["bytes"]:
            raise WeightsUnusable(f"{name}: {size} bytes, the manifest says {entry['bytes']}")
        actual = file_sha256(found[name])
        if actual != entry["sha256"]:
            raise WeightsUnusable(f"{name}: sha256 {actual}, the manifest says {entry['sha256']}")
        shas[name] = actual
    return {"spec": "snow0-libero-plus", "repo": manifest["repo"], "revision": manifest["revision"], "n_files": len(shas), "bytes": sum(entry["bytes"] for entry in manifest["files"].values()), "files": shas}


def fetch(manifest: Mapping, directory: pathlib.Path, snapshot_download: Callable[..., Any]) -> None:
    if directory.exists():
        raise WeightsUnusable(f"{directory} already exists")
    snapshot_download(repo_id=manifest["repo"], revision=manifest["revision"], local_dir=str(directory), allow_patterns=sorted(manifest["files"]))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    fet = sub.add_parser("fetch")
    fet.add_argument("--manifest", type=pathlib.Path, required=True)
    fet.add_argument("--dir", type=pathlib.Path, required=True)
    ver = sub.add_parser("verify")
    ver.add_argument("--manifest", type=pathlib.Path, required=True)
    ver.add_argument("--dir", type=pathlib.Path, required=True)
    ver.add_argument("--out", type=pathlib.Path, required=True)
    return parser


def main(argv: Sequence[str]) -> int:
    args = build_parser().parse_args(list(argv))
    manifest = load_manifest(args.manifest)
    if args.command == "fetch":
        from huggingface_hub import snapshot_download

        fetch(manifest, args.dir, snapshot_download)
        print(f"hf ok {args.dir}")
    else:
        if args.out.exists():
            raise WeightsUnusable(f"{args.out} already exists")
        report = verify(manifest, args.dir)
        args.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
        print(f"weights verified: {report['n_files']} files, {report['bytes']} bytes, revision {report['revision']}")
    return 0


if __name__ == "__main__":
    import sys

    raise SystemExit(main(sys.argv[1:]))
