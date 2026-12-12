"""Recording fingerprints: **name `.mkv` and `.mcap` files by sha256, not by path.**

The project's rule for experiments:

> **Identify inputs and artifacts by fingerprint, not filename.**
> A path can be overwritten; a hash cannot.

**Here this is not decoration but the only evidence.**
`.gitignore` blocks `*.mkv` / `*.mcap` by extension, so **the recordings themselves never enter git.**
This value is the only thing that can say **which file** a number in a committed JSON belongs to.

Self-made recordings cannot be re-recorded even with the same seed: the world and the contents of the window do not come out the same.
**The less a thing can be re-taken, the more it needs a fingerprint.**

**This module does one thing only.** `file_sha256` used to live only in a recording tool
that is not part of this release, and **the report tool that carries the check results had no
fingerprint at all.** The manifest had a sha256, but **the JSON holding the numbers of checks 1a/1b named
its inputs only by path and byte count.** Re-recording into the same `--output-dir` replaced
only the manifest with the new sha, and **the old check JSON silently remained.**
"""

from __future__ import annotations

import hashlib
import pathlib

SHA256_CHUNK_BYTES = 1 << 20
"""Number of bytes read at a time when taking a fingerprint. **An `.mkv` can be tens of MB.**"""


def file_sha256(path: pathlib.Path) -> str:
    """Return the sha256 of `path` as hex.

    **Read in chunks.** Reading the whole file would load the entire `.mkv` into memory for a long recording.
    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(SHA256_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()
