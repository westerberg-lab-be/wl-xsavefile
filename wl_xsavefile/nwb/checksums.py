"""Checksums of the file's written-once datasets (parent spec section 8.2,
for wl.works Plan 24 section 3.3; design spec
`2026-09-28-nwb-builder-design.md` section 7), as `sha256`: wl.works' Plan 24
settles the algorithm (design spec `2026-09-29-nwb-publishing-design.md`
section 7).

**Each dataset's DECODED contents, never a group's**: `colnames` is an
attribute that changes when a column is appended, so a group checksum
breaks on exactly the accretion it must tolerate. **A ragged column is a
pair**: `x` and `x_index` are recorded together, so a change cannot hide in
the half left unnamed. **No numeric dataset is held whole**: it is hashed a
block of rows at a time, which gives the digest of the whole. Not hashed: `/specifications` (the schema the file
carries, not data) and `/file_create_date` (when it was written)."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from collections.abc import Iterator
from pathlib import Path
from sys import argv, executable
from sys import path as search_path

import h5py
import numpy as np

_SKIPPED = ("/specifications", "/file_create_date")


#: How much of a numeric dataset is read at once. A probe's signal is gigabytes.
BLOCK_BYTES = 16 * 1024 * 1024


def _content(dataset: h5py.Dataset) -> Iterator[bytes]:
    """The decoded contents, as bytes that do not depend on HDF5's layout,
    chunking or compression, nor on where they are cut."""
    if dataset.ndim and dataset.dtype.kind in "biufc":
        # Whole chunks, or each would be decompressed once for every block it is in.
        together = dataset.chunks[0] if dataset.chunks else 1
        row_bytes = dataset.dtype.itemsize * int(np.prod(dataset.shape[1:], dtype=int))
        rows = together * max(1, BLOCK_BYTES // max(1, together * row_bytes))
        for start in range(0, len(dataset), rows):
            yield np.ascontiguousarray(dataset[start:start + rows]).tobytes()
    else:
        yield _small_content(dataset)


def _small_content(dataset: h5py.Dataset) -> bytes:
    """`_content` of a text, a reference or a single value, read whole."""
    values = dataset[()]
    if dataset.dtype.kind == "O" and h5py.check_string_dtype(dataset.dtype) is None:
        # Object references: hash the paths they point at.
        flat = np.asarray(values).ravel()
        return "\x00".join(dataset.file[ref].name if ref else "" for ref in flat).encode()
    if h5py.check_string_dtype(dataset.dtype) is not None or dataset.dtype.kind in "SO":
        flat = np.asarray(values, dtype=object).ravel()
        return b"\x00".join(v if isinstance(v, bytes) else str(v).encode() for v in flat)
    return np.ascontiguousarray(values).tobytes()


def dataset_checksums(path: Path, only: frozenset[str] | set[str] | None = None) -> list[dict]:
    """One row per dataset: `dataset_path`, `dtype`, `shape`, `sha256` and
    `paired_with` (a ragged column's other half, '' otherwise); with `only`,
    just those datasets, without reading the rest."""
    rows = []
    with h5py.File(path, "r") as handle:
        names = []
        handle.visititems(lambda name, obj: names.append("/" + name) if isinstance(obj, h5py.Dataset) else None)
        present = set(names)
        for name in sorted(names):
            if name.startswith(_SKIPPED) or (only is not None and name not in only):
                continue
            dataset, digest = handle[name], hashlib.sha256()
            for part in _content(dataset):
                digest.update(part)
            if name.endswith("_index"):
                paired = name[: -len("_index")]
            elif name + "_index" in present:
                paired = name + "_index"
            else:
                paired = ""
            rows.append({
                "dataset_path": name,
                "dtype": str(dataset.dtype),
                "shape": str(tuple(dataset.shape)),
                "sha256": digest.hexdigest(),
                "paired_with": paired if paired in present else "",
            })
    return rows


class NotReadable(Exception):
    """HDF5 cannot read the file: it is damaged."""


class NotReadInTime(Exception):
    """The file could not be read in the time allowed. It may be damaged, or
    the disk slow: nothing is known about it."""


# What a file is allowed: a fixed time, and more for each byte.
READ_SECONDS = 300.0
READ_BYTES_PER_SECOND = 10_000_000


def checksums_of_a_doubtful_file(path: Path) -> list[dict]:
    """`dataset_checksums`, read by a process of its own. HDF5 can fail in
    any way on a damaged file, and can also never return."""
    limit = READ_SECONDS + Path(path).stat().st_size / READ_BYTES_PER_SECOND
    try:
        done = subprocess.run(
            [executable, "-m", "wl_xsavefile.nwb.checksums", str(path)],
            capture_output=True, text=True, timeout=limit,
            env={**os.environ, "PYTHONPATH": os.pathsep.join(part for part in search_path if part)})
    except subprocess.TimeoutExpired:
        raise NotReadInTime(f"it could not be read in {limit:.0f} s") from None
    if done.returncode:
        raise NotReadable((done.stderr.strip().splitlines() or [f"exit code {done.returncode}"])[-1])
    return json.loads(done.stdout.splitlines()[-1])


if __name__ == "__main__":  # the process of its own
    print(json.dumps(dataset_checksums(Path(argv[1]))))
