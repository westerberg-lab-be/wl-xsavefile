"""Writing the file so a half-written one never carries the final name
(parent spec section 11.5; design spec `2026-09-28-nwb-builder-design.md`
section 6)."""

from __future__ import annotations

import math
import os
import warnings
from pathlib import Path

import numpy as np
from hdmf.data_utils import DataIO, GenericDataChunkIterator
from pynwb import NWBHDF5IO, NWBFile

from wl_xsavefile.archive.room import require_room


def _uncompressed(nwb: NWBFile) -> int:
    """How many bytes the file's datasets are before they are compressed; a value of a list, or a text, counts as 64."""
    total = 0
    for held in nwb.objects.values():
        for name in ("data", "timestamps"):
            values = getattr(held, name, None)
            values = values.data if isinstance(values, DataIO) else values
            if isinstance(values, GenericDataChunkIterator):
                total += math.prod(values.maxshape) * values.dtype.itemsize
            elif isinstance(values, np.ndarray) and values.dtype.kind in "biufc":
                total += values.nbytes
            elif isinstance(values, (np.ndarray, list, tuple)):
                total += 64 * len(values)
    return total


def partial_of(path: Path) -> Path:
    """What `path` is called until it is whole."""
    return path.with_name(path.name + ".partial")


def write_atomically(nwb: NWBFile, path: Path) -> None:
    """Write to `{path}.partial`, then rename over `path`. OSError (ENOSPC), before anything is opened, where the disk may
    have no room for it (`archive/room.py`)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = partial_of(path)
    if partial.exists():
        partial.unlink()
    require_room(path.parent, _uncompressed(nwb))
    try:
        with warnings.catch_warnings():
            # pynwb asks for a `.nwb` extension; `.partial` is the point.
            warnings.filterwarnings("ignore", message="The file path provided: .* does not end in '.nwb'")
            with NWBHDF5IO(str(partial), "w") as io:
                io.write(nwb)
        os.replace(partial, path)
    finally:
        if partial.exists():
            partial.unlink()
