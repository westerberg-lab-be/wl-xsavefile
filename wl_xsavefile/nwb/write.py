"""Writing the file so a half-written one never carries the final name
(parent spec section 11.5; design spec `2026-09-28-nwb-builder-design.md`
section 6)."""

from __future__ import annotations

import math
import os
import uuid
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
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


@contextmanager
def whole(path: Path) -> Iterator[Path]:
    """The name to write `path` under, which is renamed over it when the block ends well and removed when it does not.

    **Each attempt has a name of its own**, and only its own process renames it. A writer in a process apart
    (`archive/room.py`) lives on when its daemon is killed: under one name for all, it would go on in the file of the next
    daemon's attempt, or put that into place half written. What a killed daemon leaves, `clear_partials` removes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.name}.{uuid.uuid4().hex[:12]}.partial")
    try:
        yield partial
        os.replace(partial, path)
    finally:
        partial.unlink(missing_ok=True)


def clear_partials(nwb_root: Path) -> list[str]:
    """Remove every file under `nwb_root` that was never whole, and return what could not be removed. For who holds the NWB
    stages' lock (`nwb/lock.py`), under which alone they are written."""
    said = []
    for partial in nwb_root.glob("*/*/*.partial"):
        try:
            partial.unlink(missing_ok=True)
        except OSError as fault:
            said.append(f"NwbFile: {partial}: a file that was never whole could not be removed: {fault}")
    return said


def write(nwb: NWBFile, path: Path) -> None:
    """Write to `path` as it stands. OSError (ENOSPC), before anything is opened, where the disk may have no room for it
    (`archive/room.py`)."""
    require_room(path.parent, _uncompressed(nwb))
    with warnings.catch_warnings():
        # pynwb asks for a `.nwb` extension; `.partial` is the point.
        warnings.filterwarnings("ignore", message="The file path provided: .* does not end in '.nwb'")
        with NWBHDF5IO(str(path), "w") as io:
            io.write(nwb)


def write_atomically(nwb: NWBFile, path: Path) -> None:
    """`write` by way of a name of its own (`whole`)."""
    with whole(path) as partial:
        write(nwb, partial)
