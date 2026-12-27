"""The HDF5 half of `ephys/signal_file.py`, which runs in a process of its own (`archive/room.py::apart`). It imports
little, since that process imports it for every file."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import h5py
import numpy as np

_CHUNK_CHANNELS = 32
#: Samples written and compared at a time: whole chunks of them.
CHUNKS_AT_ONCE = 60


def parts(spool: Path, shape: tuple[int, int], length: int, scale: float):
    """The spooled values as they are stored, `length` samples at a time."""
    for start in range(0, shape[0], length):
        stop = min(start + length, shape[0])
        uv = np.fromfile(spool, dtype=np.float32, count=(stop - start) * shape[1], offset=4 * start * shape[1])
        yield slice(start, stop), np.rint(uv.reshape(-1, shape[1]) / scale).astype(np.int16)


def chunk_of(shape: tuple[int, int], rate_hz: float) -> tuple[int, int]:
    """A second of 32 channels, or what there is."""
    return max(1, min(round(rate_hz), shape[0])), max(1, min(_CHUNK_CHANNELS, shape[1]))


def stored(path: Path, spool: Path, shape: tuple[int, int], scale: float, beside: Mapping[str, np.ndarray],
            about: Mapping[str, str | int | float]) -> None:
    """Write the HDF5 file `path`."""
    chunk = chunk_of(shape, about["rate_hz"])
    with h5py.File(path, "w") as file:
        file.attrs.update(about)
        # Empty where a gap took everything, which no chunk can be.
        packed = {"chunks": chunk, "shuffle": True, "compression": "gzip", "compression_opts": 4} if all(shape) else {}
        data = file.create_dataset("signal", shape, dtype=np.int16, **packed)
        for part, values in parts(spool, shape, CHUNKS_AT_ONCE * chunk[0], scale):
            data[part] = values
        for name, column in beside.items():
            file.create_dataset(name, data=column)
