"""One signal of one probe in one segment as a file on scratch (design spec `2026-12-25-neural-signals-design.md`
section 4): LFP or MUA in 16-bit numbers with one scale, and when each sample was.

**A file under its name is whole.** It is written under another, read again and compared, and only then renamed. What a
killed process leaves begins with a dot, and the next write of the same signal removes it.

**The times stand in the file**, one for each sample, so a reader needs neither the database nor the clock's fit."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path

import h5py
import numpy as np

from wl_xsavefile.contracts.done import blake3_file
from wl_xsavefile.ephys.signals import Kept, step_uv

#: The layout's number, for a reader of a later one.
_LAYOUT = 1
_CHUNK_CHANNELS = 32
#: Samples written and compared at a time: whole chunks of them.
_CHUNKS_AT_ONCE = 60
_DATASETS = ("signal", "time_s", "sample", "gaps_s", "electrode")


class Damaged(ValueError):
    """The file is not the one that was written."""


def write(path: Path, pieces: Iterable[tuple[slice, np.ndarray]], kept: Kept,
          session_s: Callable[[np.ndarray], np.ndarray], electrodes: np.ndarray,
          attrs: Mapping[str, str | int | float]) -> str:
    """Write `pieces` (`signals.pieces`') to `path`, making its folder, and answer the file's digest.

    `session_s` gives session seconds for samples of the recording, for the kept ones and for the gaps' two ends.
    `electrodes` are the columns'. `attrs` go into the file as they are and must have `rate_hz`; the scale, `edge_ms`
    and the unit are added to them.

    A fault of the machine is raised as an OSError, whichever way HDF5 tells of it, and leaves nothing behind."""
    path.parent.mkdir(parents=True, exist_ok=True)
    spool, partial = (path.with_name(f".{path.name}.{part}") for part in ("spool", "partial"))
    shape = (len(kept.sample), len(electrodes))
    try:
        # The scale is the whole signal's, so its largest value has to be known before the first is stored.
        scale = step_uv(_spooled(spool, pieces, shape))
        about = {**attrs, "layout": _LAYOUT, "unit": "uV", "scale_uv": scale, "edge_ms": kept.edge_ms}
        beside = {"time_s": np.asarray(session_s(kept.sample), dtype=np.float64), "sample": kept.sample,
                  "gaps_s": np.asarray(session_s(kept.gaps), dtype=np.float64), "electrode": np.asarray(electrodes)}
        try:
            _stored(partial, spool, shape, scale, beside, about)
            _fsync(partial)
            _compared(partial, spool, shape, scale, beside)
        except RuntimeError as error:
            raise OSError(f"{path.name} could not be written: {error}") from error
        digest = blake3_file(partial)
        os.replace(partial, path)
        _fsync(path.parent)
        return digest
    finally:
        spool.unlink(missing_ok=True)
        partial.unlink(missing_ok=True)


def _spooled(spool: Path, pieces: Iterable[tuple[slice, np.ndarray]], shape: tuple[int, int]) -> float:
    """Put the values on disk as they come, and answer the largest of them, up or down."""
    peak, at = 0.0, 0
    with spool.open("wb") as handle:
        for part, uv in pieces:
            if part.start != at or uv.shape != (part.stop - part.start, shape[1]):
                raise ValueError(f"a piece of {uv.shape} for samples {part.start} to {part.stop}, where {at} is next")
            here = float(np.abs(uv).max(initial=0.0))
            if not np.isfinite(here):
                raise ValueError(f"samples {part.start} to {part.stop} hold a value that is not finite")
            peak, at = max(peak, here), part.stop
            handle.write(np.ascontiguousarray(uv, dtype=np.float32).data)
    if at != shape[0]:
        raise ValueError(f"{at} samples were made and {shape[0]} are kept")
    return peak


def _parts(spool: Path, shape: tuple[int, int], length: int, scale: float):
    """The spooled values as they are stored, `length` samples at a time."""
    for start in range(0, shape[0], length):
        stop = min(start + length, shape[0])
        uv = np.fromfile(spool, dtype=np.float32, count=(stop - start) * shape[1], offset=4 * start * shape[1])
        yield slice(start, stop), np.rint(uv.reshape(-1, shape[1]) / scale).astype(np.int16)


def _chunk(shape: tuple[int, int], rate_hz: float) -> tuple[int, int]:
    """A second of 32 channels, or what there is."""
    return max(1, min(round(rate_hz), shape[0])), max(1, min(_CHUNK_CHANNELS, shape[1]))


def _stored(path: Path, spool: Path, shape: tuple[int, int], scale: float, beside: Mapping[str, np.ndarray],
            about: Mapping[str, str | int | float]) -> None:
    chunk = _chunk(shape, about["rate_hz"])
    with h5py.File(path, "w") as file:
        file.attrs.update(about)
        # Empty where a gap took everything, which no chunk can be.
        packed = {"chunks": chunk, "shuffle": True, "compression": "gzip", "compression_opts": 4} if all(shape) else {}
        data = file.create_dataset("signal", shape, dtype=np.int16, **packed)
        for part, stored in _parts(spool, shape, _CHUNKS_AT_ONCE * chunk[0], scale):
            data[part] = stored
        for name, values in beside.items():
            file.create_dataset(name, data=values)


def _compared(path: Path, spool: Path, shape: tuple[int, int], scale: float, beside: Mapping[str, np.ndarray]) -> None:
    with h5py.File(path, "r") as file:
        same = all(np.array_equal(file[name][...], values) for name, values in beside.items()) and all(
            np.array_equal(file["signal"][part], stored)
            for part, stored in _parts(spool, shape, _CHUNKS_AT_ONCE * _chunk(shape, file.attrs["rate_hz"])[0], scale))
    if not same:
        raise OSError(f"{path.name} does not hold what was written to it")


def _fsync(path: Path) -> None:
    """Of a file or a folder."""
    handle = os.open(path, os.O_RDONLY)
    try:
        os.fsync(handle)
    finally:
        os.close(handle)


class Signal:
    """An open file. Only what is asked for is read."""

    def __init__(self, file: h5py.File):
        self._file = file
        #: What was written of it: the rate, the scale, `edge_ms`, the clock and the filters among them.
        self.attrs = dict(file.attrs)
        #: The probe's electrode of each column.
        self.electrodes = file["electrode"][:]
        #: `(start, stop)` in session seconds of what was not recorded. Values within `edge_ms` of one are left out.
        self.gaps = file["gaps_s"][:]

    def __len__(self) -> int:
        return self._file["signal"].shape[0]

    @property
    def time_s(self) -> h5py.Dataset:
        """Every sample's session seconds, on disk: to be searched and not loaded."""
        return self._file["time_s"]

    def times(self, samples: slice) -> np.ndarray:
        """Session seconds."""
        return self._file["time_s"][samples]

    def samples(self, samples: slice) -> np.ndarray:
        """Their numbers in the recording the signal was made from."""
        return self._file["sample"][samples]

    def stored(self, samples: slice) -> np.ndarray:
        """(samples, channels) as they stand in the file: 16-bit numbers, in steps of the attribute `scale_uv`."""
        return self._file["signal"][samples]

    def read(self, channels: slice | Iterable[int], samples: slice) -> np.ndarray:
        """(samples, channels) in microvolts, the channels by column and in the order asked for."""
        if not isinstance(channels, slice):
            # HDF5 takes a list only in order and without a repeat.
            channels, order = np.unique(np.asarray(list(channels), dtype=np.int64), return_inverse=True)
            stored = self._file["signal"][samples, channels][:, order]
        else:
            stored = self._file["signal"][samples, channels]
        return (stored * self.attrs["scale_uv"]).astype(np.float32)

    def close(self) -> None:
        self._file.close()

    def __enter__(self) -> Signal:
        return self

    def __exit__(self, *_fault) -> None:
        self.close()


def open_signal(path: Path, digest: str | None = None) -> Signal:
    """Open `path`. With `digest`, the whole file is read once first, and one that differs is `Damaged`: HDF5 may answer
    a damaged file with wrong values, or never."""
    if digest is not None and blake3_file(path) != digest:
        raise Damaged(f"{path.name} is not the file that was written: its digest differs")
    if not path.is_file():
        raise FileNotFoundError(path)
    try:
        file = h5py.File(path, "r")
    except OSError as error:
        if error.errno:
            raise
        raise Damaged(f"{path.name} cannot be read: {error}") from error
    if missing := [name for name in _DATASETS if name not in file]:
        file.close()
        raise Damaged(f"{path.name} is no signal of ours: it has no {', '.join(missing)}")
    return Signal(file)
