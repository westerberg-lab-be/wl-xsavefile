"""Layout 8's branch of the reader: layout 7's, and each probe's LFP and MUA (design spec
`2026-12-25-neural-signals-design.md` section 5). What there is of them is read with the session; a stretch of one is read
by `read_signal`, from the disk and no more than was asked for.

**Frozen once a layout 8 file is published**, as `v1.py` says."""

from __future__ import annotations

import dataclasses
import json
import math

import h5py
import numpy as np

from wl_xsavefile.nwb.read import (
    KindWrong, NwbSession, PartMissing, SignalAbsent, SignalInfo, SignalSamples, Table)
from wl_xsavefile.nwb.read_layouts import v4, v7
from wl_xsavefile.nwb.read_layouts.v1 import _first_at_or_after

LAYOUT = 8

SIGNALS = "/processing/wl_xsavefile/neural_signals"
GAPS = "/processing/wl_xsavefile/neural_signal_gaps"
ELECTRODES = "/general/extracellular_ephys/electrodes"
#: Where each kind of signal is, by its electrode group.
SERIES = {"lfp": "/processing/ecephys/LFP/{group}", "mua": "/processing/ecephys/MUA_{group}"}
DTYPE, UNIT = "int16", "volts"
#: The states of a signal the file has, by whether `reason` is empty; and those of one it lacks.
HELD = {"present": True, "partial": False}
LACKING = {"failed", "no_samples", "sites_differ", "not_placed", "stimulated"}

TABLES = {
    **v7.TABLES,
    SIGNALS: (
        {"group": "str", "signal": "str", "state": "str", "reason": "str", "series": "str", "sampling_rate_hz": "float",
         "edge_ms": "float", "early_ms": "float", "filters": "json", "reference": "str", "clock": "str",
         "clock_method": "str", "clock_reason": "str"},
        {},
    ),
    GAPS: ({"group": "str", "signal": "str", "start_s": "float", "stop_s": "float", "why": "str"}, {}),
    ELECTRODES: (
        {"location": "str", "group": "ref", "rel_x": "float", "rel_y": "float", "shank": "int", "electrode": "int",
         "target_area": "str", "assigned_area": "str", "assigned_area_source": "str", "group_name": "str",
         "lfp_label": "str", "lfp_interpolated": "bool", "mua_label": "str", "mua_interpolated": "bool"},
        {},
    ),
}
PUPIL_FORMS = v7.PUPIL_FORMS
#: The covered tables every layout 8 file holds.
ALWAYS = v7.ALWAYS | {SIGNALS, GAPS}

#: Samples read at a time, whole chunks of the file's.
_BLOCK_S = 60


def _taken(table: Table, rows) -> Table:
    return {name: values[rows] for name, values in table.items()}


@dataclasses.dataclass(frozen=True)
class Branch(v4.Branch):
    """Layout 7's reading, and the signals."""

    def _held(self, handle: h5py.File, named: str, where: str) -> Table:
        table = self._table(handle, named, where)
        if table is None:
            raise PartMissing(f"{named}: {where} is missing; layout {self.layout} requires it")
        return table

    def _signal_group(self, handle: h5py.File, named: str, where: str) -> h5py.Group:
        """The series at `where`, held to the layout without reading a sample."""
        group = handle.get(where)
        if not isinstance(group, h5py.Group):
            raise PartMissing(f"{named}: {where} is missing, which {SIGNALS} says is there")
        data, times, columns = (group.get(name) for name in ("data", "timestamps", "electrodes"))
        if not all(isinstance(part, h5py.Dataset) for part in (data, times, columns)):
            raise PartMissing(f"{named}: {where} lacks its data, its timestamps or its electrodes")
        unit = data.attrs.get("unit")
        unit = unit.decode() if isinstance(unit, bytes) else unit
        if (data.dtype.name != DTYPE or data.ndim != 2 or unit != UNIT or "conversion" not in data.attrs
                or times.dtype.name != "float64" or times.shape != data.shape[:1] or columns.shape != data.shape[1:]):
            raise KindWrong(f"{named}: {where} is {data.dtype.name} {list(data.shape)} in {unit!r} with "
                            f"{list(times.shape)} times and {list(columns.shape)} electrodes; layout {self.layout} has it "
                            f"{DTYPE} [n, c] in {UNIT!r}, with its conversion, n times in float64 and c electrodes")
        return group

    def read_signals(self, handle: h5py.File, named: str) -> dict[tuple[str, str], SignalInfo]:
        """What the file says of each probe's signals, and where they are."""
        rows, gaps = self._held(handle, named, SIGNALS), self._held(handle, named, GAPS)
        electrodes = self._table(handle, named, ELECTRODES)
        if electrodes is not None:
            del electrodes["group"]  # a reference into the file, which is closed; `group_name` says the same
        out = {}
        for k, (group, signal) in enumerate(zip(rows["group"].tolist(), rows["signal"].tolist())):
            said = {name: values[k].item() for name, values in rows.items()}
            said["filters"] = tuple(json.loads(said["filters"])) if said["filters"] else ()
            for name in ("sampling_rate_hz", "edge_ms", "early_ms"):
                said[name] = None if math.isnan(said[name]) else said[name]
            if signal not in SERIES or said["series"] not in ("", SERIES[signal].format(group=group)) or (
                    said["state"] not in {*HELD, *LACKING} or (said["state"] in HELD) != bool(said["series"])
                    or HELD.get(said["state"], not said["reason"]) != (not said["reason"])) or (group, signal) in out:
                raise PartMissing(f"{named}: {SIGNALS} row {k} ({group}, {signal}, {said['state']}, {said['series']!r}) is none "
                                  f"that layout {self.layout} has")
            n_samples, on = 0, np.empty(0, dtype=np.int64)
            if said["series"]:
                series = self._signal_group(handle, named, said["series"])
                n_samples, on = int(series["data"].shape[0]), series["electrodes"][()]
                known = 0 if electrodes is None else len(electrodes["group_name"])
                if len(on) and (on.min() < 0 or on.max() >= known or set(electrodes["group_name"][on]) != {group}):
                    raise PartMissing(f"{named}: {said['series']} names electrodes that are not rows of {group} in {ELECTRODES}")
            out[group, signal] = SignalInfo(
                **said, n_samples=n_samples, electrodes={} if electrodes is None else _taken(electrodes, on),
                gaps={name: gaps[name][(gaps["group"] == group) & (gaps["signal"] == signal)]
                      for name in ("start_s", "stop_s", "why")})
        return out

    def read_session(self, handle: h5py.File, named: str) -> NwbSession:
        signals = self.read_signals(handle, named)
        return dataclasses.replace(super().read_session(handle, named), signals=signals,
                                   signals_state="listed" if signals else "no_probe")

    def read_signal(self, handle: h5py.File, named: str, group: str, signal: str, channels, start_s: float | None,
                    stop_s: float | None) -> SignalSamples:
        """`read.read_signal`'s answer."""
        signals = self.read_signals(handle, named)
        info = signals.get((group, signal))
        if info is None:
            if not signals:
                raise SignalAbsent(named, group, signal, "no_probe", "the session recorded no probe")
            raise SignalAbsent(named, group, signal, "unknown_group", "the file's electrode groups are "
                               + ", ".join(dict.fromkeys(name for name, _signal in signals)))
        if not info.has_signal:
            raise SignalAbsent(named, group, signal, info.state, info.reason)
        series = handle[info.series]
        data, stamps = series["data"], series["timestamps"]
        n, width = data.shape
        columns = np.arange(width) if channels is None else np.asarray(channels)
        if columns.ndim != 1 or (columns.size and columns.dtype.kind not in "iu"):
            raise ValueError(f"channels are column numbers, 0 to {width - 1}, not {channels!r}")
        columns = columns.astype(np.int64)
        if columns.size and (columns.min() < 0 or columns.max() >= width):
            raise ValueError(f"channels are column numbers, 0 to {width - 1}, not {channels!r}")
        first = 0 if start_s is None else _first_at_or_after(stamps, n, start_s)
        last = n if stop_s is None else max(first, _first_at_or_after(stamps, n, stop_s))
        times = stamps[first:last]
        gaps = info.gaps
        met = np.ones(len(gaps["start_s"]), dtype=bool)
        if start_s is not None:
            met &= gaps["stop_s"] > start_s
        if stop_s is not None:
            met &= gaps["start_s"] < stop_s
        return SignalSamples(
            times=times, values=_microvolts(data, first, last, columns), gaps=_taken(gaps, met), layout=self.layout,
            electrodes=_taken(info.electrodes, columns))


def _microvolts(data: h5py.Dataset, first: int, last: int, columns: np.ndarray) -> np.ndarray:
    """Rows `first` to `last` of `columns`, in µV and in the order asked for. Of the file's chunks it opens only those
    that hold a column asked for, a minute at a time."""
    scale = float(data.attrs["conversion"]) * 1e6
    out = np.empty((last - first, len(columns)), dtype=np.float32)
    rows, wide = data.chunks or (last - first or 1, data.shape[1] or 1)
    step = rows * _BLOCK_S
    for chunk in np.unique(columns // wide).tolist():
        places = np.flatnonzero(columns // wide == chunk)
        low, high = int(columns[places].min()), int(columns[places].max()) + 1
        for start in range(first, last, step):
            stop = min(start + step, last)
            out[start - first:stop - first, places] = data[start:stop, low:high][:, columns[places] - low] * scale
    return out


BRANCH = Branch(LAYOUT, TABLES)
read_identity, read_session, read_series = BRANCH.read_identity, BRANCH.read_session, BRANCH.read_series
read_signal = BRANCH.read_signal
