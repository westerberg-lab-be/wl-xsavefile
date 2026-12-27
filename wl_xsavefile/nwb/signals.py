"""Which stretch of which signal goes into an activation's file, or why none does (design spec
`2026-12-25-neural-signals-design.md` sections 5 and 9).

`ephys.Signal` makes the LFP and the MUA of each probe in each SpikeGLX file, on scratch. A data file holds the samples
inside its own runs, joined over the SpikeGLX files they lie in. No value is made up where there was none: samples are
missing there, their times jump, and `SignalPart.gaps` lists the stretch.

**No signal is ever held whole.** Finding the stretches reads a few of its times, and writing copies it a few seconds at
a time: a probe's eight hours are gigabytes."""

from __future__ import annotations

import inspect
import json
import re
from bisect import bisect_left
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from hdmf.backends.hdf5 import H5DataIO
from hdmf.data_utils import GenericDataChunkIterator
from pynwb import NWBFile
from pynwb.core import DynamicTable
from pynwb.ecephys import LFP, ElectricalSeries

from wl_xsavefile.ephys.signals import BAND_ORDER, LOWPASS_ORDER
from wl_xsavefile.nwb.columns import column
from wl_xsavefile.nwb.layout import IDENTITY_MODULE
from wl_xsavefile.nwb.probes import group_name
from wl_xsavefile.nwb.trim import BlockSet

KINDS = ("lfp", "mua")
#: Why a file has a signal or has none.
STATES = {
    "present": "the file has it",
    "failed": "it could not be made, and reason says why",
    "no_samples": "the probe recorded nothing inside the file's runs",
    "sites_differ": "the probe's sites changed inside the file's runs, or are not in the file's electrode table",
    "not_placed": "no insertion of the probe is known, so its channels were never looked at",
    "stimulated": "the probe stimulated, and the artifacts are not removed yet",
}
#: Why a stretch inside the file's runs has no samples.
GAPS = {
    "not_recorded": "the probe's samples were lost, or it was not recording yet, or no longer",
    "between_segments": "SpikeGLX was stopped and started again",
    "failed": "the signal could not be made of this SpikeGLX file, and the reason in neural_signals says why",
}
#: The worst first: what an electrode is called whose label is not the same in every SpikeGLX file.
_WORST = ("dead", "noise", "out", "good")


@dataclass(frozen=True)
class Found:
    """What `ephys.Signal` holds of one probe in one segment that overlaps the file's runs. With a `problem` there is no
    signal; else `path` is its file, whose blake3 is `digest`, and `labels` each electrode's label and whether it is
    interpolated. `start_s` and `stop_s` are the segment's."""

    segment: str
    start_s: float
    stop_s: float
    problem: str = ""
    stimulated: bool = False
    path: Path | None = None
    digest: str | None = None
    labels: Mapping[int, tuple[str, bool]] = field(default_factory=dict)


@dataclass(frozen=True)
class Piece:
    """The samples `part` of the signal file `path`, whose columns are taken in the order `columns`. One step of its
    numbers is `scale_uv`."""

    path: Path
    part: slice
    columns: tuple[int, ...]
    scale_uv: float


@dataclass(frozen=True)
class SignalPart:
    """One probe's `kind` in one file. Without `state` "present" there is no more than the `reason`."""

    kind: str
    probe: str  # its serial
    state: str
    reason: str = ""  # empty, or why there is none, or none of a part of it
    electrodes: tuple[int, ...] = ()  # of each column
    pieces: tuple[Piece, ...] = ()  # in the order of time
    gaps: tuple[tuple[float, float, str], ...] = ()  # start and stop in session seconds, and one of GAPS
    scale_uv: float | None = None
    n_samples: int = 0
    rate_hz: float | None = None
    edge_ms: float | None = None
    early_ms: float | None = None
    filters: tuple[dict, ...] = ()
    clock_method: str = ""
    clock_reason: str = ""
    labels: Mapping[int, tuple[str, bool]] = field(default_factory=dict)

    @property
    def reference(self) -> str:
        """What was taken from every channel: `common_median` or `none`, and empty without a signal."""
        if self.state != "present":
            return ""
        return "common_median" if any(step["kind"] == "common_median_reference" for step in self.filters) else "none"


def cut(times: Sequence[float], blocks: BlockSet) -> list[slice]:
    """Which of `times`, which only rise, fall inside each block: half-open, as `BlockSet.contains`. A block that holds
    none has no slice. `times` may be a dataset on disk, of which a few values are read."""
    found = []
    for start_s, stop_s in blocks.intervals:
        first = bisect_left(times, start_s)
        last = bisect_left(times, stop_s, lo=first)
        if last > first:
            found.append(slice(first, last))
    return found


def join(kind: str, probe: str, found: Iterable[Found], blocks: BlockSet, sites: Collection[int]) -> SignalPart:
    """The probe's signal over `found`, the segments in the order of time, inside `blocks`. `sites` are the electrodes
    that the file's table has of this probe.

    A segment without a signal is a gap where another has one. The columns are in the order of the first segment's."""
    from wl_xsavefile.ephys.signal_file import open_signal

    found = sorted(found, key=lambda one: one.start_s)
    problems = list(dict.fromkeys(one.problem for one in found if one.problem))
    reason = "; ".join(problems)
    pieces, used, gaps, abouts, spans = [], [], [], [], []
    electrodes: tuple[int, ...] = ()
    for one in found:
        if one.problem:
            gaps += [(*stretch, "failed") for stretch in blocks.clip(one.start_s, one.stop_s)]
            continue
        with open_signal(one.path, one.digest) as signal:
            gaps += [(*stretch, "not_recorded") for gap in signal.gaps.tolist() for stretch in blocks.clip(*gap)]
            parts = cut(signal.time_s, blocks)
            if not parts:
                continue
            columns = tuple(signal.electrodes.tolist())
            electrodes = electrodes or columns
            if set(columns) != set(electrodes):
                return SignalPart(kind, probe, "sites_differ", "the probe's sites changed inside this file's runs")
            order = tuple(columns.index(electrode) for electrode in electrodes)
            pieces += [Piece(one.path, part, order, float(signal.attrs["scale_uv"])) for part in parts]
            spans.append((float(signal.time_s[parts[0].start]), float(signal.time_s[parts[-1].stop - 1])))
            abouts.append(signal.attrs)
            used.append(one)
    if not pieces:
        if not problems:
            return SignalPart(kind, probe, "no_samples")
        every = all(one.stimulated for one in found if one.problem)
        return SignalPart(kind, probe, "stimulated" if every else "failed", reason)
    if not set(electrodes) <= set(sites):
        return SignalPart(kind, probe, "sites_differ", "the probe's sites are not in this file's electrode table")
    if any(before[1] >= after[0] for before, after in zip(spans, spans[1:])):
        return SignalPart(kind, probe, "failed", "two of its SpikeGLX files overlap in session time")
    steps = [filter_steps(kind, json.loads(about["parameters"]), about["clock_method"]) for about in abouts]
    rates = {float(about["rate_hz"]) for about in abouts}
    if any(step != steps[0] for step in steps) or len(rates) > 1:
        return SignalPart(kind, probe, "failed", "its SpikeGLX files were not all filtered alike")
    gaps += _unrecorded(found, blocks)
    # A probe is as well timed as the worst of its files.
    worst = [about for about in abouts if about["clock_method"] == "header"] or abouts[:1]
    return SignalPart(
        kind, probe, "present", reason, electrodes, tuple(pieces), tuple(sorted(gaps)),
        scale_uv=max(piece.scale_uv for piece in pieces),
        n_samples=sum(piece.part.stop - piece.part.start for piece in pieces), rate_hz=rates.pop(),
        edge_ms=max(float(about["edge_ms"]) for about in abouts),
        early_ms=max(float(about["early_ms"]) for about in abouts), filters=steps[0],
        clock_method=str(worst[0]["clock_method"]),
        clock_reason="; ".join(dict.fromkeys(str(about["clock_reason"]) for about in worst if about["clock_reason"])),
        labels=_labels(electrodes, used))


def _unrecorded(found: Sequence[Found], blocks: BlockSet) -> list[tuple[float, float, str]]:
    """The stretches inside `blocks` that no segment covers."""
    stretches = [(float("-inf"), found[0].start_s, "not_recorded")]
    stretches += [(before.stop_s, after.start_s, "between_segments") for before, after in zip(found, found[1:])]
    stretches.append((found[-1].stop_s, float("inf"), "not_recorded"))
    return [(*stretch, why) for start_s, stop_s, why in stretches if stop_s > start_s
            for stretch in blocks.clip(start_s, stop_s)]


def _labels(electrodes: Iterable[int], used: Sequence[Found]) -> dict[int, tuple[str, bool]]:
    return {electrode: (min((one.labels[electrode][0] for one in used), key=_WORST.index),
                        any(one.labels[electrode][1] for one in used)) for electrode in electrodes}


def filter_steps(kind: str, parameters: Mapping, clock_method: str) -> tuple[dict, ...]:
    """What was done to the recording to make the signal, in order, from the parameters its file states. A filter has its
    `design`, the `order` of one pass, its `corners_hz`, and `both_ways`: forward and backward, which delays nothing."""
    def a_filter(kind: str, order: int, *corners_hz: float) -> dict:
        return {"kind": kind, "design": "butterworth", "order": order, "corners_hz": [float(hz) for hz in corners_hz],
                "both_ways": True}

    # An Intan's channels are not aligned: its recording does not say when each was read.
    steps = [{"kind": "align_channels"}] if clock_method in ("wave", "header") else []
    if kind == "mua":
        steps.append(a_filter("high_pass", _highpass_order(), parameters["highpass_hz"]))
    steps.append({"kind": "interpolate_bad_channels"})
    if parameters["reference_mode"] == "global_cmr":
        steps.append({"kind": "common_median_reference"})
    if kind == "mua":
        steps += [a_filter("band_pass", BAND_ORDER, *parameters["mua_band_hz"]), {"kind": "rectify"}]
    steps += [a_filter("low_pass", LOWPASS_ORDER, parameters[f"{kind}_lowpass_hz"]), {"kind": "downsample"}]
    return tuple(steps)


def _highpass_order() -> int:
    """SpikeInterface's own, which `ephys/chain.py` leaves as it is."""
    from spikeinterface.preprocessing.filter import FilterRecording

    return inspect.signature(FilterRecording.__init__).parameters["filter_order"].default


#: From a folder at the root, or a drive of Windows, up to the last name. A name with a space in it is taken along.
_FOLDERS = re.compile(r"""(?<![^\s'"(=:,])(?:[A-Za-z]:)?[\\/](?:[^\\/\n]*[\\/])+""")
#: A person's own folder, whose name is theirs, also where the words end with it.
_HOME = re.compile(r"[\\/](?:Users|home)[\\/][^\\/\s]+")


def safe_words(words: str) -> str:
    """`words` without any folder of the machine that made them. Data files are shared."""
    return _FOLDERS.sub("", _HOME.sub("", words))


# -- into the file ----------------------------------------------------------------------------------------------------

#: How a signal's session times were worked out, by what its file on scratch calls it.
CLOCKS = {
    "wave": ("sync_wave", "by the 1 Hz wave that the probe and the NI card both recorded"),
    "header": ("file_header", "by the two files' common start and the rates in their headers, for want of that wave: it "
                              "may be a third of a second out after eight hours"),
    "rhs": ("same_as_system", "the Intan's own samples are the system's clock"),
}
_NAMES = {"lfp": "LFP", "mua": "MUA"}
_MADE = {
    "lfp": "The probe's local field potential.",
    "mua": ("The probe's multi-unit activity: the envelope of the spike band, which is the size of the signal in that "
            "band. It is never a count of spikes."),
}
_ONSETS = ("The filters run forward and backward, so they delay nothing, and they spread a sudden change backward as well "
           "as forward: an onset finer than early_ms needs the spikes or the raw data.")
_EDGES = ("Within edge_ms of where a recording starts or ends, a value is not to be trusted. Beside samples that were "
          "lost, values that near are left out.")

_SIGNAL_COLUMNS = (
    ("group", "The probe's electrode group."),
    ("signal", "lfp or mua."),
    ("state", "Whether the file has it: " + "; ".join(f"{state}: {means}" for state, means in STATES.items()) + "."),
    ("reason", "Why there is none, in words; or, with state present, why a SpikeGLX file gave none, a gap whose why is "
               "failed. Empty else."),
    ("series", "The path of its ElectricalSeries, or empty."),
    ("sampling_rate_hz", "Samples a second by the probe's own clock; NaN for none. Each sample's time is in the series' "
                         "timestamps, and they jump at a gap."),
    ("edge_ms", _EDGES + " NaN for none."),
    ("early_ms", "How long before a sudden step a tenth of its height is reached, in ms. " + _ONSETS + " NaN for none."),
    ("filters", "What was done to the recording, in order, as a JSON list: each step's kind; and of a filter its design, "
                "the order of one pass, corners_hz, and both_ways (run forward and backward, so without delay). "
                "downsample keeps one sample in n, to sampling_rate_hz, and is no filter. Empty for none."),
    ("reference", "common_median: the median over the probe's usable channels was taken from each. none: nothing was. "
                  "Empty for no signal."),
    ("clock", "session: the series' timestamps are this file's session time in seconds, the same as the trials' and the "
              "events'. Empty for no signal."),
    ("clock_method", "How they were worked out from the probe's own clock: " + "; ".join(
        f"{name}: {means}" for name, means in CLOCKS.values()) + ". Empty for no signal."),
    ("clock_reason", "Why not by the wave, in words, with file_header; empty else."),
)
_GAP_COLUMNS = (
    ("group", "The probe's electrode group."),
    ("signal", "lfp or mua."),
    ("start_s", "Where the stretch that is missing starts, in session seconds."),
    ("stop_s", "Where it stops. Beside samples that were lost, those within the signal's edge_ms of either end are left "
               "out too."),
    ("why", "Why it has none: " + "; ".join(f"{why}: {means}" for why, means in GAPS.items()) + "."),
)
#: Bytes of a series read, scaled and compressed at a time.
_BUFFER_BYTES = 32 * 1024 * 1024
_CHUNK_CHANNELS = 32
#: Timestamps in one chunk: 128 KB, of which a search for a time reads one after another.
_CHUNK_TIMES = 16 * 1024


class _Joined(GenericDataChunkIterator):
    """A part's pieces end to end, read from their files as they are written: its times, or its stored numbers."""

    def __init__(self, part: SignalPart, times: bool, chunk_shape: tuple[int, ...]):
        self._part, self._times = part, times
        self._starts = np.cumsum([0, *(piece.part.stop - piece.part.start for piece in part.pieces)])
        row_bytes = 8 if times else 2 * len(part.electrodes)
        rows = max(1, _BUFFER_BYTES // (row_bytes * chunk_shape[0])) * chunk_shape[0]
        super().__init__(buffer_shape=(min(rows, part.n_samples), *self._get_maxshape()[1:]), chunk_shape=chunk_shape)

    def _get_maxshape(self) -> tuple[int, ...]:
        return (self._part.n_samples,) if self._times else (self._part.n_samples, len(self._part.electrodes))

    def _get_dtype(self) -> np.dtype:
        return np.dtype(np.float64 if self._times else np.int16)

    def _get_data(self, selection: tuple[slice, ...]) -> np.ndarray:
        from wl_xsavefile.ephys.signal_file import open_signal

        first, stop = selection[0].start, selection[0].stop
        out = []
        for piece, start, end in zip(self._part.pieces, self._starts[:-1].tolist(), self._starts[1:].tolist()):
            if start >= stop or end <= first:
                continue
            wanted = slice(piece.part.start + max(first - start, 0), piece.part.start + min(stop, end) - start)
            with open_signal(piece.path) as signal:
                if self._times:
                    out.append(signal.times(wanted))
                    continue
                stored = signal.stored(wanted)[:, piece.columns]
            if piece.scale_uv != self._part.scale_uv:
                stored = np.rint(stored * (piece.scale_uv / self._part.scale_uv)).astype(np.int16)
            out.append(stored[:, selection[1]])
        return np.concatenate(out)


def _series(nwb: NWBFile, part: SignalPart, name: str, rows: Mapping[int, int]) -> ElectricalSeries:
    """The ElectricalSeries of a part that is present. `rows` is each electrode's row in the file's table."""
    chunk = (min(round(part.rate_hz), part.n_samples), min(_CHUNK_CHANNELS, len(part.electrodes)))
    data, times = _Joined(part, False, chunk), _Joined(part, True, (min(_CHUNK_TIMES, part.n_samples),))
    packed = {"compression": "gzip", "compression_opts": 4, "shuffle": True}
    return ElectricalSeries(
        name=name, description=f"{_MADE[part.kind]} {_ONSETS} /processing/{IDENTITY_MODULE}/neural_signals says more of "
                               "it, and neural_signal_gaps beside that where it has no samples.",
        data=H5DataIO(data, **packed), timestamps=H5DataIO(times, **packed), conversion=part.scale_uv * 1e-6,
        electrodes=nwb.create_electrode_table_region([rows[electrode] for electrode in part.electrodes],
                                                     "The electrode of each column."),
        filtering=filtering_words(part.filters))


def filtering_words(steps: Iterable[Mapping]) -> str:
    """`filter_steps`' answer in words."""
    said = {"align_channels": "the channels aligned in time", "interpolate_bad_channels": "bad channels interpolated",
            "common_median_reference": "the probe's median taken away", "rectify": "rectified",
            "downsample": "downsampled"}
    return ", ".join(said.get(step["kind"]) or (
        f"{step['kind'].replace('_', '-')} {'-'.join(f'{hz:g}' for hz in step['corners_hz'])} Hz (Butterworth, order "
        f"{step['order']}, forward and backward)") for step in steps)


def add_signals(nwb: NWBFile, probes: Iterable[dict], signals: Iterable[SignalPart]) -> None:
    """Each present signal's series in `processing/ecephys`, and the two tables that say what there is and is not of
    each probe, which a file of a session without a probe has too, empty. `probes` and `signals` are
    `gather.Gathered`'s, and `probes.add_probes` has run."""
    groups = {probe["serial"]: group_name(probe) for probe in probes}
    signals = list(signals)
    rows: dict[str, dict[int, int]] = {}
    if any(part.state == "present" for part in signals):
        for row, (group, electrode) in enumerate(zip(nwb.electrodes["group_name"].data,
                                                     nwb.electrodes["electrode"].data, strict=True)):
            rows.setdefault(group, {})[electrode] = row
        module = nwb.create_processing_module(
            name="ecephys", description="Each probe's LFP and MUA, as wl-xsavefile's own filters give them.")
        if any(part.state == "present" and part.kind == "lfp" for part in signals):
            module.add(lfp := LFP(name="LFP"))
    listed, gaps = [], []
    for part in signals:
        group, path = groups[part.probe], ""
        if part.state == "present":
            name = group if part.kind == "lfp" else f"MUA_{group}"
            series = _series(nwb, part, name, rows[group])
            if part.kind == "lfp":
                lfp.add_electrical_series(series)
            else:
                module.add(series)
            path = f"/processing/ecephys/{'LFP/' if part.kind == 'lfp' else ''}{name}"
            gaps += [(group, part.kind, float(start_s), float(stop_s), why) for start_s, stop_s, why in part.gaps]
        there = part.state == "present"
        listed.append((
            group, part.kind, part.state, part.reason, path,
            *(float(value) if there else np.nan for value in (part.rate_hz, part.edge_ms, part.early_ms)),
            json.dumps(part.filters) if there else "", part.reference, "session" if there else "",
            CLOCKS[part.clock_method][0] if there else "", part.clock_reason))
    identity = nwb.processing[IDENTITY_MODULE]
    for name, description, columns, found in (
            ("neural_signals", "The LFP and the MUA of each of the file's probes: whether the file has it, how it was "
                               "made, or why there is none. Without a row, the session recorded no probe.",
             _SIGNAL_COLUMNS, listed),
            ("neural_signal_gaps", "Each stretch inside the file's runs in which a signal the file has holds no sample. No "
                                   "value was made up for it. The time between two of the file's runs is in no table: the "
                                   "file holds nothing of it.", _GAP_COLUMNS, gaps)):
        identity.add(DynamicTable(name=name, description=description, columns=[
            column(title, means, [row[k] for row in found]) for k, (title, means) in enumerate(columns)]))


def absences(probes: Iterable[dict], signals: Iterable[SignalPart]) -> list[str]:
    """The notes of a file's description on the signals it lacks, or lacks a part of. That a probe has no insertion is a
    note already (`gather._probes`)."""
    groups = {probe["serial"]: group_name(probe) for probe in probes}
    notes = []
    for part in signals:
        if part.state == "present" and part.reason:
            notes.append(f"{groups[part.probe]}'s {_NAMES[part.kind]} lacks a part: {part.reason}")
        elif part.state not in ("present", "not_placed"):
            notes.append(f"{groups[part.probe]} has no {_NAMES[part.kind]} in this file: "
                         f"{part.reason or STATES[part.state]}")
    return notes
