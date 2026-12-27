"""Which stretch of which signal goes into an activation's file, or why none does (design spec
`2026-12-25-neural-signals-design.md` sections 5 and 9).

`ephys.Signal` makes the LFP and the MUA of each probe in each SpikeGLX file, on scratch. A data file holds the samples
inside its own runs, joined over the SpikeGLX files they lie in. No value is made up where there was none: samples are
missing there, their times jump, and `SignalPart.gaps` lists the stretch.

**No signal is ever held whole.** Finding the stretches reads a few of its times, and writing copies it a few seconds at
a time: a probe's eight hours are gigabytes."""

from __future__ import annotations

import json
import re
from bisect import bisect_left
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from hdmf.backends.hdf5 import H5DataIO
from hdmf.data_utils import GenericDataChunkIterator
from pynwb import NWBFile
from pynwb.core import DynamicTable
from pynwb.ecephys import LFP, ElectricalSeries

from wl_xsavefile.nwb.columns import column
from wl_xsavefile.nwb.layout import IDENTITY_MODULE
from wl_xsavefile.nwb.probes import group_name
from wl_xsavefile.nwb.trim import BlockSet

KINDS = ("lfp", "mua")
#: Whether a file has a signal, and why it has none. It has one in the first two (`SignalPart.has_signal`).
STATES = {
    "present": "the file has it, and no part of it failed",
    "partial": "the file has it, but one or more of the probe's SpikeGLX files gave none, and reason says why",
    "failed": "it could not be made, and reason says why",
    "no_samples": "nothing inside the file's runs was recorded of the probe at this insertion, and reason says why",
    "sites_differ": "the probe's sites changed inside the file's runs, or are not in the file's electrode table",
    "not_placed": "no insertion of the probe, or none of its sites, is known, so its channels were never looked at",
    "stimulated": "the probe stimulated, and the artifacts are not removed yet",
}
#: Why a stretch inside the file's runs has no samples.
GAPS = {
    "not_recorded": "the probe's samples were lost, or it was not recording yet, or no longer, or a SpikeGLX file had "
                    "other probes and not this one",
    "between_segments": "SpikeGLX was stopped and started again",
    "failed": "the signal could not be made of this SpikeGLX file, and the reason in neural_signals says why",
    "not_inserted": "the probe was not at this insertion during this run",
    "position_uncertain": "the probe was put in, moved or taken out during this run, so which part belongs to this "
                          "insertion is not known",
}
#: What a gap of more than one cause says: the first of these that is in it. A file that failed comes first, since the
#: state `partial` points to it; and a restart says more than samples lost beside it.
GAPS_FIRST = ("failed", "not_inserted", "position_uncertain", "between_segments", "not_recorded")
#: The worst first: what an electrode is called whose label is not the same in every SpikeGLX file.
_WORST = ("dead", "noise", "out", "good")


@dataclass(frozen=True)
class Found:
    """What `ephys.Signal` holds of one probe in one segment that overlaps the file's runs. With a `problem` there is no
    signal; else `path` is its file, whose blake3 is `digest`, and `labels` each electrode's label and whether it is
    interpolated. Not `recorded`: the segment has other probes, and not this one. `start_s` and `stop_s` are the
    segment's."""

    segment: str
    start_s: float
    stop_s: float
    problem: str = ""
    recorded: bool = True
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
    """One probe's `kind` in one file. Without a signal (`has_signal`) there is no more than the `reason`."""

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
    reference: str = ""
    clock_method: str = ""
    clock_reason: str = ""
    labels: Mapping[int, tuple[str, bool]] = field(default_factory=dict)

    @property
    def has_signal(self) -> bool:
        """Whether the file has it, whole or a part of it."""
        return self.state in ("present", "partial")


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


def join(kind: str, probe: str, found: Iterable[Found], blocks: BlockSet, sites: Collection[int],
         own: BlockSet | None = None, away: Iterable[tuple[float, float, str]] = (), nowhere: str = "") -> SignalPart:
    """The probe's signal over `found`, the segments, inside `blocks`, the file's runs. `sites` are the electrodes that
    the file's table has of this probe.

    **Only what lies in `own` is the insertion's**, the time the probe was at it (None: all of it). What was recorded
    outside is left out, and a segment wholly outside has no say in anything. `away` are the stretches of the runs that
    are not in `own`, and why, and `nowhere` why there is no `own` in the runs at all, in words.

    A segment without a signal is a gap where another has one. The columns are in the order of the first segment's.
    `gaps` are all the stretches of `blocks` without a value (`_empty`)."""
    from wl_xsavefile.ephys.signal_file import open_signal

    found = sorted(found, key=lambda one: one.start_s)
    # Between two files that both have the probe, SpikeGLX was stopped. A file between them without it recorded others.
    causes = [*away, *((before.stop_s, after.start_s, "between_segments") for before, after in zip(found, found[1:])
                       if before.recorded and after.recorded)]
    its = blocks if own is None else BlockSet(tuple(part for block in own.intervals for part in blocks.clip(*block)))
    found = [one for one in found if one.recorded and its.clip(one.start_s, one.stop_s)]
    if not its.intervals:
        return SignalPart(kind, probe, "no_samples",
                          nowhere or "the probe was not at this insertion during the file's runs")
    problems = list(dict.fromkeys(one.problem for one in found if one.problem))
    reason = "; ".join(problems)
    pieces, used, abouts, spans = [], [], [], []
    held = []  # the first and last time of each run of values
    electrodes: tuple[int, ...] = ()
    for one in found:
        if one.problem:
            causes += [(start_s, stop_s, "failed") for start_s, stop_s in its.clip(one.start_s, one.stop_s)]
            continue
        with open_signal(one.path, one.digest) as signal:
            lost = signal.gaps.tolist()
            parts = cut(signal.time_s, its)
            if not parts:
                continue
            columns = tuple(signal.electrodes.tolist())
            electrodes = electrodes or columns
            if set(columns) != set(electrodes):
                return SignalPart(kind, probe, "sites_differ", "the probe's sites changed inside this file's runs")
            order = tuple(columns.index(electrode) for electrode in electrodes)
            pieces += [Piece(one.path, part, order, float(signal.attrs["scale_uv"])) for part in parts]
            held += [run for part in parts for run in _runs(signal.time_s, part, lost)]
            spans.append((float(signal.time_s[parts[0].start]), float(signal.time_s[parts[-1].stop - 1])))
            abouts.append(signal.attrs)
            used.append(one)
    if not pieces:
        if not problems:
            return SignalPart(kind, probe, "no_samples",
                              "the probe recorded nothing inside the file's runs while it was at this insertion")
        every = all(one.stimulated for one in found if one.problem)
        return SignalPart(kind, probe, "stimulated" if every else "failed", reason)
    if not set(electrodes) <= set(sites):
        return SignalPart(kind, probe, "sites_differ", "the probe's sites are not in this file's electrode table")
    if any(before[1] >= after[0] for before, after in zip(spans, spans[1:])):
        return SignalPart(kind, probe, "failed", "two of its SpikeGLX files overlap in session time")
    filters = _filters(abouts)
    rates = [float(about["rate_hz"]) for about in abouts]
    if filters is None or any(abs(rate - rates[0]) > _ALIKE * rates[0] for rate in rates):
        return SignalPart(kind, probe, "failed", "its SpikeGLX files were not all filtered alike")
    gaps = _empty(held, causes, blocks, 1 / rates[0])
    return SignalPart(
        kind, probe, "partial" if problems else "present", reason, electrodes, tuple(pieces), tuple(gaps),
        scale_uv=max(piece.scale_uv for piece in pieces),
        n_samples=sum(piece.part.stop - piece.part.start for piece in pieces), rate_hz=rates[0],
        edge_ms=max(float(about["edge_ms"]) for about in abouts),
        early_ms=max(float(about["early_ms"]) for about in abouts), filters=filters,
        reference=str(abouts[0]["reference"]), **_clock(abouts, spans), labels=_labels(electrodes, used))


#: How far the rates of a probe's files may be apart, as a part of them. A new calibration moves one by millionths.
_ALIKE = 1e-3


def _clock(abouts: Sequence[Mapping], spans: Sequence[tuple[float, float]]) -> dict[str, str]:
    """A probe is as well timed as the worst of its files. Where only some are timed by their headers, the words name the
    session seconds of those (`spans`, of each file)."""
    late = [(about, span) for about, span in zip(abouts, spans) if about["clock_method"] == "header"]
    if not late:
        return {"clock_method": str(abouts[0]["clock_method"]), "clock_reason": str(abouts[0]["clock_reason"])}
    said = [("" if len(late) == len(abouts) else f"from {first:.1f} to {last:.1f} s: ") + str(about["clock_reason"])
            for about, (first, last) in late]
    return {"clock_method": "header", "clock_reason": "; ".join(dict.fromkeys(said))}


def _runs(times: Sequence[float], part: slice, lost: Iterable[Sequence[float]]) -> Iterator[tuple[float, float]]:
    """The first and the last time of each stretch of `part` with nothing `lost` in it."""
    first = part.start
    for start_s, _stop_s in lost:
        after = bisect_left(times, start_s, lo=first, hi=part.stop)
        if first < after < part.stop:
            yield float(times[first]), float(times[after - 1])
            first = after
    yield float(times[first]), float(times[part.stop - 1])


#: How much longer than its period, as a part of it, the distance of two values is at least where one is missing between
#: them. A probe's clock is off by far less, and so is what a time loses in rounding.
_LONGER = 1e-3


def _empty(held: Sequence[tuple[float, float]], causes: Sequence[tuple[float, float, str]], blocks: BlockSet,
           period_s: float) -> list[tuple[float, float, str]]:
    """The stretches of `blocks` without a value, and why: from a period after the last value to the next one, or to the
    block's edge where there is none. `held` are the runs of values, in the order of time.

    So it has what was left out within `edge_ms` of samples that were lost too, and what was lost on both sides of too
    little to keep is one stretch. Of several causes it says the first of `GAPS_FIRST`, and without one `not_recorded`."""
    firsts = [first for first, _last in held]
    starts, stops = (np.array([cause[side] for cause in causes]) for side in (0, 1))
    whys = np.array([cause[2] for cause in causes])
    out = []
    for block_start, block_stop in blocks.intervals:
        inside = held[bisect_left(firsts, block_start):bisect_left(firsts, block_stop)]
        # The first value may come up to a period after the block's start, and the last up to one before its stop.
        begins = [block_start, *(last + period_s for _first, last in inside)]
        ends = [*(first for first, _last in inside), block_stop]
        for k, (start_s, stop_s) in enumerate(zip(begins, ends)):
            if stop_s - start_s > (_LONGER if k else 1 + _LONGER) * period_s:
                met = set(whys[(starts < stop_s) & (stops > start_s)].tolist())
                out.append((start_s, stop_s, next((why for why in GAPS_FIRST if why in met), "not_recorded")))
    return out


def _labels(electrodes: Iterable[int], used: Sequence[Found]) -> dict[int, tuple[str, bool]]:
    return {electrode: (min((one.labels[electrode][0] for one in used), key=_WORST.index),
                        any(one.labels[electrode][1] for one in used)) for electrode in electrodes}


def _filters(abouts: Sequence[Mapping]) -> tuple[dict, ...] | None:
    """What was done to all of a probe's files, as each says it (`ephys/chain.py::steps`, `ephys/signals.py::steps`), or
    None if it was not the same. Which channels were made of their neighbours may differ: all of them are named."""
    said = [json.loads(about["filters"]) for about in abouts]
    if any([step for step in steps if step["kind"] != "interpolate"]
           != [step for step in said[0] if step["kind"] != "interpolate"] for steps in said):
        return None
    made = {electrode for steps in said for step in steps if step["kind"] == "interpolate"
            for electrode in step["electrodes"]}
    fullest = max(said, key=len)
    return tuple({**step, "electrodes": sorted(made)} if step["kind"] == "interpolate" else step for step in fullest)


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
           "as forward: ripple of more than a hundredth of the step reaches back as far as edge_ms. So early_ms is not the "
           "limit of an onset: what shows within edge_ms before a change can be the filters' own, and a finer onset needs "
           "the spikes or the raw data.")
_EDGES = ("Within edge_ms of where a SpikeGLX file starts or ends, a value is not to be trusted. Beside samples that were "
          "lost, values that near are left out.")

_SIGNAL_COLUMNS = (
    ("group", "The probe's electrode group."),
    ("signal", "lfp or mua."),
    ("state", "Whether the file has it: " + "; ".join(f"{state}: {means}" for state, means in STATES.items()) + "."),
    ("reason", "Why there is none, in words; or, with state partial, why a SpikeGLX file gave none. That is a gap whose "
               "why is failed, unless what the file covers of the runs is shorter than one sampling period. Always empty "
               "with present."),
    ("series", "The path of its ElectricalSeries, or empty."),
    ("sampling_rate_hz", "Samples a second by the probe's own clock, as the first of its SpikeGLX files states it; NaN for "
                         "none. It is nominal: the rates of the probe's files may differ by a few millionths, and what "
                         "holds is each sample's time in the series' timestamps, which jump at a gap."),
    ("edge_ms", _EDGES + " NaN for none."),
    ("early_ms", "How long before a sudden step a tenth of its height is reached, in ms, and no more than that. " + _ONSETS
     + " NaN for none."),
    ("filters", "What was done to the recording, in order, as a JSON list of steps. Each has its kind. align: the "
                "channels, which are sampled one after another, were shifted to one time. highpass, bandpass, lowpass: a "
                "filter, with its family, the order of one pass, corners_hz, and both_ways (run forward and backward, so "
                "without delay). interpolate: electrodes, the probe's numbers of those whose signal was made of their "
                "neighbours', in any of its SpikeGLX files. reference: mode, as in the column reference. rectify: the "
                "absolute value. keep_one_in: n, one sample in so many was kept, which gives sampling_rate_hz. Empty for "
                "no signal."),
    ("reference", "global_cmr: the median over the probe's usable channels was taken from each. none: nothing was. "
                  "Empty for no signal."),
    ("clock", "session: the series' timestamps are this file's session time in seconds, the same as the trials' and the "
              "events'. Empty for no signal."),
    ("clock_method", "How they were worked out from the probe's own clock: " + "; ".join(
        f"{name}: {means}" for name, means in CLOCKS.values()) + ". Empty for no signal."),
    ("clock_reason", "Why not by the wave, in words, with file_header; empty else. Where only some of the probe's SpikeGLX "
                     "files are timed so, it names from which session second to which."),
)
_GAP_COLUMNS = (
    ("group", "The probe's electrode group."),
    ("signal", "lfp or mua."),
    ("start_s", "Where the stretch without a value starts, in session seconds: one sampling period after the last value "
                "before it, or where the file's run starts if there is none in it."),
    ("stop_s", "The time of the first value after it, or where the run stops if there is none in it. No value is from "
               "start_s up to stop_s, and every such stretch inside a run that is longer than one sampling period has a "
               "row. Beside samples that were lost, values are left out too, so the loss itself starts and ends up to "
               "edge_ms inside the row."),
    ("why", "Why it has none: " + "; ".join(f"{why}: {means}" for why, means in GAPS.items()) + ". A stretch "
            "of more than one cause has one row, which says the first of " + ", ".join(GAPS_FIRST) + "."),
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
    """The ElectricalSeries of a part that has a signal. `rows` is each electrode's row in the file's table."""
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
    """A signal's `filters` in words."""
    said = {"align": lambda step: "the channels aligned in time",
            "interpolate": lambda step: f"{len(step['electrodes'])} bad channel(s) interpolated",
            "reference": lambda step: "the median of the probe's usable channels taken from each",
            "rectify": lambda step: "rectified",
            "keep_one_in": lambda step: f"one sample in {step['n']} kept"}
    return ", ".join(said[step["kind"]](step) if step["kind"] in said else (
        f"{step['kind']} {'-'.join(f'{hz:g}' for hz in step['corners_hz'])} Hz ({step['family'].capitalize()}, order "
        f"{step['order']}, forward and backward)") for step in steps)


def add_signals(nwb: NWBFile, probes: Iterable[dict], signals: Iterable[SignalPart]) -> None:
    """Each present signal's series in `processing/ecephys`, and the two tables that say what there is and is not of
    each probe, which a file of a session without a probe has too, empty. `probes` and `signals` are
    `gather.Gathered`'s, and `probes.add_probes` has run."""
    groups = {probe["serial"]: group_name(probe) for probe in probes}
    signals = list(signals)
    rows: dict[str, dict[int, int]] = {}
    if any(part.has_signal for part in signals):
        for row, (group, electrode) in enumerate(zip(nwb.electrodes["group_name"].data,
                                                     nwb.electrodes["electrode"].data, strict=True)):
            rows.setdefault(group, {})[electrode] = row
        module = nwb.create_processing_module(
            name="ecephys", description="Each probe's LFP and MUA, as wl-xsavefile's own filters give them.")
        if any(part.has_signal and part.kind == "lfp" for part in signals):
            module.add(lfp := LFP(name="LFP"))
    listed, gaps = [], []
    for part in signals:
        group, path = groups[part.probe], ""
        if part.has_signal:
            name = group if part.kind == "lfp" else f"MUA_{group}"
            series = _series(nwb, part, name, rows[group])
            if part.kind == "lfp":
                lfp.add_electrical_series(series)
            else:
                module.add(series)
            path = f"/processing/ecephys/{'LFP/' if part.kind == 'lfp' else ''}{name}"
            gaps += [(group, part.kind, float(start_s), float(stop_s), why) for start_s, stop_s, why in part.gaps]
        there = part.has_signal
        listed.append((
            group, part.kind, part.state, part.reason, path,
            *(float(value) if there else np.nan for value in (part.rate_hz, part.edge_ms, part.early_ms)),
            json.dumps(part.filters) if there else "", part.reference, "session" if there else "",
            CLOCKS[part.clock_method][0] if there else "", part.clock_reason))
    identity = nwb.processing[IDENTITY_MODULE]
    for name, description, columns, found in (
            ("neural_signals", "The LFP and the MUA of each of the file's probes: whether the file has it, how it was "
                               "made, or why there is none. A signal is only there while the probe was at its group's "
                               "insertion. Without a row, the session recorded no probe.",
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
        if part.state == "partial":
            notes.append(f"{groups[part.probe]}'s {_NAMES[part.kind]} lacks a part: {part.reason}")
        elif part.state not in ("present", "not_placed"):
            notes.append(f"{groups[part.probe]} has no {_NAMES[part.kind]} in this file: "
                         f"{part.reason or STATES[part.state]}")
    return notes
