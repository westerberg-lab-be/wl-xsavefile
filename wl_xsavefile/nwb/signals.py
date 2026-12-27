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

from wl_xsavefile.ephys.signals import BAND_ORDER, LOWPASS_ORDER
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
