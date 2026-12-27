"""One signal of one probe in one segment made and written for `ephys.Signal` (design spec
`2026-12-25-neural-signals-design.md` section 4), or the reason it was not.

No table is read here. `schema/ephys.py` gives what the database says of the probe, and stores what comes back."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from wl_xsavefile import __version__
from wl_xsavefile.ephys import chain, signals
from wl_xsavefile.ephys.chain import Labels, filtered
from wl_xsavefile.ephys.gaps import bridged, filled, held, shortest
from wl_xsavefile.ephys.params import LfpParams, MuaParams, PreprocessingApParams, PreprocessingLfParams
from wl_xsavefile.ephys.preprocessing import FAULTS, open_segment, words_of
from wl_xsavefile.ephys.reader import LfFileGone
from wl_xsavefile.ephys.signal_file import open_signal, write
from wl_xsavefile.ephys.signals import Kind, early_ms, kept_rate_hz, pieces, plan
from wl_xsavefile.ephys.spikeglx_probes import ap_meta_of
from wl_xsavefile.timebase.sync_wave import ClockMap

if TYPE_CHECKING:
    from spikeinterface.core import BaseRecording

#: The band of the recording each signal is made of.
BAND_OF: dict[Kind, str] = {"lfp": "lf", "mua": "ap"}

#: Samples that stand for what came before a file and after it (`gaps.held`). More than every filter reads beyond a
#: piece by the lab's parameters: 6500 for the LFP of a wide band, 4750 for the MUA. No more than that is read of them.
_HELD = 10_000


@dataclass(frozen=True)
class Times:
    """When a recording's samples were, in session time: `clock`, the probe's to the NI card's, or None for a system
    that is its own; then the system's `scale` to session time and the segment's `offset_s`."""

    clock: ClockMap | None
    scale: float
    offset_s: float

    def session_s(self, file_s: np.ndarray) -> np.ndarray:
        """Of seconds of the recording's file. An LF file's are the AP file's: they start together, on one clock."""
        return (file_s if self.clock is None else self.clock.to_ni(file_s)) / self.scale + self.offset_s


@dataclass(frozen=True)
class Made:
    """What `ephys.Signal` stores of a signal that was written. `gaps` is `(start, stop)` in session seconds."""

    digest: str
    n_bytes: int
    rate_hz: float
    n_samples: int
    scale_uv: float
    edge_ms: float
    early_ms: float
    gaps: list[tuple[float, float]]


def make(run: Path, system: str, stream: str | None, sites: Iterable[dict],
         filters: PreprocessingApParams | PreprocessingLfParams, channels: Mapping[int, tuple[str, bool]], kind: Kind,
         params: LfpParams | MuaParams, times: Times, path: Path, about: Mapping[str, str]) -> tuple[str, Made | None]:
    """`(problem, made)`: the signal `kind` of one probe in one segment, written to `path`, or why there is none.
    `channels` is each electrode's label and whether it is interpolated, as `ephys.Preprocessing` found them by
    `filters`. `about` goes into the file as it is.

    **Files that are gone raise,** those of this one band as well, which are a problem to the filters: they found them,
    so a session's folder that lacks one now is being freed or moved. So does every OSError."""
    try:
        raw = open_segment(run, system, stream, BAND_OF[kind], sites)
        gaps = filled(raw, shortest(raw.get_num_channels()))
        labels = _labels(raw, channels)
        recording = filtered(held(bridged(raw, gaps), _HELD), filters, labels)
    except FAULTS as exc:
        problem = words_of(exc, run, system, stream, "the signal was made")
        if isinstance(exc, LfFileGone) or not all(path.is_file() for path in _samples(run, stream, kind)):
            raise FileNotFoundError(problem) from exc
        return problem, None
    rate_hz = recording.get_sampling_frequency()
    kept = plan(raw.get_num_samples(), rate_hz, kind, params, gaps)
    if not len(kept.sample):
        return "no sample is clear of what the probe missed", None
    electrodes = recording.get_property("electrode")
    made_of = [*chain.steps(filters, raw.get_property("inter_sample_shift") is not None,
                            electrodes[labels.interpolated].tolist()), *signals.steps(rate_hz, kind, params)]
    of_held = replace(kept, sample=kept.sample + _HELD)
    digest = write(path, pieces(recording, kind, params, of_held), kept, lambda sample: times.session_s(sample / rate_hz),
                   electrodes,
                   {"kind": kind, "rate_hz": kept_rate_hz(rate_hz, kind, params), "source_rate_hz": rate_hz,
                    "early_ms": early_ms(kind, params), "filters": json.dumps(made_of),
                    "reference": filters.reference_mode, "version": __version__, **about})
    with open_signal(path) as signal:
        said = signal.attrs
        return "", Made(digest, path.stat().st_size, float(said["rate_hz"]), len(signal), float(said["scale_uv"]),
                        float(said["edge_ms"]), float(said["early_ms"]), [tuple(gap) for gap in signal.gaps.tolist()])


def _samples(run: Path, stream: str | None, kind: Kind) -> list[Path]:
    """The files of the probe's samples that `kind` may be made of: whichever its `.meta`s are there for."""
    if stream is None:
        return []
    ap_meta = ap_meta_of(run, stream)
    lf_meta = ap_meta.with_name(ap_meta.name.removesuffix("ap.meta") + "lf.meta")
    metas = (ap_meta, lf_meta) if kind == "lfp" else (ap_meta,)
    return [meta.with_suffix(".bin") for meta in metas if meta.is_file()]


def _labels(raw: BaseRecording, channels: Mapping[int, tuple[str, bool]]) -> Labels:
    found = [channels[electrode] for electrode in raw.get_property("electrode").tolist()]
    return Labels(raw.channel_ids.tolist(), [label for label, _ in found], [interpolated for _, interpolated in found])
