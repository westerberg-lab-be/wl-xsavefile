"""LFP and MUA of one recording, in numbers and no file (design spec `2026-12-25-neural-signals-design.md` section 4).

LFP is a low-pass at 200 Hz. MUA is the band from 500 to 5000 Hz, its absolute value, and a low-pass at 400 Hz. Both
are then thinned to one sample in n. Every filter is a Butterworth run forward and backward, so it adds no delay, and
spreads a sudden change backward as well as forward: `early_ms` and `edge_ms` say how far.

**The samples stay the recording's own.** The kept ones are those whose number is a multiple of n, counted from the
file's first, and no value is made up for a time in between. So how the work is cut into pieces changes nothing: each
is read with a margin that the filters forget within."""

from __future__ import annotations

import os
from collections import deque
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Literal

import numpy as np
from scipy.signal import butter, sosfiltfilt

from wl_xsavefile.ephys.chain import butterworth
from wl_xsavefile.ephys.params import LfpParams, MuaParams

if TYPE_CHECKING:
    from spikeinterface.core import BaseRecording

Kind = Literal["lfp", "mua"]

#: The orders, each of one pass of the two.
LOWPASS_ORDER, BAND_ORDER = 4, 3
#: Periods of the lowest corner read on each side of a piece. What is left there of anything before them is 1e-10.
_MARGIN_PERIODS = 10
#: Values, over all channels, that a piece is long: 46 MB as they are read. The chain and the filters take ten times that
#: for each piece at work, and larger ones are no faster.
_PIECE_VALUES = 12_000_000
#: Channels filtered together, which keeps the 64-bit copy small.
_TOGETHER = 32
#: Two ways of cutting the work into pieces differ by up to 0.008 uV in the MUA, through the median and the margins of
#: the chain (`ephys/chain.py`), and its noise is of the order of 1 uV. A finer step would tell nothing more.
_FINEST_UV = 0.02
_WORKERS = min(4, os.cpu_count() or 1)
#: The rate the filters' reach is worked out at.
_FINE_HZ = 30_000.0
#: What counts as reached early, and as settled, as a share of a step.
_EARLY, _SETTLED = 0.1, 0.01


@dataclass(frozen=True)
class Kept:
    """Which samples of a recording a signal keeps: `sample`, their numbers in it; `gaps`, the runs `[first, last)`
    that were not recorded; and `edge_ms`, how far from those nothing is kept, and how far from the file's two ends a
    value is not to be trusted, though it is there."""

    sample: np.ndarray
    gaps: np.ndarray
    edge_ms: float


def plan(n_samples: int, rate_hz: float, kind: Kind, params: LfpParams | MuaParams, gaps: np.ndarray) -> Kept:
    """What is kept of a recording of `n_samples` at `rate_hz` in which `gaps` (`gaps.filled`'s) were not recorded."""
    every = _every(rate_hz, kind, params)
    edge = edge_ms(kind, params)
    reach = int(np.floor(edge / 1000 * rate_hz))
    kept = np.ones(-(-n_samples // every), dtype=bool)
    for first, last in np.asarray(gaps).tolist():
        # The multiples of `every` from `first - reach` up to `last - 1 + reach`.
        kept[max(-(-(first - reach) // every), 0):(last - 1 + reach) // every + 1] = False
    return Kept(np.flatnonzero(kept).astype(np.int64) * every, np.asarray(gaps, dtype=np.int64).reshape(-1, 2), edge)


def kept_rate_hz(rate_hz: float, kind: Kind, params: LfpParams | MuaParams) -> float:
    """What is left of `rate_hz`: a whole part of it, the nearest to what `params` ask for."""
    return rate_hz / _every(rate_hz, kind, params)


def _every(rate_hz: float, kind: Kind, params: LfpParams | MuaParams) -> int:
    return max(1, round(rate_hz / (params.lfp_rate_hz if kind == "lfp" else params.mua_rate_hz)))


def pieces(recording: BaseRecording, kind: Kind, params: LfpParams | MuaParams, kept: Kept, *,
           piece_s: float | None = None, workers: int | None = None) -> Iterator[tuple[slice, np.ndarray]]:
    """The signal at `kept.sample`, a piece at a time and in order: which of them, and their values, (samples, channels)
    in float32 microvolts. `recording` is `ephys.filtered_recording`'s, with a line across its gaps (`gaps.bridged`).

    The pieces are `piece_s` long, by default as long as `_PIECE_VALUES` makes them, and `workers` of them, by default
    `_WORKERS`, are worked on at once."""
    workers = workers or _WORKERS
    rate_hz, n_samples = recording.get_sampling_frequency(), recording.get_num_samples()
    length = max(1, round(piece_s * rate_hz) if piece_s else _PIECE_VALUES // recording.get_num_channels())
    margin = round(_margin_s(kind, params) * rate_hz)
    filters = _filters(kind, params, rate_hz)
    borders = np.searchsorted(kept.sample, np.arange(0, n_samples + length, length))

    def one(a: int, b: int) -> np.ndarray:
        # From the first sample wanted to the last, which a gap may put far inside the piece.
        first, last = max(int(kept.sample[a]) - margin, 0), min(int(kept.sample[b - 1]) + 1 + margin, n_samples)
        traces = recording.get_traces(start_frame=first, end_frame=last)
        at, made = kept.sample[a:b] - first, np.empty((b - a, traces.shape[1]), dtype=np.float32)
        for some in range(0, traces.shape[1], _TOGETHER):
            made[:, some:some + _TOGETHER] = _filtered(
                traces[:, some:some + _TOGETHER].T.astype(np.float64), filters)[:, at].T
        return made

    parts = [(int(a), int(b)) for a, b in zip(borders[:-1], borders[1:], strict=True) if b > a]
    with ThreadPoolExecutor(workers) as pool:
        waiting: deque = deque()
        try:
            for part in parts:
                waiting.append((part, pool.submit(one, *part)))
                if len(waiting) == workers:
                    (a, b), made = waiting.popleft()
                    yield slice(a, b), made.result()
            while waiting:
                (a, b), made = waiting.popleft()
                yield slice(a, b), made.result()
        finally:
            for _part, made in waiting:
                made.cancel()


def steps(rate_hz: float, kind: Kind, params: LfpParams | MuaParams) -> list[dict]:
    """What `pieces` does to a recording at `rate_hz`, in its order, as `chain.steps` tells of what came before."""
    lowpass = butterworth("lowpass", LOWPASS_ORDER, params.lfp_lowpass_hz if kind == "lfp" else params.mua_lowpass_hz)
    made = [] if kind == "lfp" else [butterworth("bandpass", BAND_ORDER, *params.mua_band_hz), {"kind": "rectify"}]
    return [*made, lowpass, {"kind": "keep_one_in", "n": _every(rate_hz, kind, params)}]


def step_uv(peak_uv: float) -> float:
    """Microvolts in one step of the 16-bit numbers a signal is stored in, where no value is farther from nought than
    `peak_uv`: as small as holds that, and not under `_FINEST_UV`."""
    return max(float(peak_uv) / 32767, _FINEST_UV)


def edge_ms(kind: Kind, params: LfpParams | MuaParams) -> float:
    """How far a start, an end or a gap reaches into the values: beyond it a sudden step is settled to 1% of its
    height."""
    return _reach(kind, params)[1]


def early_ms(kind: Kind, params: LfpParams | MuaParams) -> float:
    """How long before a sudden step a tenth of its height is reached."""
    return _reach(kind, params)[0]


@lru_cache
def _reach(kind: Kind, params: LfpParams | MuaParams) -> tuple[float, float]:
    """`(early_ms, edge_ms)`, from the filters as they are built. For the MUA the step is noise that sets in, as many
    spikes together are: the band-pass spreads it before the low-pass does, and the mean height it gives at a moment is
    the root of the share of its response's energy that has come in by then."""
    half = round(_margin_s(kind, params) * _FINE_HZ)
    step = (np.arange(2 * half + 1) >= half).astype(float)
    filters = _filters(kind, params, _FINE_HZ)
    if kind == "lfp":
        height = _filtered(step, filters)
    else:
        band, lowpass = filters
        response = sosfiltfilt(band, np.eye(1, 2 * half + 1, half)[0])
        come_in = np.cumsum(response ** 2)
        height = sosfiltfilt(lowpass, np.sqrt(come_in / come_in[-1]))
    ms = (np.arange(2 * half + 1) - half) / _FINE_HZ * 1000
    k = int(np.argmax(height >= _EARLY))
    early = float(np.interp(_EARLY, height[k - 1:k + 1], ms[k - 1:k + 1]))
    return -early, float(np.abs(ms[np.abs(height - step) > _SETTLED]).max())


def _margin_s(kind: Kind, params: LfpParams | MuaParams) -> float:
    return _MARGIN_PERIODS / (params.lfp_lowpass_hz if kind == "lfp" else min(params.mua_lowpass_hz,
                                                                             params.mua_band_hz[0]))


def _filters(kind: Kind, params: LfpParams | MuaParams, rate_hz: float) -> list[np.ndarray]:
    """The low-pass of an LFP, or the band-pass and the low-pass of an MUA."""
    if kind == "lfp":
        return [butter(LOWPASS_ORDER, params.lfp_lowpass_hz, fs=rate_hz, output="sos")]
    return [butter(BAND_ORDER, params.mua_band_hz, "bandpass", fs=rate_hz, output="sos"),
            butter(LOWPASS_ORDER, params.mua_lowpass_hz, fs=rate_hz, output="sos")]


def _filtered(traces: np.ndarray, filters: list[np.ndarray]) -> np.ndarray:
    """Along the last axis. In 64 bits: a corner far below the rate takes more than 32 have."""
    for before, sos in enumerate(filters):
        traces = sosfiltfilt(sos, np.abs(traces) if before else traces)
    return traces
