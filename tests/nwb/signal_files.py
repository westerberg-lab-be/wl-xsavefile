"""Signal files as `ephys.Signal` leaves them on scratch, small, with values that tell the probe, the electrode and the
time of each: for what copies them."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from wl_xsavefile.ephys import chain, signals
from wl_xsavefile.ephys.params import MODELS, checked
from wl_xsavefile.ephys.signal_file import write
from wl_xsavefile.ephys.signals import Kept
from wl_xsavefile.nwb.signals import Found

RATES = {"lfp": 500.0, "mua": 1000.0}
SOURCE_HZ = {"lfp": 2500.0, "mua": 30_000.0}
BANDS = {"lfp": "preprocessing_lf", "mua": "preprocessing_ap"}


def planted_uv(times, electrodes, seed: float, peak_uv: float = 100.0) -> np.ndarray:
    """(times, electrodes): no two electrodes, and no two `seed`s, are alike."""
    times, electrodes = np.asarray(times, dtype=float)[:, None], np.asarray(electrodes)[None, :]
    return (peak_uv * np.sin(2 * np.pi * (1 + 0.01 * electrodes + seed) * times)).astype(np.float32)


def found(folder: Path, kind: str, electrodes, start_s: float, stop_s: float, *, seed: float = 0.0,
          gaps=(), peak_uv: float = 100.0, name: str = "a", labels=None, ppm: float = 0.0, **about) -> Found:
    """The signal of one segment from `start_s` to `stop_s`, written, without the samples in `gaps` and those within
    `edge_ms` of them, as `ephys/signals.py::plan` leaves them out. `about` changes the
    parameters and what the file says of its rate, clock and edges."""
    rate_hz, electrodes = about.pop("rate_hz", RATES[kind]), np.asarray(electrodes)
    step = (1 + ppm * 1e-6) / rate_hz
    sample = np.arange(round((stop_s - start_s) / step))

    def session_s(number):
        return start_s + np.asarray(number) * step

    edge_ms = about.pop("edge_ms", {"lfp": 6.0, "mua": 3.1}[kind])
    lost = np.array([[round((a - start_s) / step), round((b - start_s) / step)] for a, b in gaps]).reshape(-1, 2)
    reach = int(edge_ms / 1000 * rate_hz)
    for a, b in lost:
        sample = sample[(sample < a - reach) | (sample >= b + reach)]
    # As `ephys/making.py::make` says them.
    filters, params = (MODELS[name].model_validate({k: v for k, v in about.items() if k in MODELS[name].model_fields})
                       for name in (BANDS[kind], kind))
    steps = [*chain.steps(filters, True, sorted(k for k, (_label, made) in (labels or {}).items() if made)),
             *signals.steps(SOURCE_HZ[kind], kind, params)]
    said = {"filters": json.dumps(steps), "reference": filters.reference_mode, "kind": kind, "rate_hz": rate_hz, "early_ms": about.pop("early_ms", {"lfp": 1.13, "mua": 0.74}[kind]),
            "clock_method": about.pop("clock_method", "wave"), "clock_reason": about.pop("clock_reason", ""),
            "parameters": json.dumps({**checked(BANDS[kind], {}), **checked(kind, {}), **about}), "software": "none"}
    path = folder / f"{name}.{kind}.{seed}.h5"
    uv = planted_uv(session_s(sample), electrodes, seed, peak_uv)
    digest = write(path, [(slice(0, len(sample)), uv)], Kept(sample, lost, edge_ms), session_s, electrodes, said)
    return Found(name, start_s, stop_s, path=path, digest=digest,
                 labels=labels or {int(electrode): ("good", False) for electrode in electrodes})


def gaps_fit(times, gaps, blocks, rate_hz: float) -> None:
    """`gaps`, (start, stop, why) each, are the stretches of `blocks` without a value of `times`: no value is in one, and
    any stretch inside a block that is longer than one sampling period and has no value meets one."""
    times, period = np.asarray(times, dtype=float), 1 / rate_hz
    rows = [(float(start), float(stop)) for start, stop, _why in gaps]
    assert all(start < stop for start, stop in rows)
    assert all(before[1] < after[0] for before, after in zip(rows, rows[1:]))
    for start, stop in rows:
        assert not np.any((times >= start) & (times < stop)), (start, stop)
        assert any(first <= start and stop <= last for first, last in blocks.intervals), (start, stop)
    met = 0
    for first, last in blocks.intervals:
        inside = times[(times >= first) & (times < last)]
        # Each value's own period is not missing; before the first value there is no such.
        empty = list(zip([first, *(inside + period)], [*inside, last]))
        for k, (start, stop) in enumerate(empty):
            # A clock may be off by a thousandth, and a stretch at a block's start is one if longer than a period.
            if stop - start > (period if k == 0 else 0) + 1e-3 * period:
                assert any(row == (start, stop) for row in rows), (start, stop, rows)
                met += 1
    assert met == len(rows)
