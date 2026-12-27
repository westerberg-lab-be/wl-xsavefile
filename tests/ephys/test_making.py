"""`ephys/making.py` without a database. What it makes is tested through the daemon, in `tests/schema/test_signal.py`."""

from __future__ import annotations

import tracemalloc

import numpy as np
import pytest

from tests.ephys.recorded_run import AP_BIT_UV, LF_BIT_UV, write_run
from tests.ephys.test_chain import AP_HZ, LF_HZ, N, _brain
from wl_xsavefile.ephys import signals
from wl_xsavefile.ephys.geometry import electrode_rows
from wl_xsavefile.ephys.making import BAND_OF, Times, make
from wl_xsavefile.ephys.params import PreprocessingApParams, PreprocessingLfParams, SignalParams
from wl_xsavefile.ephys.signal_file import open_signal
from wl_xsavefile.timebase.sync_wave import ClockMap


def test_a_system_that_is_its_own_clock_goes_straight_to_session_time():
    """An Intan's file has no probe clock between it and the system's."""
    assert Times(None, 1.25, 3.0).session_s(np.array([0.0, 10.0])) == pytest.approx([3.0, 11.0])


def test_a_probes_clock_comes_before_the_systems():
    clock = ClockMap(np.array([0.0, 10.0]), np.array([1.0, 21.0]))
    assert Times(clock, 1.25, 3.0).session_s(np.array([0.0, 5.0])) == pytest.approx([3.8, 11.8])


def _made(folder, kind, missed_s, seconds=6.0):
    """`make` of a probe whose channels stand a millivolt off, up and down in turn, where `missed_s` was not recorded."""
    offset = np.where(np.arange(N) % 4 < 2, 1000.0, -1000.0)
    bits = {}
    for band, rate_hz, bit_uv in (("ap", AP_HZ, AP_BIT_UV), ("lf", LF_HZ, LF_BIT_UV)):
        uv = _brain(rate_hz, seconds) + offset
        uv[round(missed_s[0] * rate_hz):round(missed_s[1] * rate_hz)] = 0
        bits[band] = np.round(uv / bit_uv).astype(np.int16)
    run = write_run(folder, bits["ap"], lf_bits=bits["lf"], saved=np.arange(N))
    run.with_suffix(".meta").write_text("nSavedChans=1\n")
    sites = [row for row in electrode_rows("NP1000") if row["electrode"] < N]
    filters = PreprocessingLfParams() if BAND_OF[kind] == "lf" else PreprocessingApParams()
    return make(run, "spikeglx", "imec0", sites, filters, {k: ("good", False) for k in range(N)}, kind, SignalParams(),
                Times(None, 1.0, 0.0), folder / "signal.h5", {})


@pytest.mark.parametrize("kind", ["lfp", "mua"])
def test_a_channel_that_stands_off_from_nought_leaves_nothing_beside_a_gap(tmp_path, kind):
    """What was not recorded is nought in the file, which is a step of the whole offset at each of its ends."""
    problem, made = _made(tmp_path, kind, (3.0, 3.2))
    assert problem == "" and made.gaps == [pytest.approx((3.0, 3.2))]
    whole = tmp_path / "whole"
    whole.mkdir()
    assert _made(whole, kind, (0.0, 0.0))[0] == ""
    with open_signal(tmp_path / "signal.h5") as signal, open_signal(whole / "signal.h5") as unbroken:
        t, all_t = signal.times(slice(None)), unbroken.times(slice(None))
        beside = np.abs(t - 3.1) < 0.115
        assert 5 < beside.sum() < 40
        apart = (signal.read(slice(None), slice(None))[beside]
                 - unbroken.read(slice(None), slice(None))[np.isin(all_t, t[beside])])
        assert np.abs(apart).max() < {"lfp": 0.5, "mua": 0.1}[kind]


@pytest.mark.parametrize("kind", ["lfp", "mua"])
def test_a_probe_that_recorded_next_to_nothing_has_no_signal_and_says_so(tmp_path, kind):
    problem, made = _made(tmp_path, kind, (0.001, 5.999))
    assert (problem, made) == ("no sample is clear of what the probe missed", None)
    assert not (tmp_path / "signal.h5").exists()


@pytest.mark.parametrize(("kind", "seconds"), [("mua", 10), ("lfp", 100)])
def test_a_whole_probe_takes_less_than_3_gb_at_any_length(tmp_path, monkeypatch, kind, seconds):
    """The plan's limit is 4 GB for the process, and this counts only what is asked for: the process has some of its own,
    and keeps some that was given back. The recording is long enough that every thread has a full piece."""
    monkeypatch.setattr(signals, "_WORKERS", 4)
    n, rng = 384, np.random.default_rng(0)
    bits = {band: np.tile(rng.integers(-20, 21, (round(rate_hz), n)).astype(np.int16), (seconds if made_of else 1, 1))
            for band, rate_hz, made_of in (("ap", AP_HZ, kind == "mua"), ("lf", LF_HZ, kind == "lfp"))}
    values = bits[BAND_OF[kind]].size
    assert values >= 4 * signals._PIECE_VALUES
    run = write_run(tmp_path, bits["ap"], lf_bits=bits["lf"])
    run.with_suffix(".meta").write_text("nSavedChans=1\n")
    del bits
    sites = [row for row in electrode_rows("NP1000") if row["electrode"] < n]
    tracemalloc.start()
    try:
        problem, _made = make(
            run, "spikeglx", "imec0", sites, PreprocessingLfParams() if kind == "lfp" else PreprocessingApParams(),
            {k: ("good", False) for k in range(n)}, kind, SignalParams(), Times(None, 1.0, 0.0), tmp_path / "s.h5", {})
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert problem == ""
    assert peak < 3e9
