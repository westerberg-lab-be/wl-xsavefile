"""`ephys/making.py` without a database. What it makes is tested through the daemon, in `tests/schema/test_signal.py`."""

from __future__ import annotations

import json
import tracemalloc

import numpy as np
import pytest

from tests.ephys.recorded_run import AP_BIT_UV, LF_BIT_UV, write_band, write_run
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
        assert np.abs(apart).max() < LEFT_UV[kind]


@pytest.mark.parametrize("kind", ["lfp", "mua"])
def test_a_probe_that_recorded_next_to_nothing_has_no_signal_and_says_so(tmp_path, kind):
    problem, made = _made(tmp_path, kind, (0.001, 5.999))
    assert (problem, made) == ("no sample is clear of what the probe missed", None)
    assert not (tmp_path / "signal.h5").exists()


def _of(folder, kind, uv, rate_hz, times=Times(None, 1.0, 0.0), filters=None, n=N, **about):  # noqa: B008
    """`make` of the band `uv` alone, at the header rate `rate_hz`; the other band's file is there for its header."""
    band, other = BAND_OF[kind], "ap" if BAND_OF[kind] == "lf" else "lf"
    run = folder / "run_g0_t0.nidq.bin"
    bits = np.round(uv / (AP_BIT_UV if band == "ap" else LF_BIT_UV)).astype(np.int16)
    write_band(folder, "run_g0_t0.imec0", bits, band, saved=np.arange(n), rate_hz=rate_hz)
    write_band(folder, "run_g0_t0.imec0", np.ones((10, n), dtype=np.int16), other, saved=np.arange(n),
               rate_hz=rate_hz * 12 if other == "ap" else rate_hz / 12)
    run.touch()
    run.with_suffix(".meta").write_text("nSavedChans=1\n")
    sites = [row for row in electrode_rows("NP1000") if row["electrode"] < n]
    filters = filters or (PreprocessingLfParams() if band == "lf" else PreprocessingApParams())
    problem, made = make(run, "spikeglx", "imec0", sites, filters, {k: ("good", False) for k in range(n)}, kind,
                         SignalParams(), times, folder / "signal.h5", about)
    assert problem == ""
    return made


@pytest.mark.parametrize(("kind", "rate_hz"), [("lfp", 2500.051025), ("mua", 30_000.6123)])
def test_a_sample_is_when_its_files_own_rate_says(tmp_path, kind, rate_hz):
    """No probe's rate is round. By the nominal one, an hour would end 73 ms late."""
    clock = ClockMap(np.array([0.0, 2.0, 5.0]), np.array([0.3, 2.3001, 5.3003]))
    made = _of(tmp_path, kind, _brain(AP_HZ if kind == "mua" else LF_HZ, 5.0), rate_hz, Times(clock, 1.00002, 0.7))
    with open_signal(tmp_path / "signal.h5") as signal:
        sample = signal.samples(slice(None))
        assert len(sample) > 2000 and sample[-1] > 4.9 * rate_hz
        np.testing.assert_allclose(signal.times(slice(None)), clock.to_ni(sample / rate_hz) / 1.00002 + 0.7,
                                   rtol=0, atol=1e-9)
        assert signal.attrs["source_rate_hz"] == rate_hz
        assert made.rate_hz == signal.attrs["rate_hz"] == pytest.approx(rate_hz / (5 if kind == "lfp" else 30))


#: Microvolts left beside a gap on channels that stand 1 mV off, and so what may be left at a file's two ends.
LEFT_UV = {"lfp": 0.5, "mua": 0.1}


@pytest.mark.parametrize("reference", ["none", "global_cmr"])
@pytest.mark.parametrize("kind", ["lfp", "mua"])
def test_a_files_two_ends_are_a_step_no_larger_than_a_gaps(tmp_path, kind, reference):
    """A file cut out of a longer recording: beyond `edge_ms` it is as the longer one is, though its channels stand a
    millivolt off, which is nought just outside it."""
    rate_hz = AP_HZ if kind == "mua" else LF_HZ
    uv = _brain(rate_hz, 6.0) + np.where(np.arange(N) % 4 < 2, 1000.0, -1000.0)
    filters = (PreprocessingApParams if kind == "mua" else PreprocessingLfParams)(reference_mode=reference)
    first, last = round(2 * rate_hz), round(4 * rate_hz)
    read = []
    for name, part in (("whole", uv), ("cut", uv[first:last])):
        _of(tmp_path / name, kind, part, rate_hz, filters=filters)
        with open_signal(tmp_path / name / "signal.h5") as signal:
            read.append((signal.samples(slice(None)), signal.read(slice(None), slice(None)), signal.attrs["edge_ms"]))
    (whole_at, whole, _edge), (cut_at, cut, edge) = read
    assert np.array_equal(cut_at, np.arange(0, last - first, cut_at[1]))
    apart = np.abs(cut - whole[np.isin(whole_at, cut_at + first)]).max(axis=1)
    from_end_ms = np.minimum(cut_at, last - first - 1 - cut_at) / rate_hz * 1000
    assert apart[from_end_ms > edge].max() < LEFT_UV[kind]


def test_a_dead_channel_is_said_to_be_its_neighbours(tmp_path):
    uv = _brain(LF_HZ, 1.0)
    write_run(tmp_path, np.ones((10, N), dtype=np.int16), lf_bits=np.round(uv / LF_BIT_UV).astype(np.int16),
              saved=np.arange(N)).with_suffix(".meta").write_text("nSavedChans=1\n")
    problem, _made = make(
        tmp_path / "run_g0_t0.nidq.bin", "spikeglx", "imec0",
        [row for row in electrode_rows("NP1000") if row["electrode"] < N], PreprocessingLfParams(),
        {k: ("dead", True) if k in (7, 30) else ("good", False) for k in range(N)}, "lfp", SignalParams(),
        Times(None, 1.0, 0.0), tmp_path / "signal.h5", {})
    assert problem == ""
    with open_signal(tmp_path / "signal.h5") as signal:
        assert json.loads(signal.attrs["filters"])[1] == {"kind": "interpolate", "electrodes": [7, 30]}


def test_the_package_says_the_version_it_is_installed_as():
    import tomllib
    from pathlib import Path

    from wl_xsavefile import __version__

    said = tomllib.loads((Path(__file__).parents[2] / "pyproject.toml").read_text())
    assert said["project"]["version"] == __version__


@pytest.mark.parametrize("kind", ["lfp", "mua"])
def test_the_file_says_what_was_done_to_it(tmp_path, kind):
    from wl_xsavefile import __version__

    uv = _brain(AP_HZ if kind == "mua" else LF_HZ, 1.0)
    _of(tmp_path, kind, uv, AP_HZ if kind == "mua" else LF_HZ)
    with open_signal(tmp_path / "signal.h5") as signal:
        said, filters = signal.attrs, json.loads(signal.attrs["filters"])
        kept_hz = said["rate_hz"]
    assert said["version"] == __version__ and said["reference"] == ("none" if kind == "lfp" else "global_cmr")
    lowpass = {"kind": "lowpass", "family": "butterworth", "order": 4, "both_ways": True,
               "corners_hz": [200.0 if kind == "lfp" else 400.0]}
    if kind == "lfp":
        assert filters == [{"kind": "align"}, lowpass, {"kind": "keep_one_in", "n": 5}]
    else:
        assert filters == [
            {"kind": "align"},
            {"kind": "highpass", "family": "butterworth", "order": 5, "both_ways": True, "corners_hz": [300.0]},
            {"kind": "reference", "mode": "global_cmr"},
            {"kind": "bandpass", "family": "butterworth", "order": 3, "both_ways": True, "corners_hz": [500.0, 5000.0]},
            {"kind": "rectify"}, lowpass, {"kind": "keep_one_in", "n": 30}]
    assert kept_hz == {"lfp": 500.0, "mua": 1000.0}[kind]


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
