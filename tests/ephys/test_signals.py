"""`ephys/signals.py`: LFP and MUA as numbers (design spec `2026-12-25-neural-signals-design.md` sections 4, 7 and 9)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.signal import butter, sosfiltfilt
from spikeinterface.core import NumpyRecording

from tests.ephys.test_chain import AP, AP_HZ, LF, LF_HZ, _as_recorded, _labels, _recording
from wl_xsavefile.ephys.chain import filtered
from wl_xsavefile.ephys.gaps import bridged, filled
from wl_xsavefile.ephys.params import SignalParams
from wl_xsavefile.ephys.signals import early_ms, edge_ms, pieces, plan, step_uv

P = SignalParams()
NO_GAPS = np.empty((0, 2), dtype=np.int64)


def _plain(uv: np.ndarray, rate_hz: float) -> NumpyRecording:
    return NumpyRecording([np.asarray(uv, dtype=np.float32).reshape(len(uv), -1)], rate_hz)


def _made(recording, kind, gaps=NO_GAPS, **said):
    """The whole signal, its samples' numbers, and that the pieces came in order and complete."""
    kept = plan(recording.get_num_samples(), recording.get_sampling_frequency(), kind, P, gaps)
    parts = list(pieces(recording, kind, P, kept, **said))
    assert [part.start for part, _uv in parts] == [0, *(part.stop for part, _uv in parts[:-1])]
    assert parts[-1][0].stop == len(kept.sample)
    assert all(uv.dtype == np.float32 and len(uv) == part.stop - part.start for part, uv in parts)
    return np.concatenate([uv for _part, uv in parts]), kept


# -- which samples are kept ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("kind", "rate_hz", "every"), [
    ("lfp", 2500.0, 5), ("lfp", 30_000.0, 60), ("mua", 30_000.0, 30),
    # A real probe's rate is not round, and the nearest whole step is taken.
    ("lfp", 2500.0341, 5), ("mua", 29_999.31, 30), ("lfp", 2800.0, 6), ("lfp", 400.0, 1), ("lfp", 200.0, 1)])
def test_one_sample_in_n_is_kept_from_the_files_first_on(kind, rate_hz, every):
    kept = plan(100_001, rate_hz, kind, P, NO_GAPS)
    assert np.array_equal(kept.sample, np.arange(0, 100_001, every)) and kept.sample.dtype == np.int64
    assert kept.edge_ms == edge_ms(kind, P) and kept.gaps.shape == (0, 2)


@pytest.mark.parametrize(("kind", "rate_hz"), [("lfp", 2500.0), ("lfp", 30_000.0), ("mua", 30_000.0)])
@pytest.mark.parametrize("gaps", [
    [[0, 700]], [[59_000, 60_000]], [[30_000, 30_003]], [[30_000, 30_001], [30_004, 30_005]],
    [[20_000, 21_000], [21_010, 21_200], [40_000, 40_001]], [[0, 5], [59_999, 60_000]]])
def test_nothing_is_kept_in_a_gap_or_within_its_edge(kind, rate_hz, gaps):
    """At the start, at the end, shorter than the filters' width, and two close together: every other sample stays."""
    gaps = np.array(gaps)
    kept = plan(60_000, rate_hz, kind, P, gaps)
    assert np.array_equal(kept.gaps, gaps)
    grid = plan(60_000, rate_hz, kind, P, NO_GAPS).sample
    # From a sample to the nearest one that was not recorded.
    missing = np.concatenate([np.arange(first, last) for first, last in gaps])
    away_ms = np.array([np.abs(missing - s).min() for s in grid]) / rate_hz * 1000
    assert np.array_equal(kept.sample, grid[away_ms > kept.edge_ms])
    assert 0 < len(kept.sample) < len(grid)


def test_a_recording_that_is_all_gap_keeps_nothing():
    kept = plan(60_000, 30_000.0, "mua", P, np.array([[0, 60_000]]))
    assert len(kept.sample) == 0
    assert list(pieces(_plain(np.zeros(60_000), AP_HZ), "mua", P, kept)) == []


# -- the LFP -------------------------------------------------------------------------------------------------------------


def _sine(hz: float, rate_hz: float, seconds: float = 4.0) -> np.ndarray:
    return 100 * np.sin(2 * np.pi * hz * np.arange(round(seconds * rate_hz)) / rate_hz)


@pytest.mark.parametrize("rate_hz", [LF_HZ, AP_HZ])
def test_40_hz_comes_through_the_lfp_with_its_height_and_its_phase(rate_hz):
    """To 1% and to 0.1 ms, from the LF band and from a wide one."""
    uv, kept = _made(_plain(_sine(40, rate_hz) + 800, rate_hz), "lfp")
    t = kept.sample / rate_hz
    middle = (t > 0.5) & (t < 3.5)
    found = 2 * np.mean((uv[middle, 0] - uv[middle, 0].mean()) * np.exp(-2j * np.pi * 40 * t[middle]))
    assert abs(found) == pytest.approx(100, rel=0.01)
    assert abs(np.angle(found) + np.pi / 2) / (2 * np.pi * 40) < 1e-4
    assert uv[middle, 0].mean() == pytest.approx(800, abs=0.1)


@pytest.mark.parametrize("rate_hz", [LF_HZ, AP_HZ])
def test_400_hz_does_not_appear_at_a_false_frequency(rate_hz):
    """Kept as it is, one sample in 500 would show it at 100 Hz."""
    uv, _kept = _made(_plain(_sine(400, rate_hz), rate_hz), "lfp")
    assert np.abs(uv[50:-50]).max() < 1


# -- the MUA -------------------------------------------------------------------------------------------------------------


def _spike(after: float = 40) -> np.ndarray:
    """1.6 ms, its trough of 120 uV at 0.5 ms and then a hump of `after`."""
    t = np.arange(48) / AP_HZ * 1000
    return -120 * np.exp(-((t - 0.5) / 0.12) ** 2) + after * np.exp(-((t - 0.95) / 0.25) ** 2)


def _spiking(rate_hz, n: int, seed: int, spike=None) -> np.ndarray:
    """Trains whose troughs come at `rate_hz` spikes a second, a number for each sample."""
    rng = np.random.default_rng(seed)
    train = np.zeros(n)
    at = np.flatnonzero(rng.random(n) < np.broadcast_to(rate_hz, n) / AP_HZ)
    train[at] = 1
    spike = _spike() if spike is None else spike
    return np.roll(np.convolve(train, spike)[:n], -int(np.argmin(spike)))


def test_mua_follows_the_rate_of_the_units():
    """Twice the spikes make twice the signal, on their own channel alone."""
    n = 40 * AP_HZ
    uv = np.stack([_spiking(rate, n, seed) for seed, rate in enumerate((20.0, 40.0, 0.0))], axis=1)
    made, _kept = _made(_plain(uv, AP_HZ), "mua")
    slow, fast, none = made[20:-20].mean(axis=0)
    assert slow > 0.5 and fast / slow == pytest.approx(2, rel=0.1) and abs(none) < 1e-3


def test_mua_rises_with_the_spikes_and_not_after_them():
    """The mean over 4000 onsets, 100 ms apart, of units silent before each: at half its height where the first troughs
    may come, to 0.1 ms. The spikes are troughs alone: what follows a trough would count as well."""
    period, n_onsets, n_channels = 3000, 500, 8
    n = period * n_onsets
    # Both the onset and the kept samples are a millisecond apart, so the onset moves by a sample from one to the next.
    onset = np.arange(n_onsets) * (period + 1) + period // 2
    n += n_onsets + period
    rate = np.zeros(n)
    for start in onset:
        rate[start:start + period // 2 - 10] = 400
    uv = np.stack([_spiking(rate, n, seed, _spike(after=0)) for seed in range(n_channels)], axis=1)
    made, kept = _made(_plain(uv, AP_HZ), "mua")
    since = kept.sample[:, None] - onset[None]
    near = np.abs(since) <= 450
    # In bins of a sample, the grid's phase running over them all.
    total, count = np.zeros(901), np.zeros(901)
    rows, columns = np.nonzero(near)
    np.add.at(total, since[rows, columns] + 450, made[rows].mean(axis=1))
    np.add.at(count, since[rows, columns] + 450, 1)
    mean = np.convolve(total / count, np.ones(9) / 9, "same")
    top = mean[600:890].mean()
    half_ms = (np.argmax(mean[4:-4] > top / 2) + 4 - 450) / AP_HZ * 1000
    assert abs(half_ms) < 0.1


# -- pieces --------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["lfp", "mua"])
def test_a_step_at_a_pieces_border_leaves_no_trace(kind):
    """One of 2 mV on each border, and between them: with pieces and without, the same."""
    rate_hz = LF_HZ if kind == "lfp" else AP_HZ
    rng = np.random.default_rng(3)
    uv = rng.normal(0, 10, (6 * rate_hz, 3))
    for k in range(1, 6):
        uv[k * rate_hz:] += 2000 * (-1) ** k
        uv[k * rate_hz + rate_hz // 2:] += 700
    recording = _plain(uv, rate_hz)
    whole, _kept = _made(recording, kind, piece_s=100)
    cut, _kept = _made(recording, kind, piece_s=1)
    np.testing.assert_allclose(cut, whole, atol=step_uv(np.abs(whole).max()) / 2, rtol=0)


@pytest.mark.parametrize("kind", ["lfp", "mua"])
def test_any_way_of_cutting_the_work_gives_the_same(kind):
    """To half a step of what is stored, behind the whole chain, with offsets of 1 mV and two gaps. Within `edge_ms` of
    the file's ends, where nothing is to be trusted, to 0.05 uV."""
    rate_hz, seconds, params = (LF_HZ, 30, LF) if kind == "lfp" else (AP_HZ, 5, AP)
    uv = _as_recorded(rate_hz, seconds)
    for at_s in (0.3 * seconds, 0.6 * seconds):
        uv[round(at_s * rate_hz):round((at_s + 0.05) * rate_hz)] = 0
    raw = _recording(uv, rate_hz)
    gaps = filled(raw)
    assert len(gaps) == 2
    recording = filtered(bridged(raw, gaps), params, _labels(raw, dead=[4], out=[24, 25]))
    whole, kept = _made(recording, kind, gaps, piece_s=100, workers=1)
    reach = edge_ms(kind, P) / 1000 * rate_hz
    inside = (kept.sample > reach) & (kept.sample < len(uv) - 1 - reach)
    for piece_s in (0.31, 1.0, 1.7):
        cut, _kept = _made(recording, kind, gaps, piece_s=piece_s)
        np.testing.assert_allclose(cut[inside], whole[inside], atol=step_uv(np.abs(whole).max()) / 2, rtol=0)
        np.testing.assert_allclose(cut, whole, atol=0.05, rtol=0)


def test_no_more_is_read_than_the_piece_and_its_margins():
    """And nothing where a gap leaves no sample to keep, so an hour takes no more memory than a minute."""
    read = []

    class Watched(NumpyRecording):
        def get_traces(self, start_frame=None, end_frame=None, **said):
            read.append((start_frame, end_frame))
            return super().get_traces(start_frame=start_frame, end_frame=end_frame, **said)

    recording = _plain(np.random.default_rng(0).normal(size=(10 * AP_HZ, 2)), AP_HZ)
    recording.__class__ = Watched
    _made(recording, "mua", np.array([[2 * AP_HZ, 7 * AP_HZ]]), piece_s=1)
    assert len(read) == 5 and max(stop - start for start, stop in read) <= 1.2 * AP_HZ
    assert not any(start >= 2 * AP_HZ and stop <= 7 * AP_HZ for start, stop in read)


def test_a_fault_while_reading_is_raised():
    class Broken(NumpyRecording):
        def get_traces(self, start_frame=None, end_frame=None, **said):
            if start_frame > AP_HZ:
                raise OSError("Input/output error")
            return super().get_traces(start_frame=start_frame, end_frame=end_frame, **said)

    recording = _plain(np.zeros((4 * AP_HZ, 2)), AP_HZ)
    recording.__class__ = Broken
    with pytest.raises(OSError, match="Input/output"):
        _made(recording, "mua", piece_s=1)


# -- how far a sudden change reaches ----------------------------------------------------------------------------------------


def test_how_early_and_how_far_a_step_reaches():
    """The LFP's as in the design's table. The MUA's is of the whole chain: the table's 0.6 ms is its low-pass alone."""
    assert early_ms("lfp", P) == pytest.approx(1.1, abs=0.1)
    assert early_ms("mua", P) == pytest.approx(0.73, abs=0.02)
    assert edge_ms("lfp", P) == pytest.approx(6.0, abs=0.1)
    assert edge_ms("mua", P) == pytest.approx(3.1, abs=0.1)


def test_they_follow_the_parameters():
    slower = SignalParams(lfp_lowpass_hz=100.0, mua_lowpass_hz=200.0)
    assert early_ms("lfp", slower) == pytest.approx(2 * early_ms("lfp", P), rel=0.02)
    assert edge_ms("lfp", slower) == pytest.approx(2 * edge_ms("lfp", P), rel=0.02)
    assert early_ms("mua", slower) > 1.5 * early_ms("mua", P)


def _step_response(kind: str, rate_hz: int) -> tuple[np.ndarray, np.ndarray]:
    """`(ms from the step, height as a share of it)` of what `pieces` makes of a sudden change, at every sample: the
    grid is moved by a sample at a time. The change is in the voltage for the LFP. For the MUA noise as loud as spikes
    sets in, and the mean over many channels is taken."""
    every = 5 if kind == "lfp" else 30
    n, at = rate_hz // 5 * 2, rate_hz // 5
    times, heights = [], []
    rng = np.random.default_rng(5)
    for shift in range(0, every, 1 if kind == "lfp" else 3):
        if kind == "lfp":
            uv = np.zeros((n, 1))
            uv[at + shift:] = 100.0
        else:
            uv = rng.normal(0, 100, (n, 400))
            uv[:at + shift] = 0
        made, kept = _made(_plain(uv, rate_hz), kind)
        times.append((kept.sample - at - shift) / rate_hz * 1000)
        heights.append(made.mean(axis=1))
    order = np.argsort(np.concatenate(times), kind="stable")
    ms, height = np.concatenate(times)[order], np.concatenate(heights)[order]
    return ms, height / height[(ms > 20) & (ms < 150)].mean()


def test_the_lfps_figures_are_what_comes_out():
    ms, height = _step_response("lfp", LF_HZ)
    assert -ms[np.argmax(height >= 0.1)] == pytest.approx(early_ms("lfp", P), abs=0.45)
    middle = np.abs(ms) < 100
    outside = middle & (np.abs(ms) > edge_ms("lfp", P) + 0.4)
    assert np.abs(height - (ms >= 0))[outside].max() < 0.01


def test_the_muas_figures_are_what_comes_out():
    ms, height = _step_response("mua", AP_HZ)
    before = height[ms < 0]
    assert -ms[np.argmax(height >= 0.1)] == pytest.approx(early_ms("mua", P), abs=0.15)
    assert np.abs(before[ms[ms < 0] < -edge_ms("mua", P)]).max() < 0.01


def test_a_gap_leaves_nothing_of_a_channels_offset():
    """SpikeGLX's zeros are a step as large as the offset. With the line across them, what is kept is what a recording
    without a gap has, a sine and noise a little off apart."""
    for kind, rate_hz, params, limit in (("lfp", LF_HZ, LF, 0.2), ("mua", AP_HZ, AP, 0.02)):
        offsets = np.resize([1000.0, -1000.0, 300.0], 24)
        plain = _recording(np.tile(offsets, (2 * rate_hz, 1)), rate_hz)
        uv = np.tile(offsets, (2 * rate_hz, 1))
        uv[rate_hz:rate_hz + rate_hz // 10] = 0
        raw = _recording(uv, rate_hz)
        gaps = filled(raw)
        assert gaps.tolist() == [[rate_hz, rate_hz + rate_hz // 10]]
        labels = _labels(raw)
        made, kept = _made(filtered(bridged(raw, gaps), params, labels), kind, gaps)
        expected, grid = _made(filtered(plain, params, labels), kind)
        near = np.abs(kept.sample - rate_hz) < rate_hz // 2
        same = expected[np.isin(grid.sample, kept.sample)]
        assert near.any() and np.abs(made - same)[near].max() < limit
        # Without the line it is not so.
        stepped, _kept = _made(filtered(raw, params, labels), kind, gaps)
        assert np.abs(stepped - same)[near].max() > 20 * limit


def test_a_stored_step_holds_the_largest_value_and_is_no_finer_than_the_work():
    assert [step_uv(peak) for peak in (0.0, 1.0, 655.34, 3276.7)] == pytest.approx([0.02, 0.02, 0.02, 0.1])
    assert 5000.0 / step_uv(5000.0) <= 32767


def test_the_filters_are_those_the_design_names():
    """Against scipy's own, over the whole of a short recording."""
    uv = np.random.default_rng(8).normal(0, 20, (2 * AP_HZ, 2))
    band = butter(3, (500, 5000), "bandpass", fs=AP_HZ, output="sos")
    low = butter(4, 400, fs=AP_HZ, output="sos")
    made, kept = _made(_plain(uv, AP_HZ), "mua")
    expected = sosfiltfilt(low, np.abs(sosfiltfilt(band, uv, axis=0)), axis=0)[kept.sample]
    np.testing.assert_allclose(made[30:-30], expected[30:-30], atol=1e-3)
