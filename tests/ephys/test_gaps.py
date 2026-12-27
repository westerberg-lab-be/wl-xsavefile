"""`ephys/gaps.py`: what a probe missed, which SpikeGLX fills with zeros (design spec
`2026-12-25-neural-signals-design.md` sections 4 and 9)."""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError
from spikeinterface.core import NumpyRecording

from tests.ephys.recorded_run import write_run
from wl_xsavefile.ephys import gaps
from wl_xsavefile.ephys.gaps import bridged, filled, held, shortest
from wl_xsavefile.ephys.reader import open_probe
from wl_xsavefile.synth.recipe import CI_RECIPE, SessionRecipe, SyncWaveSpec
from wl_xsavefile.synth.session import generate_session
from wl_xsavefile.synth.spikeglx import SPIKEGLX_PRE_ROLL_S
from wl_xsavefile.timebase.ni_lines import PROBE_WAVE_BIT

N = 96


def _bits(n_samples: int, n: int = N, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).integers(-6, 7, (n_samples, n)).astype(np.int16)


def _opened(tmp_path, bits, band="ap"):
    """The SY column beside them is 64 throughout, as while the wave is high."""
    return open_probe(write_run(tmp_path, bits, lf_bits=bits, saved=np.arange(bits.shape[1])), "imec0", band)


@pytest.mark.parametrize("band", ["ap", "lf"])
@pytest.mark.parametrize("chunk", [gaps._CHUNK, 7001])
def test_planted_runs_are_found_to_the_sample(tmp_path, monkeypatch, band, chunk):
    """Also where the pieces the file is read in cut one, and at the file's two ends."""
    monkeypatch.setattr(gaps, "_CHUNK", chunk)
    planted = [[0, 5], [1000, 1003], [6990, 7290], [20_000, 50_000], [50_010, 50_013], [59_997, 60_000]]
    bits = _bits(60_000)
    for first, last in planted:
        bits[first:last] = 0
    # Two samples are fewer than three.
    bits[3000:3002] = 0
    found = filled(_opened(tmp_path, bits, band))
    assert found.tolist() == planted and found.dtype == np.int64


def test_a_run_shorter_than_asked_for_is_none(tmp_path):
    bits = _bits(5000)
    bits[100:101] = 0
    bits[200:203] = 0
    recording = _opened(tmp_path, bits)
    assert filled(recording, 1).tolist() == [[100, 101], [200, 203]]
    assert filled(recording, 4).shape == (0, 2)


@pytest.mark.parametrize("alive", [N - 1, 1])
def test_silent_channels_are_no_gap_while_one_is_not(tmp_path, alive):
    """Whichever it is: the first look is at a few of the channels only."""
    for channel in (0, 1, 50, N - 1):
        bits = _bits(4000) | 1
        silent = np.setdiff1d(np.arange(N), [channel]) if alive == 1 else [channel]
        bits[1000:2000, silent] = 0
        assert filled(_opened(tmp_path / f"{alive}_{channel}", bits), 1).shape == (0, 2)


def test_what_is_looked_for_is_the_stored_zero_and_not_zero_microvolts():
    """An offset lifts a gap off nought, and may bring a value that was recorded to it."""
    from spikeinterface.preprocessing import scale_to_uV

    bits = _bits(1000)
    bits[100:200], bits[500:600] = 0, 10
    stored = NumpyRecording([bits], 30_000)
    stored.set_channel_gains(2.0)
    stored.set_channel_offsets(-20.0)
    assert filled(scale_to_uV(stored)).tolist() == [[100, 200]]


def test_a_stretch_of_the_file_is_looked_at_alone(tmp_path):
    bits = _bits(9000)
    bits[1000:1100] = bits[5000:5100] = 0
    assert filled(_opened(tmp_path, bits), first=1050, last=5010).tolist() == [[1050, 1100], [5000, 5010]]


def test_the_shortest_run_that_chance_does_not_make_depends_on_the_channels():
    """Noise is a stored zero on up to half the samples of a quiet channel, so three samples of four channels are so
    several times a minute; and one of 384 is so never."""
    assert [shortest(n) for n in (384, 96, 95, 32, 4, 1)] == [1, 1, 2, 3, 24, 96]
    rng = np.random.default_rng(1)
    quiet = NumpyRecording([rng.normal(0, 1.7, (150_000, 4)).astype(np.int16)], 2500)
    assert len(filled(quiet)) > 0 and len(filled(quiet, shortest(4))) == 0


def test_a_probe_that_missed_everything_has_a_problem_and_no_channels(tmp_path):
    """The recording's own fault, so it is recorded and stops nothing else."""
    from wl_xsavefile.ephys.geometry import electrode_rows
    from wl_xsavefile.ephys.params import PreprocessingApParams
    from wl_xsavefile.ephys.preprocessing import look

    nidq = write_run(tmp_path, np.zeros((60_000, N), dtype=np.int16), saved=np.arange(N))
    nidq.with_suffix(".meta").touch()
    problem, channels = look(nidq, "spikeglx", "imec0", "ap", electrode_rows("NP1000")[:N], PreprocessingApParams())
    assert "missed samples all through" in problem and channels == []


# -- the line across a gap -----------------------------------------------------------------------------------------------


GAPS = np.array([[0, 40], [1000, 1003], [1010, 1500], [2990, 3000]])


def _with_gaps(tmp_path):
    bits = _bits(3000) + np.resize([400, -400, 100], N).astype(np.int16)
    for first, last in GAPS:
        bits[first:last] = 0
    return _opened(tmp_path, bits)


def test_a_line_joins_the_samples_on_both_sides_of_a_gap_and_nothing_else_changes(tmp_path):
    """At an end of the file, where there is one side only, that side's value is held."""
    raw = _with_gaps(tmp_path)
    before, after = raw.get_traces(), bridged(raw, GAPS).get_traces()
    assert after.dtype == np.float32
    recorded = np.ones(3000, dtype=bool)
    for first, last in GAPS:
        recorded[first:last] = False
    assert np.array_equal(after[recorded], before[recorded])
    assert np.all(after[:40] == before[40]) and np.all(after[2990:] == before[2989])
    for first, last in GAPS[1:3]:
        ends = before[[first - 1, last]]
        share = (np.arange(first, last) - (first - 1))[:, None] / (last - first + 1)
        np.testing.assert_allclose(after[first:last], ends[0] + share * (ends[1] - ends[0]), atol=1e-3)


def test_a_part_of_it_read_alone_is_the_same(tmp_path):
    """Also a part that begins or ends in a gap, or lies in one, and of some channels only."""
    made = bridged(_with_gaps(tmp_path), GAPS)
    whole = made.get_traces()
    for start, stop in ((0, 10), (30, 1001), (1001, 1002), (1002, 1200), (1200, 1300), (1499, 2995), (2995, 3000)):
        np.testing.assert_array_equal(made.get_traces(start_frame=start, end_frame=stop), whole[start:stop])
    np.testing.assert_array_equal(made.get_traces(start_frame=30, end_frame=1200, channel_ids=made.channel_ids[[7, 3]]),
                                  whole[30:1200, [7, 3]])


def test_it_keeps_what_the_chain_needs_to_know(tmp_path):
    raw = _with_gaps(tmp_path)
    made = bridged(raw, GAPS)
    for name in ("channel", "electrode", "inter_sample_shift"):
        assert np.array_equal(made.get_property(name), raw.get_property(name))
    assert np.array_equal(made.get_channel_locations(), raw.get_channel_locations())
    assert bridged(raw, GAPS[:0]) is raw


def test_a_file_that_is_one_gap_stays_nought(tmp_path):
    raw = _opened(tmp_path, np.zeros((500, N), dtype=np.int16))
    assert not bridged(raw, np.array([[0, 500]])).get_traces().any()


# -- the synthetic recording -------------------------------------------------------------------------------------------


def _recipe(**update) -> SessionRecipe:
    return SessionRecipe.model_validate({**CI_RECIPE.model_dump(), "extra_probes": [{"serial": "19011110002"}], **update})


def _files(root, recipe) -> dict[str, np.ndarray]:
    generate_session(root, recipe)
    return {path.name.removeprefix(f"{recipe.session_id}_"): np.fromfile(path, dtype=np.int16).reshape(
                -1, recipe.n_ap_channels + 1)
            for path in sorted((root / recipe.session_id / "spikeglx").glob("*imec*.bin"))}


def test_a_filled_stretch_is_zero_with_the_miss_bit_and_all_else_as_it_was(tmp_path):
    """As SpikeGLX writes it: every channel nought, and in SY bit 11 and the wave's level, high only where it is high on
    both sides. Seconds are the NI file's, so a fast probe misses more samples of the same stretch."""
    wave = SyncWaveSpec(probe_drift_ppm=(0.0, 1000.0))
    # The wave is high from 0.35 to 0.85 of each second.
    fills = (("imec1", 4.4, 4.5), ("imec1", 6.4, 7.0), ("imec0", 9.0, 9.0001))
    plain = _files(tmp_path / "plain", _recipe(sync_wave=wave))
    made = _files(tmp_path / "filled", _recipe(sync_wave=wave, probe_fills=fills))
    assert plain.keys() == made.keys()
    miss, high = 1 << 11, 1 << PROBE_WAVE_BIT
    for stream, start_s, stop_s in fills:
        rate = 1.001 if stream == "imec1" else 1.0
        first, last = (round(at * rate * 30_000) for at in (start_s, stop_s))
        for band, step in (("ap", 1), ("lf", 12)):
            a, b = -(-first // step), -(-last // step)
            assert (b > a) or (stream, band) == ("imec0", "lf")
            stretch = made[f"{stream}.{band}.bin"][a:b]
            assert not stretch[:, :-1].any()
            assert np.all(stretch[:, -1] == miss | (high if start_s == 4.4 else 0)), (stream, band, start_s)
            plain[f"{stream}.{band}.bin"][a:b] = stretch
    assert all(np.array_equal(plain[name], made[name]) for name in plain)


def test_a_probe_with_no_filled_stretch_is_byte_for_byte_what_it_was(tmp_path):
    """The hash of the files before the field existed is in `tests/synth/test_sync_wave_synth.py`."""
    assert _recipe().probe_fills == ()
    plain, made = (_files(tmp_path / name, _recipe(probe_fills=fills))
                   for name, fills in (("plain", ()), ("filled", (("imec1", 3.0, 3.1),))))
    assert np.array_equal(plain["imec0.ap.bin"], made["imec0.ap.bin"])
    assert not np.array_equal(plain["imec1.ap.bin"], made["imec1.ap.bin"])


def test_a_stretch_may_reach_the_files_ends(tmp_path):
    long = CI_RECIPE.duration_s + SPIKEGLX_PRE_ROLL_S
    made = _files(tmp_path, _recipe(probe_fills=(("imec0", 0.0, 0.5), ("imec0", long - 0.5, long + 1))))["imec0.ap.bin"]
    assert not made[:15_000, :-1].any() and not made[-14_990:, :-1].any() and made[15_000:-15_010, :-1].any()


@pytest.mark.parametrize("fill", [("imec2", 1.0, 2.0), ("ni", 1.0, 2.0), ("imec0", 2.0, 2.0), ("imec0", -1.0, 2.0)])
def test_a_stretch_that_cannot_be_is_refused(fill):
    with pytest.raises(ValidationError, match="probe_fills"):
        _recipe(probe_fills=(fill,))


# -- the two ends of a file --------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("start", "stop"), [
    (0, 5), (0, 40), (35, 45), (40, 90), (100, 135), (138, 160), (155, 180), (0, 180)])
def test_beyond_a_files_ends_stand_its_first_and_its_last_value(tmp_path, start, stop):
    raw = _opened(tmp_path, _bits(100))
    before, made = raw.get_traces(), held(raw, 40)
    whole = np.concatenate([np.repeat(before[:1], 40, axis=0), before, np.repeat(before[-1:], 40, axis=0)])
    assert made.get_num_samples() == 180
    np.testing.assert_array_equal(made.get_traces(start_frame=start, end_frame=stop), whole[start:stop])
    np.testing.assert_array_equal(
        made.get_traces(start_frame=start, end_frame=stop, channel_ids=made.channel_ids[[7, 3]]),
        whole[start:stop, [7, 3]])
    for name in ("channel", "electrode", "inter_sample_shift"):
        assert np.array_equal(made.get_property(name), raw.get_property(name))
    assert np.array_equal(made.get_channel_locations(), raw.get_channel_locations())
