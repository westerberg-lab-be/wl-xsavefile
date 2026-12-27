"""Reading a probe's LFP and MUA back from a file (`nwb/read.py::read_signal`, layout 8's branch), from files that
`nwb/signals.py` wrote: `test_signals_written.py`'s two probes, whose site numbers, columns, rows and insertions all
differ."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

from tests.nwb.signal_files import gaps_fit, planted_uv
from tests.nwb.test_signals_written import BLOCKS, ON, PEAK_UV, PROBES, SEED, _probe, _signals, write
from wl_xsavefile.nwb.read import (
    KindWrong, LayoutUnknown, PartMissing, ReadRefused, SignalAbsent, read_session, read_signal)
from wl_xsavefile.nwb.signals import SignalPart
from wl_xsavefile.nwb.trim import BlockSet

GROUPS = {"insertion-1": "P2", "insertion-2": "P1"}
FROZEN = Path(__file__).resolve().parents[2] / "docs" / "fixtures" / "nwb"
OLDER = sorted(path for path in FROZEN.glob("v*/*/*.nwb") if int(path.parts[-3][1:]) < 8)


def numbered(path: Path, layout: int = 8) -> Path:
    """`path`, stamped with the layout number, which is all of the identity `read_signal` looks at."""
    with h5py.File(path, "r+") as handle:
        handle["processing/wl_xsavefile"].create_group("file_identity")["layout"] = np.array([layout])
    return path


def _infos(path):
    from wl_xsavefile.nwb.read_layouts.v8 import BRANCH

    with h5py.File(path, "r") as handle:
        return BRANCH.read_signals(handle, "file")


@pytest.fixture(scope="module")
def path(tmp_path_factory):
    folder = tmp_path_factory.mktemp("read-signals")
    return numbered(write(folder / "a.nwb", PROBES, _signals(folder)))


# -- a stretch --------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("group", GROUPS)
@pytest.mark.parametrize("kind", ["lfp", "mua"])
def test_a_stretch_in_microvolts_with_its_electrodes(path, group, kind):
    got = read_signal(path, group, kind, start_s=9.5, stop_s=10.5)
    on = ON[GROUPS[group]]
    assert got.values.dtype == np.float32 and got.times.dtype == np.float64 and got.layout == 8
    assert got.values.shape == (len(got.times), len(on)) and len(got.times) == (500 if kind == "lfp" else 1000)
    assert got.times[0] >= 9.5 > got.times[0] - 0.003 and got.times[-1] < 10.5 <= got.times[-1] + 0.003
    assert got.electrodes["electrode"].tolist() == on and set(got.electrodes["group_name"]) == {group}
    np.testing.assert_allclose(got.values, planted_uv(got.times, on, SEED[GROUPS[group], kind], PEAK_UV), atol=0.2)


def test_channels_come_in_the_order_asked_for(path):
    whole = read_signal(path, "insertion-1", "lfp", start_s=2, stop_s=4)
    some = read_signal(path, "insertion-1", "lfp", channels=[4, 0, 3, 0], start_s=2, stop_s=4)
    np.testing.assert_array_equal(some.values, whole.values[:, [4, 0, 3, 0]])
    assert some.electrodes["electrode"].tolist() == [700, 3, 385, 3]
    assert some.electrodes["rel_y"].tolist() == [14_000.0, 60.0, 7_700.0, 60.0]
    assert read_signal(path, "insertion-1", "lfp", channels=[]).values.shape[1] == 0


def test_channels_from_several_chunks_of_the_file(tmp_path):
    from tests.nwb.signal_files import found
    from wl_xsavefile.nwb.signals import join

    on = [(k * 37) % 101 for k in range(101)]
    part = join("lfp", "P", [found(tmp_path, "lfp", on, 0, 130)], BlockSet(((0.25, 128.0),)), on)
    path = numbered(write(tmp_path / "a.nwb", [_probe("P", 1, on)], [part]))
    asked = [100, 2, 33, 31, 32, 64, 1]
    got = read_signal(path, "insertion-1", "lfp", channels=asked, start_s=1.3, stop_s=127.7)
    with h5py.File(path, "r") as handle:
        series = handle["processing/ecephys/LFP/insertion-1"]
        inside = (series["timestamps"][:] >= 1.3) & (series["timestamps"][:] < 127.7)
        expected = series["data"][:][inside][:, asked] * (series["data"].attrs["conversion"] * 1e6)
    np.testing.assert_array_equal(got.values, expected.astype(np.float32))
    assert got.electrodes["electrode"].tolist() == [on[channel] for channel in asked]


@pytest.mark.parametrize("channels", [[5], [-1], [0.5], [[0]], 0, [True]])
def test_a_channel_that_is_none_is_refused(path, channels):
    with pytest.raises(ValueError, match="0 to 4"):
        read_signal(path, "insertion-1", "lfp", channels=channels)


def test_a_stretch_across_a_gap_says_so(path):
    got = read_signal(path, "insertion-2", "lfp", start_s=2.5, stop_s=4.0)
    # Half a second was lost, and three values on either side of it are left out.
    assert np.diff(got.times).max() == pytest.approx(0.514, abs=1e-3)
    assert got.gaps["why"].tolist() == ["not_recorded"] and got.gaps["start_s"][0] == pytest.approx(2.994, abs=1e-3)
    assert got.gaps["stop_s"][0] in got.times and len(got.times) == pytest.approx(494, abs=2)
    np.testing.assert_allclose(got.values, planted_uv(got.times, ON["P1"], SEED["P1", "lfp"], PEAK_UV), atol=0.2)
    # The other signal's gap, and one the stretch does not meet, are not its own.
    assert read_signal(path, "insertion-1", "lfp", start_s=2.5, stop_s=4.0).gaps["why"].tolist() == []
    assert read_signal(path, "insertion-2", "mua").gaps["why"].tolist() == ["not_recorded", "between_segments"]
    assert read_signal(path, "insertion-2", "mua", start_s=11.5, stop_s=12).gaps["why"].tolist() == []
    assert read_signal(path, "insertion-2", "mua", start_s=10, stop_s=11.0).gaps["why"].tolist() == []


def test_a_stretch_without_a_value_meets_its_gap(path):
    """Also where nothing was lost and the values are left out for being too near to what was."""
    for start, stop in ((2.9955, 2.9995), (3.1, 3.2), (3.5005, 3.5045)):
        got = read_signal(path, "insertion-2", "lfp", start_s=start, stop_s=stop)
        assert len(got.times) == 0 and got.gaps["why"].tolist() == ["not_recorded"], start
    for group, kind in _infos(path):
        whole = read_signal(path, group, kind)
        gaps_fit(whole.times, zip(*(whole.gaps[name] for name in ("start_s", "stop_s", "why"))), BLOCKS,
                 {"lfp": 500, "mua": 1000}[kind])


@pytest.mark.parametrize("path", sorted(FROZEN.glob("v8/*/*.nwb")), ids=lambda path: path.parts[-2])
def test_the_gaps_of_a_frozen_file_are_all_that_has_no_value(path):
    session = read_session(path)
    runs = BlockSet.of([{"start_s": start, "end_s": stop} for start, stop in zip(
        session.runs["start_time"].tolist(), session.runs["stop_time"].tolist())])
    held = [key for key, info in session.signals.items() if info.has_signal]
    assert held
    for group, kind in held:
        got = read_signal(path, group, kind)
        gaps_fit(got.times, zip(*(got.gaps[name] for name in ("start_s", "stop_s", "why"))), runs,
                 session.signals[group, kind].sampling_rate_hz)


def test_the_ends_of_a_stretch(path):
    whole = read_signal(path, "insertion-2", "mua")
    assert whole.times[0] == pytest.approx(2.0, abs=2e-3) and whole.times[-1] == pytest.approx(15.0, abs=2e-3)
    k = 700
    edge = read_signal(path, "insertion-2", "mua", start_s=whole.times[k], stop_s=whole.times[k + 3])
    np.testing.assert_array_equal(edge.times, whole.times[k:k + 3])
    np.testing.assert_array_equal(edge.values, whole.values[k:k + 3])
    for start, stop in ((6.0, 8.0), (20.0, None), (None, 1.0), (12.0, 11.0)):
        got = read_signal(path, "insertion-2", "mua", start_s=start, stop_s=stop)
        assert got.values.shape == (0, 4) and got.times.shape == (0,)


# -- what the file says of them ---------------------------------------------------------------------------------------


def test_what_the_session_says_of_each_signal(path):
    infos = _infos(path)
    assert list(infos) == [(group, kind) for group in GROUPS for kind in ("lfp", "mua")]
    info = infos["insertion-2", "lfp"]
    assert (info.group, info.signal, info.state, info.reason) == ("insertion-2", "lfp", "present", "")
    assert info.series == "/processing/ecephys/LFP/insertion-2"
    assert (info.sampling_rate_hz, info.edge_ms, info.early_ms, info.reference) == (500, 6.0, 1.13, "none")
    assert (info.clock, info.clock_method, info.clock_reason) == (
        "session", "file_header", "from 11.5 to 15.0 s: no wave")
    assert info.filters[-1] == {"kind": "keep_one_in", "n": 5}
    assert info.n_samples == len(read_signal(path, "insertion-2", "lfp").times)
    assert info.electrodes["electrode"].tolist() == ON["P1"]
    assert info.electrodes["lfp_label"].tolist() == ["outside_brain", "dead", "good", "good"]
    assert info.electrodes["lfp_interpolated"].tolist() == [False, True, False, False]
    assert "group" not in info.electrodes and info.gaps["why"].tolist() == ["not_recorded", "between_segments"]
    assert infos["insertion-1", "lfp"].gaps["why"].tolist() == ["between_segments"]


def test_a_signal_that_lacks_a_part_is_read_as_one_that_does_not(tmp_path):
    """It says `partial`, why, and where; and what the other SpikeGLX file gave is there."""
    from tests.nwb.signal_files import found
    from wl_xsavefile.nwb.signals import Found, join

    on = ON["P2"]
    whole = join("lfp", "P2", [found(tmp_path, "lfp", on, 0, 5)], BlockSet(((1.0, 4.0),)), on)
    part = join("mua", "P2", [found(tmp_path, "mua", on, 0, 5), Found("b", 5, 9, problem="too short")],
                BlockSet(((1.0, 8.0),)), on)
    path = numbered(write(tmp_path / "a.nwb", PROBES[:1], [whole, part]))
    infos = _infos(path)
    assert {signal: (info.state, info.reason, info.has_signal) for (_g, signal), info in infos.items()} == {
        "lfp": ("present", "", True), "mua": ("partial", "too short", True)}
    assert infos["insertion-1", "mua"].gaps["why"].tolist() == ["failed"]
    got = read_signal(path, "insertion-1", "mua")
    assert got.values.shape == (4000, len(on)) and got.gaps["why"].tolist() == ["failed"]


@pytest.fixture(scope="module")
def absent(tmp_path_factory):
    """One present signal, and one of each state of the rest."""
    folder = tmp_path_factory.mktemp("absent")
    probes = [*PROBES, _probe("P3", 3, [9]), _probe("P4", None, [])]
    parts = [_signals(folder)[0], SignalPart("mua", "P2", "failed", "the AP file is short"),
             SignalPart("lfp", "P1", "no_samples"), SignalPart("mua", "P1", "sites_differ", "they changed"),
             SignalPart("lfp", "P3", "stimulated", "stimulated"), SignalPart("mua", "P3", "stimulated", "stimulated"),
             SignalPart("lfp", "P4", "not_placed", "no insertion"), SignalPart("mua", "P4", "not_placed", "no insertion")]
    return numbered(write(folder / "b.nwb", probes, parts))


@pytest.mark.parametrize(("group", "kind", "state", "reason"), [
    ("insertion-1", "mua", "failed", "the AP file is short"), ("insertion-2", "lfp", "no_samples", ""),
    ("insertion-2", "mua", "sites_differ", "they changed"), ("insertion-3", "lfp", "stimulated", "stimulated"),
    ("probe-P4", "mua", "not_placed", "no insertion")])
def test_a_signal_that_is_absent_says_why(absent, group, kind, state, reason):
    with pytest.raises(SignalAbsent) as raised:
        read_signal(absent, group, kind)
    assert (raised.value.state, raised.value.reason) == (state, reason)
    assert not isinstance(raised.value, ReadRefused)
    info = _infos(absent)[group, kind]
    assert (info.state, info.reason, info.n_samples, info.series, info.filters) == (state, reason, 0, "", ())
    assert info.sampling_rate_hz is info.edge_ms is info.early_ms is None
    assert info.gaps["why"].tolist() == info.electrodes["electrode"].tolist() == []


def test_an_unknown_group_and_no_probe_at_all(absent, tmp_path):
    with pytest.raises(SignalAbsent, match="insertion-1, insertion-2, insertion-3, probe-P4") as raised:
        read_signal(absent, "insertion-9", "lfp")
    assert raised.value.state == "unknown_group"
    none = numbered(write(tmp_path / "a.nwb", [], []))
    assert _infos(none) == {}
    with pytest.raises(SignalAbsent) as raised:
        read_signal(none, "insertion-1", "lfp")
    assert raised.value.state == "no_probe"
    with pytest.raises(ValueError, match="'lfp' or 'mua'"):
        read_signal(absent, "insertion-1", "spikes")


@pytest.mark.parametrize("path", OLDER, ids=lambda path: "/".join(path.parts[-3:-1]))
def test_a_file_of_an_older_layout_says_it_is(path):
    session = read_session(path)
    assert (session.signals, session.signals_state) == ({}, "older_layout")
    with pytest.raises(SignalAbsent) as raised:
        read_signal(path, "insertion-1", "lfp")
    assert raised.value.state == "older_layout"


# -- a file that is not as its layout says ----------------------------------------------------------------------------


def _with(path, tmp_path, change) -> Path:
    copy = tmp_path / "copy.nwb"
    shutil.copyfile(path, copy)
    with h5py.File(copy, "r+") as handle:
        change(handle)
    return copy


_SERIES = "processing/ecephys/LFP/insertion-1"


def _another_probes_rows(handle):
    handle[f"{_SERIES}/electrodes"][0] = 7


def _volts_lost(handle):
    handle[f"{_SERIES}/data"].attrs["unit"] = "microvolts"


def _no_series(handle):
    del handle[_SERIES]


def _no_table(handle):
    del handle["processing/wl_xsavefile/neural_signal_gaps"]


def _path_of_another(handle):
    handle["processing/wl_xsavefile/neural_signals/series"][0] = "/processing/ecephys/LFP/insertion-2"


def _says(state, reason):
    def change(handle):
        table = handle["processing/wl_xsavefile/neural_signals"]
        table["state"][0], table["reason"][0] = state, reason

    return change


@pytest.mark.parametrize(("change", "error"), [
    (_says("present", "too short"), PartMissing), (_says("partial", ""), PartMissing),
    (_says("failed", "too short"), PartMissing), (_says("whole", ""), PartMissing),
    (_another_probes_rows, PartMissing), (_volts_lost, KindWrong), (_no_series, PartMissing), (_no_table, PartMissing),
    (_path_of_another, PartMissing)])
def test_a_file_that_contradicts_itself_is_refused(path, tmp_path, change, error):
    with pytest.raises(error):
        read_signal(_with(path, tmp_path, change), "insertion-1", "lfp")


@pytest.mark.parametrize(("state", "error"), [("failed", SignalAbsent), ("missing", PartMissing)])
def test_a_state_word_that_the_layout_has_not_is_refused(path, tmp_path, state, error):
    def change(handle):
        _says(state, "too short")(handle)
        _no_series(handle)
        handle["processing/wl_xsavefile/neural_signals/series"][0] = ""

    with pytest.raises(error):
        read_signal(_with(path, tmp_path, change), "insertion-1", "lfp")


def test_a_layout_to_come_is_refused(path, tmp_path):
    def number(handle):
        handle["processing/wl_xsavefile/file_identity/layout"][0] = 9

    with pytest.raises(LayoutUnknown):
        read_signal(_with(path, tmp_path, number), "insertion-1", "lfp")


# -- cost -------------------------------------------------------------------------------------------------------------

SECOND = """
import sys, time
import h5py
from wl_xsavefile.nwb.read import read_signal
import wl_xsavefile.nwb.read_layouts.v8
took = []
for _ in range(3):
    start = time.perf_counter()
    got = read_signal(sys.argv[1], "insertion-1", "mua", start_s=1800.5, stop_s=1801.5)
    took.append(time.perf_counter() - start)
assert got.values.shape == (1000, 384), got.values.shape
print(min(took))
"""


def test_a_second_of_an_hour_costs_little(large_folder, monkeypatch):
    """1000 samples a second of 384 channels: 2.8 GB. Read: the bytes that the two datasets' chunks come to."""
    n, path = 3_600_000, large_folder / "hour.nwb"
    from tests.nwb.signal_files import found
    from wl_xsavefile.nwb.signals import join

    on = list(range(384))
    part = join("mua", "P", [found(large_folder, "mua", on, 0, 2)], BlockSet(((0.0, 2.0),)), on)
    numbered(write(path, [_probe("P", 1, on)], [part]))
    with h5py.File(path, "r+") as handle:
        series = handle["processing/ecephys/MUA_insertion-1"]
        for name, shape in (("data", (n, 384)), ("timestamps", (n,))):
            attributes = dict(series[name].attrs)
            chunks = (1000, 32) if name == "data" else (16_384,)
            del series[name]
            new = series.create_dataset(name, shape, "i2" if name == "data" else "f8", chunks=chunks, compression="gzip",
                                        compression_opts=1, shuffle=True)
            new.attrs.update(attributes)
        series["timestamps"][:] = np.arange(n) / 1000
        block = np.random.default_rng(1).integers(-300, 300, (3000, 384), dtype=np.int16)
        series["data"][1_800_000:1_803_000] = block

    read = [0]
    original = h5py.Dataset.__getitem__

    def counting(self, key):
        got = original(self, key)
        chunk = self.chunks
        if self.name.endswith("timestamps"):
            read[0] += (chunk[0] if np.ndim(got) == 0 else (len(got) // chunk[0] + 2) * chunk[0]) * 8
        elif self.name.endswith("data"):
            read[0] += (len(got) // chunk[0] + 2) * chunk[0] * chunk[1] * 2
        return got

    monkeypatch.setattr(h5py.Dataset, "__getitem__", counting)
    got = read_signal(path, "insertion-1", "mua", start_s=1800.5, stop_s=1801.5)
    monkeypatch.undo()
    with h5py.File(path, "r") as handle:
        scale = handle["processing/ecephys/MUA_insertion-1/data"].attrs["conversion"] * 1e6
    np.testing.assert_allclose(got.values, block[500:1500] * scale, rtol=1e-6)
    assert got.times[0] == 1800.5 and 0 < read[0] < 20e6, read[0]
    took = float(subprocess.run([sys.executable, "-c", SECOND, str(path)], capture_output=True, text=True, check=True).stdout)
    assert took < 0.5
