"""Layout 8's LFP and MUA as they stand in a file (`nwb/signals.py::add_signals`), from signal files and no database."""

from __future__ import annotations

import dataclasses
import datetime
import errno
import json
import os
import shutil
import signal
import subprocess
import time
from sys import executable

import h5py
import numpy as np
import pytest

from tests.nwb.signal_files import found, planted_uv
from tests.peak_memory import peak_of
from wl_xsavefile.nwb import assemble
from wl_xsavefile.nwb.signals import Found, SignalPart, join
from wl_xsavefile.nwb.trim import BlockSet
from wl_xsavefile.nwb.write import clear_partials
from wl_xsavefile.nwb.write import whole as write_whole

BLOCKS = BlockSet(((2.0, 5.0), (9.0, 15.0)))
#: Two probes with sites in common, whose columns are in no order. The second to be recorded is the first insertion.
ON = {"P1": [385, 3, 386, 1], "P2": [3, 384, 1, 385, 700]}
#: The first segment's peak, large enough that its files' steps are their own. The second segment's is 2.5 times it.
PEAK_UV = 3000.0
SEED = {("P1", "lfp"): 0.1, ("P1", "mua"): 0.4, ("P2", "lfp"): 0.7, ("P2", "mua"): 1.3}


def _probe(serial, number, electrodes) -> dict:
    return {"serial": serial, "named_by": "meta", "probe_type": "NP1000", "insertion_number": number,
            "trajectory_id": None, "target": None, "assignment": None, "area_from": "unknown", "area": "unknown",
            "electrodes": [{"electrode": electrode, "shank": 0, "x": 16.0, "y": 20.0 * electrode}
                           for electrode in sorted(electrodes)]}


PROBES = [_probe("P2", 1, ON["P2"]), _probe("P1", 2, ON["P1"])]


def _signals(folder) -> list[SignalPart]:
    out = []
    for probe in PROBES:
        for kind in ("lfp", "mua"):
            serial = probe["serial"]
            seed, on = SEED[serial, kind], ON[serial]
            labels = {electrode: ("good", False) for electrode in on}
            if serial == "P1":
                labels.update({3: ("dead", True), 385: ("out", False)} if kind == "lfp" else {1: ("noise", False)})
            segments = [found(folder, kind, on, 0, 11, seed=seed, name=f"{serial}a", labels=labels, ppm=30.0,
                              peak_uv=PEAK_UV,
                              gaps=[(3.0, 3.5)] if serial == "P1" else ()),
                        found(folder, kind, on[::-1], 11.5, 20, seed=seed, name=f"{serial}b", peak_uv=2.5 * PEAK_UV,
                              labels=labels, clock_method="header", clock_reason="no wave")]
            out.append(join(kind, serial, segments, BLOCKS, on))
    return out


def write(path, probes, signals):
    """A whole file with no more than these probes and signals."""
    from pynwb import NWBFile
    from pynwb.file import Subject

    from wl_xsavefile.nwb.layout import IDENTITY_MODULE
    from wl_xsavefile.nwb.probes import add_probes
    from wl_xsavefile.nwb.signals import add_signals
    from wl_xsavefile.nwb.write import write_atomically

    nwb = NWBFile(session_description="x", identifier="x", session_id="x",
                  session_start_time=datetime.datetime(2025, 7, 20, 9, tzinfo=datetime.UTC),
                  subject=Subject(subject_id="monk01", species="Macaca mulatta", sex="F", age="P9Y"))
    nwb.create_processing_module(name=IDENTITY_MODULE, description="x")
    add_probes(nwb, probes, signals)
    add_signals(nwb, probes, signals)
    write_atomically(nwb, path)
    return path


@pytest.fixture(scope="module")
def signals(tmp_path_factory):
    return _signals(tmp_path_factory.mktemp("signals"))


@pytest.fixture(scope="module")
def path(signals, tmp_path_factory):
    return write(tmp_path_factory.mktemp("written") / "a.nwb", PROBES, signals)


def _table(path, name) -> list[dict]:
    from pynwb import NWBHDF5IO

    with NWBHDF5IO(str(path), "r") as handle:
        return handle.read().processing["wl_xsavefile"][name].to_dataframe().to_dict("records")


def _where(group, kind) -> str:
    return f"processing/ecephys/LFP/{group}" if kind == "lfp" else f"processing/ecephys/MUA_{group}"


def test_every_value_is_on_its_own_electrodes_row_and_at_its_own_time(path):
    """By pynwb, as anyone would read it: the row a column points at is the site it was recorded on."""
    from pynwb import NWBHDF5IO

    with NWBHDF5IO(str(path), "r") as handle:
        ecephys = handle.read().processing["ecephys"]
        for group, serial in (("insertion-1", "P2"), ("insertion-2", "P1")):
            for kind, series in (("lfp", ecephys["LFP"][group]), ("mua", ecephys[f"MUA_{group}"])):
                sites = series.electrodes.to_dataframe()
                assert set(sites["group_name"]) == {group} and sites["electrode"].tolist() == ON[serial]
                assert sites["rel_y"].tolist() == [20.0 * electrode for electrode in ON[serial]]
                times, uv = series.timestamps[:], series.data[:] * series.conversion * 1e6
                assert series.unit == "volts" and series.data.dtype == np.int16 and times.dtype == np.float64
                expected = planted_uv(times, ON[serial], SEED[serial, kind], PEAK_UV)
                expected[times >= 11.5] *= 2.5
                # Half a step of the first segment's own file, and half of the one step of both.
                step = series.conversion * 1e6
                assert np.abs(uv - expected)[times >= 11.5].max() < 0.52 * step
                assert np.abs(uv - expected)[times < 11].max() < 0.72 * step


def test_the_times_are_the_signal_files_exactly_and_none_is_made_up(path, signals):
    from wl_xsavefile.ephys.signal_file import open_signal

    with h5py.File(path, "r") as handle:
        for part in signals:
            taken = []
            for piece in part.pieces:
                with open_signal(piece.path) as signal:
                    taken.append(signal.times(piece.part))
            group = "insertion-1" if part.probe == "P2" else "insertion-2"
            times = handle[f"{_where(group, part.kind)}/timestamps"][:]
            np.testing.assert_array_equal(times, np.concatenate(taken))
            assert BLOCKS.contains(times).all() and np.all(np.diff(times) > 0) and len(times) == part.n_samples
            assert not ((times >= 3.0005) & (times < 3.4995)).any() or part.probe == "P2"


def test_a_segment_with_the_probes_own_step_is_copied_as_it_stands(path, signals):
    from wl_xsavefile.ephys.signal_file import open_signal

    part = signals[0]
    last = part.pieces[-1]
    assert last.scale_uv == part.scale_uv
    with h5py.File(path, "r") as handle, open_signal(last.path) as signal:
        stored = handle["processing/ecephys/LFP/insertion-1/data"][-(last.part.stop - last.part.start):]
        np.testing.assert_array_equal(stored, signal.stored(last.part)[:, ::-1])


def test_what_is_said_of_each_signal(path):
    rows = _table(path, "neural_signals")
    assert [(row["group"], row["signal"], row["state"], row["series"]) for row in rows] == [
        (group, kind, "present", "/" + _where(group, kind)) for group in ("insertion-1", "insertion-2")
        for kind in ("lfp", "mua")]
    for row in rows:
        lfp = row["signal"] == "lfp"
        assert (row["sampling_rate_hz"], row["edge_ms"], row["early_ms"]) == ((500, 6.0, 1.13) if lfp else (1000, 3.1, 0.74))
        assert (row["reference"], row["clock"], row["clock_method"], row["clock_reason"], row["reason"]) == (
            "none" if lfp else "global_cmr", "session", "file_header", "from 11.5 to 15.0 s: no wave", "")
        steps = json.loads(row["filters"])
        assert [step["corners_hz"] for step in steps if "corners_hz" in step] == (
            [[200.0]] if lfp else [[300.0], [500.0, 5000.0], [400.0]])
        assert all(step["both_ways"] is True for step in steps if "order" in step)


def test_the_gaps_are_listed_by_signal(path):
    rows = [tuple(row.values()) for row in _table(path, "neural_signal_gaps")]
    assert rows == [
        *(("insertion-1", kind, pytest.approx(11.0, abs=4e-4), 11.5, "between_segments") for kind in ("lfp", "mua")),
        # What was lost from 3.0 to 3.5 s, and the values within `edge_ms` of it.
        *(row for kind, early, late in (("lfp", 2.994, 3.506), ("mua", 2.997, 3.503)) for row in (
            ("insertion-2", kind, pytest.approx(early, abs=1e-3), pytest.approx(late, abs=1e-3), "not_recorded"),
            ("insertion-2", kind, pytest.approx(11.0, abs=4e-4), 11.5, "between_segments")))]


def test_a_time_on_the_second_is_still_a_float(path):
    """hdmf stores a column of whole numbers as it gets them, and the layout has these as floats."""
    with h5py.File(path, "r") as handle:
        module = handle["processing/wl_xsavefile"]
        assert {module["neural_signal_gaps"][name].dtype.name for name in ("start_s", "stop_s")} == {"float64"}
        assert {module["neural_signals"][name].dtype.name for name in ("sampling_rate_hz", "edge_ms", "early_ms")} == {
            "float64"}


def test_the_signals_are_as_the_layout_declares_them(path):
    from wl_xsavefile.nwb.read_layouts.declared import findings, load

    declared = load(8)
    ours = [line for line in findings(path, declared) if "ecephys" in line or "neural_signal" in line]
    assert ours == []
    with h5py.File(path, "r") as handle:
        for where in ("general/extracellular_ephys/electrodes", "processing/wl_xsavefile/neural_signals",
                      "processing/wl_xsavefile/neural_signal_gaps"):
            said = declared["objects"]["/" + where]["required"]
            assert {name: means["means"] for name, means in said.items()} == {
                name: handle[where][name].attrs["description"] for name in said}


def test_the_electrodes_say_what_was_found_of_each(path):
    from pynwb import NWBHDF5IO

    with NWBHDF5IO(str(path), "r") as handle:
        table = handle.read().electrodes.to_dataframe()
    said = {(row.group_name, row.electrode): (row.lfp_label, row.lfp_interpolated, row.mua_label, row.mua_interpolated)
            for row in table.itertuples()}
    good = ("good", False, "good", False)
    assert said == {**{("insertion-1", electrode): good for electrode in ON["P2"]},
                    ("insertion-2", 385): ("outside_brain", False, "good", False),
                    ("insertion-2", 3): ("dead", True, "good", False), ("insertion-2", 386): good,
                    ("insertion-2", 1): ("good", False, "noisy", False)}


def test_a_series_is_stored_to_be_read_a_second_at_a_time(tmp_path):
    electrodes = list(range(40))
    part = join("mua", "P", [found(tmp_path, "mua", electrodes, 0, 20)], BlockSet(((0.5, 18.5),)), electrodes)
    path = write(tmp_path / "a.nwb", [_probe("P", 1, electrodes)], [part])
    with h5py.File(path, "r") as handle:
        data = handle["processing/ecephys/MUA_insertion-1/data"]
        times = handle["processing/ecephys/MUA_insertion-1/timestamps"]
        assert data.chunks == (1000, 32) and data.shape == (18_000, 40)
        assert (data.compression, data.compression_opts, data.shuffle) == ("gzip", 4, True) == (
            times.compression, times.compression_opts, times.shuffle)


# -- what is not there ------------------------------------------------------------------------------------------------


def test_a_probe_without_a_signal_has_its_rows_and_no_series(tmp_path, signals):
    probes = [*PROBES, _probe("P3", None, [])]
    absent = [SignalPart("lfp", "P2", "failed", "the LF file is gone"), signals[1],
              SignalPart("lfp", "P1", "no_samples"), SignalPart("mua", "P1", "sites_differ", "changed"),
              SignalPart("lfp", "P3", "not_placed", "no insertion"), SignalPart("mua", "P3", "not_placed", "none")]
    path = write(tmp_path / "a.nwb", probes, absent)
    rows = _table(path, "neural_signals")
    assert [(row["group"], row["signal"], row["state"], row["reason"]) for row in rows] == [
        ("insertion-1", "lfp", "failed", "the LF file is gone"), ("insertion-1", "mua", "present", ""),
        ("insertion-2", "lfp", "no_samples", ""), ("insertion-2", "mua", "sites_differ", "changed"),
        ("probe-P3", "lfp", "not_placed", "no insertion"), ("probe-P3", "mua", "not_placed", "none")]
    for row in rows:
        if row["state"] != "present":
            assert all(row[name] == "" for name in ("series", "filters", "reference", "clock", "clock_method", "clock_reason"))
            assert all(np.isnan(row[name]) for name in ("sampling_rate_hz", "edge_ms", "early_ms"))
    with h5py.File(path, "r") as handle:
        assert list(handle["processing/ecephys"]) == ["MUA_insertion-1"]
        table = handle["general/extracellular_ephys/electrodes"]
        first = np.array([name == b"insertion-1" for name in table["group_name"]])
        assert set(table["lfp_label"][:]) == {b""} == set(table["mua_label"][~first])
        assert set(table["mua_label"][first]) == {b"good"}


def test_a_session_without_a_probe_has_both_tables_and_they_are_empty(tmp_path):
    path = write(tmp_path / "a.nwb", [], [])
    assert _table(path, "neural_signals") == _table(path, "neural_signal_gaps") == []
    with h5py.File(path, "r") as handle:
        assert "ecephys" not in handle["processing"]


def test_the_notes_name_what_the_file_lacks(signals):
    from wl_xsavefile.nwb.signals import absences

    parts = [signals[0], SignalPart("mua", "P2", "failed", "bad"), SignalPart("lfp", "P1", "no_samples", "it was elsewhere"),
             SignalPart("mua", "P1", "not_placed", "no insertion")]
    assert absences(PROBES, parts) == [
        "insertion-1 has no MUA in this file: bad",
        "insertion-2 has no LFP in this file: it was elsewhere"]


def test_a_segment_that_failed_is_a_gap_and_a_note(tmp_path):
    from wl_xsavefile.nwb.signals import absences

    part = join("lfp", "P1", [found(tmp_path, "lfp", ON["P1"], 0, 5), Found("b", 5, 9, problem="too short")],
                BlockSet(((1.0, 8.0),)), ON["P1"])
    path = write(tmp_path / "a.nwb", PROBES[1:], [part])
    (row,) = _table(path, "neural_signals")
    assert (row["state"], row["reason"]) == ("partial", "too short")
    assert [row["why"] for row in _table(path, "neural_signal_gaps")] == ["failed"]
    assert absences(PROBES, [part]) == ["insertion-2's LFP lacks a part: too short"]


# -- the file as a whole ----------------------------------------------------------------------------------------------


def test_the_inspector_finds_nothing_critical(path):
    from wl_xsavefile.nwb.validate import blocks, inspect_file

    assert [finding for finding in inspect_file(path) if blocks(finding)] == []


def test_a_run_of_less_than_a_second_is_a_good_file(tmp_path):
    """The inspector calls more channels than samples a file on its side."""
    from wl_xsavefile.nwb.validate import blocks, inspect_file

    electrodes = list(range(60))
    part = join("lfp", "P", [found(tmp_path, "lfp", electrodes, 0, 5)], BlockSet(((1.0, 1.1),)), electrodes)
    findings = inspect_file(write(tmp_path / "a.nwb", [_probe("P", 1, electrodes)], [part]))
    assert "check_data_orientation" in {finding["check"] for finding in findings}
    assert [finding for finding in findings if blocks(finding)] == []


def test_any_other_table_on_its_side_still_blocks():
    from wl_xsavefile.nwb.validate import blocks

    finding = {"check": "check_data_orientation", "importance": "CRITICAL", "message": "x", "object": "x"}
    assert not blocks({**finding, "location": "/processing/ecephys/LFP/insertion-1"})
    assert blocks({**finding, "location": "/processing/behavior/PupilTracking/pupil_left"})
    assert blocks({**finding, "check": "check_electrical_series_dims", "location": "/processing/ecephys/LFP/insertion-1"})


def test_two_builds_are_the_same_file_by_their_checksums(path, signals, tmp_path):
    from wl_xsavefile.nwb.checksums import dataset_checksums

    first, second = dataset_checksums(path), dataset_checksums(write(tmp_path / "b.nwb", PROBES, signals))
    assert first == second
    assert {"/processing/ecephys/LFP/insertion-1/data", "/processing/ecephys/MUA_insertion-2/timestamps"} <= {
        row["dataset_path"] for row in first}


def test_a_signal_file_that_goes_while_it_is_copied_leaves_no_file(signals, tmp_path):
    folder = tmp_path / "signals"
    folder.mkdir()
    parts = _signals(folder)
    parts[-1].pieces[-1].path.unlink()
    with pytest.raises(OSError):
        write(tmp_path / "nwb" / "a.nwb", PROBES, parts)
    assert list((tmp_path / "nwb").iterdir()) == []


def test_a_file_that_the_disk_has_no_room_for_is_not_begun(signals, tmp_path, monkeypatch):
    """A disk that fills while HDF5 writes can end the process, with no exception to catch. So the room is looked at
    first, here on a disk with 5 GB left for a signal of 16 GB. (Not a signal larger than any disk: hdmf's iterator takes
    43 bytes for each million samples, and 43 GB of them once ended another test's process.)"""
    monkeypatch.setattr(shutil, "disk_usage", lambda _path: shutil._ntuple_diskusage(10**14, 10**14, 5 * 10**9))
    long = dataclasses.replace(signals[0], n_samples=10**9)
    with pytest.raises(OSError) as raised:
        write(tmp_path / "nwb" / "a.nwb", PROBES, [long])
    assert raised.value.errno == errno.ENOSPC and list((tmp_path / "nwb").iterdir()) == []


def _halfway(caller, path):
    """In the process that writes: what it had written is there, and it is gone. Never the `caller`'s own."""
    assert os.getpid() != caller, "the process that was to be killed is the test's own"
    path.write_bytes(b"half")
    os.kill(os.getpid(), signal.SIGSEGV)


def test_a_process_that_ends_while_it_writes_leaves_no_half_of_a_file(tmp_path, monkeypatch):
    monkeypatch.setattr(assemble, "_write", _halfway)
    with pytest.raises(OSError, match="SIGSEGV"):
        assemble.write_file(os.getpid(), tmp_path / "a.nwb")
    assert list(tmp_path.iterdir()) == []


_LEFT = """
import pathlib, sys
from tests.nwb import test_signals_written as tests
from wl_xsavefile.nwb import assemble
assemble._write = tests._slowly
assemble.write_file(None, pathlib.Path(sys.argv[1]))
"""


def _slowly(_data, path):
    """Half of a file, then the rest when it is told to, and a word that it is done."""
    path.write_bytes(b"old")
    folder = path.parent.parent
    (folder / "begun").touch()
    while not (folder / "go").exists():
        time.sleep(0.02)
    with open(path, "ab") as file:
        file.write(b"er")
    (folder / "done").touch()


def _until(there) -> None:
    for _ in range(3000):
        if there():
            return
        time.sleep(0.02)
    raise AssertionError("it never came")


def test_a_writer_that_outlives_its_daemon_puts_nothing_into_place(tmp_path):
    """The daemon is killed, its writer goes on, and the next daemon writes the same file meanwhile."""
    path = tmp_path / "nwb" / "a.nwb"
    daemon = subprocess.Popen([executable, "-c", _LEFT, str(path)], env={**os.environ, "PYTHONPATH": os.getcwd()})
    try:
        _until((tmp_path / "begun").exists)
        daemon.kill()
        daemon.wait()
        (left,) = path.parent.iterdir()
        with write_whole(path) as partial:
            assert partial != left
            partial.write_bytes(b"ne")
            (tmp_path / "go").touch()
            _until((tmp_path / "done").exists)
            time.sleep(0.5)
            assert not path.exists() and partial.read_bytes() == b"ne"
            partial.write_bytes(b"new")
        assert path.read_bytes() == b"new"
    finally:
        daemon.kill()
        (tmp_path / "go").touch()


def test_what_was_never_whole_is_removed_and_nothing_else(tmp_path):
    folder = tmp_path / "monk01" / "2025-06-10_01"
    folder.mkdir(parents=True)
    for name in ("a.nwb", "a.nwb.0123456789ab.partial", "b.nwb.partial"):
        (folder / name).touch()
    (folder / "c.partial").mkdir()
    (said,) = clear_partials(tmp_path)
    assert "c.partial" in said and sorted(found.name for found in folder.iterdir()) == ["a.nwb", "c.partial"]


def test_the_room_a_file_needs_is_all_it_holds_uncompressed(path, signals, monkeypatch, tmp_path):
    from wl_xsavefile.nwb import write as writing

    asked = []
    room = writing.require_room
    monkeypatch.setattr(writing, "require_room", lambda folder, n_bytes: asked.append((folder, n_bytes)) or room(folder, n_bytes))
    write(tmp_path / "a.nwb", PROBES, signals)
    held = []
    with h5py.File(path, "r") as handle:
        handle.visititems(lambda name, item: held.append(item.size * item.dtype.itemsize) if isinstance(item, h5py.Dataset)
                          and not name.startswith("specifications") else None)
    ((folder, n_bytes),) = asked
    assert folder == tmp_path and sum(held) <= n_bytes < 1.2 * sum(held)


BUILD = """
import json, pathlib, sys
from tests.nwb.test_signals_written import _probe, write
from wl_xsavefile.nwb.signals import Found, join
from wl_xsavefile.nwb.trim import BlockSet
on = list(range(384))
labels = {e: ("good", False) for e in on}
found = [Found("a", 0.0, 1e9, path=pathlib.Path(args[0]), labels=labels)]
part = join("mua", "P", found, BlockSet(((0.0, 1e9),)), on)
write(pathlib.Path(args[1]), [_probe("P", 1, on)], [part])
result = part.n_samples
"""


def test_a_large_signal_is_written_in_little_memory(large_folder):
    """600 MB of one signal, which a probe has in a quarter of an hour."""
    n = 800_000
    source = large_folder / "big.h5"
    small = found(large_folder, "mua", list(range(384)), 0, 1)
    with h5py.File(small.path, "r") as old, h5py.File(source, "w") as new:
        new.attrs.update(old.attrs)
        new["electrode"], new["gaps_s"] = old["electrode"][:], np.zeros((0, 2))
        new["time_s"], new["sample"] = np.arange(n) / 1000, np.arange(n)
        stored = new.create_dataset("signal", (n, 384), np.int16, chunks=(1000, 32), compression="gzip",
                                    compression_opts=1, shuffle=True)
        block = np.repeat((np.arange(50_000) % 500).astype(np.int16)[:, None], 384, axis=1)
        for start in range(0, n, len(block)):
            stored[start:start + len(block)] = block
    written, peak = peak_of(BUILD, source, large_folder / "big.nwb")
    assert written == n and peak < 1_000_000_000, f"{peak / 1e6:.0f} MB"
    with h5py.File(large_folder / "big.nwb", "r") as handle:
        data = handle["processing/ecephys/MUA_insertion-1/data"]
        np.testing.assert_array_equal(data[555_000:555_010, 383], np.arange(555_000, 555_010) % 500)
