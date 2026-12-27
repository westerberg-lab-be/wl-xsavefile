"""`ephys.Signal` through the daemon (design spec `2026-12-25-neural-signals-design.md` sections 4, 5 and 7): the LFP
and the MUA of every probe in every segment, as files beside the session's folder, each value at its session time."""

from __future__ import annotations

import datetime
import json
import os
from pathlib import Path

import numpy as np
import pytest
import spikeinterface

from tests.ephys.recorded_run import AP_BIT_UV, LF_BIT_UV, imro_1, write_band
from tests.ephys.test_chain import AP_HZ, LF_HZ, N, _brain
from tests.identities import new_animal, new_serial
from tests.other_process import other_process
from tests.schema.test_preprocessing import (
    BANKS,
    _age,
    _folder,
    _made_again,
    _no_lf,
    _on,
    _other_defaults,
    _pass,
    _put,
    _segment,
    _standing,
    _status,
    _write,
)
from tests.schema.test_spikeglx_restart import _session

#: Each probe's clock against the NI card's, and the NI card's against session time.
PPM, NI_PPM = {"imec0": 400.0, "imec1": -250.0}, 18.0
PRE_ROLL_S = 0.7
#: Session seconds of what is planted: a slow wave in every channel's LF band, and a burst at 2 kHz on two in the AP.
EVENTS = (3.2, 7.7, 10.9)
BURST = [70, 71]
#: Session seconds of what the second probe missed.
GAP = (5.0, 5.2)


def _probe_s(session_s, stream: str):
    """Seconds of the probe's file at session time, as the generator's clocks have it."""
    return (np.asarray(session_s) * (1 + NI_PPM * 1e-6) + PRE_ROLL_S) * (1 + PPM[stream] * 1e-6)


def _planted_run(directory: Path, stream: str, serial: str) -> None:
    """The events on that probe's own clock, in files as long as the generator's and with their wave."""
    (meta,) = directory.glob(f"*_{stream}.ap.meta")
    for band, rate_hz, bit_uv in (("ap", AP_HZ, AP_BIT_UV), ("lf", LF_HZ, LF_BIT_UV)):
        (old,) = directory.glob(f"*_{stream}.{band}.bin")
        n_saved = next(int(line.partition("=")[2]) for line in old.with_suffix(".meta").read_text().splitlines()
                       if line.startswith("nSavedChans="))
        sync = np.fromfile(old, dtype="<i2").reshape(-1, n_saved)[:, -1]
        t = np.arange(len(sync)) / rate_hz
        uv = _brain(rate_hz, len(sync) / rate_hz + 1)[:len(sync)]
        for at in _probe_s(EVENTS, stream):
            if band == "lf":
                uv += 4000 * np.exp(-((t - at) / 0.005) ** 2 / 2)[:, None]
            else:
                burst = 400 * np.sin(2 * np.pi * 2000 * (t - at)) * np.exp(-((t - at) / 0.003) ** 2 / 2)
                uv[:, BURST] += burst[:, None]
        if stream == "imec1":
            first, last = np.round(_probe_s(GAP, stream) * rate_hz).astype(int)
            uv[first:last] = 0
        path = write_band(directory, meta.name.removesuffix(".ap.meta"), np.round(uv / bit_uv).astype(np.int16), band,
                          saved=np.arange(N), imDatPrb_sn=serial, imro=imro_1(banks=BANKS))
        np.memmap(path, dtype="<i2", mode="r+").reshape(-1, N + 1)[:, -1] = sync


def _recorded(tmp_path_factory, write, probes=1, **said):
    """`(key, serials)` of a landed session whose probes `write` recorded."""
    session, serials = new_animal().session(), [new_serial() for _ in range(probes)]

    def mutate(directory: Path) -> None:
        for number, serial in enumerate(serials):
            write(directory, f"imec{number}", serial)

    _recipe, key = _session(
        tmp_path_factory, mutate, subject=session.subject, session_id=session.session_id,
        session_datetime=session.session_datetime, runs=True, probe_serial=serials[0],
        extra_probes=[{"serial": serial} for serial in serials[1:]], **said)
    return key, serials


@pytest.fixture(scope="module")
def sessions(dj_conn, prefix, tmp_path_factory):
    """Each `(key, serials)`, after the pass that placed its probes. Deleted when the module ends."""
    from wl_xsavefile import daemon
    from wl_xsavefile.schema import pipeline
    from wl_xsavefile.synth.recipe import SyncWaveSpec

    def without_lf(directory: Path, stream: str, serial: str) -> None:
        _write(directory, stream, serial)
        _no_lf(directory)

    daemon.activate_all(prefix=prefix)
    made = {
        "clocks": _recorded(tmp_path_factory, _planted_run, probes=2, system_drift_ppm=[["spikeglx", NI_PPM]],
                            sync_wave=SyncWaveSpec(probe_drift_ppm=(PPM["imec0"], PPM["imec1"]))),
        "one": _recorded(tmp_path_factory, _write), "no_lf": _recorded(tmp_path_factory, without_lf),
        "swapped": _recorded(tmp_path_factory, _write, probes=2),
        "corrected": _recorded(tmp_path_factory, _write, probes=2),
    }
    _pass(prefix, made["one"][0])
    for key, serials in made.values():
        _put(key, serials, prefix)
    report = daemon.run_once(prefix=prefix)
    mine = [error for error in report["errors"] if error.startswith("Signal: ")
            or any(key["subject"] in error for key, _serials in made.values())]
    assert not mine, mine
    yield made
    for key, _serials in made.values():
        (pipeline.Session & key).delete(prompt=False)


@pytest.fixture
def one(sessions):
    """The session "one", as it was afterwards: no choice, and the default rows alone, with their signals and no other
    file."""
    from wl_xsavefile.schema import ephys

    key, _serials = sessions["one"]
    yield key
    if chosen := (ephys.PreprocessingChoice & key).keys():
        (ephys.Preprocessing & chosen).delete(prompt=False)
        (ephys.PreprocessingChoice & chosen).delete(prompt=False)
    ephys.Preprocessing.populate(key)
    ephys.Signal.populate(key)
    for left in set(_files(key)) - {ephys.signal_path(row) for row in _rows(key)}:
        left.unlink()


def _rows(key, **where) -> list[dict]:
    from wl_xsavefile.schema import ephys

    return (ephys.Signal & key & where).to_dicts(order_by=("insertion_number", "kind", "paramset_idx", "signal_idx"))


def _made(key, **where) -> list[dict]:
    """`_rows`, of which there are some."""
    rows = _rows(key, **where)
    assert rows
    return rows


def _where(row) -> dict:
    from wl_xsavefile.schema import ephys

    return {name: row[name] for name in ephys.Signal.primary_key}


def _signals_folder(key) -> Path:
    from wl_xsavefile.schema import ephys

    return ephys.signals_dir(_folder(key).parent)


def _files(key) -> list[Path]:
    return sorted(path for path in _signals_folder(key).rglob("*") if path.is_file())


# -- what is made ----------------------------------------------------------------------------------------------------


def test_every_probe_has_both_signals_after_the_pass_that_placed_it(sessions):
    from wl_xsavefile.contracts.done import blake3_file
    from wl_xsavefile.schema import ephys

    key = sessions["clocks"][0]
    rows = _rows(key)
    assert [(row["insertion_number"], row["kind"], row["paramset_type"], row["signal_type"], row["stream"])
            for row in rows] == [
        (number, kind, f"preprocessing_{band}", kind, f"imec{number - 1}")
        for number in (1, 2) for kind, band in (("lfp", "lf"), ("mua", "ap"))]
    for row in rows:
        assert row["problem"] == "" and row["rate_hz"] == {"lfp": 500.0, "mua": 1000.0}[row["kind"]]
        assert row["early_ms"] == pytest.approx({"lfp": 1.13, "mua": 0.74}[row["kind"]], abs=0.01)
        path = ephys.signal_path(row)
        assert blake3_file(path) == row["digest"] and path.stat().st_size == row["n_bytes"]
        with ephys.open_signal(row) as signal:
            assert len(signal) == row["n_samples"]
            assert signal.attrs["scale_uv"] == row["scale_uv"] and signal.attrs["edge_ms"] == row["edge_ms"]
            assert signal.attrs["rate_hz"] == row["rate_hz"]
            assert signal.attrs["source_rate_hz"] == {"lfp": 2500.0, "mua": 30_000.0}[row["kind"]]
            assert (signal.attrs["clock_method"], signal.attrs["clock_reason"]) == ("wave", "")
            assert signal.attrs["software"] == f"SpikeInterface {spikeinterface.__version__}"
            assert sorted(signal.electrodes) == _on(range(N))
            said = json.loads(signal.attrs["parameters"])
            assert said["reference_mode"] == ("none" if row["kind"] == "lfp" else "global_cmr")
            assert (f"{row['kind']}_rate_hz") in said
    assert _files(key) == sorted(ephys.signal_path(row) for row in rows)


def test_a_file_whose_clock_is_by_the_headers_alone_says_so_and_why(sessions):
    """No wave is on that probe, so its times may be a third of a second out after 8 hours."""
    from wl_xsavefile.schema import ephys

    for row in _made(sessions["one"][0]):
        clock = (ephys.ProbeClock & {name: row[name] for name in ephys.ProbeClock.primary_key}).fetch1()
        assert clock["method"] == "header" and clock["reason"]
        with ephys.open_signal(row) as signal:
            assert (signal.attrs["clock_method"], signal.attrs["clock_reason"]) == ("header", clock["reason"])


def test_the_files_are_beside_the_sessions_folder_and_not_in_it(sessions):
    """Archiving copies that folder whole, and freeing refuses a file in it that the archive lacks."""
    for key, _serials in sessions.values():
        session_dir = _folder(key).parent
        assert _signals_folder(key).parent == session_dir.parent
        assert not list(session_dir.rglob("*.h5"))


@pytest.mark.parametrize("number", [1, 2])
def test_each_sample_is_at_its_session_time_by_its_own_probes_clock(sessions, number):
    from wl_xsavefile.schema import ephys

    stream = f"imec{number - 1}"
    for row in _made(sessions["clocks"][0], insertion_number=number):
        rate_hz = LF_HZ if row["kind"] == "lfp" else AP_HZ
        with ephys.open_signal(row) as signal:
            at, sample = signal.times(slice(None)), signal.samples(slice(None))
        np.testing.assert_allclose(_probe_s(at, stream), sample / rate_hz, atol=5e-5)
        assert np.all(sample % (5 if row["kind"] == "lfp" else 30) == 0) and sample[0] == 0


@pytest.mark.parametrize("number", [1, 2])
def test_what_was_planted_is_found_at_its_session_time_in_both_signals(sessions, number):
    from wl_xsavefile.schema import ephys

    where = _on([BURST[0]])[0]
    for row in _made(sessions["clocks"][0], insertion_number=number):
        half_s = 0.02 if row["kind"] == "lfp" else 0.012
        with ephys.open_signal(row) as signal:
            t = signal.times(slice(None))
            column = signal.electrodes.tolist().index(where)
            uv = signal.read([column], slice(None))[:, 0]
        for event in EVENTS:
            near = np.abs(t - event) < half_s
            weight = uv[near] - np.median(uv)
            assert weight.max() > 5 * np.std(uv[(t > 1) & (t < 3)])
            assert np.sum(weight * t[near]) / weight.sum() == pytest.approx(event, abs=5e-4)


def test_what_a_probe_missed_is_a_gap_in_both_its_signals_and_in_no_other(sessions):
    from wl_xsavefile.schema import ephys

    for row in _made(sessions["clocks"][0]):
        gaps = (ephys.Signal.Gap & _where(row)).to_dicts(order_by="start_s")
        with ephys.open_signal(row) as signal:
            t = signal.times(slice(None))
            assert [(gap["start_s"], gap["stop_s"]) for gap in gaps] == [tuple(gap) for gap in signal.gaps]
        if row["insertion_number"] == 1:
            assert gaps == [] and np.diff(t).max() < 2.1e-3
            continue
        (gap,) = gaps
        assert (gap["start_s"], gap["stop_s"]) == pytest.approx(GAP, abs=5e-4)
        edge_s, step = row["edge_ms"] / 1000, 1 / row["rate_hz"]
        (k,) = np.flatnonzero(np.diff(t) > 2.1 * step)
        assert 0 <= GAP[0] - edge_s - t[k] < step + 5e-4 and 0 <= t[k + 1] - GAP[1] - edge_s < step + 5e-4


def test_the_values_are_those_of_the_filtered_recording(sessions):
    from wl_xsavefile.ephys.params import SignalParams
    from wl_xsavefile.ephys.signals import pieces, plan
    from wl_xsavefile.schema import ephys

    for row in _made(sessions["one"][0]):
        recording = ephys.filtered_recording(row)
        kept = plan(recording.get_num_samples(), recording.get_sampling_frequency(), row["kind"], SignalParams(),
                    np.empty((0, 2)))
        expected = np.concatenate([uv for _part, uv in pieces(recording, row["kind"], SignalParams(), kept)])
        # At the file's two ends the signal is made as if the first and the last value had stood (`gaps.held`).
        clear = slice(np.searchsorted(kept.sample, 0.05 * recording.get_sampling_frequency()), -50)
        with ephys.open_signal(row) as signal:
            # Within one step, of which rounding is half. How a recording is cut for the filters moves the MUA by up to
            # 0.008 uV, and this one ends in a cliff, of which a little is left 50 ms away.
            np.testing.assert_allclose(signal.read(slice(None), clear), expected[clear], atol=row["scale_uv"])
            assert signal.electrodes.tolist() == recording.get_property("electrode").tolist()


def test_a_second_pass_adds_nothing(sessions, prefix):
    before = _rows(sessions["one"][0]), _files(sessions["one"][0])
    _pass(prefix, sessions["one"][0])
    assert (_rows(sessions["one"][0]), _files(sessions["one"][0])) == before


def test_a_band_that_cannot_be_filtered_has_no_signal_and_says_why(sessions):
    """Without its LF file a Neuropixels 1.0 has no LFP, and its MUA is as good as any."""
    from wl_xsavefile.schema import ephys

    lfp, mua = _rows(sessions["no_lf"][0])
    assert "the LF file is gone" in lfp["problem"] and (lfp["path"], lfp["n_samples"], lfp["digest"]) == (None,) * 3
    assert mua["problem"] == "" and _files(sessions["no_lf"][0]) == [ephys.signal_path(mua)]
    for asked in (ephys.open_signal, ephys.signal_path):
        with pytest.raises(ValueError, match="the LF file is gone"):
            asked(lfp)


# -- which one holds -------------------------------------------------------------------------------------------------


def test_the_signals_wanted_are_those_of_the_filters_that_hold(sessions):
    """The table asks for them all at once, `held_preprocessing` for one probe: they must not differ."""
    from wl_xsavefile.schema import ephys

    for key, _serials in sessions.values():
        for segment in (ephys.SegmentConfig & key).keys():
            for band, kind in (("lf", "lfp"), ("ap", "mua")):
                _agree(segment, band)
                (row,) = _rows(segment, kind=kind)
                assert ephys.held_signal(segment, kind) == _where(row)


def _agree(segment, band) -> dict:
    """The row of `band`'s filters that holds, by both ways to ask for it."""
    from wl_xsavefile.schema import ephys

    (found,) = (ephys._holding() & segment & {"paramset_type": f"preprocessing_{band}"}).keys()
    assert found == ephys.held_preprocessing(segment, band)
    return found


def test_a_persons_choice_makes_a_second_signal_that_holds_and_keeps_the_first(one, prefix):
    from wl_xsavefile.schema import ephys

    segment = _segment(one)
    (before,) = _rows(one, kind="mua")
    chosen = ephys.choose_preprocessing(segment, "ap", {"labels": {7: "dead"}, "reference_mode": "none"})
    # It is the one asked for from now on, though it is not made yet.
    held = ephys.held_signal(segment, "mua")
    assert {name: held[name] for name in chosen} == chosen and not ephys.Signal & held
    assert ephys.signals_waiting(one) == (0, 0)  # its filters come first, and `bands_waiting` waits for those
    _pass(prefix, one)
    first, second = _rows(one, kind="mua")
    assert first == before and _where(second) == held == ephys.held_signal(segment, "mua")
    assert first["digest"] != second["digest"] and len(_files(one)) == 3
    assert ephys.held_signal(segment, "lfp") == _where(_rows(one, kind="lfp")[0])
    # The first set chosen again: nothing is to be made, and the newest choice holds, not the newest row.
    ephys.choose_preprocessing(segment, "ap", {})
    assert ephys.held_signal(segment, "mua") == _where(first) and ephys.signals_waiting(one) == (0, 0)
    assert _agree(segment, "ap")["paramset_idx"] == first["paramset_idx"]
    ephys.choose_preprocessing(segment, "ap", {"labels": {7: "dead"}, "reference_mode": "none"})
    assert ephys.held_signal(segment, "mua") == _where(second)
    assert _agree(segment, "ap")["paramset_idx"] == second["paramset_idx"]
    assert not ephys.Signal().key_source & one


def test_the_states_are_those_of_the_signals_that_hold(sessions):
    """The listing asks for all of them at once, and `held_signal` for one probe: they must not differ."""
    from wl_xsavefile.schema import ephys

    keys = [key for key, _serials in sessions.values()]
    states = ephys.signal_states(keys)
    placed = (ephys.SegmentConfig * ephys.ProbeInsertion.proj("probe_serial") & keys).to_dicts()
    assert set(states) == {tuple(row[name] for name in ephys.STATE_KEY) for row in placed} and len(placed) == 6
    for row in placed:
        said = states[tuple(row[name] for name in ephys.STATE_KEY)]
        for kind in ("lfp", "mua"):
            held = ephys.Signal & ephys.held_signal(row, kind)
            assert said[kind] == ("failed" if held.fetch1("problem") else "present")
    key, (serial,) = sessions["no_lf"]
    assert [said for where, said in states.items() if where[-1] == serial] == [{"lfp": "failed", "mua": "present"}]


def test_a_signal_that_is_to_be_made_again_is_waited_for(one, prefix):
    from wl_xsavefile.schema import ephys

    def said():
        (states,) = ephys.signal_states([one]).values()
        return states["lfp"], states["mua"]

    assert said() == ("present", "present")
    ephys.choose_preprocessing(_segment(one), "ap", {"labels": {7: "dead"}, "reference_mode": "none"})
    assert said() == ("present", "waiting")  # the older one is there, and no longer the one to use
    ephys.Preprocessing.populate(one)
    assert said() == ("present", "waiting")
    ephys.Signal.populate(one)
    assert said() == ("present", "present")


def test_of_two_signals_of_the_same_filters_the_first_made_is_the_one_that_holds(one):
    """The second is by other parameters of the signal's own, and could not be made."""
    from wl_xsavefile.schema import ephys, paramset

    (row,) = _rows(one, kind="lfp")
    other = paramset.register("lfp", {"lfp_lowpass_hz": 90.0})
    second = {**row, "signal_idx": other, "problem": "bad", "made_at": row["made_at"] + datetime.timedelta(seconds=1)}
    ephys.Signal.insert1(second, allow_direct_insert=True)
    try:
        (states,) = ephys.signal_states([one]).values()
        assert states["lfp"] == "present" and ephys.held_signal(_segment(one), "lfp") == _where(row)
    finally:
        (ephys.Signal & _where(second)).delete(prompt=False)


def test_a_probe_that_stimulated_says_so_and_two_insertions_have_the_worse(one, monkeypatch):
    """By words, since no stage can place an Intan's probe, or a probe that was moved while it recorded."""
    from wl_xsavefile.ephys.preprocessing import STIMULATED
    from wl_xsavefile.schema import ephys

    row = _where(_rows(one, kind="mua")[0])
    ephys.Signal.update1({**row, "problem": f"{STIMULATED}: x"})
    try:
        (states,) = ephys.signal_states([one]).values()
        assert states == {"lfp": "present", "mua": "stimulated"}
    finally:
        ephys.Signal.update1({**row, "problem": ""})
    assert [ephys.worst_state(states) for states in (
        ["present"], ["present", "stimulated"], ["stimulated", "failed"], ["failed", "waiting", "present"])] == [
        "present", "stimulated", "failed", "waiting"]


def test_of_two_rows_by_default_sets_the_first_holds_and_gets_the_signal(one, prefix, monkeypatch):
    """A person asked for a later version's defaults, and took that back."""
    from wl_xsavefile.schema import ephys

    segment, before = _segment(one), _rows(one)
    first = _agree(segment, "ap")
    with monkeypatch.context() as patched:
        _other_defaults(patched)
        ephys.register_default_paramsets()
        later = ephys.choose_preprocessing(segment, "ap", {"dead": -0.45})
        ephys.Preprocessing.populate(segment)
    assert _agree(segment, "ap") == later != first
    try:
        (ephys.PreprocessingChoice & later).delete(prompt=False)
        assert len(ephys.Preprocessing & segment & "by_default" & {"paramset_type": "preprocessing_ap"}) == 2
        assert _agree(segment, "ap") == first
        _pass(prefix, one)
        assert _rows(one) == before
    finally:
        (ephys.Preprocessing & later).delete(prompt=False)


def test_a_change_of_the_defaults_does_not_touch_a_signal_that_is_made(one, prefix, monkeypatch):
    """Neither one of the filters', nor one of the signals' own."""
    from wl_xsavefile.ephys.params import checked
    from wl_xsavefile.schema import ephys

    segment, before = _segment(one), _rows(one)
    with monkeypatch.context() as patched:
        _other_defaults(patched)
        _pass(prefix, one)
        assert _rows(one) == before and ephys.signals_waiting(one) == (0, 0)
    slower = {"lfp": {"lfp_lowpass_hz": 100.0}, "mua": {"mua_lowpass_hz": 200.0}}
    with monkeypatch.context() as patched:
        patched.setattr(ephys, "checked", lambda kind, params: checked(kind, {**slower.get(kind, {}), **params}))
        # Before the new sets are registered, and after.
        assert ephys.signals_waiting(one) == (0, 0)
        assert ephys.held_signal(segment, "lfp") == _where(before[0])
        _pass(prefix, one)
        assert _rows(one) == before and ephys.held_signal(segment, "lfp") == _where(before[0])
        # One that was never made is made by the new set.
        (ephys.Signal & _where(before[0])).delete(prompt=False)
        assert ephys.signals_waiting(one) == (0, 1)
        _pass(prefix, one)
        lfp, mua = _rows(one)
        assert mua == before[1] and lfp["signal_idx"] > before[0]["signal_idx"]
        assert lfp["edge_ms"] == pytest.approx(2 * before[0]["edge_ms"], rel=0.05)
    assert ephys.held_signal(segment, "lfp") == _where(lfp)
    (ephys.Signal & _where(lfp)).delete(prompt=False)


def test_a_file_that_is_not_the_one_written_is_not_read(one):
    import shutil

    from wl_xsavefile.ephys.signal_file import Damaged
    from wl_xsavefile.schema import ephys

    lfp, mua = _rows(one)
    kept = ephys.signal_path(lfp).read_bytes()
    try:
        shutil.copyfile(ephys.signal_path(mua), ephys.signal_path(lfp))
        with pytest.raises(Damaged):
            ephys.open_signal(lfp)
    finally:
        ephys.signal_path(lfp).write_bytes(kept)


# -- files and disks that fail ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("gone", ["folder", "ap_bin", "lf_meta", "lf_bin"])
def test_files_that_are_gone_are_waited_for_and_never_recorded(one, tmp_path, gone):
    """The filters found them, so one that is missing now is a session's folder on its way out."""
    from wl_xsavefile.schema import ephys

    row = _rows(one)[0 if gone.startswith("lf") else 1]
    folder = _folder(one)
    moved = {"folder": folder, "ap_bin": next(folder.glob("*_imec0.ap.bin")),
             "lf_meta": next(folder.glob("*_imec0.lf.meta")), "lf_bin": next(folder.glob("*_imec0.lf.bin"))}[gone]
    (ephys.Signal & _where(row)).delete(prompt=False)
    moved.rename(tmp_path / "away")
    try:
        with pytest.raises(FileNotFoundError):
            ephys.Signal.populate(_where(row))
        assert not ephys.Signal & _where(row)
    finally:
        (tmp_path / "away").rename(moved)


def test_a_full_disk_leaves_neither_a_row_nor_a_file_and_is_tried_again(one, prefix, monkeypatch):
    from wl_xsavefile import daemon
    from wl_xsavefile.ephys import signal_file
    from wl_xsavefile.schema import ephys

    (row,) = _rows(one, kind="mua")
    ephys.signal_path(row).unlink()
    (ephys.Signal & _where(row)).delete(prompt=False)

    def full(*_args):
        raise RuntimeError("Can't write data (errno = 28, error message = 'No space left on device')")

    def errors() -> list[str]:
        return [error for error in daemon.run_once(prefix=prefix)["errors"] if one["subject"] in error]

    try:
        with monkeypatch.context() as patched:
            patched.setattr(signal_file, "apart", full)
            (said,) = errors()
        assert "Signal" in said and "No space left" in said
        assert not ephys.Signal & _where(row) and len(_files(one)) == 1
        _age(ephys.Signal, one, 58)
        assert errors() == [] and set(_status(ephys.Signal, one)) == {"error"}
        _age(ephys.Signal, one, 61)
        assert errors() == [] and len(_rows(one)) == 2 and _status(ephys.Signal, one) == []
    finally:
        _made_again(ephys.Signal, one)


def test_a_session_freed_while_a_signal_is_made_gets_neither_the_row_nor_the_file(one, tmp_path, monkeypatch):
    """Its rows and its folder went when it was freed, and this would be left for good."""
    from wl_xsavefile.ephys import making
    from wl_xsavefile.schema import ephys

    (row,) = _rows(one, kind="lfp")
    ephys.signal_path(row).unlink()
    (ephys.Signal & _where(row)).delete(prompt=False)
    session_dir, write = _folder(one).parent, making.write

    def freed_meanwhile(*args, **said):
        digest = write(*args, **said)
        session_dir.rename(tmp_path / "away")
        return digest

    try:
        with monkeypatch.context() as patched:
            patched.setattr(making, "write", freed_meanwhile)
            with pytest.raises(FileNotFoundError):
                ephys.Signal.populate(_where(row))
    finally:
        (tmp_path / "away").rename(session_dir)
    assert not ephys.Signal & _where(row) and len(_files(one)) == 1


#: Another process that makes the signals under one key, and waits before the file is written or once it is.
_MAKES = """
import json
from wl_xsavefile.ephys import making
from wl_xsavefile.schema import ephys

daemon.activate_all(prefix=PREFIX)
write, when = making.write, argv[3]

def waiting(path, *args, **kwargs):
    if when == "before":
        say(path)
        told()
    digest = write(path, *args, **kwargs)
    if when == "after":
        say(path)
        told()
    return digest

making.write = waiting
result = ephys.Signal.populate(argv[2], reserve_jobs=True, suppress_errors=True)
say(json.dumps([error for _key, error in result["error_list"]]))
"""


def _sql(row) -> str:
    from wl_xsavefile.schema import ephys

    return " AND ".join(f"`{name}` = '{row[name]}'" for name in ephys.Signal.primary_key)


def _unmade(row) -> None:
    from wl_xsavefile.schema import ephys

    ephys.signal_path(row).unlink()
    (ephys.Signal & _where(row)).delete(prompt=False)


@pytest.mark.parametrize("when", ["before", "after"])
def test_a_session_is_held_for_as_long_as_another_process_makes_its_signal(one, prefix, when):
    from wl_xsavefile.archive.in_use import InUse, moving

    (row,) = _rows(one, kind="lfp")
    _unmade(row)
    session_dir = _folder(one).parent
    with other_process(_MAKES, prefix, _sql(row), when) as other:
        other.hears()
        with pytest.raises(InUse), moving(session_dir):
            pass
        other.tell()
        assert other.hears() == "[]" and other.ends() == 0
    with moving(session_dir):
        pass
    assert [made["digest"] for made in _rows(one, kind="lfp")] == [row["digest"]]
    assert _files(one) == sorted(path for path in map(_path, _rows(one)))


def _path(row) -> Path:
    from wl_xsavefile.schema import ephys

    return ephys.signal_path(row)


@pytest.mark.parametrize("table", ["ProbeClock", "Preprocessing", "Signal"])
def test_a_session_that_is_being_freed_is_read_by_none(one, table):
    from wl_xsavefile import daemon
    from wl_xsavefile.archive.in_use import InUse, moving
    from wl_xsavefile.schema import ephys

    row = _rows(one)[0]
    (getattr(ephys, table) & one).delete(prompt=False)
    try:
        with moving(_folder(one).parent), pytest.raises(InUse) as raised:
            getattr(ephys, table).populate(one)
        # As a fault of the machine it is tried again after an hour.
        assert daemon._passes(f"{type(raised.value).__name__}: {raised.value}")
        assert not getattr(ephys, table) & one
    finally:
        ephys.ProbeClock.populate(one)
    assert row["path"]


def test_a_signal_whose_session_is_being_freed_when_it_is_done_is_not_kept(one, monkeypatch):
    from wl_xsavefile.archive.in_use import InUse, moving
    from wl_xsavefile.schema import ephys

    (row,) = _rows(one, kind="lfp")
    _unmade(row)
    insert = ephys.Signal.make_insert

    def being_freed(self, *args):
        assert len(_files(one)) == 2
        with moving(_folder(one).parent):
            insert(self, *args)

    with monkeypatch.context() as patched:
        patched.setattr(ephys.Signal, "make_insert", being_freed)
        with pytest.raises(InUse):
            ephys.Signal.populate(_where(row))
    assert not ephys.Signal & _where(row) and len(_files(one)) == 1


def test_a_signal_that_went_with_the_old_copy_of_its_session_is_not_kept(one, monkeypatch):
    """Freed and restored between the computation and its row: the folder is there again, and the file is not."""
    from wl_xsavefile import daemon
    from wl_xsavefile.schema import ephys

    (row,) = _rows(one, kind="lfp")
    _unmade(row)
    insert = ephys.Signal.make_insert

    def restored(self, key, problem, made, path, *args):
        (ephys.signals_dir(_folder(one).parent) / path).unlink()
        insert(self, key, problem, made, path, *args)

    with monkeypatch.context() as patched:
        patched.setattr(ephys.Signal, "make_insert", restored)
        with pytest.raises(FileNotFoundError) as raised:
            ephys.Signal.populate(_where(row))
    assert daemon._passes(f"{type(raised.value).__name__}: {raised.value}")
    assert not ephys.Signal & _where(row)
    ephys.Signal.populate(_where(row))
    assert len(_files(one)) == 2


def _relinked() -> tuple[int, list[str]]:
    """What a pass does of a corrected position."""
    from wl_xsavefile import daemon

    daemon._montage_stage()
    return daemon._link_stage()


@pytest.mark.parametrize("corrected", ["once", "and_back"])
def test_a_link_corrected_while_another_process_makes_the_signal_does_not_wait_and_loses_nothing(
        sessions, prefix, corrected):
    """The other finds that what it had read is gone, and stores nothing. What is made since is not taken for its."""
    from wl_xsavefile.schema import ephys

    key, serials = sessions["corrected"]
    _put(key, serials, prefix, seq=1 if corrected == "once" else 3)
    _pass(prefix, key)
    (row,) = _rows(key, kind="lfp", insertion_number=1)
    _unmade(row)
    with other_process(_MAKES, prefix, _sql(row), "after") as other:
        first = Path(other.hears())
        _put(key, serials[::-1], prefix, seq=2 if corrected == "once" else 4)
        assert _relinked() == (2, []) and first.is_file()
        if corrected == "and_back":
            _put(key, serials, prefix, seq=5)
            assert _relinked() == (2, [])
        ephys.Preprocessing.populate(key)
        ephys.Signal.populate(key)
        # Its maker is still at work, so it is not taken for left behind.
        assert first.is_file()
        rows = _rows(key)
        other.tell()
        said = other.hears()
        assert other.ends() == 0
    if corrected == "once":
        assert "make_fetch" in said or "Integrity" in said, said
    assert _rows(key) == rows and len(rows) == 4 and all(_path(row).is_file() for row in rows)
    # What it left goes with the next signal that is made of that segment.
    _unmade(rows[0])
    ephys.Signal.populate(key)
    assert _files(key) == sorted(map(_path, _rows(key)))


def test_what_a_killed_process_left_goes_with_the_next_signal(one, prefix):
    from wl_xsavefile.schema import ephys

    (row,) = _rows(one, kind="lfp")
    _unmade(row)
    with other_process(_MAKES, prefix, _sql(row), "after") as other:
        left = Path(other.hears())
        spool = left.with_name(f".{left.name}.spool")
        spool.write_bytes(b"0")
        other.kill()
    # And what this process made before, and was refused.
    refused = left.with_name(f"{left.name.rsplit('.', 2)[0]}.{os.getpid()}-00000000.h5")
    refused.write_bytes(b"0")
    kept = left.with_name("a-persons-own.h5")
    kept.write_bytes(b"0")
    try:
        (ephys.Signal.jobs & _where(row)).delete_quick()
        ephys.Signal.populate(_where(row))
        assert _files(one) == sorted([kept, *map(_path, _rows(one))]) and not spool.exists() and not left.exists()
        assert not refused.exists()
    finally:
        kept.unlink()


def test_a_clock_made_again_has_the_signals_made_again(one):
    """Their times are the old clock's."""
    from wl_xsavefile.schema import ephys

    assert len(_rows(one)) == 2
    (ephys.ProbeClock & one).delete(prompt=False)
    assert _rows(one) == []
    # Without a clock they wait, and are waited for.
    ephys.Signal.populate(one)
    assert _rows(one) == [] and ephys.signals_waiting(one) == (0, 2)
    ephys.ProbeClock.populate(one)
    ephys.Signal.populate(one)
    assert len(_rows(one)) == 2


def test_a_systems_clock_made_again_has_the_signals_made_again(one, prefix):
    """Every session time in the file is by it too, after the probe's own."""
    from wl_xsavefile.schema import ephys, timebase

    before = _made(one)
    held = timebase.SystemTimebase & one & {"system": "spikeglx"}
    row = held.fetch1()
    copies = (timebase.SystemTimebase.Copy & row).to_dicts()
    held.delete(prompt=False)
    try:
        assert _rows(one) == []
        # Without it they wait, are waited for, and are no job that failed.
        _pass_of(ephys.Signal, one)
        assert _rows(one) == [] and ephys.signals_waiting(one) == (0, 2)
    finally:
        timebase.SystemTimebase.insert1(row, allow_direct_insert=True)
        timebase.SystemTimebase.Copy.insert(copies, allow_direct_insert=True)
    _pass_of(ephys.Signal, one)
    assert [row["digest"] for row in _rows(one)] == [row["digest"] for row in before]


def _pass_of(table, key) -> None:
    table.populate(key, reserve_jobs=True)


def test_two_probes_corrected_for_each_other_have_their_signals_made_again(sessions, prefix):
    from wl_xsavefile.schema import ephys

    key, (first, second) = sessions["swapped"]
    before = {(row["insertion_number"], row["kind"]): row["digest"] for row in _rows(key)}
    assert len(before) == 4
    _put(key, [second, first], prefix, seq=2)
    _pass(prefix, key)
    rows = _rows(key)
    assert [row["stream"] for row in rows] == ["imec1", "imec1", "imec0", "imec0"]
    assert _files(key) == sorted(ephys.signal_path(row) for row in rows)
    # A link taken back takes its signals along, and their files.
    _put(key, [first, new_serial()], prefix, seq=3)
    _pass(prefix, key)
    rows = _rows(key)
    assert {row["insertion_number"] for row in rows} == {1}
    assert _files(key) == sorted(ephys.signal_path(row) for row in rows)


# -- freeing scratch -------------------------------------------------------------------------------------------------


def _condition(key, prefix):
    from wl_xsavefile.archive.reclaim import reclaim_conditions

    (found,) = [one for one in reclaim_conditions(key, 0, prefix=prefix).conditions if one.name == "signals_made"]
    return found


def test_freeing_scratch_waits_until_the_signals_are_made(sessions, one, prefix):
    from wl_xsavefile.schema import ephys

    for done in (one, sessions["no_lf"][0]):
        assert (_condition(done, prefix).passed, _condition(done, prefix).detail) == (True, "")
    rows = _rows(one)
    (ephys.Signal & one).delete(prompt=False)
    waits = _condition(one, prefix)
    assert (waits.passed, waits.overridable) == (False, True) and "2 not yet run" in waits.detail
    assert "failed" not in waits.detail
    with _standing({ephys.Signal: (_where(rows[0]), "ValueError: no")}):
        assert "1 failed, 1 not yet run" in _condition(one, prefix).detail
        ephys.Signal.populate(_where(rows[1]))
        waits = _condition(one, prefix)
        assert not waits.passed and waits.detail.endswith(": 1 failed")


def test_forgetting_a_sessions_signals_leaves_another_sessions(sessions, one):
    from wl_xsavefile.schema import ephys

    others = len(_rows(sessions["clocks"][0]))
    ephys.forget_signals(one)
    assert _rows(one) == [] and len(_rows(sessions["clocks"][0])) == others == 4


def test_a_restored_session_has_its_signals_made_again(one, prefix):
    """Its rows went with the files when it was freed. No pass reads it until it is back."""
    import shutil

    from tests.schema.test_daemon_skips_freed_sessions import _freed, _restored
    from wl_xsavefile.schema import archive, ephys

    before = [(row["kind"], row["digest"]) for row in _rows(one)]
    ephys.forget_signals(one)
    shutil.rmtree(_signals_folder(one))
    _freed(one, 10, prefix)
    try:
        _pass(prefix, one)
        assert _rows(one) == [] and not _signals_folder(one).exists()
        _restored(one, 11, prefix)
        _pass(prefix, one)
        assert [(row["kind"], row["digest"]) for row in _rows(one)] == before
    finally:
        for table in (archive.ScratchRehydration, archive.ScratchReclamation):
            (table & one).delete(prompt=False)


# -- who hears of it -------------------------------------------------------------------------------------------------


def _section(text: str, name: str) -> list[str]:
    (found,) = [part for part in text.split("\n## ") if part.startswith(name)]
    return found.splitlines()


def test_the_daily_report_names_a_signal_that_cannot_be_made_and_only_for_its_own_reason(
        sessions, one, prefix, tmp_path):
    import datetime

    from wl_xsavefile.cli.report import build_report
    from wl_xsavefile.schema import ephys, ingest

    now = datetime.datetime(2024, 7, 1, 12, tzinfo=datetime.UTC)
    keys = [key for key, _serials in sessions.values()]
    for key in keys:
        ingest.Ingestion.update1({**key, "ingested_at": datetime.datetime(2024, 6, 28)})

    def lines(at=now) -> list[str]:
        found = _section(build_report(tmp_path, prefix=prefix, now=at), "Signals that were not made")
        return [line for line in found if any(f"`{key['subject']}`" in line for key in keys)]

    # That a band cannot be filtered is said once, under the probes that cannot be.
    assert lines() == []
    (row,) = _rows(one, kind="lfp")
    ephys.Signal.update1({**_where(row), "problem": "nothing is left"})
    try:
        (line,) = lines()
        assert "LFP" in line and "nothing is left" in line and "insertion 1" in line and row["segment_id"] in line
        assert lines(now + datetime.timedelta(days=7)) == []
        # Of filters that hold no longer it says nothing: nobody uses that signal.
        ephys.choose_preprocessing(_segment(one), "lf", {"labels": {7: "dead"}})
        assert lines() == []
    finally:
        ephys.Signal.update1({**_where(row), "problem": ""})


def test_the_daily_report_says_that_a_signal_is_tried_again(one, prefix, tmp_path):
    from wl_xsavefile.cli.report import build_report
    from wl_xsavefile.schema import ephys

    (row,) = _rows(one, kind="lfp")
    (ephys.Signal & _where(row)).delete(prompt=False)
    with _standing({ephys.Signal: (_where(row), "OSError: [Errno 28] No space left on device")}):
        found = _section(build_report(tmp_path, prefix=prefix), "Jobs that failed")
    assert any("Signal is tried again after an hour" in line or "or Signal" in line for line in found)


# -- a fault of the recording's own ----------------------------------------------------------------------------------


def test_a_recording_that_changed_since_is_a_problem_and_no_folder_of_this_machine_is_in_it(one):
    """As when half of it was cut off: the file is there, and is not what its header says."""
    from wl_xsavefile.schema import ephys

    (row,) = _rows(one, kind="mua")
    (path,) = _folder(one).glob("*_imec0.ap.bin")
    whole = path.read_bytes()
    (ephys.Signal & _where(row)).delete(prompt=False)
    try:
        path.write_bytes(whole[:-3])
        ephys.Signal.populate(_where(row))
        (found,) = _rows(one, kind="mua")
        assert path.name in found["problem"] and str(_folder(one)) not in found["problem"] and found["path"] is None
    finally:
        path.write_bytes(whole)
        (ephys.Signal & _where(row)).delete(prompt=False)
