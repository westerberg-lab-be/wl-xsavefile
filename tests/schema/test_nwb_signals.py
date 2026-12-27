"""What `nwb/gather.py` finds of each probe's LFP and MUA for a file (design spec `2026-12-25-neural-signals-design.md`
sections 5 and 9), from landed sessions through the daemon."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from tests.positions import before_t0, passed, put
from tests.schema.signal_sessions import BANKS, FIRST, N, OTHER_BANKS, SECOND, landed, on
from tests.schema.test_nwb_probes import _canonical
from tests.schema.test_spikeglx_restart import RESTART


def _place(key, serials, prefix) -> None:
    put(key, [{"serial": serial, "insertion_number": number, "inserted_at": before_t0(key)}
              for number, serial in enumerate(serials, start=1)], prefix=prefix)


@pytest.fixture(scope="module")
def sessions(dj_conn, prefix, tmp_path_factory):
    """Each session's canonical, by name. Deleted when the module ends.

    "two": the first probe is insertion 2 and the second insertion 1, so neither the files' order nor the serials' is
    the insertions'. "restart": SpikeGLX was restarted inside run 2, and the second probe has no position. "banks": the
    same restart, and the first probe records other sites after it; the second has no LF files."""
    from wl_xsavefile import daemon
    from wl_xsavefile.schema import pipeline

    daemon.activate_all(prefix=prefix)
    made = {
        "two": landed(tmp_path_factory, [FIRST, SECOND], ni_ppm=18.0),
        "restart": landed(tmp_path_factory, [SECOND, FIRST], spikeglx_restart=RESTART),
        "banks": landed(tmp_path_factory, [dataclasses.replace(FIRST, banks=(BANKS, OTHER_BANKS)),
                                           dataclasses.replace(SECOND, lf=False)], spikeglx_restart=RESTART),
    }
    passed(daemon, prefix, made["two"][0])
    for name, placed in (("two", made["two"][1][::-1]), ("restart", made["restart"][1][:1]), ("banks", made["banks"][1])):
        _place(made[name][0], placed, prefix)
    for key, _serials in made.values():
        passed(daemon, prefix, key)
    yield {name: (_canonical(daemon, prefix, key, f"{key['subject']}-signals", []), serials)
           for name, (key, serials) in made.items()}
    for key, _serials in made.values():
        (pipeline.Session & key).delete(prompt=False)


def _parts(activation) -> dict:
    from wl_xsavefile.nwb.gather import gather

    data = gather(activation)
    assert [(part.probe, part.kind) for part in data.signals] == [
        (probe["serial"], kind) for probe in data.probes for kind in ("lfp", "mua")]
    return {(part.probe, part.kind): part for part in data.signals}


@pytest.fixture(scope="module")
def two(sessions):
    activation, serials = sessions["two"]
    return activation, serials, _parts(activation)


def test_both_signals_of_both_probes_are_there(two):
    _activation, serials, parts = two
    assert [(key[0] == serials[0], key[1], part.state, part.reason) for key, part in parts.items()] == [
        (False, "lfp", "present", ""), (False, "mua", "present", ""), (True, "lfp", "present", ""),
        (True, "mua", "present", "")]
    for (_serial, kind), part in parts.items():
        assert part.rate_hz == {"lfp": 500.0, "mua": 1000.0}[kind] and part.clock_method == "wave"
        assert part.reference == {"lfp": "none", "mua": "common_median"}[kind]
        assert part.early_ms == pytest.approx({"lfp": 1.13, "mua": 0.74}[kind], abs=0.01)


def test_the_columns_are_the_signals_own_and_each_probes_labels_are_its_own(two):
    """Neither in the electrodes' order, nor the other probe's."""
    _activation, serials, parts = two
    for serial, plan in zip(serials, (FIRST, SECOND), strict=True):
        for kind in ("lfp", "mua"):
            part = parts[serial, kind]
            assert part.electrodes == tuple(on(range(N))) and list(part.electrodes) != sorted(part.electrodes)
            for label, planted in (("dead", plan.dead), ("noise", plan.noise), ("out", plan.out)):
                assert sorted(e for e, (said, _i) in part.labels.items() if said == label) == sorted(on(planted))
            assert sorted(e for e, (_s, interpolated) in part.labels.items() if interpolated) == sorted(
                on((*plan.dead, *plan.noise)))


def test_the_samples_are_those_of_the_probes_own_file_inside_the_runs(two):
    from wl_xsavefile.ephys.signal_file import open_signal
    from wl_xsavefile.nwb.trim import BlockSet
    from wl_xsavefile.schema import core, ephys

    activation, serials, parts = two
    session = {name: activation[name] for name in ("subject", "session_datetime")}
    runs = (core.Run & session).to_dicts()
    blocks = BlockSet.of([{"start_s": row["run_start_time"], "end_s": row["run_stop_time"]} for row in runs])
    for (serial, kind), part in parts.items():
        (row,) = (ephys.Signal & session & {"kind": kind, "insertion_number": 2 - serials.index(serial)}).to_dicts()
        assert {piece.path for piece in part.pieces} == {ephys.signal_path(row)}
        assert ephys.signal_path(row).name.split(".")[1] == f"imec{serials.index(serial)}"
        with open_signal(ephys.signal_path(row)) as signal:
            inside = blocks.contains(signal.times(slice(None)))
            taken = np.concatenate([signal.times(piece.part) for piece in part.pieces])
            np.testing.assert_array_equal(taken, signal.times(slice(None))[inside])
        assert part.n_samples == inside.sum() and part.scale_uv == row["scale_uv"]


def test_what_one_probe_missed_is_a_gap_of_both_its_signals_and_not_of_the_others(two):
    _activation, serials, parts = two
    for (serial, _kind), part in parts.items():
        if serial == serials[0]:
            assert part.gaps == ()
        else:
            ((start_s, stop_s, why),) = part.gaps
            assert (start_s, stop_s) == pytest.approx(SECOND.gap, abs=5e-4) and why == "not_recorded"


def test_a_restart_inside_a_run_is_a_gap_between_two_pieces(sessions):
    activation, serials = sessions["restart"]
    parts = _parts(activation)
    for kind in ("lfp", "mua"):
        part = parts[serials[0], kind]
        assert part.state == "present" and len({piece.path for piece in part.pieces}) == 2
        between = [gap for gap in part.gaps if gap[2] == "between_segments"]
        assert between == [(pytest.approx(11.0, abs=1e-3), pytest.approx(11.5, abs=1e-3), "between_segments")]
        assert part.scale_uv == max(piece.scale_uv for piece in part.pieces)


def test_a_probe_without_an_insertion_was_never_looked_at(sessions):
    activation, serials = sessions["restart"]
    parts = _parts(activation)
    for kind in ("lfp", "mua"):
        assert (parts[serials[1], kind].state, parts[serials[1], kind].pieces) == ("not_placed", ())
        assert "no insertion" in parts[serials[1], kind].reason


def test_a_probe_whose_sites_changed_inside_a_run(sessions):
    activation, serials = sessions["banks"]
    parts = _parts(activation)
    assert {parts[serials[0], kind].state for kind in ("lfp", "mua")} == {"sites_differ"}


def test_a_signal_that_could_not_be_made_says_why_and_the_other_is_there(sessions):
    activation, serials = sessions["banks"]
    parts = _parts(activation)
    lfp, mua = parts[serials[1], "lfp"], parts[serials[1], "mua"]
    assert lfp.state == "failed" and "the LF file is gone" in lfp.reason and "/" not in lfp.reason
    assert mua.state == "present"


def _found(activation, probe, extent=None):
    """`gather._signals` for one probe, over the file's runs or `extent`."""
    from wl_xsavefile.nwb.gather import _run_set, _signals
    from wl_xsavefile.nwb.trim import BlockSet

    session = {name: activation[name] for name in ("subject", "session_datetime")}
    runs = _run_set(activation, session)
    return _signals(session, [probe], runs, extent or BlockSet.of(runs), {})


def test_runs_in_which_the_probe_recorded_nothing(two):
    from wl_xsavefile.nwb.gather import gather
    from wl_xsavefile.nwb.trim import BlockSet

    activation, serials, _parts_ = two
    (probe,) = [probe for probe in gather(activation).probes if probe["serial"] == serials[1]]
    parts = _found(activation, probe, BlockSet(((5.05, 5.15),)))
    assert [part.state for part in parts] == ["no_samples", "no_samples"]


def test_an_intan_that_stimulated(dj_conn, prefix, tmp_path_factory):
    """Placed by hand: no stage can place an Intan's probe yet."""
    from tests.schema.test_preprocessing import _place_by_hand, _stimulated
    from wl_xsavefile import daemon
    from wl_xsavefile.nwb.gather import _signals
    from wl_xsavefile.nwb.trim import BlockSet
    from wl_xsavefile.schema import ephys, pipeline

    daemon.activate_all(prefix=prefix)
    key = _stimulated(tmp_path_factory)
    try:
        passed(daemon, prefix, key)
        _place_by_hand(key, "rhs")
        passed(daemon, prefix, key)
        serial = (ephys.ProbeInsertion & key).fetch1("probe_serial")
        parts = _signals(key, [{"serial": serial, "insertion_number": 200, "electrodes": []}],
                         [{"start_s": 1.0, "end_s": 5.0}], BlockSet(((1.0, 5.0),)), {})
        assert [(part.state, "stimulated" in part.reason) for part in parts] == [("stimulated", True)] * 2
    finally:
        (pipeline.Session & key).delete(prompt=False)


def test_words_that_name_a_person_or_a_folder_do_not_reach_the_file(sessions):
    from wl_xsavefile.nwb import gather
    from wl_xsavefile.schema import ephys

    activation, serials = sessions["banks"]
    session = {name: activation[name] for name in ("subject", "session_datetime")}
    row = (ephys.Signal & session & {"kind": "lfp", "insertion_number": 2}).keys()[0]
    said = (ephys.Signal & row).fetch1("problem")
    ephys.Signal.update1({**row, "problem": "Ann Other's /scratch/x/run.lf.bin is cut"})
    try:
        runs = gather._run_set(activation, session)
        part = gather._signals(session, [{"serial": serials[1], "insertion_number": 2, "electrodes": []}], runs,
                               gather.BlockSet.of(runs), {"Ann Other": "experimenter"})[0]
        assert "experimenter's run.lf.bin is cut" in part.reason
        assert "Ann" not in part.reason and "scratch" not in part.reason
    finally:
        ephys.Signal.update1({**row, "problem": said})


# -- waiting ----------------------------------------------------------------------------------------------------------


def test_a_file_waits_for_its_signals_and_for_the_filters_before_them(two, prefix):
    from wl_xsavefile import daemon
    from wl_xsavefile.nwb.gather import gather, readiness
    from wl_xsavefile.schema import ephys

    activation, _serials, _parts_ = two
    session = {name: activation[name] for name in ("subject", "session_datetime")}
    assert readiness(activation) is None
    (ephys.Signal & (ephys.Signal & session & {"kind": "mua", "insertion_number": 2}).keys()).delete(prompt=False)
    assert readiness(activation).startswith("waiting on Signal: 1 of this session")
    with pytest.raises(LookupError, match="not made yet"):
        gather(activation)
    segment = (ephys.SegmentConfig & session & {"insertion_number": 2}).fetch1("KEY")
    chosen = ephys.choose_preprocessing(segment, "ap", {"labels": {4: "dead"}})
    try:
        assert readiness(activation).startswith("waiting on Preprocessing: 1 of this session")
        passed(daemon, prefix, session)
        assert readiness(activation) is None
        assert {part.kind: part.labels[on([4])[0]][0] for part in gather(activation).signals[2:]} == {
            "lfp": "good", "mua": "dead"}
    finally:
        (ephys.Preprocessing & chosen).delete(prompt=False)
        (ephys.PreprocessingChoice & chosen).delete(prompt=False)
        passed(daemon, prefix, session)


def test_a_signal_whose_job_failed_holds_the_file_and_is_counted(two, monkeypatch):
    """A fault of the machine passes. A problem of the recording has a row, and holds nothing."""
    from wl_xsavefile.nwb.gather import readiness
    from wl_xsavefile.schema import ephys

    activation, _serials, _parts_ = two
    monkeypatch.setattr(ephys, "signals_waiting", lambda _session: (1, 0))
    assert readiness(activation) == "waiting on Signal: 0 of this session not yet computed, and 1 whose job failed"
