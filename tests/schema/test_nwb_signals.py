"""What `nwb/gather.py` finds of each probe's LFP and MUA for a file (design spec `2026-12-25-neural-signals-design.md`
sections 5 and 9), from landed sessions through the daemon."""

from __future__ import annotations

import ast
import dataclasses
import datetime

import numpy as np
import pytest

from tests.nwb.signal_files import gaps_fit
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
        assert part.reference == {"lfp": "none", "mua": "global_cmr"}[kind]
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
        gaps_fit(taken, part.gaps, blocks, part.rate_hz)


def test_what_one_probe_missed_is_a_gap_of_both_its_signals_and_not_of_the_others(two):
    _activation, serials, parts = two
    for (serial, _kind), part in parts.items():
        # The last run stops a millisecond after the recording, and a probe with a slower clock than the NI card's ends
        # some milliseconds before it.
        lost = [gap for gap in part.gaps if gap[1] < 14.9]
        assert all(0 < stop_s - start_s < 0.007 and why == "not_recorded" for start_s, stop_s, why in set(part.gaps) - set(lost))
        if serial == serials[0]:
            assert lost == []
        else:
            ((start_s, stop_s, why),) = lost
            # And up to `edge_ms`, and one value's distance, on either side.
            before, after = SECOND.gap[0] - start_s, stop_s - SECOND.gap[1]
            assert 0 < before < 0.0065 and 0.003 < after < 0.0085 and why == "not_recorded"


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


def test_a_segment_whose_sites_were_never_known_is_a_gap_that_says_so(sessions, monkeypatch):
    """The probe is in its census, and it has no row of sites there."""
    from wl_xsavefile.schema import ephys

    activation, serials = sessions["restart"]
    before = _parts(activation)[serials[0], "lfp"]
    second = before.pieces[-1].path.parent.name
    monkeypatch.setattr(ephys, "SegmentConfig", ephys.SegmentConfig & f"segment_id != '{second}'")
    part = _parts(activation)[serials[0], "lfp"]
    assert part.state == "partial" and len({piece.path for piece in part.pieces}) == 1
    assert part.reason == f"{second}: the probe's sites are not known"
    # What it missed in the first segment; then the restart and the second segment, to the runs' end.
    assert [why for *_when, why in part.gaps] == ["not_recorded", "failed"]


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
    from wl_xsavefile.nwb.gather import _run_set, _signals, _stored_montages
    from wl_xsavefile.nwb.trim import BlockSet

    session = {name: activation[name] for name in ("subject", "session_datetime")}
    runs = _run_set(activation, session)
    return _signals(session, [probe], runs, extent or BlockSet.of(runs), {}, _stored_montages(session))


def test_runs_in_which_the_probe_recorded_nothing(two):
    from wl_xsavefile.nwb.gather import gather
    from wl_xsavefile.nwb.trim import BlockSet

    activation, serials, _parts_ = two
    (probe,) = [probe for probe in gather(activation).probes if probe["serial"] == serials[1]]
    parts = _found(activation, probe, BlockSet(((5.05, 5.15),)))
    assert [part.state for part in parts] == ["no_samples", "no_samples"]


def test_a_site_that_the_files_table_lacks(two):
    """The table is made from the probe's own, so a column that has no row there has no place."""
    from wl_xsavefile.nwb.gather import gather

    activation, serials, _parts_ = two
    (probe,) = [probe for probe in gather(activation).probes if probe["serial"] == serials[1]]
    parts = _found(activation, {**probe, "electrodes": probe["electrodes"][1:]})
    assert [part.state for part in parts] == ["sites_differ", "sites_differ"]


def test_an_intan_that_stimulated(dj_conn, prefix, tmp_path_factory):
    """Placed by hand: no stage can place an Intan's probe yet."""
    from tests.schema.test_preprocessing import _place_by_hand, _stimulated
    from wl_xsavefile import daemon
    from wl_xsavefile.nwb.gather import _signals, _stored_montages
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
                         [{"start_s": 1.0, "end_s": 5.0}], BlockSet(((1.0, 5.0),)), {}, _stored_montages(key))
        assert [(part.state, "stimulated" in part.reason) for part in parts] == [("stimulated", True)] * 2
    finally:
        (pipeline.Session & key).delete(prompt=False)


def test_an_intans_file_of_the_same_name_is_not_the_probes(sessions):
    """Names are one system's own. The probe's second file starts inside run 2, so run 1's file knows nothing of its other
    sites, though the Intan's file of that name began with the session."""
    from wl_xsavefile.nwb import gather
    from wl_xsavefile.schema import core

    activation, serials = sessions["banks"]
    session = {name: activation[name] for name in ("subject", "session_datetime")}
    first, both = (gather._run_set(activation, session)[:count] for count in (1, 2))
    stored = gather._stored_montages(session)
    alone, together = (gather._probes(activation, session, runs, stored) for runs in (first, both))
    assert "two site maps" not in " ".join(alone[1]) and "two site maps" in " ".join(together[1])
    second = (core.Segment & session & {"system": "spikeglx"}).to_dicts(order_by="start_s")[-1]
    assert second["start_s"] > first[0]["end_s"]
    system = {**(core.AcquisitionSystem & session & {"system": "spikeglx"}).fetch1(), "system": "rhs"}
    core.AcquisitionSystem.insert1(system)
    try:
        # Over run 1 alone, so taken for the probe's it adds the probe's second file to run 1, and takes it from run 2.
        core.Segment.insert1({**second, "system": "rhs", "start_s": 0.0, "end_s": float(first[0]["end_s"])},
                             allow_direct_insert=True)
        assert gather._probes(activation, session, first, stored) == alone
        assert gather._probes(activation, session, both, stored) == together
    finally:
        (core.AcquisitionSystem & session & {"system": "rhs"}).delete(prompt=False)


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
                               gather.BlockSet.of(runs), {"Ann Other": "experimenter"},
                               gather._stored_montages(session))[0]
        assert "experimenter's run.lf.bin is cut" in part.reason
        assert "Ann" not in part.reason and "scratch" not in part.reason
    finally:
        ephys.Signal.update1({**row, "problem": said})


# -- where the probe was ----------------------------------------------------------------------------------------------

RUN_1, RUN_2 = (0.001, 9.001), (9.002, 15.001)


def _at(key, seconds: float):
    """Session second `seconds` by the wall clock, which stands for its own second alone."""
    from wl_xsavefile.schema import timebase

    at = (timebase.ClockReference & key).fetch1("reference_time") + datetime.timedelta(seconds=seconds)
    return at if at.second or at.microsecond else at + datetime.timedelta(milliseconds=1)


@pytest.fixture(scope="module")
def moving(dj_conn, prefix, tmp_path_factory):
    """Two probes, SpikeGLX restarted in run 2, and no place yet: `(key, serials)` of three sessions. t = 0 is taken as
    exact, since a minute to either side is more than these runs last."""
    from wl_xsavefile import daemon
    from wl_xsavefile.montage import derive
    from wl_xsavefile.schema import pipeline

    daemon.activate_all(prefix=prefix)
    patch = pytest.MonkeyPatch()
    patch.setattr(derive, "widen_for", lambda _source: 0.0)
    made = [landed(tmp_path_factory, [FIRST, SECOND], spikeglx_restart=RESTART) for _ in range(3)]
    passed(daemon, prefix, made[0][0])
    yield made
    patch.undo()
    for key, _serials in made:
        (pipeline.Session & key).delete(prompt=False)


def _positioned(prefix, key, positions, **update) -> None:
    from wl_xsavefile import daemon

    put(key, [{"serial": serial, "insertion_number": number, "inserted_at": before_t0(key), **about}
              for serial, number, about in positions], prefix=prefix, **update)
    passed(daemon, prefix, key)


def _file(prefix, key, name, **update) -> tuple[dict, dict]:
    """The file's parts by insertion and kind, and the times of each."""
    from wl_xsavefile import daemon
    from wl_xsavefile.ephys.signal_file import open_signal
    from wl_xsavefile.nwb.gather import gather

    data = gather(_canonical(daemon, prefix, key, f"{key['subject']}-{name}", [], **update))
    numbers = {probe["serial"]: probe["insertion_number"] for probe in data.probes}
    parts, times = {}, {}
    for part in data.signals:
        where = numbers[part.probe], part.kind
        parts[where], times[where] = part, []
        for piece in part.pieces:
            with open_signal(piece.path) as signal:
                times[where] += signal.times(piece.part).tolist()
    return parts, times


def _within(times, run) -> None:
    assert run[0] <= times[0] < run[0] + 0.01 and run[1] - 0.01 < times[-1] < run[1]


def test_a_signal_ends_when_its_probe_is_withdrawn_and_starts_when_it_is_put_in(moving, prefix):
    """SpikeGLX records both probes throughout, in two files, and the second of them has nothing of the first probe's
    insertion."""
    key, serials = moving[0]
    now = before_t0(key, 0)
    _positioned(prefix, key, [(serials[0], 1, {"ended_at": now, "end_kind": "withdrawn", "ended_after_run": 1}),
                              (serials[1], 2, {"inserted_at": now, "inserted_after_run": 1})])
    parts, times = _file(prefix, key, "withdrawn")
    for kind in ("lfp", "mua"):
        first, second = parts[1, kind], parts[2, kind]
        assert [(part.state, part.reason) for part in (first, second)] == [("present", "")] * 2
        _within(times[1, kind], RUN_1)
        _within(times[2, kind], RUN_2)
        assert first.gaps == ((*map(pytest.approx, RUN_2), "not_inserted"),) and len(first.pieces) == 1
        assert second.gaps[0] == (*map(pytest.approx, RUN_1), "not_inserted")
        assert [gap[2] for gap in second.gaps[1:]][:1] == ["between_segments"]


def test_each_insertion_of_one_probe_has_the_signal_of_its_own_time(moving, prefix):
    key, serials = moving[1]
    now = before_t0(key, 0)
    _positioned(prefix, key, [(serials[0], 1, {"ended_at": now, "end_kind": "moved", "ended_after_run": 1}),
                              (serials[0], 2, {"inserted_at": now, "inserted_after_run": 1}), (serials[1], 3, {})])
    for montage_id, run in ((1, RUN_1), (2, RUN_2)):
        parts, times = _file(prefix, key, f"m{montage_id}", montage_id=montage_id)
        assert {number for number, _kind in parts} == {montage_id, 3}
        for kind in ("lfp", "mua"):
            _within(times[montage_id, kind], run)
            assert "not_inserted" not in {gap[2] for gap in parts[montage_id, kind].gaps}


def test_a_run_during_which_the_probe_moved_is_nobodys_until_the_time_is_corrected(moving, prefix):
    from wl_xsavefile.schema import core

    key, serials = moving[2]
    at = _at(key, 12.5)
    _positioned(prefix, key, [(serials[0], 1, {"ended_at": at, "end_kind": "moved"}),
                              (serials[0], 2, {"inserted_at": at}), (serials[1], 3, {})])
    assert (core.MontageDerivation.Flag & key).to_arrays("code").tolist() == ["position_edge_inside_run"] * 2
    parts, times = _file(prefix, key, "inside")
    for kind in ("lfp", "mua"):
        part = parts[1, kind]
        assert (part.state, part.reason) == ("present", "")
        _within(times[1, kind], RUN_1)
        assert part.gaps == ((*map(pytest.approx, RUN_2), "position_uncertain"),)
        assert times[3, kind][-1] > 14.9
    # A file of that run alone has nothing of the probe, and says what brings it back.
    alone, _times_ = _file(prefix, key, "alone", run_numbers=[2])
    assert {alone[1, kind].state for kind in ("lfp", "mua")} == {"no_samples"}
    assert "during run 2" in alone[1, "lfp"].reason and "is corrected" in alone[1, "lfp"].reason
    # And so it does: it was withdrawn after run 2.
    _positioned(prefix, key, [(serials[0], 1, {"ended_at": _at(key, 16.0), "end_kind": "withdrawn"}), (serials[1], 3, {})],
                seq=2, reopen="the time was wrong")
    (montage_id,) = (core.Montage - core.RetiredMontage.proj() & key).to_arrays("montage_id")
    parts, times = _file(prefix, key, "corrected", montage_id=int(montage_id))
    for kind in ("lfp", "mua"):
        assert parts[1, kind].state == "present" and times[1, kind][-1] > 14.9
        assert not {gap[2] for gap in parts[1, kind].gaps} & {"not_inserted", "position_uncertain"}


def test_a_probe_put_in_during_the_only_run_says_so(two):
    """No run is its insertion's, so the file knows of no insertion."""
    from wl_xsavefile.nwb import gather

    activation, serials, _parts_ = two
    session = {name: activation[name] for name in ("subject", "session_datetime")}
    stored = dataclasses.replace(gather._stored_montages(session), placed=(), flags=(
        {"code": "position_edge_inside_run", "serial": serials[0], "insertion_number": 1, "run_number": 1},))
    runs = gather._run_set(activation, session)
    for serial, words in ((serials[0], "during run 1"), (serials[1], "no insertion of this probe")):
        parts = gather._signals(session, [{"serial": serial, "insertion_number": None, "electrodes": []}], runs,
                                gather.BlockSet.of(runs), {}, stored)
        assert [(part.state, words in part.reason) for part in parts] == [("not_placed", True)] * 2


def test_the_words_on_a_clock_name_no_person_and_no_folder(two, monkeypatch):
    """They are the raw file's own faults, as the words on a signal that failed are."""
    from wl_xsavefile.nwb import gather, signals

    activation, serials, _parts_ = two
    session = {name: activation[name] for name in ("subject", "session_datetime")}
    runs, made = gather._run_set(activation, session), signals.join

    def join(*args, **kwargs):
        return dataclasses.replace(made(*args, **kwargs), clock_reason="Ann Other's /scratch/x/run.nidq.bin is cut")

    monkeypatch.setattr(gather, "join", join)
    (part, _mua) = gather._signals(session, [{"serial": serials[1], "insertion_number": 1, "electrodes": []}], runs,
                                   gather.BlockSet.of(runs), {"Ann Other": "experimenter"}, gather._stored_montages(session))
    assert part.clock_reason == "experimenter's run.nidq.bin is cut"


# -- a signal file that is not what was written ------------------------------------------------------------------------


@pytest.mark.parametrize("harm", ["damaged", "gone"])
def test_the_daily_report_names_a_damaged_signal_and_what_it_says_to_do_cures_it(
        dj_conn, prefix, tmp_path_factory, tmp_path, harm):
    from wl_xsavefile import daemon
    from wl_xsavefile.cli.report import build_report
    from wl_xsavefile.nwb.build import run_stage
    from wl_xsavefile.schema import ephys, nwb, pipeline

    daemon.activate_all(prefix=prefix)
    key, serials = landed(tmp_path_factory, [FIRST])
    try:
        passed(daemon, prefix, key)
        _place(key, serials, prefix)
        passed(daemon, prefix, key)

        def lines():
            (section,) = [part for part in build_report(tmp_path, prefix=prefix).split("\n## ")
                          if part.startswith("Signals whose file is damaged or gone")]
            return [line for line in section.splitlines() if f"`{key['subject']}`" in line]

        (row,) = (ephys.Signal & key & {"kind": "mua"}).to_dicts()
        path = ephys.signal_path(row)
        whole = path.read_bytes()
        path.unlink()
        if harm == "damaged":
            path.write_bytes(whole[:-1] + bytes([whole[-1] ^ 1]))
        # Nobody has asked for a file yet, so nobody is held up.
        assert lines() == []
        activation = _canonical(daemon, prefix, key, f"{key['subject']}-{harm}", [])
        _n, errors = run_stage(tmp_path / "nwb")
        assert [error for error in errors if key["subject"] in error] and not nwb.NwbFile & activation
        (line,) = lines()
        assert "MUA" in line and "insertion 1" in line and row["segment_id"] in line
        assert ("is gone" if harm == "gone" else "digest differs") in line
        # Exactly what the line says to do.
        gaps = len(ephys.Signal.Gap & key & {"signal_type": "lfp"})
        ephys.forget_signals(ast.literal_eval(line.split("`ephys.forget_signals(")[1].split(")`")[0]))
        assert (ephys.Signal & key).to_arrays("kind").tolist() == ["lfp"]
        assert len(ephys.Signal.Gap & key & {"signal_type": "lfp"}) == gaps
        passed(daemon, prefix, key)
        assert path.read_bytes() == whole
        run_stage(tmp_path / "nwb")
        assert (nwb.NwbFile & activation).fetch1("status") == "written" and lines() == []
    finally:
        (pipeline.Session & key).delete(prompt=False)


# -- the built file ---------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def files(sessions, tmp_path_factory):
    from wl_xsavefile.nwb.build import build

    return {name: build(activation, tmp_path_factory.mktemp(f"signals-{name}")) for name, (activation, _s) in sessions.items()}


@pytest.mark.parametrize("name", ["two", "restart", "banks"])
def test_each_file_is_good_and_as_its_layout_declares_it(files, name):
    from wl_xsavefile.nwb.read_layouts.declared import findings, load

    built = files[name]
    assert built.status == "written", (built.reason, built.findings)
    assert findings(built.path, load(8)) == []


def test_what_was_planted_on_one_site_is_read_from_that_site_and_no_other(files, sessions):
    """From the raw files to the reader: at its moment in session time, in microvolts, on its electrode, of its probe."""
    from wl_xsavefile.nwb.read import read_session, read_signal

    path, (_activation, serials) = files["two"].path, sessions["two"]
    session = read_session(path)
    assert session.signals_state == "listed" and len(session.signals) == 4
    for serial, plan in zip(serials, (FIRST, SECOND), strict=True):
        group = f"insertion-{2 - serials.index(serial)}"
        (site,) = on([plan.events_on])
        for kind in ("lfp", "mua"):
            for at in plan.events:
                got = read_signal(path, group, kind, start_s=at - 0.1, stop_s=at + 0.1)
                size = np.abs(got.values - np.median(got.values, axis=0))
                row, column = np.unravel_index(size.argmax(), size.shape)
                assert got.electrodes["electrode"][column] == site, (group, kind, at)
                assert got.times[row] == pytest.approx(at, abs=2.5e-3)
                others = np.delete(size.max(axis=0), column)
                assert size[row, column] > (3000 if kind == "lfp" else 200) and others.max() < size[row, column] / 3


def test_each_probes_labels_in_the_file_are_those_of_its_own_channels(files, sessions):
    from wl_xsavefile.nwb.read import read_session

    signals = read_session(files["two"].path).signals
    for serial, plan in zip(sessions["two"][1], (FIRST, SECOND), strict=True):
        for kind in ("lfp", "mua"):
            sites = signals[f"insertion-{2 - sessions['two'][1].index(serial)}", kind].electrodes
            for label, planted in (("dead", plan.dead), ("noisy", plan.noise), ("outside_brain", plan.out)):
                assert sorted(e for e, said in zip(sites["electrode"], sites[f"{kind}_label"]) if said == label) == sorted(
                    on(planted))
            assert sorted(e for e, made in zip(sites["electrode"], sites[f"{kind}_interpolated"]) if made) == sorted(
                on((*plan.dead, *plan.noise)))


def test_the_file_and_its_description_say_what_each_probe_has(files, sessions):
    from wl_xsavefile.nwb.read import SignalAbsent, read_session, read_signal

    said = files["banks"].description
    assert said["data_types"]["ephys"] == {"lfp": {"insertion-1": "sites_differ", "insertion-2": "failed"},
                                           "mua": {"insertion-1": "sites_differ", "insertion-2": "present"}}
    assert any(note.startswith("insertion-2 has no LFP in this file: ") and "the LF file is gone" in note
               for note in said["notes"])
    states = {key: info.state for key, info in read_session(files["banks"].path).signals.items()}
    assert states == {(group, kind): state for kind, groups in said["data_types"]["ephys"].items()
                      for group, state in groups.items()}
    with pytest.raises(SignalAbsent, match="the LF file is gone"):
        read_signal(files["banks"].path, "insertion-2", "lfp")
    lost = f"probe-{sessions['restart'][1][1]}"
    assert files["restart"].description["data_types"]["ephys"]["lfp"] == {"insertion-1": "present", lost: "not_placed"}


def test_the_same_activation_built_again_has_the_same_checksums(files, sessions, tmp_path):
    from wl_xsavefile.nwb.build import build

    again = build(sessions["two"][0], tmp_path)
    assert again.description["checksums"] == files["two"].description["checksums"]
    paths = {row["dataset_path"] for row in again.description["checksums"]["datasets"]}
    assert {"/processing/ecephys/LFP/insertion-1/data", "/processing/ecephys/MUA_insertion-2/timestamps"} <= paths


@pytest.mark.parametrize("share", [0.3, 0.6, 0.95])
def test_a_file_that_hdf5_cannot_finish_costs_its_process_and_not_this_one(files, sessions, tmp_path, share):
    """No file over a size is allowed, which fails HDF5 where a full disk does. What it does then differs: it raises, or
    it ends its process."""
    import resource

    from wl_xsavefile.nwb.assemble import write_file
    from wl_xsavefile.nwb.gather import gather

    data = gather(sessions["two"][0])
    soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    resource.setrlimit(resource.RLIMIT_FSIZE, (int(files["two"].path.stat().st_size * share), hard))
    try:
        with pytest.raises((OSError, RuntimeError)):
            write_file(data, tmp_path / "cut.nwb")
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))
    assert list(tmp_path.iterdir()) == []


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
