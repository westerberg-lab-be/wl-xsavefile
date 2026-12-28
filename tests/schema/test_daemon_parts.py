"""The daemon in two processes, `wlxsf daemon --only signals` beside `--only rest` (`docs/ops/daemon.md`)."""

from __future__ import annotations

import datetime
import platform
import subprocess
import sys

import pytest

from tests.other_process import other_process
from tests.schema.test_preprocessing import _age, _put, _status, _write
from tests.schema.test_running import _until
from tests.schema.test_signal import _folder, _path, _recorded, _rows, _unmade, _where


@pytest.fixture(scope="module")
def sessions(dj_conn, prefix, tmp_path_factory):
    """Two sessions of one probe each, all made. Deleted when the module ends."""
    from wl_xsavefile import daemon
    from wl_xsavefile.schema import pipeline

    daemon.activate_all(prefix=prefix)
    made = {name: _recorded(tmp_path_factory, _write) for name in ("first", "second")}
    # A probe's position is told by the session's own time.
    daemon.run_once(prefix=prefix, only="rest")
    for key, serials in made.values():
        _put(key, serials, prefix)
    daemon.run_once(prefix=prefix, only="rest")
    daemon.run_once(prefix=prefix, only="signals")
    yield {name: key for name, (key, _serials) in made.items()}
    for key, _serials in made.values():
        (pipeline.Session & key).delete(prompt=False)


#: `wlxsf daemon --only signals`, which waits before each file is written.
_DAEMON = """
from wl_xsavefile.cli.main import main
from wl_xsavefile.ephys import making

write = making.write

def waiting(path, *args, **kwargs):
    say(path)
    told()
    return write(path, *args, **kwargs)

making.write = waiting
say(main(["daemon", "--prefix", PREFIX, "--only", argv[2]]))
"""


def test_each_part_fills_its_own_tables(sessions, prefix):
    from wl_xsavefile import daemon
    from wl_xsavefile.schema import ephys, timebase

    key = sessions["first"]
    assert len(_rows(key)) == 2 and all(row["problem"] == "" for row in _rows(key))
    (timebase.TimingProvenance & key).delete(prompt=False)
    (ephys.ProbeClock & key).delete(prompt=False)
    (ephys.Preprocessing & key).delete(prompt=False)
    report = daemon.run_once(prefix=prefix, only="rest")
    assert timebase.TimingProvenance & key and not ephys.ProbeClock & key and not ephys.Preprocessing & key
    assert report["archived"] is None and report["populated"] >= 1
    (timebase.TimingProvenance & key).delete(prompt=False)
    report = daemon.run_once(prefix=prefix, only="signals")
    assert report["populated"] == 5 and not report["errors"]
    # In one pass, though the signals are owed only once the clock and the filters are there.
    assert ephys.ProbeClock & key and len(_rows(key)) == 2 and not timebase.TimingProvenance & key
    daemon.run_once(prefix=prefix, only="rest")
    assert timebase.TimingProvenance & key


def test_every_table_is_one_parts_and_only_one(dj_conn, prefix):
    from wl_xsavefile import daemon
    from wl_xsavefile.schema import ephys

    daemon.activate_all(prefix=prefix)
    signals, rest = daemon._tables_of("signals"), daemon._tables_of("rest")
    assert signals == [ephys.ProbeClock, ephys.Preprocessing, ephys.Signal]
    assert [table for table in daemon._tables_of(None) if table not in signals] == rest
    with pytest.raises(ValueError, match="no part 'both'"):
        daemon.run_once(prefix=prefix, only="both")


def test_a_session_that_lands_while_a_signal_is_made_does_not_wait(sessions, prefix, tmp_path_factory):
    from wl_xsavefile import daemon
    from wl_xsavefile.schema import pipeline, timebase

    (row,) = _rows(sessions["first"], kind="lfp")
    _unmade(row)
    with other_process(_DAEMON, prefix, "signals") as other:
        other.hears()
        landed, serials = _recorded(tmp_path_factory, _write)
        try:
            daemon.run_once(prefix=prefix, only="rest")
            _put(landed, serials, prefix)
            report = daemon.run_once(prefix=prefix, only="rest")
            assert not [error for error in report["errors"] if landed["subject"] in error]
            assert timebase.TimingProvenance & landed and pipeline.event.BehaviorRecording & landed
            assert not _rows(sessions["first"], kind="lfp") and not _rows(landed)
            # Neither of the same part, nor of both.
            for only in (["--only", "signals"], []):
                ended = subprocess.run([sys.executable, "-c", _COMMAND, prefix, *only], capture_output=True, text=True,
                                       env=_env())
                assert ended.returncode == 1 and "refusing to run" in ended.stdout, ended.stdout + ended.stderr
                assert "signals already" in ended.stdout
            other.tell()
            assert other.hears() == "0" and other.ends() == 0
            assert len(_rows(sessions["first"])) == 2
            # It is the next pass's.
            daemon.run_once(prefix=prefix, only="signals")
            assert len(_rows(landed)) == 2
        finally:
            (pipeline.Session & landed).delete(prompt=False)


_COMMAND = """
import os
from sys import argv, exit
import datajoint as dj
from wl_xsavefile.schema._compat import apply_datajoint_compat
apply_datajoint_compat()
for name in ("host", "port", "user", "password"):
    dj.config[f"database.{name}"] = os.environ[f"WLXSF_OTHER_{name}"]
from wl_xsavefile.cli.main import main
exit(main(["daemon", "--prefix", *argv[1:]]))
"""


def _env() -> dict:
    import os
    from pathlib import Path

    import datajoint as dj

    said = {f"WLXSF_OTHER_{name}": str(dj.config[f"database.{name}"]) for name in ("host", "port", "user", "password")}
    return {**os.environ, **said, "PYTHONPATH": str(Path(__file__).parents[2])}


# -- a pass that is ended --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("how", ["killed", "told"])
def test_what_an_ended_pass_was_at_is_made_by_the_next(sessions, prefix, how):
    """Killed, its job stays reserved. Told to stop, as by `systemctl stop`, it is stored as failed."""
    from wl_xsavefile import daemon
    from wl_xsavefile.schema import ephys

    key = sessions["first"]
    (row,) = _rows(key, kind="mua")
    _unmade(row)
    with other_process(_DAEMON, prefix, "signals") as other:
        other.hears()
        assert _status(ephys.Signal, key) == ["reserved"]
        # The other part leaves it alone, and so does this one while its process is there.
        daemon.run_once(prefix=prefix, only="rest")
        assert daemon.put_back_abandoned([ephys.Signal]) == 0 and _status(ephys.Signal, key) == ["reserved"]
        if how == "killed":
            other.kill()
        else:
            other.terminate()
            assert other.ends() != 0
    assert _status(ephys.Signal, key) == [{"killed": "reserved", "told": "error"}[how]]
    _until(lambda: _is_free(prefix))
    assert daemon.run_once(prefix=prefix, only="rest")["jobs_put_back"] == 0
    report = daemon.run_once(prefix=prefix, only="signals")
    assert (report["jobs_put_back"], report["errors"], report["stale_jobs_reaped"]) == (1, [], 0)
    assert [made["digest"] for made in _rows(key, kind="mua")] == [row["digest"]] and _status(ephys.Signal, key) == []


def _is_free(prefix) -> bool:
    from tests.schema.test_running import _free

    return _free(prefix, "signals")


@pytest.fixture
def job(sessions):
    """`plant(age_s=, **columns)`: a job of `Signal` reserved so long ago. Its status is then asked with `_status`."""
    import datajoint as dj

    from wl_xsavefile.schema import ephys

    key = sessions["first"]
    where = _where(_rows(key)[0])

    def plant(age_s: float, **said) -> None:
        now = dj.conn().query("SELECT CURRENT_TIMESTAMP(3)").fetchone()[0]
        (ephys.Signal.jobs & where).delete_quick()
        ephys.Signal.jobs.insert1({**where, "status": "reserved", "priority": 5, "host": platform.node(),
                                   "reserved_time": now - datetime.timedelta(seconds=age_s), **said})

    yield plant
    (ephys.Signal.jobs & where).delete_quick()


@pytest.mark.parametrize(("age", "reserved_s", "put_back"), [
    (None, 10, 1),          # no such process
    (10_000, 90, 0),        # older than the reservation, so it is the one that made it
    (10_000, 10_100, 0),    # as old as it, within the margin
    (10_000, 90_000, 1),    # begun long after it: another, that was given the number
    ("unknown", 10_000, 0)])
def test_a_job_is_put_back_only_when_its_own_process_is_gone(sessions, job, monkeypatch, age, reserved_s, put_back):
    from wl_xsavefile import daemon
    from wl_xsavefile.processes import Unknown
    from wl_xsavefile.schema import ephys

    def age_s(pid):
        assert pid == 4321
        if age == "unknown":
            raise Unknown("ps did not say")
        return age

    monkeypatch.setattr(daemon, "age_s", age_s)
    # `ps` cuts to whole seconds. Here the margin is wide, so that a slow computer does not use it up.
    assert daemon._AGE_MARGIN_S >= 2
    monkeypatch.setattr(daemon, "_AGE_MARGIN_S", 3600)
    job(reserved_s, pid=4321)
    assert daemon.put_back_abandoned([ephys.Signal]) == put_back
    assert _status(ephys.Signal, sessions["first"]) == ["pending" if put_back else "reserved"]


def test_a_job_of_another_computer_or_of_the_other_part_is_never_put_back(sessions, job, monkeypatch):
    from wl_xsavefile import daemon
    from wl_xsavefile.schema import ephys

    monkeypatch.setattr(daemon, "age_s", lambda _pid: None)
    job(5000, pid=4321, host="another")
    assert daemon.put_back_abandoned([ephys.Signal]) == 0
    job(5000, pid=4321)
    assert daemon.put_back_abandoned([ephys.ProbeClock, ephys.Preprocessing]) == 0
    assert _status(ephys.Signal, sessions["first"]) == ["reserved"]
    assert daemon.put_back_abandoned([ephys.Signal]) == 1


def test_a_job_whose_connection_is_still_there_is_not_put_back(sessions, job, monkeypatch):
    """Its process may be one this one cannot see, as in another container of the same name. A server that was started
    again since has counted its connections anew."""
    from wl_xsavefile import daemon
    from wl_xsavefile.running import _own_connection
    from wl_xsavefile.schema import ephys

    monkeypatch.setattr(daemon, "age_s", lambda _pid: None)
    other, connections = _own_connection(), daemon._connections
    assert other.connection_id in connections()[0] and connections()[1] > 0
    try:
        monkeypatch.setattr(daemon, "_connections", lambda: (connections()[0], 10_000))
        job(1, pid=4321, connection_id=other.connection_id)
        assert daemon.put_back_abandoned([ephys.Signal]) == 0
        job(10 ** 8, pid=4321, connection_id=other.connection_id)
        assert daemon.put_back_abandoned([ephys.Signal]) == 1
    finally:
        other.close()
    job(1, pid=4321, connection_id=10 ** 9)
    assert daemon.put_back_abandoned([ephys.Signal]) == 1


def test_a_living_process_keeps_its_job_whatever_the_databases_clock_shows(sessions, job, monkeypatch):
    """Summer time begins while the job runs, or this connection has another time zone than the one that wrote."""
    import datajoint as dj

    from wl_xsavefile import daemon
    from wl_xsavefile.schema import ephys

    monkeypatch.setattr(daemon, "age_s", lambda _pid: 3000)
    job(600, pid=4321)
    try:
        dj.conn().query("SET time_zone = '+13:00'")
        assert daemon.put_back_abandoned([ephys.Signal]) == 0
        monkeypatch.setattr(daemon, "age_s", lambda _pid: 100)
        assert daemon.put_back_abandoned([ephys.Signal]) == 1
    finally:
        dj.conn().query("SET time_zone = 'SYSTEM'")


def test_a_job_names_the_connection_that_there_is_now(sessions, prefix, monkeypatch):
    """DataJoint keeps the number of the first, so after a break a living process would seem to have none."""
    import datajoint as dj

    from wl_xsavefile import daemon
    from wl_xsavefile.ephys import making
    from wl_xsavefile.schema import ephys

    (row,) = _rows(sessions["first"], kind="lfp")
    _unmade(row)
    make, seen = making.make, []

    def looked(*args, **kwargs):
        now = dj.conn().query("SELECT CONNECTION_ID()").fetchone()[0]
        seen.append((int((ephys.Signal.jobs & _where(row)).fetch1("connection_id")), now))
        return make(*args, **kwargs)

    monkeypatch.setattr(making, "make", looked)
    monkeypatch.setattr(dj.conn(), "connection_id", 1)
    assert daemon.run_once(prefix=prefix, only="signals")["errors"] == []
    ((named, there),) = seen
    assert named == there != 1


def test_a_job_that_failed_by_itself_is_not_put_back(sessions, job):
    from wl_xsavefile import daemon
    from wl_xsavefile.schema import ephys

    for message in ("ValueError: SystemExit: SIGTERM received", "SystemExit: 3", ""):
        job(5000, status="error", error_message=message)
        assert daemon.put_back_abandoned([ephys.Signal]) == 0
    for message in ("SystemExit: SIGTERM received", "KeyboardInterrupt"):
        job(5000, status="error", error_message=message)
        assert daemon.put_back_abandoned([ephys.Signal]) == 1


# -- the order of the work -------------------------------------------------------------------------------------------


@pytest.mark.parametrize("only", ["signals", None])
@pytest.mark.parametrize("earlier", ["first", "second"])
def test_the_session_that_landed_first_is_first_and_in_it_lfp_before_mua(sessions, prefix, monkeypatch, only, earlier):
    from wl_xsavefile import daemon
    from wl_xsavefile.ephys import making
    from wl_xsavefile.schema import ephys, ingest

    later = {"first": "second", "second": "first"}[earlier]
    landed = {name: (ingest.Ingestion & key).fetch1("ingested_at") for name, key in sessions.items()}
    made, make = [], making.make
    try:
        for name, day in ((earlier, 1), (later, 2)):
            ingest.Ingestion.update1({**sessions[name], "ingested_at": datetime.datetime(2020, 1, day)})
            (ephys.Preprocessing & sessions[name]).delete(prompt=False)
        folders = {_folder(key).parent: name for name, key in sessions.items()}
        looked, look = [], ephys.Preprocessing.make_compute

        def recorded(run, *args, **kwargs):
            made.append((folders[run.parents[1]], args[5]))
            return make(run, *args, **kwargs)

        def looking(self, key, *args):
            looked.append((key["subject"], key["paramset_type"], len(made)))
            return look(self, key, *args)

        monkeypatch.setattr(making, "make", recorded)
        monkeypatch.setattr(ephys.Preprocessing, "make_compute", looking)
        assert daemon.run_once(prefix=prefix, only=only)["errors"] == []
    finally:
        for name, at in landed.items():
            ingest.Ingestion.update1({**sessions[name], "ingested_at": at})
    assert made == [(earlier, "lfp"), (earlier, "mua"), (later, "lfp"), (later, "mua")]
    one, two = sessions[earlier]["subject"], sessions[later]["subject"]
    # In a process of its own a session is done with before the next is begun.
    done = 2 if only else 0
    assert looked == [(one, "preprocessing_lf", 0), (one, "preprocessing_ap", 0),
                      (two, "preprocessing_lf", done), (two, "preprocessing_ap", done)]


def test_a_session_freed_during_a_pass_is_not_begun(sessions, prefix, monkeypatch):
    """What is owed was listed before."""
    from tests.schema.test_daemon_skips_freed_sessions import _freed
    from wl_xsavefile import daemon
    from wl_xsavefile.ephys import making
    from wl_xsavefile.schema import archive

    lfp, mua = _rows(sessions["first"])
    _unmade(lfp)
    _unmade(mua)
    make = making.make

    def then_freed(*args, **kwargs):
        done = make(*args, **kwargs)
        _freed(sessions["first"], 10, prefix)
        return done

    try:
        with monkeypatch.context() as patched:
            patched.setattr(making, "make", then_freed)
            assert daemon.run_once(prefix=prefix, only="signals")["errors"] == []
        assert [row["kind"] for row in _rows(sessions["first"])] == ["lfp"]
    finally:
        (archive.ScratchReclamation & sessions["first"]).delete(prompt=False)
    daemon.run_once(prefix=prefix, only="signals")
    assert [_path(row).is_file() for row in _rows(sessions["first"])] == [True, True]


# -- who hears of it -------------------------------------------------------------------------------------------------


def test_the_daily_report_says_how_each_part_is_getting_on(sessions, prefix, tmp_path):
    from wl_xsavefile import daemon
    from wl_xsavefile.cli.report import build_report
    from wl_xsavefile.schema.daemon_run import DaemonRun

    def section(now=None) -> list[str]:
        text = build_report(tmp_path, prefix=prefix, now=now)
        (found,) = [part for part in text.split("\n## ") if part.startswith("The daemon's two parts")]
        return [line for line in found.splitlines()[1:] if line]

    daemon.run_once(prefix=prefix, only="rest")
    (DaemonRun & {"part": "signals"}).delete_quick()
    rest, signals, both = section()
    assert rest == "- `rest`: last pass ended 0 min ago" and signals == "- **`signals`: has never run**"
    assert "both must" in both
    daemon.run_once(prefix=prefix)
    assert section() == ["- `rest`: last pass ended 0 min ago", "- `signals`: last pass ended 0 min ago"]
    later = datetime.datetime.now(datetime.UTC) + datetime.timedelta(hours=3, minutes=1)
    assert section(later)[:2] == ["- **`rest`: no sign of life for 3 h**", "- **`signals`: no sign of life for 3 h**"]
