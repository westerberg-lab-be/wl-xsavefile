"""One pass at a time of each part of the daemon, and its sign of life (`wl_xsavefile/running.py`)."""

from __future__ import annotations

import datetime
import os
import time

import pytest

from tests.other_process import other_process
from wl_xsavefile import running
from wl_xsavefile.running import AlreadyRunning, fault, state

NOW = datetime.datetime(2027, 3, 1, 12)

_HOLDS = """
from wl_xsavefile import running
with running.running(argv[2].split(), PREFIX, lambda: daemon.activate_all(prefix=PREFIX)) as sign:
    say("running")
    if told() == "fail":
        raise ValueError("no")
"""


def _ago(**time) -> datetime.datetime:
    return NOW - datetime.timedelta(**time)


def _row(**said) -> dict:
    return {"started_at": _ago(minutes=20), "alive_at": _ago(minutes=10), "doing": None, "about": "",
            "doing_since": None, "finished_at": _ago(minutes=10), "unfinished_since": None, **said}


def _busy(**said) -> dict:
    return _row(**{"alive_at": _ago(minutes=1), "doing": "Signal", "doing_since": _ago(minutes=40),
                   "unfinished_since": _ago(minutes=50), **said})


@pytest.mark.parametrize(("part", "row", "wrong", "words"), [
    ("rest", None, True, "has never run"),
    ("rest", _row(), False, "last pass ended 10 min ago"),
    ("signals", _busy(), False, "at Signal for 40 min"),
    ("signals", _row(finished_at=None, unfinished_since=_ago(minutes=20)), False, "last pass was stopped 10 min ago"),
    ("signals", _row(finished_at=_ago(hours=3), unfinished_since=_ago(minutes=20)), False,
     "last pass was stopped 10 min ago"),
    # The timer stopped, or the process did.
    ("rest", _row(alive_at=_ago(hours=2, minutes=1), finished_at=_ago(hours=2, minutes=1)), True,
     "no sign of life for 2 h"),
    ("rest", _row(started_at=_ago(hours=2), alive_at=_ago(minutes=119), finished_at=_ago(minutes=119)), False,
     "last pass ended 119 min ago"),
    ("signals", _busy(alive_at=_ago(hours=5)), True, "no sign of life for 5 h, and it was at Signal then"),
    # Alive, and at one probe for hours, which it may take, or for half a day.
    ("signals", _busy(doing_since=_ago(hours=11)), False, "at Signal for 11 h"),
    ("signals", _busy(doing_since=_ago(hours=13)), True, "at Signal for 13 h"),
    # Killed in each pass, or never through with what it has to do.
    ("rest", _busy(unfinished_since=_ago(hours=23)), False, "at Signal for 40 min"),
    ("rest", _busy(unfinished_since=_ago(hours=25)), True, "no pass has come to its end for 25 h"),
    ("rest", _row(unfinished_since=_ago(hours=25)), True, "no pass has come to its end for 25 h"),
    ("signals", _busy(unfinished_since=_ago(hours=71)), False, "at Signal for 40 min"),
    ("signals", _busy(unfinished_since=_ago(hours=100)), True, "no pass has come to its end for 4 days"),
])
def test_how_a_part_is_getting_on(part, row, wrong, words):
    assert state(part, row, NOW) == words
    assert fault(part, row, NOW) == (words if wrong else None)


@pytest.fixture
def activated(dj_conn, prefix):
    from wl_xsavefile import daemon

    daemon.activate_all(prefix=prefix)
    return prefix


def _runs(prefix, *parts):
    return running.running(parts, prefix, lambda: None)


@pytest.mark.parametrize(("theirs", "ours", "may"), [
    ("signals", ["rest"], True), ("rest", ["signals"], True), ("signals", ["signals"], False),
    ("rest", ["rest"], False), ("signals", ["rest", "signals"], False), ("rest signals", ["rest"], False)])
def test_two_processes_may_be_at_different_parts_only(activated, theirs, ours, may):
    with other_process(_HOLDS, activated, theirs) as other:
        assert other.hears() == "running"
        if may:
            with _runs(activated, *ours):
                pass
        else:
            before = running.last_runs(activated)
            with pytest.raises(AlreadyRunning), _runs(activated, *ours):
                pytest.fail("it ran")
            # Refused, it has not written over the sign of the one that runs, nor kept the other part's lock.
            assert {part: row and row["pid"] for part, row in running.last_runs(activated).items()} == {
                part: row and row["pid"] for part, row in before.items()}
            for free in {"rest", "signals"} - set(theirs.split()):
                with _runs(activated, free):
                    pass
        other.tell()
        assert other.ends() == 0
    with _runs(activated, *ours):
        pass


def test_a_killed_pass_holds_nothing_and_has_not_ended(activated):
    with _runs(activated, "signals"):
        pass
    with other_process(_HOLDS, activated, "signals") as other:
        other.hears()
        other.kill()
    row = running.last_runs(activated)["signals"]
    assert row["pid"] == other.pid and row["doing"] == "beginning" and row["finished_at"] < row["started_at"]
    since = row["unfinished_since"]
    assert since == row["started_at"]
    _until(lambda: _free(activated, "signals"))
    # `unfinished_since` stands until a pass comes to its end.
    with pytest.raises(ValueError, match="no"), _runs(activated, "signals"):
        raise ValueError("no")
    row = running.last_runs(activated)["signals"]
    assert (row["pid"], row["doing"], row["unfinished_since"]) == (os.getpid(), None, since)
    with _runs(activated, "signals"):
        pass
    row = running.last_runs(activated)["signals"]
    assert row["unfinished_since"] is None and row["finished_at"] >= row["started_at"] > since
    assert row["alive_at"] == row["finished_at"]


def _free(prefix, part) -> bool:
    import datajoint as dj

    return dj.conn().query("SELECT IS_FREE_LOCK(%s)", args=(running.lock_name(prefix, part),)).fetchone()[0] == 1


def _until(true, seconds=15) -> None:
    end = time.monotonic() + seconds
    while not true():
        assert time.monotonic() < end, "it did not come to that"
        time.sleep(0.05)


def test_the_sign_goes_on_while_the_pass_is_at_one_long_step(activated, monkeypatch):
    monkeypatch.setattr(running, "_BEAT_S", 0.1)
    with _runs(activated, "signals") as sign:
        sign.doing("Signal", "a session")
        _until(lambda: running.last_runs(activated)["signals"]["doing"] == "Signal")
        first = running.last_runs(activated)["signals"]
        assert first["about"] == "a session"
        _until(lambda: running.last_runs(activated)["signals"]["alive_at"] > first["alive_at"])
        assert running.last_runs(activated)["signals"]["doing_since"] == first["doing_since"]


def test_a_new_step_is_told_at_once(activated):
    """And not with the next beat, a minute later."""
    with _runs(activated, "rest") as sign:
        for step in ("events", "links"):
            sign.doing(step)
            _until(lambda step=step: running.last_runs(activated)["rest"]["doing"] == step)


def test_a_lost_connection_is_made_again_and_the_lock_taken_again(activated, monkeypatch):
    import datajoint as dj

    monkeypatch.setattr(running, "_BEAT_S", 0.1)
    held = "SELECT IS_USED_LOCK(%s)"
    name = running.lock_name(activated, "signals")
    with _runs(activated, "signals"):
        lost = dj.conn().query(held, args=(name,)).fetchone()[0]
        dj.conn().query(f"KILL {int(lost)}")
        _until(lambda: dj.conn().query(held, args=(name,)).fetchone()[0] not in (None, lost))
        since = running.last_runs(activated)["signals"]["alive_at"]
        _until(lambda: running.last_runs(activated)["signals"]["alive_at"] > since)
    assert _free(activated, "signals") and running.last_runs(activated)["signals"]["finished_at"]


def test_two_that_begin_together_make_the_tables_one_after_the_other(activated, monkeypatch):
    import threading

    order, began = [], threading.Event()

    def slow():
        order.append("rest in")
        began.set()
        time.sleep(0.5)
        order.append("rest out")

    def first():
        with running.running(("rest",), activated, slow):
            pass

    one = threading.Thread(target=first)
    one.start()
    assert began.wait(10)
    with running.running(("signals",), activated, lambda: order.append("signals")):
        pass
    one.join()
    assert order == ["rest in", "rest out", "signals"]


def test_the_end_of_a_pass_waits_for_a_database_that_does_not_answer_no_longer_than_a_beat(activated, monkeypatch):
    """The connection is then that of the thread that still waits, and is closed and not asked."""
    import threading

    monkeypatch.setattr(running, "_BEAT_S", 0.2)
    stuck, asked, over = threading.Event(), [], threading.Event()

    def beat(_sign):
        stuck.set()
        over.wait(30)

    monkeypatch.setattr(running.Sign, "_beat", beat)
    monkeypatch.setattr(running, "_let_go", asked.append)
    try:
        with _runs(activated, "signals"):
            assert stuck.wait(10)
    finally:
        over.set()
    assert asked == []
    _until(lambda: _free(activated, "signals"))


def test_a_pass_whose_tables_cannot_be_made_holds_nothing(activated):
    def fails():
        raise ValueError("no")

    with pytest.raises(ValueError, match="no"), running.running(("rest", "signals"), activated, fails):
        pytest.fail("it ran")
    assert all(_free(activated, name) for name in ("rest", "signals", "begin"))
