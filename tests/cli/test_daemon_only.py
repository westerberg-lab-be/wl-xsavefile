"""`wlxsf daemon --only`, before anything touches the database."""

from __future__ import annotations

import pytest

from wl_xsavefile.cli.main import main

_REPORT = {"populated": 3, "errors": [], "stale_jobs_reaped": 0, "jobs_put_back": 2, "archived": None, "nwb": None,
           "nwb_published": None, "nwb_moved": None, "nwb_corrected": None, "freed_skipped": 1}


@pytest.fixture
def passes(monkeypatch):
    from wl_xsavefile import daemon

    found = []
    monkeypatch.setattr(daemon, "run_once", lambda **said: found.append(said) or dict(_REPORT))
    return found


def test_the_part_asked_for_is_run_and_without_one_both(passes, capsys):
    assert main(["daemon", "--only", "signals"]) == main(["daemon", "--only", "rest"]) == main(["daemon"]) == 0
    assert [said["only"] for said in passes] == ["signals", "rest", None]


def test_the_long_part_says_nothing_of_what_it_never_does(passes, capsys):
    main(["daemon", "--only", "signals"])
    assert capsys.readouterr().out.splitlines() == [
        "populated: 3", "stale jobs reaped: 0", "jobs of ended processes put back: 2", "freed sessions skipped: 1",
        "errors: none"]
    main(["daemon", "--only", "rest"])
    assert "archived: skipped" in capsys.readouterr().out


def test_the_long_part_needs_no_library_of_a_detector(passes, monkeypatch, capsys):
    from wl_xsavefile.eye.detect import registry

    monkeypatch.setattr(registry, "unavailable_detectors", lambda: {"uneye": "no torch"})
    assert main(["daemon", "--only", "signals"]) == 0
    assert main(["daemon", "--only", "rest"]) == 1 and len(passes) == 1


@pytest.mark.parametrize("option", [
    ["--nas-root", "/x"], ["--auto-reclaim"], ["--host", "h"], ["--share", "s"], ["--behaviour-root", "/x"],
    ["--nwb-root", "/x"], ["--nwb-fast-headroom-gb", "1"], ["--nidq-timezone", "Europe/Amsterdam"]])
def test_an_option_of_the_other_part_is_refused_and_named(passes, capsys, option):
    with pytest.raises(SystemExit) as raised:
        main(["daemon", "--only", "signals", *option])
    assert raised.value.code == 2 and passes == []
    assert option[0] in capsys.readouterr().err


def test_a_part_that_there_is_not_is_refused(passes, capsys):
    assert main(["daemon", "--only", "nwb"]) == 2
    assert "signals" in capsys.readouterr().err and passes == []


def test_a_part_at_work_already_is_said_in_a_line(monkeypatch, capsys):
    from wl_xsavefile import daemon
    from wl_xsavefile.running import AlreadyRunning

    def busy(**_said):
        raise AlreadyRunning("another wlxsf daemon is at the rest already")

    monkeypatch.setattr(daemon, "run_once", busy)
    assert main(["daemon", "--only", "rest"]) == 1
    assert capsys.readouterr().out == "refusing to run: another wlxsf daemon is at the rest already\n"


def test_a_pass_that_lost_its_part_is_said_in_a_line(monkeypatch, capsys):
    from wl_xsavefile import daemon
    from wl_xsavefile.running import Lost

    def lost(**_said):
        raise Lost("the database connection broke, and another process is at the rest now")

    monkeypatch.setattr(daemon, "run_once", lost)
    assert main(["daemon", "--only", "rest"]) == 1
    assert capsys.readouterr().out == (
        "stopped before its end: the database connection broke, and another process is at the rest now\n")
