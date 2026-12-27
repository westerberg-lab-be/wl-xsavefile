"""`processes.py` by real processes."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from wl_xsavefile import processes


def test_a_process_has_its_age():
    began = time.monotonic()
    other = subprocess.Popen([sys.executable, "-c", "input()"], stdin=subprocess.PIPE)
    try:
        time.sleep(2.2)
        age = processes.age_s(other.pid)
        # `ps` counts from a clock tick, and starting took a while.
        assert 1 <= age <= time.monotonic() - began + 1
    finally:
        other.communicate(b"\n")
    assert processes.age_s(other.pid) is None


def test_a_process_that_ended_and_was_not_asked_how_is_gone():
    other = subprocess.Popen([sys.executable, "-c", ""])
    try:
        os.waitid(os.P_PID, other.pid, os.WEXITED | os.WNOWAIT)
        os.kill(other.pid, 0)  # Its id is still its own.
        assert processes.age_s(other.pid) is None
    finally:
        other.wait()


def test_anothers_process_is_there():
    """The first process is the system's own, and this user may not signal it."""
    assert processes.age_s(1) >= 0


@pytest.mark.parametrize(("said", "age"), [
    ("Ss 00:02", 2), ("S+   01:05", 65), ("R 02:03:04", 7384), ("Sl 3-02:03:04", 266584), ("Z+ 00:02", None)])
def test_the_ages_that_ps_writes(monkeypatch, said, age):
    monkeypatch.setattr(processes.subprocess, "run", lambda *_a, **_k: SimpleNamespace(stdout=said + "\n", stderr=""))
    assert processes.age_s(os.getpid()) == age


@pytest.mark.parametrize("said", ["", "S ?", "S 1:2:3:4:5"])
def test_what_cannot_be_told_is_not_taken_for_gone(monkeypatch, said):
    monkeypatch.setattr(processes.subprocess, "run", lambda *_a, **_k: SimpleNamespace(stdout=said, stderr=""))
    with pytest.raises(processes.Unknown):
        processes.age_s(os.getpid())


def test_a_system_without_ps_is_not_taken_for_one_without_the_process(monkeypatch):
    def none(*_args, **_said):
        raise FileNotFoundError("ps")

    monkeypatch.setattr(processes.subprocess, "run", none)
    with pytest.raises(processes.Unknown):
        processes.age_s(os.getpid())


@pytest.mark.parametrize("pid", [0, -1])
def test_a_number_that_is_no_process_is_refused(pid):
    """To the system these mean a whole group of processes."""
    with pytest.raises(processes.Unknown):
        processes.age_s(pid)


def test_a_number_beyond_any_process_is_gone():
    assert processes.age_s(2 ** 40) is None
