"""`archive/in_use.py` between real processes."""

from __future__ import annotations

import contextlib
import errno
import os
import subprocess
import sys
from pathlib import Path

import pytest

from wl_xsavefile.archive.in_use import InUse, moving, reading

_HOLD = """
from pathlib import Path
from sys import argv, stdin
from wl_xsavefile.archive import in_use
with getattr(in_use, argv[1])(Path(argv[2])):
    print("held", flush=True)
    stdin.read()
"""


@contextlib.contextmanager
def reader(folder: Path, how: str = "reading"):
    """Another process that holds `folder`, until the end of the block."""
    root = str(Path(__file__).parents[2])
    other = subprocess.Popen([sys.executable, "-c", _HOLD, how, str(folder)], stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, text=True, env={**os.environ, "PYTHONPATH": root})
    try:
        assert other.stdout.readline() == "held\n"
        yield other
    finally:
        other.communicate()


@pytest.mark.parametrize(("theirs", "ours", "both"), [
    ("reading", reading, True), ("reading", moving, False), ("moving", reading, False), ("moving", moving, False)])
def test_many_read_and_one_moves(tmp_path, theirs, ours, both):
    with reader(tmp_path, theirs):
        if both:
            with ours(tmp_path):
                pass
        else:
            with pytest.raises(InUse) as raised, ours(tmp_path):
                pass
            # As an OSError the daemon tries it again.
            assert isinstance(raised.value, OSError) and raised.value.errno == errno.EAGAIN
            assert raised.value.filename == str(tmp_path)
    with moving(tmp_path):
        pass


def test_a_killed_process_holds_nothing(tmp_path):
    with reader(tmp_path) as other:
        other.kill()
        other.wait()
        with moving(tmp_path):
            pass


def test_the_hold_goes_when_what_it_was_for_fails(tmp_path):
    with pytest.raises(KeyError), reading(tmp_path):
        raise KeyError
    with moving(tmp_path):
        pass


def test_a_folder_that_is_not_there_cannot_be_held(tmp_path):
    with pytest.raises(FileNotFoundError), reading(tmp_path / "gone"):
        pass


@pytest.mark.parametrize("then", ["gone", "another"])
def test_a_folder_moved_away_just_before_it_is_held_is_not_taken_for_held(tmp_path, monkeypatch, then):
    from wl_xsavefile.archive import in_use

    folder, lock = tmp_path / "session", in_use.fcntl.flock
    folder.mkdir()

    def moved_first(handle, how):
        folder.rename(tmp_path / "away")
        if then == "another":
            folder.mkdir()
        lock(handle, how)

    monkeypatch.setattr(in_use.fcntl, "flock", moved_first)
    with pytest.raises(FileNotFoundError if then == "gone" else InUse), reading(folder):
        pass
