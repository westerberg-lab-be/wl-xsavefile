"""`archive/room.py`: what stands between HDF5 and a disk that fills."""

from __future__ import annotations

import errno
import os
import shutil
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

from wl_xsavefile.archive.room import apart, require_room
from wl_xsavefile.processes import age_s

GB = 10 ** 9


@pytest.fixture
def free(monkeypatch):
    """Sets how much the disk has left."""
    def set_to(n_bytes: int) -> None:
        monkeypatch.setattr(shutil, "disk_usage", lambda _path: shutil._ntuple_diskusage(100 * GB, 0, n_bytes))

    return set_to


@pytest.mark.parametrize(("n_bytes", "margin", "needed"), [
    (5 * GB, None, 6 * GB), (0, None, GB), (20 * GB, None, 21 * GB), (40 * GB, None, 42 * GB),
    (5 * GB, 0, 5 * GB), (5 * GB, 7, 5 * GB + 7)])
def test_what_is_to_be_written_and_the_margin_must_be_free(tmp_path, free, n_bytes, margin, needed):
    """A gigabyte, or a twentieth where that is more."""
    free(needed + 1)
    require_room(tmp_path, n_bytes, margin)
    free(needed)
    with pytest.raises(OSError, match="6.0 GB" if needed == 6 * GB else "free") as raised:
        require_room(tmp_path, n_bytes, margin)
    assert raised.value.errno == errno.ENOSPC


def _sum(a, b):
    print("not the answer", flush=True)
    return a + b, os.getpid()


def _fault(error):
    raise error


class _OwnFault(Exception):
    def __reduce__(self):
        raise TypeError("cannot be sent")


def test_a_function_runs_in_a_process_of_its_own_and_answers():
    total, pid = apart(_sum, 2, 3)
    assert total == 5 and pid != os.getpid()


def test_the_callers_own_script_is_not_run_again(tmp_path):
    """As `multiprocessing` would, where the script does not guard its `__main__`."""
    script = tmp_path / "script.py"
    script.write_text("import operator\nfrom wl_xsavefile.archive.room import apart\n"
                      "print('ran', apart(operator.add, 2, 3))\n")
    root = str(Path(__file__).parents[2])
    ended = subprocess.run([sys.executable, str(script)], capture_output=True, text=True,
                           env={**os.environ, "PYTHONPATH": root})
    assert (ended.stdout, ended.returncode) == ("ran 5\n", 0), ended.stderr


def test_what_it_raises_is_raised_here():
    with pytest.raises(OSError, match="Input/output") as raised:
        apart(_fault, OSError(errno.EIO, "Input/output error"))
    assert raised.value.errno == errno.EIO
    with pytest.raises(RuntimeError, match="KeyError"):
        apart(_raises_what_cannot_be_sent)


def _raises_what_cannot_be_sent():
    raise _OwnFault("KeyError of a kind")


def test_a_process_that_dies_is_an_oserror_that_says_of_what():
    with pytest.raises(OSError, match="SIGSEGV"):
        apart(_killed, signal.SIGSEGV, os.getpid())
    with pytest.raises(OSError, match="7"):
        apart(os._exit, 7)


class _EndsWhatReadsIt:
    def __reduce__(self):
        return os._exit, (7,)


def test_a_process_that_dies_before_it_has_read_everything_is_the_same():
    with pytest.raises(OSError, match="exit code 7"):
        apart(_sum, _EndsWhatReadsIt(), bytes(10 ** 7))


def test_what_cannot_be_sent_is_said_and_no_process_waits_for_it():
    with pytest.raises(TypeError, match="cannot be sent"):
        apart(_sum, bytes(10 ** 6), _OwnFault())


def test_large_arguments_are_not_copied_on_the_way(tmp_path):
    """What a file is made of holds hours of eye samples."""
    script = textwrap.dedent("""
        import resource
        import numpy as np
        from wl_xsavefile.archive.room import apart

        def peak():
            return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

        values = np.ones(50_000_000)
        before = peak()
        assert apart(np.sum, values) == 50_000_000
        # In bytes on macOS and in kilobytes on Linux: as a share it is the same.
        assert peak() < 1.3 * before, (before, peak())
        """)
    ended = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, cwd=tmp_path,
                           env={**os.environ, "PYTHONPATH": str(Path(__file__).parents[2])})
    assert ended.returncode == 0, ended.stderr


def _long(said: str):
    Path(said).write_text(str(os.getpid()))
    time.sleep(60)


@pytest.mark.parametrize("how", [signal.SIGTERM, signal.SIGKILL])
def test_it_ends_with_the_process_that_asked(tmp_path, how):
    """Told to stop, or killed: a signal of hours is not written on for nobody, and a restart does not wait for it."""
    script = textwrap.dedent("""
        import signal
        from sys import argv, exit
        from tests.archive.test_room import _long
        from wl_xsavefile.archive.room import apart

        signal.signal(signal.SIGTERM, lambda *_: exit("told to stop"))
        apart(_long, argv[1])
        """)
    said = tmp_path / "pid"
    caller = subprocess.Popen([sys.executable, "-c", script, str(said)],
                              env={**os.environ, "PYTHONPATH": str(Path(__file__).parents[2])})
    try:
        end = time.monotonic() + 60
        while not (said.exists() and said.read_text()):
            assert time.monotonic() < end and caller.poll() is None
            time.sleep(0.05)
        caller.send_signal(how)
        assert caller.wait(timeout=30) == (1 if how == signal.SIGTERM else -signal.SIGKILL)
        end = time.monotonic() + 30
        while age_s(int(said.read_text())) is not None:
            assert time.monotonic() < end, "it goes on"
            time.sleep(0.05)
    finally:
        caller.kill()
        caller.wait()


def _killed(by, caller):
    """Never the process that runs the tests."""
    assert os.getpid() != caller, "the process that was to be killed is the test's own"
    os.kill(os.getpid(), by)
