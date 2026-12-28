"""What stands between HDF5 and a disk that fills.

**A write that fails inside HDF5 ends the process with a segmentation fault** (HDF5 2.0.0 with h5py 3.16.0, on macOS and
Linux, 2026-12-27). No exception is raised, so nothing cleans up, and a daemon ends with it. So whoever writes such a
file first asks for the room, uncompressed (`require_room`), and writes it in a process of its own (`apart`), since
another writer may take the room meanwhile."""

from __future__ import annotations

import errno
import os
import pickle
import shutil
import signal
import subprocess
import threading
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from sys import executable, path, stdin
from typing import Any

#: What is left free beside what is to be written: this, or this share of it, whichever is more.
_MARGIN_BYTES, _MARGIN_SHARE = 10 ** 9, 0.05


def require_room(folder: Path, n_bytes: int, margin: int | None = None) -> None:
    """Raise an OSError (ENOSPC) unless the disk of `folder` has more free than `n_bytes` and `margin`, by default a
    gigabyte or a twentieth of `n_bytes`, whichever is more."""
    needed = n_bytes + (max(_MARGIN_BYTES, round(n_bytes * _MARGIN_SHARE)) if margin is None else margin)
    free = shutil.disk_usage(folder).free
    if free <= needed:
        raise OSError(errno.ENOSPC, f"{free / 1e9:.1f} GB are free and {needed / 1e9:.1f} GB are needed", str(folder))


def apart(function: Callable, *args) -> Any:
    """`function(*args)` in a process of its own, and what it answers. What it raises is raised here. A process that ends
    otherwise is an OSError that names the signal.

    The process is started afresh, so `function` is one that a module names, and it and `args` can be pickled. That takes
    as long as its module takes to import. `multiprocessing` is not used: it would run the caller's own script again.

    It ends with this one: at once where this one is told to stop, and where this one is killed, by the pipe that then
    closes."""
    with subprocess.Popen(
            [executable, "-c", f"from {__name__} import _answer; _answer()"], stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, env={**os.environ, "PYTHONPATH": os.pathsep.join(path)}) as ended:
        try:
            # Straight into the pipe, and by the protocol that copies no array: `args` may hold hours of eye samples.
            with suppress(BrokenPipeError):  # It has ended already, and says below how.
                pickle.dump((function, args), ended.stdin, protocol=5)
                ended.stdin.flush()
            said = ended.stdout.read()
        except BaseException:
            ended.kill()
            raise
        finally:
            with suppress(BrokenPipeError):
                ended.stdin.close()
    fault, answer = pickle.loads(said) if said else (None, None)
    if fault is not None:
        raise fault
    if ended.returncode:
        by = signal.Signals(-ended.returncode).name if ended.returncode < 0 else f"exit code {ended.returncode}"
        raise OSError(f"the process that ran {function.__name__} was ended by {by}")
    return answer


def _end_with_the_caller() -> None:
    """Nothing more comes in, so the pipe ends when the caller does, or when it has the answer: hence no error."""
    os.read(stdin.fileno(), 1)
    os._exit(0)


def _answer() -> None:
    """The other process: what it is to do comes in, and what came of it goes out, by the pipes `apart` holds."""
    out = os.dup(1)
    os.dup2(2, 1)  # What the function prints is not its answer.
    function, args = pickle.load(stdin.buffer)
    threading.Thread(target=_end_with_the_caller, daemon=True).start()
    try:
        said = (None, function(*args))
    except Exception as error:  # noqa: BLE001 -- whatever it is, it is raised in the other process
        said = (error, None)
        try:
            pickle.loads(pickle.dumps(error))
        except Exception:  # noqa: BLE001
            said = (RuntimeError(f"{type(error).__name__}: {error}"), None)
    with os.fdopen(out, "wb") as pipe:
        pickle.dump(said, pipe)
