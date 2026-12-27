"""Who may take a session's folder off scratch while another process reads it.

A long computation reads the raw files for hours in one process (`daemon.run_once(only="signals")`), and another process
may free the session meanwhile. So whoever reads for long holds the folder with `reading`, and whoever takes it away, or
removes what was made of it, holds it with `moving`. Many may read at once. Neither waits for the other.

**The hold is the operating system's, on the folder itself** (`flock`): it goes with the process however that ends, it
outlives a lost database connection, and it leaves no file behind. It holds between processes of one computer, and
scratch is a disk of the server that runs them all."""

from __future__ import annotations

import contextlib
import errno
import fcntl
import os
from collections.abc import Iterator
from pathlib import Path


class InUse(BlockingIOError):
    """Another process holds the folder. An OSError, so a job it stops is tried again."""


def reading(folder: Path) -> contextlib.AbstractContextManager[None]:
    """Hold `folder` for reading: until the end nobody moves it. Raises `InUse` where it is being moved, and
    FileNotFoundError where it is not there."""
    return _held(folder, fcntl.LOCK_SH, "is being freed, or tidied up after")


def moving(folder: Path) -> contextlib.AbstractContextManager[None]:
    """Hold `folder` alone, to take it or what was made of it away. Raises `InUse` where anyone reads or moves it, and
    FileNotFoundError where it is not there."""
    return _held(folder, fcntl.LOCK_EX, "is being read by a computation")


@contextlib.contextmanager
def _held(folder: Path, how: int, words: str) -> Iterator[None]:
    handle = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(handle, how | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise InUse(errno.EAGAIN, words, str(folder)) from error
        # Moved between the two calls, it would be held under a name it no longer has. Raises where nothing is there.
        if not os.path.samestat(os.fstat(handle), os.stat(folder)):
            raise InUse(errno.EAGAIN, "was put in another's place just now", str(folder))
        yield
    finally:
        os.close(handle)
