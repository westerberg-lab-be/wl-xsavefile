"""That a long step gets on.

An archive takes hours, so how long it has been at it says nothing. Whoever reads or writes a large file calls `moved`
for each piece, and the daemon's sign of life (`running.py`) looks whether the count has changed. It counts for this
process, whoever runs it, and costs nothing where nobody looks."""

from __future__ import annotations

import shutil

_pieces = 0


def moved() -> None:
    """One more piece is read or written."""
    global _pieces
    _pieces += 1


def count() -> int:
    return _pieces


def copy(source, target) -> str:
    """`shutil.copy2`, counted: a `copy_function` for `shutil.copytree`."""
    done = shutil.copy2(source, target)
    moved()
    return done
