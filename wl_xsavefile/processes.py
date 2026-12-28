"""Whether a process of this computer is still there, and since when.

**A process id is given again**, to another program, some time after its process is gone. So an id alone never says that
whoever had it is still at work: its age has to be old enough too."""

from __future__ import annotations

import os
import re
import subprocess

_ELAPSED = re.compile(r"(?:(\d+)-)?(?:(\d+):)?(\d+):(\d+)")


class Unknown(Exception):
    """The system did not say."""


def age_s(pid: int) -> int | None:
    """For how many whole seconds the process `pid` has run, or None where there is none or it has ended. Raises
    `Unknown` where that cannot be told, which is no reason to take it for gone."""
    if pid <= 0:
        raise Unknown(f"{pid} is no process id")
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, OverflowError):
        return None
    except PermissionError:
        pass  # Another user's, so it is there.
    # Elapsed time is what Linux and macOS both give in one form, whatever the clock was set to since.
    try:
        said = subprocess.run(["ps", "-ww", "-o", "stat=,etime=", "-p", str(pid)], capture_output=True, text=True,
                              env={**os.environ, "LC_ALL": "C"}, timeout=30)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise Unknown(f"ps did not say how old process {pid} is: {error}") from error
    words = said.stdout.split()
    if not words:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return None  # It ended between the two questions.
        except PermissionError:
            pass
        raise Unknown(f"ps does not name process {pid}: {said.stderr.strip()}")
    if words[0].startswith("Z"):
        return None  # Ended, and its parent has not asked how.
    found = _ELAPSED.fullmatch(words[-1])
    if found is None:
        raise Unknown(f"ps says {said.stdout.strip()!r} of process {pid}")
    days, hours, minutes, seconds = (int(part or 0) for part in found.groups())
    return ((days * 24 + hours) * 60 + minutes) * 60 + seconds
