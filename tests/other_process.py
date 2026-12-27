"""A second process on the test's own database, that says how far it is and waits to be told to go on."""

from __future__ import annotations

import contextlib
import os
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import datajoint as dj

_HEAD = """
import os
from sys import argv, stdin
import datajoint as dj
from wl_xsavefile.schema._compat import apply_datajoint_compat

apply_datajoint_compat()
for name in ("host", "port", "user", "password"):
    dj.config[f"database.{name}"] = os.environ[f"WLXSF_OTHER_{name}"]
dj.config["database.port"] = int(dj.config["database.port"])
dj.config["safemode"] = False
dj.logger.setLevel("ERROR")


def say(word):
    print("SAID " + str(word), flush=True)


def told():
    return stdin.readline().strip()


from wl_xsavefile import daemon
PREFIX = argv[1]
"""


class Other:
    """What the test holds of it. `pid`, `kill` and `wait` are the process's."""

    def __init__(self, process: subprocess.Popen):
        self._process = process
        self.pid, self.kill, self.terminate = process.pid, process.kill, process.terminate

    def hears(self) -> str:
        """The next word it says. Everything else it prints is skipped."""
        lines = []
        for line in self._process.stdout:
            if line.startswith("SAID "):
                return line.removeprefix("SAID ").rstrip("\n")
            lines.append(line)
        raise AssertionError(f"it ended with {self._process.wait()} and said:\n{''.join(lines)}")

    def tell(self, word: str = "go on") -> None:
        self._process.stdin.write(word + "\n")
        self._process.stdin.flush()

    def ends(self) -> int:
        """Its exit code, once it has ended by itself."""
        with contextlib.suppress(BrokenPipeError):
            self._process.stdin.close()
        for _line in self._process.stdout:
            pass
        return self._process.wait()


@contextlib.contextmanager
def other_process(script: str, prefix: str, *args: str) -> Iterator[Other]:
    """Run `script` with `say`, `told`, `daemon` and `PREFIX` at hand, and `args` from `argv[2]` on. Killed at the end
    of the block if it is still there."""
    root = str(Path(__file__).parents[1])
    said = {f"WLXSF_OTHER_{name}": str(dj.config[f"database.{name}"]) for name in ("host", "port", "user", "password")}
    process = subprocess.Popen(
        [sys.executable, "-c", _HEAD + script, prefix, *args], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True, env={**os.environ, **said, "PYTHONPATH": root})
    try:
        yield Other(process)
    finally:
        process.kill()
        process.wait()
        for pipe in (process.stdin, process.stdout):
            with contextlib.suppress(BrokenPipeError):
                pipe.close()
