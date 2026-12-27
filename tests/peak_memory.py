"""How much memory a step needs at its peak, measured in a process of its own: HDF5's memory is not `tracemalloc`'s,
and what pytest already holds would hide a step's."""

from __future__ import annotations

import json
import os
import subprocess
import sys

# Linux: `ru_maxrss` of a new process starts at its parent's, so the kernel's own peak is read there.
_REPORT = """
def _peak():
    try:
        with open("/proc/self/status") as status:
            return next(int(line.split()[1]) * 1024 for line in status if line.startswith("VmHWM"))
    except FileNotFoundError:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
"""


def peak_of(code: str, *args) -> tuple[object, int]:
    """Run `code`, in which `args` are the arguments as text and `result` is what it leaves; return that, through
    JSON, and the process's peak in bytes."""
    text = "\n".join([_REPORT, "import json, sys", "args, result = sys.argv[1:], None", code,
                      "print(json.dumps([result, _peak()]))"])
    done = subprocess.run([sys.executable, "-c", text, *map(str, args)], capture_output=True, text=True,
                          env={**os.environ, "PYTHONPATH": os.pathsep.join(part for part in sys.path if part)})
    assert done.returncode == 0, done.stderr
    result, peak = json.loads(done.stdout.splitlines()[-1])
    return result, peak
