"""How each part of the daemon is getting on (`wl_xsavefile/running.py`, which writes it and says what is wrong)."""

from __future__ import annotations

import datajoint as dj

from wl_xsavefile.schema import DEFAULT_PREFIX

schema = dj.Schema()


@schema
class DaemonRun(dj.Manual):
    definition = """
    # The last pass of each part of the daemon: `signals`, the long
    # computations, and `rest`, everything else. A pass of both at once
    # writes both rows. All times are naive UTC. Key: (part).
    part : enum('signals','rest')
    ---
    host                    : varchar(255)
    pid                     : int64
    started_at              : datetime(6)
    alive_at                : datetime(6)   # written every minute of the pass, however long a step takes
    doing = null            : varchar(64)   # the step it is at; null once the pass has ended, however it did
    about = ''              : varchar(255)  # whose, where the step is one session's
    doing_since = null      : datetime(6)
    moved_at = null         : datetime(6)   # when it last got on, for a step that counts what it has done
    finished_at = null      : datetime(6)   # the end of the last whole pass
    unfinished_since = null : datetime(6)   # the first pass begun since then; null while there is none
    """


def activate(prefix: str = DEFAULT_PREFIX) -> None:
    """Bind this table to `{prefix}daemon_run`. Idempotent."""
    if not schema.is_activated():
        schema.activate(f"{prefix}daemon_run", create_tables=True)
