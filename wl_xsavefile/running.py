"""One pass at a time of each part of the daemon, and a sign that it is alive.

The daemon's work is in two parts, which run side by side in processes of their own: `signals`, the computations that
read whole raw files for hours, and `rest`, everything else (`daemon.run_once`). `running` keeps a second process from a
part that is at work already. It also writes to `schema/daemon_run.py` what the pass is at, once a minute, so that
a pass that takes long can be told from one that has died. `faults` says which is which, for the daily report and for
the health that wl.works asks for.

**The lock and the sign are kept on a connection of their own**, by a thread of their own. DataJoint's one is in use, or
idle for hours, while a signal is made. MySQL frees the lock when that connection ends, so a killed pass holds none.

**A lock can be lost**, with a connection that breaks. It is taken again within a minute, and where another has it by
then, this pass ends at its next step (`Lost`). Whoever removes files asks at the last moment (`alone`)."""

from __future__ import annotations

import contextlib
import contextvars
import datetime
import logging
import os
import platform
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence

import datajoint as dj

from wl_xsavefile import progress

#: The parts, in the order in which a pass of both takes their locks.
PARTS = ("rest", "signals")

_BEAT_S = 60
#: How long a pass waits for another that is making the tables.
_BEGIN_WAIT_S = 300

#: A part that shows no sign for so long has stopped, or its timer has. The timers start one every quarter of an hour.
QUIET = datetime.timedelta(hours=2)
#: The steps that say how they get on: they read and write whole files, and count each piece (`progress.py`). They may
#: take as long as they need, and one that has done nothing for `QUIET` is stuck.
COUNTED = frozenset({"archive", "freeing", "leaving the NAS"})
#: Any other step is stuck after so long at one session. The longest known one is the MUA of a probe, a third of the
#: recording's length: four hours for twelve.
STEP = datetime.timedelta(hours=12)
#: But for these. An NWB file holds the signals of every probe, is read whole again, and is copied to its share.
LONGER = {"NWB files": datetime.timedelta(hours=36)}
#: No pass came to its end for so long: it is killed each time, or it has too much to do. A day of recordings with four
#: probes takes `signals` about half a day, and `rest` as long to archive, so three such days may lie ready.
UNFINISHED = datetime.timedelta(hours=72)
#: Clocks differ by seconds. One that is so far ahead would hide for as long that a part has stopped.
AHEAD = datetime.timedelta(minutes=10)

_log = logging.getLogger(__name__)


class AlreadyRunning(Exception):
    """Another process is at this part, or is just beginning."""


class Lost(Exception):
    """This process held a part and does so no more: its connection broke, and another process has the part now."""


class _Locks:
    """The locks of some parts, on a connection of their own that a thread keeps and another asks."""

    def __init__(self, parts: Sequence[str], connection: dj.Connection, prefix: str):
        self._parts, self._connection, self._prefix = tuple(parts), connection, prefix
        self._one_at_a_time = threading.Lock()
        self._lost: str | None = None

    @contextlib.contextmanager
    def asked(self) -> Iterator[dj.Connection]:
        if not self._one_at_a_time.acquire(timeout=_BEAT_S):
            raise TimeoutError("the database does not answer")
        try:
            yield self._connection
        finally:
            self._one_at_a_time.release()

    def keep(self) -> None:
        """Take again what was lost with the connection, which DataJoint makes anew without a word. What another has by
        now stays lost, whatever that one does next: it may have freed what is being read."""
        with self.asked() as connection:
            for part in self._parts:
                if not _take(connection, lock_name(self._prefix, part), 0):
                    self._lost = self._lost or part

    def require(self) -> None:
        """Raise `Lost` where a part was found lost."""
        if self._lost:
            raise Lost(f"the database connection broke, and another process is at the {self._lost} now")

    def check(self) -> None:
        """Ask the database now. Raises `Lost` unless every part is held."""
        self.keep()
        self.require()


class Sign:
    """What a pass says of itself while it runs."""

    def __init__(self, parts: Sequence[str], connection: dj.Connection, prefix: str):
        self._parts, self._prefix, self._locks = tuple(parts), prefix, _Locks(parts, connection, prefix)
        self._doing: tuple[str, str, datetime.datetime] = ("beginning", "", _now())
        self._moved: tuple[int, datetime.datetime | None] = (0, None)
        self._changed, self._ended = threading.Event(), threading.Event()
        self._thread = threading.Thread(target=self._keep, name="wlxsf-sign", daemon=True)

    def doing(self, step: str, about: str = "") -> None:
        """The pass is at `step` from now on, for the session `about`. Raises `Lost` where it must not go on."""
        self._locks.require()
        now = _now()
        self._doing = (step[:64], about[:255], now)
        self._moved = (progress.count(), now if step in COUNTED else None)
        self._changed.set()

    def holds(self, part: str, prefix: str) -> bool:
        """Whether `part` is this pass's, or was: `check` says."""
        return part in self._parts and prefix == self._prefix

    def check(self) -> None:
        self._locks.check()

    def _keep(self) -> None:
        while not self._ended.is_set():
            self._changed.wait(_BEAT_S)
            self._changed.clear()
            if self._ended.is_set():
                return
            try:
                self._beat()
            except Exception as error:  # noqa: BLE001 -- a pass does not end because it cannot say that it runs
                _log.warning("the daemon's sign of life could not be written: %s", error)

    def _beat(self) -> None:
        self._locks.keep()
        now, done, (before, moved_at) = _now(), progress.count(), self._moved
        if moved_at is not None and done != before:
            self._moved = (done, now)
        self._write("alive_at = %s, doing = %s, about = %s, doing_since = %s, moved_at = %s", now, *self._doing,
                    self._moved[1])

    def _write(self, assignments: str, *values) -> None:
        marks = ", ".join(["%s"] * len(self._parts))
        with self._locks.asked() as connection:
            connection.query(f"UPDATE {_table()} SET {assignments} WHERE part IN ({marks}) AND host = %s AND pid = %s",
                             args=(*values, *self._parts, platform.node(), os.getpid()))

    def _begin(self) -> None:
        now = _now()
        with self._locks.asked() as connection:
            for part in self._parts:
                connection.query(
                    f"INSERT INTO {_table()} (part, host, pid, started_at, alive_at, doing, doing_since,"
                    " unfinished_since) VALUES (%s, %s, %s, %s, %s, %s, %s, %s) AS new"
                    " ON DUPLICATE KEY UPDATE host = new.host, pid = new.pid, started_at = new.started_at,"
                    " alive_at = new.alive_at, doing = new.doing, about = '', doing_since = new.doing_since,"
                    " moved_at = NULL,"
                    f" unfinished_since = COALESCE({_table()}.unfinished_since, new.unfinished_since)",
                    args=(part, platform.node(), os.getpid(), now, now, self._doing[0], now, now))
        self._thread.start()

    def _end(self, whole: bool) -> None:
        self._ended.set()
        self._changed.set()
        self._thread.join(_BEAT_S)
        if self._thread.is_alive():
            # The connection is still that thread's.
            raise TimeoutError("the database does not answer")
        now, whole_pass = _now(), ", finished_at = %s, unfinished_since = NULL" if whole else ""
        self._write(f"alive_at = %s, doing = NULL, about = '', doing_since = NULL, moved_at = NULL{whole_pass}",
                    now, *((now,) if whole else ()))


#: The pass that this process is at, in the thread that runs it.
_AT: contextvars.ContextVar[Sign | None] = contextvars.ContextVar("wlxsf_pass", default=None)


def at(step: str, about: Mapping | str) -> None:
    """The daemon's pass is at `step` for `about`, a session's key or a name, where this is one: a command that a person
    gave says nothing. Raises `Lost` where the pass must not go on, so it is called outside whatever keeps one
    session's fault from the others."""
    if (sign := _AT.get()) is not None:
        sign.doing(step, about if isinstance(about, str) else
                   f"{about['subject']} @ {about['session_datetime']:%Y-%m-%d %H:%M}")


@contextlib.contextmanager
def running(parts: Sequence[str], prefix: str, prepare) -> Iterator[Sign]:
    """Hold `parts` for one pass, or raise `AlreadyRunning` at once where another process has one of them.

    `prepare()` makes the tables and whatever else a pass needs before its first step. Two processes that begin together
    take their turn at it. The pass counts as whole when the block ends without a fault."""
    connection, answers = _own_connection(), True
    try:
        for part in sorted(parts, key=PARTS.index):
            if not _take(connection, lock_name(prefix, part), 0):
                raise AlreadyRunning(f"another wlxsf daemon is at the {part} already")
        if not _take(connection, lock_name(prefix, "begin"), _BEGIN_WAIT_S):
            raise AlreadyRunning(f"another wlxsf daemon has been beginning for {_BEGIN_WAIT_S} s")
        try:
            prepare()
        finally:
            connection.query("SELECT RELEASE_LOCK(%s)", args=(lock_name(prefix, "begin"),))
        sign = Sign(parts, connection, prefix)
        sign._begin()
        whole, before = False, _AT.set(sign)
        try:
            yield sign
            whole = True
        finally:
            _AT.reset(before)
            try:
                sign._end(whole)
            except Exception as error:  # noqa: BLE001 -- nor does it fail for that once its work is done
                answers = not isinstance(error, TimeoutError)
                _log.warning("the daemon's last sign could not be written: %s", error)
    finally:
        _let_go(connection) if answers else connection.close()


@contextlib.contextmanager
def without(part: str, prefix: str) -> Iterator[Callable[[], None]]:
    """Keep `part` from running for the block, or raise `AlreadyRunning` at once where it does. Yields what to call
    before anything is removed: it raises `Lost` where the part has begun after all."""
    connection, ended, thread = _own_connection(), threading.Event(), None
    try:
        if not _take(connection, lock_name(prefix, part), 0):
            raise AlreadyRunning(f"wlxsf daemon is at the {part} now")
        locks = _Locks((part,), connection, prefix)

        def keep() -> None:
            # The server ends a connection that nobody uses for some hours.
            while not ended.wait(_BEAT_S):
                try:
                    locks.keep()
                except Exception as error:  # noqa: BLE001 -- `check` asks again, and raises
                    _log.warning("the lock on the daemon's part could not be looked at: %s", error)

        thread = threading.Thread(target=keep, name="wlxsf-without", daemon=True)
        thread.start()
        yield locks.check
    finally:
        ended.set()
        if thread is not None:
            thread.join(_BEAT_S)
        connection.close() if thread is not None and thread.is_alive() else _let_go(connection)


@contextlib.contextmanager
def alone(part: str, prefix: str) -> Iterator[Callable[[], None]]:
    """`without`, or, in the pass that is at `part` itself, that pass's own hold of it."""
    sign = _AT.get()
    if sign is not None and sign.holds(part, prefix):
        yield sign.check
    else:
        with without(part, prefix) as check:
            yield check


def lock_name(prefix: str, part: str) -> str:
    """One for each database prefix, as `nwb/lock.py`'s. MySQL allows 64 characters."""
    return f"wlxsf_daemon_{part}_{prefix}"[:64]


def _take(connection: dj.Connection, name: str, wait_s: int) -> bool:
    """Whether `connection` holds the lock now. One it held already is not taken twice."""
    if connection.query("SELECT IS_USED_LOCK(%s) = CONNECTION_ID()", args=(name,)).fetchone()[0] == 1:
        return True
    return connection.query("SELECT GET_LOCK(%s, %s)", args=(name, wait_s)).fetchone()[0] == 1


def _let_go(connection: dj.Connection) -> None:
    """Free the locks and end the connection. The server would free them for its end alone, but a moment later, and a
    pass that began just then would be refused."""
    try:
        connection.query("SELECT RELEASE_ALL_LOCKS()")
    except Exception as error:  # noqa: BLE001 -- the end of the connection frees them all the same
        _log.warning("the daemon's locks go with its connection: %s", error)
    finally:
        connection.close()


def _own_connection() -> dj.Connection:
    said = dj.conn().conn_info
    return dj.Connection(said["host"], said["user"], said["passwd"], said["port"], said["ssl_input"])


def _table() -> str:
    from wl_xsavefile.schema.daemon_run import DaemonRun

    return DaemonRun().full_table_name


def _now() -> datetime.datetime:
    return datetime.datetime.now(datetime.UTC).replace(tzinfo=None)


def last_runs(prefix: str) -> dict[str, dict | None]:
    """Each part's row, or None for one that has never run. Reads only, so where no pass has made the table yet it is
    not made here: who asks may not be allowed to."""
    from wl_xsavefile.schema import daemon_run

    if not dj.conn().query("SELECT COUNT(*) FROM information_schema.tables WHERE table_schema = %s AND table_name = %s",
                           args=(f"{prefix}daemon_run", daemon_run.DaemonRun.table_name)).fetchone()[0]:
        return dict.fromkeys(PARTS)
    daemon_run.activate(prefix=prefix)
    rows = {row["part"]: row for row in daemon_run.DaemonRun().to_dicts()}
    return {part: rows.get(part) for part in PARTS}


def fault(row: Mapping | None, now: datetime.datetime) -> str | None:
    """What is wrong with a part, whose row is `row`, at `now` (naive UTC). None where nothing is."""
    if row is None:
        return "has never run"
    if row["alive_at"] - now > AHEAD:
        return f"its last sign of life is {_long(row['alive_at'] - now)} in the future: a clock is wrong"
    if now - row["alive_at"] > QUIET:
        during = f", and it was at {row['doing']} then" if row["doing"] else ""
        return f"no sign of life for {_long(now - row['alive_at'])}{during}"
    if row["doing"] and row["moved_at"]:
        if now - row["moved_at"] > QUIET:
            return f"at {row['doing']} and no further for {_long(now - row['moved_at'])}"
    elif row["doing"] and now - row["doing_since"] > LONGER.get(row["doing"], STEP):
        return f"at {row['doing']} for {_long(now - row['doing_since'])}"
    if row["unfinished_since"] and now - row["unfinished_since"] > UNFINISHED:
        return f"no pass has come to its end for {_long(now - row['unfinished_since'])}"
    return None


def state(row: Mapping | None, now: datetime.datetime) -> str:
    """The fault, or else how it is getting on."""
    if found := fault(row, now):
        return found
    if row["doing"]:
        return f"at {row['doing']} for {_long(now - row['doing_since'])}"
    if row["finished_at"] and row["finished_at"] >= row["started_at"]:
        return f"last pass ended {_long(now - row['finished_at'])} ago"
    return f"last pass was stopped {_long(now - row['alive_at'])} ago"


def _long(time: datetime.timedelta) -> str:
    minutes = max(0, int(time.total_seconds() // 60))
    if minutes < 120:
        return f"{minutes} min"
    return f"{minutes // 60} h" if minutes < 72 * 60 else f"{minutes // (24 * 60)} days"
