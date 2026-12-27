"""Build one activation's NWB file, and record what was written (design spec
`2026-09-28-nwb-builder-design.md` section 2)."""

from __future__ import annotations

import contextlib
import dataclasses
import datetime
from collections.abc import Iterator
from pathlib import Path

from wl_xsavefile.archive.in_use import reading
from wl_xsavefile.nwb.assemble import write_file
from wl_xsavefile.nwb.checksums import dataset_checksums
from wl_xsavefile.nwb.describe import describe
from wl_xsavefile.nwb.gather import Refused, gather, readiness
from wl_xsavefile.nwb.signals import KINDS
from wl_xsavefile.nwb.validate import inspect_file, n_critical
from wl_xsavefile.nwb.write import clear_partials
from wl_xsavefile.running import at


@dataclasses.dataclass
class BuildResult:
    status: str  # written, invalid or refused
    path: Path | None = None
    reason: str = ""
    n_bytes: int | None = None
    identifier: str = ""
    clock: dict | None = None
    findings: list = dataclasses.field(default_factory=list)
    checksums: list = dataclasses.field(default_factory=list)
    # The file's description (design spec
    # `2026-09-29-nwb-publishing-design.md` section 2); None when refused.
    description: dict | None = None
    built_at: datetime.datetime = dataclasses.field(
        default_factory=lambda: datetime.datetime.now(datetime.timezone.utc))


def nwb_path(nwb_root: Path, subject: str, session_id: str, identifier: str) -> Path:
    """`{nwb_root}/{subject}/{session_id}/{identifier}.nwb` (section 6). The
    subject scopes it, as it scopes the NAS copy
    (`archive/stage.py::nas_root_for_subject`): two animals can share a
    session id (the final review's C1)."""
    return Path(nwb_root) / subject / session_id / f"{identifier}.nwb"


def _recorded_for_another(activation_key: dict, path: Path) -> dict | None:
    """The key of another activation whose recorded file is `path`, if any."""
    from wl_xsavefile.schema import nwb as nwb_schema

    own = {k: activation_key[k] for k in ("subject", "session_datetime", "montage_id", "activation_id")}
    for row in (nwb_schema.NwbFile & {"path": str(path)}).keys():
        if row != own:
            return row
    return None


@contextlib.contextmanager
def _held(session_key: dict) -> Iterator[None]:
    """Its session's folder on scratch, so that nobody frees it or its signals meanwhile (`archive/in_use.py`). One that
    is not there is not held: `gather` says what is missing."""
    from wl_xsavefile.schema import ingest

    with contextlib.ExitStack() as held:
        for folder in (ingest.Ingestion & {k: session_key[k] for k in ("subject", "session_datetime")}
                       ).to_arrays("session_dir"):
            if Path(folder).is_dir():
                held.enter_context(reading(Path(folder)))
        yield


def build(activation_key: dict, nwb_root: Path) -> BuildResult:
    """Gather, write atomically, checksum and inspect one activation's file.
    A refusal writes nothing. Raises `archive.in_use.InUse` where the session
    is being freed."""
    with _held(activation_key):
        try:
            data = gather(activation_key)
        except Refused as refusal:
            return BuildResult(status="refused", reason=str(refusal))
        path = nwb_path(nwb_root, data.session["subject"]["subject_id"], data.session["session_id"],
                        data.session["identifier"])
        other = _recorded_for_another(activation_key, path)
        if other is not None:
            # Never replace another activation's recorded file (the final
            # review's C1, second line): one subject's two rigs can number the
            # same day's sessions alike.
            return BuildResult(status="refused", reason=f"{path} is already recorded for {other}")
        write_file(data, path)
    findings = inspect_file(path)
    status = "invalid" if n_critical(findings) else "written"
    checksums = dataset_checksums(path)
    built_at = datetime.datetime.now(datetime.timezone.utc)
    return BuildResult(
        status=status,
        path=path,
        n_bytes=path.stat().st_size,
        identifier=data.session["identifier"],
        clock=data.session["clock"],
        findings=findings,
        checksums=checksums,
        description=describe(data, status=status, n_critical=n_critical(findings), checksums=checksums,
                             built_at=built_at),
        built_at=built_at,
    )


def record(activation_key: dict, result: BuildResult) -> None:
    """One `NwbFile` row and its `Dataset` rows, in one transaction."""
    import datajoint as dj

    from wl_xsavefile.schema import nwb as nwb_schema

    key = {k: activation_key[k] for k in ("subject", "session_datetime", "montage_id", "activation_id")}
    clock = result.clock or {}
    row = {
        **key,
        "status": result.status,
        "path": str(result.path or ""),
        "n_bytes": result.n_bytes,
        "built_at": result.built_at.astimezone(datetime.timezone.utc).replace(tzinfo=None),
        "nwb_identifier": result.identifier,
        "reference_time": clock["reference_time"].astimezone(datetime.timezone.utc).replace(tzinfo=None) if clock else None,
        "reference_source": clock.get("source"),
        "started_at_difference_s": clock.get("started_at_difference_s"),
        "n_critical": None if result.status == "refused" else n_critical(result.findings),
        "inspector_findings": result.findings or None,
        "description": result.description,
        "reason": result.reason,
    }
    connection = dj.conn()
    with connection.transaction:
        nwb_schema.NwbFile.insert1(row)
        nwb_schema.NwbFile.Dataset.insert({**key, **checksum} for checksum in result.checksums)
        # What GET /nwb's cursor sees first (design spec
        # `2026-09-29-nwb-publishing-design.md` section 6).
        nwb_schema.NwbChange.insert1({**key, "kind": "built", "changed_at": row["built_at"]})


def note_superseded() -> int:
    """A `superseded` change, once, for every activation with a row that a
    replacement canonical names, so `GET /nwb`'s cursor carries it (design
    spec `2026-09-30-canonical-lifecycle-design.md` section 4); and one for
    every activation with a row whose montage a positions reopen retired
    (`_note_retired`). Recorded by the daemon, under the NWB lock with every
    other `NwbChange` writer, rather than by the responder when it accepts
    the replacement: a second writer outside the lock could commit a sequence
    number out of order and leave a hole in the cursor. Returns how many it
    recorded."""
    from wl_xsavefile.nwb.publish import record_change
    from wl_xsavefile.schema import nwb as nwb_schema
    from wl_xsavefile.schema import request

    named = [{"subject": row["subject"], "session_datetime": row["session_datetime"],
              "montage_id": row["montage_id"], "activation_id": row["supersedes"]}
             for row in (request.Activation & "supersedes IS NOT NULL").to_dicts()]
    keys = []
    if named:
        noted = (nwb_schema.NwbChange & {"kind": "superseded"}).proj(
            "subject", "session_datetime", "montage_id", "activation_id")
        keys = ((nwb_schema.NwbFile & named) - noted).keys()
        for key in keys:
            record_change(key, "superseded")
    return len(keys) + _note_retired()


def _note_retired() -> int:
    """A `superseded` change for every activation with a row whose montage is
    retired (`core.RetiredMontage`), unless it already has one at or after
    the montage's `retired_at` (reopen-positions spec 2026-11-28 section 4.3;
    plan decision D13). A file a replacement superseded before the reopen
    gets a second change, so the cursor carries the correction's mark too.
    A retired group's `SharedActivation`s have no file, so nothing to note."""
    from wl_xsavefile.nwb.publish import record_change
    from wl_xsavefile.schema import core
    from wl_xsavefile.schema import nwb as nwb_schema

    def montage(row: dict) -> tuple:
        return row["subject"], row["session_datetime"], row["montage_id"]

    def activation(row: dict) -> tuple:
        return (*montage(row), row["activation_id"])

    retired = core.RetiredMontage.proj("retired_at")
    retired_at = {montage(row): row["retired_at"] for row in retired.to_dicts()}
    if not retired_at:
        return 0
    latest: dict[tuple, datetime.datetime] = {}
    for row in (nwb_schema.NwbChange & {"kind": "superseded"} & retired.proj()).proj(
            "subject", "session_datetime", "montage_id", "activation_id", "changed_at").to_dicts():
        latest[activation(row)] = max(latest.get(activation(row), row["changed_at"]), row["changed_at"])
    keys = [key for key in (nwb_schema.NwbFile & retired.proj()).keys()
            if activation(key) not in latest or latest[activation(key)] < retired_at[montage(key)]]
    for key in keys:
        record_change(key, "superseded")
    return len(keys)


def resolved_invalid() -> list[dict]:
    """Every `invalid` activation whose subject's details differ from those
    its file was built with -- the date of birth arrived, say (design spec
    `2026-09-30-canonical-lifecycle-design.md` section 5). Compared by value:
    `responder/jobs.py::_record_subject_details` keeps no timestamp. A
    rebuild that is still invalid now matches, so it is not rebuilt again
    until the details change once more."""
    from wl_xsavefile.nwb.gather import described_subject
    from wl_xsavefile.schema import nwb as nwb_schema

    resolved, subjects = [], {}
    for row in (nwb_schema.NwbFile & {"status": "invalid"}).proj("description").to_dicts():
        # Once per subject per pass, not once per file (the 2b final
        # review's M5): every real file is invalid until wl.works sends
        # subject details.
        if row["subject"] not in subjects:
            subjects[row["subject"]] = described_subject(row["subject"])
        now = subjects[row["subject"]]
        built_with = (row["description"] or {}).get("subject") or {}
        if {field: built_with.get(field) for field in now} != now:
            resolved.append({k: row[k] for k in ("subject", "session_datetime", "montage_id", "activation_id")})
    return resolved


def _discard(key: dict) -> None:
    """An `invalid` activation's row and scratch file, so the stage rebuilds
    it. Never published (publishing takes only `written`), so no one has
    annotated it."""
    from wl_xsavefile.schema import nwb as nwb_schema

    path = (nwb_schema.NwbFile & key).fetch1("path")
    (nwb_schema.NwbFile & key).delete(prompt=False)
    if path:
        Path(path).unlink(missing_ok=True)


def discard_tier_d(session_key: dict) -> int:
    """Remove the session's `NwbFile` rows refused because it was at tier D,
    so the daemon's next pass builds each; how many. For `wlxsf waive-eye`,
    once the session has a better tier (design spec
    `2026-12-23-eye-waiver-design.md` section 5). A row refused for another
    reason, and a file that was written, stay; and so does the row of an
    activation the stage never builds again, superseded or of a retired
    montage, with its history. The caller holds the NWB stages' lock
    (`nwb/lock.py`), so no build begun at tier D records its refusal after."""
    from wl_xsavefile.nwb.gather import TIER_D_REFUSAL
    from wl_xsavefile.schema import nwb as nwb_schema
    from wl_xsavefile.schema import request

    keys = (nwb_schema.NwbFile & {k: session_key[k] for k in ("subject", "session_datetime")}
            & {"status": "refused", "reason": TIER_D_REFUSAL}).keys()
    keys = [key for key in keys if not request.is_superseded(key) and request.retired_by(key) is None]
    for key in keys:
        _discard(key)
    return len(keys)


def damaged_signals() -> list[tuple[dict, str]]:
    """Each LFP and MUA whose file is not the one that was written, or is gone, while a data file that needs it is still to
    be built, and what is wrong with it: `ephys.Signal`'s row. Every pass fails there until the signal is made again.

    Each such signal file is read whole. After a pass, a file is only still to be built if something is wrong with it, so
    they are few."""
    from wl_xsavefile.ephys.signal_file import Damaged
    from wl_xsavefile.schema import ephys, request
    from wl_xsavefile.schema import nwb as nwb_schema

    sessions = {(key["subject"], key["session_datetime"]) for key in (request.Activation - nwb_schema.NwbFile.proj()).keys()
                if not request.is_superseded(key) and request.retired_by(key) is None and readiness(key) is None}
    out = []
    for subject, session_datetime in sorted(sessions):
        for config in (ephys.SegmentConfig & {"subject": subject, "session_datetime": session_datetime}).keys(
                order_by=("insertion_number", "segment_id")):
            for kind in KINDS:
                held = ephys.held_signal(config, kind)
                for row in (ephys.Signal & held & "problem = ''").to_dicts() if held else ():
                    try:
                        ephys.open_signal(row).close()
                    except (OSError, Damaged) as fault:
                        out.append((row, "its file is gone" if isinstance(fault, FileNotFoundError) else str(fault)))
    return out


def run_stage(nwb_root: Path, freed: list[dict] | None = None) -> tuple[int, list[str]]:
    """The daemon's `_nwb_stage`: every activation without an `NwbFile` row,
    skipping freed sessions, superseded activations (a replacement arrived
    before this one was built: design spec
    `2026-09-30-canonical-lifecycle-design.md` section 4), activations of a
    montage a positions reopen retired (`request.retired_by`: never built,
    reopen-positions spec 2026-11-28 section 4.3) and, without
    recording anything, those whose inputs are not all computed yet
    (`gather.readiness`). Returns
    `(activations recorded, per-activation failures)`, the archive stage's
    shape."""
    from wl_xsavefile.schema import nwb as nwb_schema
    from wl_xsavefile.schema import request

    freed = freed or []
    recorded, errors = 0, clear_partials(nwb_root)
    try:
        note_superseded()
    except Exception as exc:  # the builds below must still run
        errors.append(f"NwbChange superseded: {exc}")
    # Only what this same pass rebuilds is discarded (the final review's I1):
    # a superseded activation "stays as it is" (spec section 4), a freed
    # session cannot be built, and one not ready would vanish from GET /nwb
    # until it is. Each is kept, invalid and listed, for a later pass.
    try:
        resolved = resolved_invalid()
    except Exception as exc:  # the builds below must still run
        resolved, errors = [], [*errors, f"NwbFile invalid: {exc}"]
    for key in resolved:
        try:
            if ({"subject": key["subject"], "session_datetime": key["session_datetime"]} in freed
                    or request.is_superseded(key) or request.retired_by(key) is not None
                    or readiness(key) is not None):
                continue
            _discard(key)
        except Exception as exc:  # one file must not stop the others
            errors.append(f"NwbFile invalid {key}: {exc}")
    for key in (request.Activation - nwb_schema.NwbFile.proj()).keys():
        if {"subject": key["subject"], "session_datetime": key["session_datetime"]} in freed:
            # Accepted after its session was reclaimed -- a replacement a
            # researcher asked for weeks later, say -- and never built until
            # someone rehydrates it: each pass says so (the 2b final
            # review's M9).
            if not request.is_superseded(key) and request.retired_by(key) is None:
                errors.append(f"NwbFile {key}: its session's scratch was reclaimed; rehydrate it "
                              "(wlxsf rehydrate) to build this activation")
            continue
        at("NWB files", key)
        try:
            if request.is_superseded(key) or request.retired_by(key) is not None or readiness(key) is not None:
                continue
            record(key, build(key, nwb_root))
            recorded += 1
        except Exception as exc:  # one bad activation must not take down the run
            errors.append(f"NwbFile {key}: {exc}")
    return recorded, errors
