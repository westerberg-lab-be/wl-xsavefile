"""wl-xgameover's reader of wl-xsavefile's NWB files (design spec
`2026-12-08-nwb-reader-design.md` section 5).

A file says which layout it was written in (its `file_identity` table, under
`/processing/wl_xsavefile`, or `/processing/wl_xpreproc` in layouts 1 to 3:
`layout.py`); the reader reads each layout by its own frozen branch
(`read_layouts/v<n>.py`), so a file published under layout 1 reads the same way
forever. A file it cannot vouch for is refused, naming the file and the part:
one with no layout number, or a number it has no branch for; a table its layout
requires that is missing; a column its layout does not list; a column of the
wrong kind.

Imports only the standard library, NumPy and h5py: wl-xgameover imports it on
every job. Every call opens the file read-only and closes it before it
returns."""

from __future__ import annotations

import dataclasses
import datetime
from collections.abc import Sequence
from pathlib import Path

import h5py
import numpy as np

from wl_xsavefile.nwb.layout import IDENTITY_PATHS, identity_path

#: A table: its columns by name, in the file's column order.
Table = dict[str, np.ndarray]

# Each layout this reader has a branch for.
_BRANCHES = (1, 2, 3, 4, 5, 6, 7, 8)


class ReadRefused(Exception):
    """A file the reader will not vouch for; the message names the file (its
    `/identifier`, or its path where it has none) and the part."""


class LayoutUnknown(ReadRefused):
    """The file carries no layout number, or one this reader has no branch for,
    or carries it twice, or under another layout's label."""


class PartMissing(ReadRefused):
    """A table, column or series the file's layout requires is not there, or
    a part is there that the layout has no place for."""


class ColumnUnknown(ReadRefused):
    """A covered table holds a column its layout does not list: the writer
    changed without a new layout number, or something was appended."""


class KindWrong(ReadRefused):
    """A column, dataset or series is not of the kind its layout declares."""


class SignalAbsent(LookupError):
    """The file has no such LFP or MUA. That is no fault of the file, so this is no `ReadRefused`. `state` is the word
    `neural_signals` has for it (`failed`, `no_samples`, `sites_differ`, `not_placed`, `stimulated`), or `older_layout`,
    `no_probe` or `unknown_group`; `reason` says why in words, and may be empty."""

    def __init__(self, named: str, group: str, signal: str, state: str, reason: str):
        super().__init__(f"{named}: no {signal} of {group}: {state}" + (f" ({reason})" if reason else ""))
        self.state, self.reason = state, reason


@dataclasses.dataclass(frozen=True)
class FileIdentity:
    """What the file says it is: its identity record, its start and its
    subject. Instants are UTC. `kiosk_session` and `lab_day` name a kiosk
    animal's lab day (layout 2 on); None for a rig's session, and in every
    file of layout 1, which has neither."""

    layout: int
    identifier: str
    subject: str
    session_id: str
    session_datetime: datetime.datetime
    rig: str | None
    montage_id: str
    role: str
    activation_id: int
    supersedes_activation_id: int | None
    demo: dict | None
    session_start_time: datetime.datetime
    subject_details: dict[str, str]
    kiosk_session: str | None = None
    lab_day: datetime.date | None = None


@dataclasses.dataclass(frozen=True)
class SeriesInfo:
    """A sample series' shape, without its samples."""

    name: str
    columns: tuple[str, ...]
    units: tuple[str, ...]
    n_samples: int


@dataclasses.dataclass(frozen=True)
class Series:
    """A sample series' times (session seconds) and values, one unit per column."""

    name: str
    times: np.ndarray
    values: np.ndarray
    columns: tuple[str, ...]
    units: tuple[str, ...]
    layout: int


@dataclasses.dataclass(frozen=True)
class SignalInfo:
    """What the file says of one probe's LFP or MUA, without its samples: its row of `neural_signals`, with None for a
    number it has none of. `electrodes` has the electrode table's row of each column, in the columns' order;
    `lfp_label` and `lfp_interpolated`, or the MUA's, say what was found of it. `gaps` (`start_s`, `stop_s`, `why`) are all
    the stretches inside the file's runs that are longer than one sampling period and have no value: from one period after
    the last value up to the next one. What was lost starts and ends up to `edge_ms` inside such a row.

    `early_ms` is only where a tenth of a sudden step's height shows. Ripple of more than a hundredth of it reaches back as
    far as `edge_ms`, so `early_ms` is not the limit of an onset."""

    group: str
    signal: str
    state: str
    reason: str
    series: str
    sampling_rate_hz: float | None
    edge_ms: float | None
    early_ms: float | None
    filters: tuple[dict, ...]
    reference: str
    clock: str
    clock_method: str
    clock_reason: str
    n_samples: int
    gaps: Table
    electrodes: Table

    @property
    def has_signal(self) -> bool:
        """Whether the file has samples of it, so that `read_signal` gives them: `state` is `present`, or `partial` where
        one or more of the probe's SpikeGLX files gave none."""
        return bool(self.series)


@dataclasses.dataclass(frozen=True)
class SignalSamples:
    """A stretch of an LFP or MUA: `values` in µV, float32, a row per time and a column per channel asked for, whose
    electrodes are `electrodes`; `times` in session seconds, which jump at a gap; and the gaps the stretch meets."""

    times: np.ndarray
    values: np.ndarray
    electrodes: Table
    gaps: Table
    layout: int


@dataclasses.dataclass(frozen=True)
class NwbSession:
    """Every table wl-xgameover reads, as plain data. A table the file may lack
    is None where it does; detections are keyed by (detector, trace), signals by
    (electrode group, `lfp` or `mua`). `signals_state` says why there may be
    none: `older_layout` (1 to 7, which have no place for them), `no_probe`, or
    `listed`, where each probe has its two and each says its own state."""

    layout: int
    identity: FileIdentity
    runs: Table
    trials: Table
    task_events: Table
    blocks: Table | None
    conditions: Table | None
    controls: Table | None
    parameter_changes: Table | None
    stimuli: Table | None
    stimulus_objects: Table | None
    detections: dict[tuple[str, str], Table]
    sources: dict[str, Table]
    agreement: Table | None
    validity: dict[str, Table]
    series: dict[str, SeriesInfo]
    signals: dict[tuple[str, str], SignalInfo] = dataclasses.field(default_factory=dict)
    signals_state: str = "older_layout"


def _named(handle: h5py.File, path: Path) -> str:
    """The file as a refusal names it: its `/identifier`, else its path."""
    identifier = handle.get("identifier")
    if isinstance(identifier, h5py.Dataset) and identifier.shape == ():
        value = identifier[()]
        return value.decode() if isinstance(value, bytes) else str(value)
    return str(path)


def _layout(handle: h5py.File, named: str) -> int:
    """The file's layout number, read under either label this package has had
    (`layout.py::identity_path`)."""
    held = [path for path in IDENTITY_PATHS if path in handle]
    if len(held) > 1:
        raise LayoutUnknown(f"{named}: two identity tables ({' and '.join(held)}): a file has one")
    table = handle[held[0]] if held else None
    if not isinstance(table, h5py.Group) or not isinstance(table.get("layout"), h5py.Dataset):
        raise LayoutUnknown(f"{named}: no layout number ({' or '.join(IDENTITY_PATHS)}): a file built before "
                            "layout 1 is not read; rebuild it")
    values = table["layout"][()]
    if values.dtype.kind not in "iu" or values.shape != (1,):
        raise LayoutUnknown(f"{named}: its layout number is not one integer ({values!r})")
    number = int(values[0])
    if number not in _BRANCHES:
        raise LayoutUnknown(f"{named}: layout {number}, which this reader has no branch for (it reads "
                            f"{', '.join(str(n) for n in sorted(_BRANCHES))})")
    if held[0] != identity_path(number):
        raise LayoutUnknown(f"{named}: layout {number} under {held[0]}; layout {number} has it under "
                            f"{identity_path(number)}")
    return number


def _branch(number: int):
    """Layout `number`'s branch, imported only when a file of it is read."""
    if number == 1:
        from wl_xsavefile.nwb.read_layouts import v1
        return v1
    if number == 2:
        from wl_xsavefile.nwb.read_layouts import v2
        return v2
    if number == 3:
        from wl_xsavefile.nwb.read_layouts import v3
        return v3
    if number == 4:
        from wl_xsavefile.nwb.read_layouts import v4
        return v4
    if number == 5:
        from wl_xsavefile.nwb.read_layouts import v5
        return v5
    if number == 6:
        from wl_xsavefile.nwb.read_layouts import v6
        return v6
    if number == 7:
        from wl_xsavefile.nwb.read_layouts import v7
        return v7
    if number == 8:
        from wl_xsavefile.nwb.read_layouts import v8
        return v8
    raise LayoutUnknown(f"layout {number} has no branch")  # unreachable: `_layout` refused it


def _open(path: Path):
    """The open file, its name for refusals, its layout and that layout's branch."""
    handle = h5py.File(path, "r")
    try:
        named = _named(handle, Path(path))
        number = _layout(handle, named)
    except BaseException:
        handle.close()
        raise
    return handle, named, number, _branch(number)


def layout_of(path: Path) -> int:
    """The file's layout number; `LayoutUnknown` for none or one without a branch."""
    with h5py.File(path, "r") as handle:
        return _layout(handle, _named(handle, Path(path)))


def read_identity(path: Path) -> FileIdentity:
    """The file's identity record, its start and its subject: a few small reads."""
    handle, named, _number, branch = _open(path)
    with handle:
        return branch.read_identity(handle, named)


def read_session(path: Path) -> NwbSession:
    """Every table wl-xgameover reads, and the sample series' shapes, but no samples."""
    handle, named, _number, branch = _open(path)
    with handle:
        return branch.read_session(handle, named)


def read_series(path: Path, name: str, start_s: float | None = None, stop_s: float | None = None) -> Series:
    """One sample series (`pupil_left`, `pupil_right`), whole, or its samples
    at or after `start_s` and before `stop_s` (session seconds)."""
    handle, named, _number, branch = _open(path)
    with handle:
        return branch.read_series(handle, named, name, start_s, stop_s)


def read_signal(path: Path, group: str, signal: str, channels: Sequence[int] | None = None,
                start_s: float | None = None, stop_s: float | None = None) -> SignalSamples:
    """The LFP (`lfp`) or MUA (`mua`) of the probe of electrode group `group`, whole, or its samples at or after `start_s`
    and before `stop_s` (session seconds). `channels` are column numbers from 0, in the order wanted: positions in
    `SignalInfo.electrodes`, not the probe's own site numbers. Only what is asked for is read from the disk, so ask for
    seconds: eight hours of a probe are gigabytes. `SignalAbsent` where the file has none."""
    if signal not in ("lfp", "mua"):
        raise ValueError(f"a signal is 'lfp' or 'mua', not {signal!r}")
    handle, named, number, branch = _open(path)
    with handle:
        if not hasattr(branch, "read_signal"):
            raise SignalAbsent(named, group, signal, "older_layout", f"layout {number} has no LFP or MUA; layout 8 on has them")
        return branch.read_signal(handle, named, group, signal, channels, start_s, stop_s)
