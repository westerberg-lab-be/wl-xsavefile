"""One activation's NWB file, put together from what `gather` found and written. No table is read here."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from pynwb import NWBFile

from wl_xsavefile.archive.room import apart
from wl_xsavefile.nwb.eye import add_eye_series, add_eye_tables, add_xeyes_tables
from wl_xsavefile.nwb.eye_events import add_agreement, add_detections, add_sources
from wl_xsavefile.nwb.identity import add_file_identity, identity_row
from wl_xsavefile.nwb.intervals import add_blocks, add_conditions, add_runs, add_task_events, add_trials
from wl_xsavefile.nwb.probes import add_probes
from wl_xsavefile.nwb.rig_record import add_rig_record, add_rig_tables
from wl_xsavefile.nwb.session import new_file
from wl_xsavefile.nwb.signals import add_signals
from wl_xsavefile.nwb.timebase import add_timebase
from wl_xsavefile.nwb.write import partial_of, write_atomically

if TYPE_CHECKING:
    from wl_xsavefile.nwb.gather import Gathered


def assembled(data: Gathered) -> NWBFile:
    """The file in memory. The samples of the LFP and the MUA are read only while it is written."""
    nwb = new_file(data.session)
    add_runs(nwb, data.runs, data.systems)
    add_blocks(nwb, data.blocks)
    add_trials(nwb, data.trials, data.systems)
    add_conditions(nwb, data.conditions)
    add_task_events(nwb, data.events)
    add_file_identity(nwb, identity_row(data))
    add_timebase(nwb, **data.timebase)
    add_probes(nwb, data.probes, data.signals)
    add_signals(nwb, data.probes, data.signals)
    if data.rig_record is not None:
        add_rig_record(nwb, data.rig_record)
    add_rig_tables(nwb, data.rig_tables)
    if data.eye is not None:
        xeyes = data.eye.get("xeyes")
        add_eye_series(nwb, data.eye["times"], data.eye["gaze"], data.eye["pupil"], data.eye["system"],
                       coarse=None if xeyes is None else xeyes["coarse"])
        add_eye_tables(nwb, data.eye["calibration"], data.eye["validity"], data.eye["repairs"])
        if xeyes is not None:
            add_xeyes_tables(nwb, data.eye["times"], xeyes["marks"], xeyes["calibration_coarse"],
                             xeyes["validity_coarse"], xeyes["pieces"])
        add_detections(nwb, data.eye["detections"])
        add_sources(nwb, data.eye["sources"])
        add_agreement(nwb, data.eye["agreement"])
    return nwb


def _write(data: Gathered, path: Path) -> None:
    write_atomically(assembled(data), path)


def write_file(data: Gathered, path: Path) -> None:
    """Write the file in a process of its own, which HDF5 may end (`archive/room.py`): then this raises, and nothing of
    the file is left."""
    try:
        apart(_write, data, path)
    finally:
        partial_of(path).unlink(missing_ok=True)
