"""Every probe, its electrodes and its areas (design spec
`2026-09-30-nwb-probes-design.md` section 3.1).

**The recording says which probe was used; wl.works says where it went** (the
requester's decision 2 of 2026-09-30). A device is named for the serial the
recording's `.meta` names, and an electrode group for the insertion wl.works
reported. Every electrode carries its insertion's area (decision 3): the aim
and the latest assignment, each labelled, per insertion and not
depth-resolved. pynwb fixes the electrode table's own description (NWB's
`ElectrodesTable`, measured on 4.1), so each area column says so instead."""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

from pynwb import NWBFile

if TYPE_CHECKING:
    from wl_xsavefile.nwb.signals import SignalPart

# How a group's description names an assignment's source (wl.works' Plan 19
# list). The design spec's own example reads "assigned at rig: V4d".
_ASSIGNED_BY = {
    "histology": "by histology",
    "functional_mapping": "by functional mapping",
    "waveform_depth": "by waveform depth",
    "structural_imaging": "by structural imaging",
    "at_rig": "at rig",
    "other": "otherwise",
}

_COLUMNS = (
    ("rel_x", "The site's x position on its probe, in micrometres, as ephys.ProbeType.Electrode gives it."),
    ("rel_y", "The site's y position on its probe, in micrometres, as ephys.ProbeType.Electrode gives it."),
    ("shank", "The site's shank on its probe."),
    ("electrode", "The site's number on its probe model, as ephys.ProbeType.Electrode numbers it."),
    ("target_area", "The insertion's aim, as wl.works' item_insertion.targetArea states it, or empty when none "
                    "was reported. The insertion's, on every one of its electrodes: not depth-resolved."),
    ("assigned_area", "The latest area wl.works had assigned the insertion when this file was built, or empty. "
                      "The insertion's, not depth-resolved; a later assignment does not rewrite this file."),
    ("assigned_area_source", "Who or what assigned it: histology, functional_mapping, waveform_depth, "
                             "structural_imaging, at_rig or other; empty when nothing was assigned."),
)

#: What an electrode's channel was found to be, by `ephys.Preprocessing.Channel`'s word for it.
LABELS = {"good": "good", "dead": "dead", "noise": "noisy", "out": "outside_brain"}
_LABEL_COLUMNS = tuple(column for kind, band in (("lfp", "LF"), ("mua", "AP")) for column in (
    (f"{kind}_label", f"What the electrode's channel was found to be in the {band} band, for the {kind.upper()}: good; "
                      "dead; noisy; or outside_brain, above the brain's surface. The worst of them, dead first, where "
                      f"its SpikeGLX files differ. Empty where the file has no {kind.upper()} of the probe."),
    (f"{kind}_interpolated", f"Whether its {kind.upper()} is its neighbours' and not its own, as for a dead or noisy "
                             "channel with a live one in reach. A dead or noisy channel without one keeps its own."),
))


def _name(serial: str) -> str:
    """`probe-<serial>`, with the `/` and `:` HDMF refuses in an object's name
    made `_` (the final review's M4): an Intan probe's serial comes from
    wl.works unchecked. The serial itself is kept whole, as `serial_number`."""
    return "probe-" + serial.replace("/", "_").replace(":", "_")


def group_name(probe: dict) -> str:
    """The probe's electrode group: `insertion-<n>`, or `probe-<serial>` where wl.works reported no insertion."""
    number = probe["insertion_number"]
    return f"insertion-{number}" if number is not None else _name(probe["serial"])


def area_text(probe: dict) -> str:
    """Both areas, each labelled, for a group's description:
    `target: V4d (CHARM, level 6); assigned at rig: V4d (2027-01-12)`."""
    parts = []
    if probe["target"] is not None:
        target = probe["target"]
        parts.append(f"target: {target['area']} ({target['atlas']}, level {target['atlas_level']})")
    if probe["assignment"] is not None:
        assignment = probe["assignment"]
        parts.append(f"assigned {_ASSIGNED_BY[assignment['source']]}: {assignment['area']} "
                     f"({assignment['asserted_at']:%Y-%m-%d})")
    return ("; ".join(parts) or "no area reported") + ". The insertion's area, not depth-resolved."


def add_probes(nwb: NWBFile, probes: list[dict], signals: Iterable[SignalPart] = ()) -> None:
    """A device per probe, named `probe-<serial>` and carrying its part
    number as its model; an electrode group per insertion, or per probe when
    wl.works reported none, located at the area label; and one electrode row
    per active site, with what it was found to be for each of `signals` the
    file has. `probes` and `signals` are `gather.Gathered`'s."""
    models, groups = {}, []
    for probe in probes:
        part = probe["probe_type"]
        if part is not None and part not in models:
            models[part] = nwb.create_device_model(name=part, manufacturer="IMEC", model_number=part,
                                                   description=f"Neuropixels probe model {part}.")
        device = nwb.create_device(
            name=_name(probe["serial"]), serial_number=probe["serial"], model=models.get(part),
            description=(f"The probe the recording's .meta names, serial {probe['serial']}." if part is not None
                         else f"The probe the recording's .meta names, serial {probe['serial']}; the .meta "
                              "names no part number, so its type is unknown." if probe.get("named_by") == "meta"
                         else f"Probe {probe['serial']}, as wl.works' report names it; the recording does not "
                              "name its type."))
        groups.append((probe, nwb.create_electrode_group(
            name=group_name(probe),
            description=area_text(probe), location=probe["area"], device=device)))
    if not any(probe["electrodes"] for probe in probes):
        return
    for name, description in (*_COLUMNS, *_LABEL_COLUMNS):
        nwb.add_electrode_column(name=name, description=description)
    labels = {(part.probe, part.kind): part.labels for part in signals}
    for probe, group in groups:
        target, assignment = probe["target"] or {}, probe["assignment"] or {}
        for site in probe["electrodes"]:
            found = {}
            for kind in ("lfp", "mua"):
                label, interpolated = labels.get((probe["serial"], kind), {}).get(site["electrode"], ("", False))
                found.update({f"{kind}_label": LABELS.get(label, ""), f"{kind}_interpolated": interpolated})
            nwb.add_electrode(group=group, location=probe["area"], rel_x=site["x"], rel_y=site["y"],
                              shank=site["shank"], electrode=site["electrode"], target_area=target.get("area", ""),
                              assigned_area=assignment.get("area", ""),
                              assigned_area_source=assignment.get("source", ""), **found)
