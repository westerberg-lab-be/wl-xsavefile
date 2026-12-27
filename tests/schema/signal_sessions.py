"""Landed sessions whose probes have an LFP and a MUA with something to find in them, for the data file's tests and its
frozen case. In them a channel, its electrode, its row in the file's table and its probe's insertion all differ in
number, and what is planted on one probe is on no other."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np

from tests.ephys.recorded_run import AP_BIT_UV, LF_BIT_UV, imro_1, write_band
from tests.ephys.test_chain import AP_HZ, LF_HZ, N, _planted
from tests.identities import new_animal, new_serial
from tests.schema.test_spikeglx_restart import _session

#: Session seconds of a slow wave in the LF band and a burst at 2 kHz in the AP band, on one channel of each probe.
EVENTS = (3.2, 7.7, 13.1)
PRE_ROLL_S = 0.7
#: The two selections a probe is recorded through: each channel's bank. In both the order of the channels is not that of
#: their electrodes.
BANKS = [1 if channel < 48 else 0 for channel in range(384)]
OTHER_BANKS = [1 if channel < 40 else 0 for channel in range(384)]


@dataclasses.dataclass(frozen=True)
class Plan:
    """One probe: its bad channels by label, the channel `events_on` that has the events, `gap`, the session seconds it
    missed, its clock against the NI card's, and its banks in each SpikeGLX file. `lf` False: without its LF files. `events`:
    when."""

    dead: tuple[int, ...]
    noise: tuple[int, ...]
    out: tuple[int, ...]
    events_on: int
    gap: tuple[float, float] | None = None
    ppm: float = 0.0
    banks: tuple = (BANKS, BANKS)
    lf: bool = True
    events: tuple[float, ...] = EVENTS


#: The channels that the frozen case saves, few to keep its file small: seven side by side, and one with none in reach.
FEW = (2, 3, 4, 5, 6, 7, 8, 70)
FIRST = Plan(dead=(20, 60), noise=(10,), out=tuple(range(32, 48)), events_on=70, ppm=400.0)
SECOND = Plan(dead=(5, 75), noise=(90,), out=tuple(range(40, 48)), events_on=24, gap=(5.0, 5.2), ppm=-250.0)


def on(channels, banks=BANKS) -> list[int]:
    """The electrodes those channels are on, in the channels' order."""
    return [channel + 384 * banks[channel] for channel in channels]


def record(directory: Path, stream: str, serial: str, plan: Plan, ni_ppm: float = 0.0, saved=range(N),
           restarts_s: float = 0.0) -> None:
    """`plan` in place of the generator's four channels, in files as long as its and with their sync wave. `saved` are
    the channels written, and `restarts_s` the second at which a second SpikeGLX file begins."""
    saved = list(saved)
    # The generator joins a first file's stream to its name by "_", and that of a restart by ".".
    metas = sorted(directory.glob(f"*[._]{stream}.ap.meta"), key=lambda meta: ("_g1_" in meta.name, meta.name))
    for number, meta in enumerate(metas):
        name = meta.name.removesuffix(".ap.meta")
        for band, rate_hz, bit_uv in (("ap", AP_HZ, AP_BIT_UV), ("lf", LF_HZ, LF_BIT_UV)):
            old = directory / f"{name}.{band}.bin"
            said = dict(line.split("=", 1) for line in old.with_suffix(".meta").read_text().splitlines())
            sync = np.fromfile(old, dtype="<i2").reshape(-1, int(said["nSavedChans"]))[:, -1]
            if band == "lf" and not plan.lf:
                old.unlink()
                old.with_suffix(".meta").unlink()
                continue
            begins = (restarts_s + PRE_ROLL_S) * (1 + plan.ppm * 1e-6) if number else 0.0
            t = begins + np.arange(len(sync)) / rate_hz
            uv = _planted(rate_hz, len(sync) / rate_hz + 1, top=list(plan.out), dead=list(plan.dead),
                          noisy=list(plan.noise))[:len(sync)]

            def probe_s(session_s):
                return (np.asarray(session_s) * (1 + ni_ppm * 1e-6) + PRE_ROLL_S) * (1 + plan.ppm * 1e-6)

            for at in probe_s(plan.events):
                near = t - at
                uv[:, plan.events_on] += (4000 * np.exp(-(near / 0.005) ** 2 / 2) if band == "lf" else
                                          800 * np.sin(2 * np.pi * 2000 * near) * np.exp(-(near / 0.003) ** 2 / 2))
            if plan.gap is not None:
                first, last = np.round((probe_s(plan.gap) - begins) * rate_hz).astype(int)
                uv[max(first, 0):max(last, 0)] = 0
            path = write_band(directory, name, np.round(uv[:, saved] / bit_uv).astype(np.int16), band, saved=saved,
                              imDatPrb_sn=serial, firstSample=said.get("firstSample", 0), imro=imro_1(banks=plan.banks[number]))
            np.memmap(path, dtype="<i2", mode="r+").reshape(-1, len(saved) + 1)[:, -1] = sync


def landed(tmp_path_factory, plans, *, serials=None, ni_ppm: float = 0.0, saved=range(N), **update) -> tuple[dict, list]:
    """`(key, serials)` of a landed session with a probe for each of `plans`, `imec0` first."""
    from wl_xsavefile.synth.recipe import SyncWaveSpec

    session, serials = new_animal().session(), serials or [new_serial() for _ in plans]

    restart = update.get("spikeglx_restart")
    begins = restart["at_s"] + restart["gap_s"] if restart else 0.0

    def mutate(directory: Path) -> None:
        for number, (serial, plan) in enumerate(zip(serials, plans, strict=True)):
            record(directory, f"imec{number}", serial, plan, ni_ppm, saved, begins)

    _recipe, key = _session(tmp_path_factory, mutate, **{
        "subject": session.subject, "session_id": session.session_id, "session_datetime": session.session_datetime,
        "runs": True, "probe_serial": serials[0], "extra_probes": [{"serial": serial} for serial in serials[1:]],
        "system_drift_ppm": [["spikeglx", ni_ppm]],
        "sync_wave": SyncWaveSpec(probe_drift_ppm=tuple(plan.ppm for plan in plans)), **update})
    return key, serials
