# wl_xsavefile/schema/ephys.py
"""The ephys branch: probe, insertion, clustering, units, waveforms, QC.

Custom rather than adopted. `element-array-ephys` was declined 2026-08-22 --
its `Clustering` is keyed (subject, session_datetime, insertion_number,
paramset_idx) with nowhere to put `activation_id`, which parent spec section
5.2 requires, so two derivative activations over different block sets would
collide on one primary key. Adopting it also imports four unpinned moving git
refs and silently replaces this project's pinned spikeinterface. See
`docs/superpowers/specs/2026-08-22-phase-2a-ephys-schema-design.md` section 2.

**Every array attribute here declares `<blob>`.** Under DataJoint 2.x a bare
`longblob` stores a numpy array as its string repr and nothing raises on insert
or on fetch -- measured at 31,488 float32 values becoming 488 bytes.
"""

from __future__ import annotations

import datetime
import errno
import json
import os
import re
from collections.abc import Iterable
from pathlib import Path
from secrets import token_hex
from typing import TYPE_CHECKING, Literal

import datajoint as dj
import numpy as np

from wl_xsavefile.archive.in_use import reading
from wl_xsavefile.ephys import geometry
from wl_xsavefile.ephys.params import MODELS, built, checked
from wl_xsavefile.processes import Unknown, age_s
from wl_xsavefile.schema import DEFAULT_PREFIX, core, paramset, pipeline, request, timebase
from wl_xsavefile.timebase.sync_wave import ClockMap

if TYPE_CHECKING:
    from spikeinterface.core import BaseRecording

schema = dj.Schema()


@schema
class ProbeType(dj.Lookup):
    definition = """
    # One probe model, named by its IMEC part number. Key: (probe_type).
    # Populated from probeinterface's OFFLINE table -- see wl_xsavefile/ephys/
    # geometry.py for why that source and not element-array-ephys's map.
    probe_type : varchar(32)  # e.g. NP1000, NP1030
    """

    class Electrode(dj.Part):
        definition = """
        # One electrode site on a probe model, in the model's own frame.
        # Key: (probe_type, electrode).
        -> master
        electrode : int unsigned
        ---
        shank      : tinyint unsigned
        shank_col  : tinyint unsigned
        shank_row  : int unsigned
        x_coord    : float  # (um)
        y_coord    : float  # (um)
        """


@schema
class Probe(dj.Manual):
    definition = """
    # One physical probe, by serial. Key: (probe_serial). Serials arrive with
    # the activation request (parent spec section 11.2); this machine cannot
    # fetch them from wl.works.
    #
    # *True when written; since the probes design (2026-09-30) a row is
    # written by the probes stage, ProbeCensus, from the serial and part
    # number the recording's own .meta names -- the requester's decision that
    # the recording says which probe was used. The request's serial is
    # recorded as InsertionReport and joined to this one.*
    probe_serial : varchar(32)
    ---
    -> ProbeType
    """


@schema
class ElectrodeConfig(dj.Manual):
    definition = """
    # A SET OF ELECTRODES, named by its contents -- not 'the configuration of a
    # recording'. Key: (electrode_config_hash, probe_type). That distinction is
    # load-bearing: the intersection of two electrode sets is itself an
    # electrode set, so a cross-montage derivative's effective config is a row
    # in this table like any other, and the canonical and derivative cases
    # need no branch. Design spec section 3.2.2.
    #
    # `-> ProbeType` moved above this divider in fix round 2 (was a secondary
    # attribute): `ElectrodeConfig.Electrode` already put `probe_type` into
    # ITS OWN key via `-> ProbeType.Electrode`, but with probe_type secondary
    # here, no foreign key tied the two together -- a part row could name a
    # different probe model than its own master declared, and nothing would
    # catch it. Moving it into this table's key makes `ElectrodeConfig.
    # Electrode`'s existing `-> master` reference a genuine composite foreign
    # key on (electrode_config_hash, probe_type), which now enforces the
    # match. This adds no new row-identity ambiguity: `probe_type` is already
    # one of the values hashed into `electrode_config_hash` itself (see
    # `register_electrode_config`), so one hash still names exactly one probe
    # type -- this only makes DataJoint enforce what was already true by
    # construction. Verified this changes the primary key of no table that
    # references `ElectrodeConfig` (SegmentConfig, Clustering -- both
    # reference it below their own divider) or `ElectrodeConfig.Electrode`
    # (Unit -- also below its divider; WaveformSet.Waveform -- already carried
    # probe_type via this same diamond, so its key's shape is unchanged).
    electrode_config_hash : varchar(32)
    -> ProbeType
    ---
    n_electrodes : int unsigned
    """

    class Electrode(dj.Part):
        definition = """
        # Key: (electrode_config_hash, probe_type, electrode).
        -> master
        -> ProbeType.Electrode
        """


@schema
class ProbeInsertion(dj.Manual):
    definition = """
    # One penetration in one session. Key: (subject, session_datetime,
    # insertion_number) -- exactly parent spec section 5.2's.
    -> pipeline.Session
    insertion_number : tinyint unsigned
    ---
    -> Probe
    # A SOFT reference into wl.works' `trajectory` table, not a foreign key:
    # that database is unreachable from this machine (parent spec section
    # 11.2 -- "no route in"), so the value arrives with the activation
    # request. Below the divider deliberately, the same way request.py's
    # Activation projects Request rather than inheriting its key: a
    # trajectory is a resource that outlives every session and is not
    # primary-key material here.
    #
    # It names WHICHEVER trajectory the penetration actually ran against, and
    # the planned/achieved stance is read through the reference. See wl-works
    # 2026-08-22-trajectory-identity-design.md section 4, and this phase's
    # design spec section 5.2.
    #
    # **Two clauses here were false and are corrected rather than quietly
    # edited.** They read: "A penetration made before any post-operative scan
    # legitimately names a `planned` one; null means only 'not recorded'."
    # Ruled 2026-08-26: probes are sometimes inserted along a trajectory that
    # was never planned. Such a penetration has no planned trajectory to name --
    # none was ever designed -- and no achieved one either until a
    # post-operative scan mints it, so there are cases with nothing to put here
    # at all. Null therefore does NOT mean only "not recorded"; it also covers a
    # penetration for which no trajectory resource exists.
    #
    # This host does not distinguish them and must not try. Null means "no
    # trajectory arrived with the request" and nothing further -- the
    # discipline `core.RunAssertion` keeps for runs: recording an assertion is
    # not authoring it.
    # wl-works' section 9 item 1 leaves the discrimination open on their side
    # and warns against "a null that means three things"; their item 2 is why
    # the no-planned-parent case is legitimate rather than an error.
    #
    # **Not a quarantine condition.** Design spec section 8.3's "no insertion
    # record -> no canonical" is about a missing INSERTION, which hides a probe
    # move and would have the sort run straight across it. An insertion naming
    # no trajectory hides nothing: only the electrode -> CT/MR chain is
    # unavailable for that penetration.
    trajectory_id = null : varchar(64)
    works_insertion_id = null : varchar(64)
    """


@schema
class InsertionLocation(dj.Manual):
    definition = """
    # The AIM, carried in from wl.works' item_insertion.targetArea and its
    # atlas qualification. Key: (subject, session_datetime, insertion_number).
    #
    # Recorded, never derived. Row 27 of wl.works pins targetArea to mean the
    # aim; what was actually hit is an insertion_area_assignment there, and
    # per-electrode anatomy is authored into the NWB electrode table here --
    # see design spec section 5.4 for the three prohibitions that meet at this
    # table.
    -> ProbeInsertion
    ---
    area        : varchar(32)
    atlas       : varchar(32)
    atlas_level : tinyint unsigned
    """


@schema
class InsertionReport(dj.Manual):
    definition = """
    # What wl.works says about one insertion, as the latest job request for
    # the session said it (design spec 2026-09-30-nwb-probes-design.md section
    # 2.2). Key: (subject, session_datetime, insertion_number).
    #
    # Recorded, never derived, and not a ProbeInsertion: the serial is plain
    # text because the probe may not have been recorded yet, and the probes
    # stage links the two once it has (section 2.3). It supplies an
    # insertion's trajectory and aim only: when an insertion held, and which
    # probe, is `core.PlacedPosition`'s (montages spec section 4.7). The
    # latest request wins, as with the subject's details -- the ELN is the
    # authority -- and an insertion a later request does not mention is left
    # alone, since a request may name only its own montage's insertions.
    -> pipeline.Session
    insertion_number : tinyint unsigned
    ---
    probe_serial : varchar(32)
    trajectory_id = null : varchar(64)
    target_area = null : varchar(32)
    target_atlas = null : varchar(32)
    target_atlas_level = null : tinyint unsigned
    """


@schema
class AreaAssignment(dj.Manual):
    definition = """
    # Each area assignment wl.works has reported for an insertion, append-only
    # as its own insertion_area_assignment is (section 2.2). Key: (subject,
    # session_datetime, insertion_number, asserted_at). The latest by
    # asserted_at is the insertion's assigned area.
    #
    # No foreign key to InsertionReport: that row is replaced when a later
    # request corrects it, and a replacement must not have to remove what was
    # asserted. datetime(6), so two assignments a second apart stay two.
    -> pipeline.Session
    insertion_number : tinyint unsigned
    asserted_at : datetime(6)  # naive UTC
    ---
    area : varchar(32)
    source : enum('histology','functional_mapping','waveform_depth','structural_imaging','at_rig','other')
    """


@schema
class SegmentConfig(dj.Manual):
    definition = """
    # Which electrode set one probe was recording through, for one segment.
    # Key: (subject, session_datetime, insertion_number, system,
    # segment_id).
    #
    # Keyed on the SEGMENT, not the insertion and not the block. Bank
    # selection changes between blocks, but a SpikeGLX .meta carries exactly
    # one ~imroTbl and probeinterface returns one probe per file -- so a bank
    # change REQUIRES a restart and is already a segment boundary (parent spec
    # section 5.2.1). Blocks and segments do not align and neither is derivable
    # from the other, so the block grain would be the wrong home even though
    # the behaviour is block-aligned. Design spec section 3.2.1.
    -> ProbeInsertion
    -> core.Segment
    ---
    -> ElectrodeConfig
    """


# `ProbeCensus.Probe.imro_table`'s width. A Neuropixels imroTbl names one
# entry per channel, about 8,000 characters for 384 channels.
IMRO_TABLE_MAX = 10240


def kept_imro_table(table: str | None) -> tuple[str | None, str | None]:
    """The table to keep, and a problem when it is too long to keep: a value
    longer than its column would fail the segment on every pass."""
    if table is not None and len(table) > IMRO_TABLE_MAX:
        return None, f"the imroTbl is {len(table)} characters, longer than the {IMRO_TABLE_MAX} kept, so it is not kept"
    return table, None


# `kept_imro_table`'s note, which the census puts last in a probe's problem.
_NOT_KEPT = re.compile(r"(?:^|; )the imroTbl is \d+ characters, longer than the \d+ kept, so it is not kept$")


def probe_problem(problem: str) -> str:
    """A probe's census problem without `kept_imro_table`'s note. The note
    says what the session listing lacks, not what is wrong with the probe,
    whose sites are read from the .meta's whole table all the same; an NWB
    file's probe notes leave it out (the session listing's M6)."""
    return _NOT_KEPT.sub("", problem)


@schema
class ProbeCensus(dj.Computed):
    definition = """
    # Which probes one SpikeGLX segment's run recorded, read from the run's own
    # .meta files (design spec 2026-09-30-nwb-probes-design.md section 2.1).
    # Key: (subject, session_datetime, system, segment_id).
    #
    # The row marks the segment READ -- with no probe as readily as with two.
    # The NWB builder waits on it (section 3.3), so a run that recorded no
    # probe must still have one, and the count is the master's, not a count
    # of parts that might be absent for either reason.
    -> core.Segment
    ---
    n_probes : tinyint unsigned
    """

    class Probe(dj.Part):
        definition = """
        # One imec stream of the run, in the recording's own words. Key:
        # (..., segment_id, stream).
        #
        # `part_number` is what the .meta says, kept whether or not
        # probeinterface knows it; the config -- and with it `probe_type` --
        # is set only when the sites could be placed, which is Phase 2a's
        # invariant: no ProbeType without its electrodes. `problem` says what
        # is missing and why, empty when nothing is.
        -> master
        stream : varchar(8)  # imec0, imec1, ...
        ---
        probe_serial = null : varchar(32)
        part_number = null : varchar(32)
        -> [nullable] ElectrodeConfig
        problem = '' : varchar(1024)
        # The segment's `~imroTbl`, verbatim from its `.meta` (design spec
        # 2026-10-01-session-listing-and-run-requests-design.md section 2.2):
        # wl.works compares a planned IMRO file with it. Null when absent, or
        # longer than the column, which is then a problem.
        imro_table = null : varchar(10240)
        """

    class Unmatched(dj.Part):
        definition = """
        # A probe's file or folder in the session's spikeglx/ that no probe was
        # read from, so `n_probes` does not count what it recorded (design spec
        # 2026-12-23-ni-checks-design.md section 5). Found over the whole
        # folder, so each segment of the session names the same ones. Key:
        # (..., segment_id, file_path).
        -> master
        file_path : varchar(255)  # relative to spikeglx/, cut to fit
        """

    @property
    def key_source(self):
        return core.Segment & {"system": "spikeglx"}

    def make(self, key: dict) -> None:
        """Read the run once. A landed file does not change, so what could not
        be read is recorded as a problem rather than raised, which would fail
        the segment on every pass and record nothing."""
        from wl_xsavefile.ephys.spikeglx_probes import read_run, unmatched_probe_files
        from wl_xsavefile.schema import ingest
        from wl_xsavefile.timebase.clock import nidq_files

        session_key = {k: key[k] for k in pipeline.Session.primary_key}
        session_dir = Path((ingest.Ingestion & session_key).fetch1("session_dir"))
        run = session_dir / key["system"] / key["segment_id"]
        parts = []
        for probe in read_run(run):
            problems = [probe.problem] if probe.problem else []
            # Every key on every row, placed or not: DataJoint refuses a batch
            # whose rows name different fields.
            config = {"electrode_config_hash": None, "probe_type": None}
            registered = (Probe & {"probe_serial": probe.serial}).to_arrays("probe_type") if probe.serial else []
            if len(registered) and registered[0] != probe.part_number:
                # One serial is one physical probe; its type cannot change.
                problems.append(f"serial {probe.serial} is registered as {registered[0]}, but this .meta says "
                                f"{probe.part_number}; its sites are not recorded under either")
            elif probe.electrodes is not None:
                register_probe_type(probe.part_number)
                if probe.serial:
                    Probe.insert1({"probe_serial": probe.serial, "probe_type": probe.part_number},
                                  skip_duplicates=True)
                config = {
                    "electrode_config_hash": register_electrode_config(probe.part_number, list(probe.electrodes)),
                    "probe_type": probe.part_number,
                }
            imro_table, too_long = kept_imro_table(probe.imro_table)
            problems += [too_long] if too_long else []
            parts.append({**key, "stream": probe.stream, "probe_serial": probe.serial,
                          "part_number": probe.part_number, **config, "problem": "; ".join(problems),
                          "imro_table": imro_table})
        self.insert1({**key, "n_probes": len(parts)})
        self.Probe.insert(parts)
        # Once each as the key compares them: without case, cut to its width.
        unmatched = {path[:255].casefold(): path[:255]
                     for path in unmatched_probe_files(session_dir / key["system"], nidq_files(session_dir))}
        self.Unmatched.insert([{**key, "file_path": path} for path in unmatched.values()])


@schema
class ProbeClock(dj.Computed):
    definition = """
    # One probe's clock against the NI card's, in one SpikeGLX segment (design
    # spec 2026-12-25-neural-signals-design.md section 1). Every headstage
    # samples on a clock of its own, and the 1 Hz wave that both record says
    # what the one read when the other read something else. Key: (subject,
    # session_datetime, system, segment_id, stream).
    #
    # `header`: no wave could be used, and `reason` says why. The map is then
    # the two files' common start and their headers' rates, which may be a
    # third of a second out after 8 hours. It is never chosen in silence: the
    # listing and the daily report name each one (probe_clock_uncertain).
    # They name a `wave` whose map does not hold too (probe_clock_doubtful):
    # the two files should end together by it, and every edge lie on it
    # and have a partner.
    -> ProbeCensus.Probe
    ---
    method                 : enum('wave','header')
    reason                 : varchar(255)   # why not by the wave, cut to fit; empty for wave
    n_pairs                : int unsigned   # edges found in both files, which the map stands on
    n_unpaired_probe       : int unsigned   # edges in the probe's file alone
    n_unpaired_ni          : int unsigned   # edges in the NI card's alone
    unpaired_share = null  : double         # the larger part of one file's edges so, only where both have the wave
    longest_gap_s = null   : double         # the longest stretch without a pair, up to the shorter file's end
    end_difference_s = null : double        # how far after the NI file's end the map puts the probe file's
    drift_ppm = null       : double         # the probe's mean rate against the NI card's, positive where it is fast
    residual_us_max = null : double         # the farthest a pair lies from the map
    sample_rate_hz = null  : double         # the AP file's, by its header; null where that does not say it
    n_samples = null       : bigint unsigned  # and its samples of each channel; null where the file is missing or cut
    knots_probe_s          : <blob>         # the map: seconds of the probe's file,
    knots_ni_s             : <blob>         # and of the NI card's, a straight line from each knot to the next
    """

    # Three-part make, as `Preprocessing`'s and for its reason. Reading a probe's whole file in a transaction would also
    # keep every other process from changing a table that it had read.

    def make_fetch(self, key: dict) -> tuple:
        return (str(_session_dir(key)),)

    def make_compute(self, key: dict, session_dir: str) -> tuple:
        """Read the wave in both files. A fault of this probe's own files is its row's `reason` and stops no other
        probe; files that are gone raise, as every stage's do, and are never recorded as a probe without the wave
        (`ephys/spikeglx_probes.py::fit_probe_clock`)."""
        from wl_xsavefile.ephys.spikeglx_probes import fit_probe_clock

        with reading(Path(session_dir)):
            return (fit_probe_clock(Path(session_dir) / key["system"] / key["segment_id"], key["stream"]),)

    def make_insert(self, key: dict, fit) -> None:
        self.insert1({
            **key, "method": fit.method, "reason": fit.reason[:255], "n_pairs": fit.n_pairs,
            "n_unpaired_probe": fit.n_unpaired_probe, "n_unpaired_ni": fit.n_unpaired_ni,
            "unpaired_share": fit.unpaired_share, "longest_gap_s": fit.longest_gap_s,
            "end_difference_s": fit.end_difference_s, "drift_ppm": fit.drift_ppm,
            "residual_us_max": fit.residual_us_max,
            "sample_rate_hz": fit.sample_rate_hz, "n_samples": fit.n_samples,
            "knots_probe_s": fit.clock.probe_s, "knots_ni_s": fit.clock.ni_s,
        })


def probe_clock(key: dict) -> ClockMap:
    """The map between one probe's file and its run's NI file. `key` names one `ProbeClock` row."""
    knots_probe_s, knots_ni_s = (ProbeClock & _clock_key(key)).fetch1("knots_probe_s", "knots_ni_s")
    return ClockMap(knots_probe_s, knots_ni_s)


def probe_session_s(key: dict, sample: np.ndarray) -> np.ndarray:
    """The session time of each `sample` of one probe's AP file, at the rate its `ProbeClock` row holds, which is the
    one its map was made at. Raises ValueError where the file's header gave no rate.

    Two maps in turn: the probe's to the NI card's clock, then the segment's from there to session time
    (`core.Segment.offset_s` and `timebase.SystemTimebase`'s rate)."""
    from wl_xsavefile.timebase.segments import rate_fit_from_row

    rate_hz = (ProbeClock & _clock_key(key)).fetch1("sample_rate_hz")
    if rate_hz is None:
        raise ValueError(f"{key['stream']} of {key['segment_id']}: its header gives no sample rate, so its samples "
                         "have no time")
    of_the_segment = {name: key[name] for name in core.Segment.primary_key}
    offset_s = (core.Segment & of_the_segment).fetch1("offset_s")
    of_the_system = {name: key[name] for name in timebase.SystemTimebase.primary_key}
    rate = rate_fit_from_row((timebase.SystemTimebase & of_the_system).fetch1())
    return probe_clock(key).to_ni(np.asarray(sample) / rate_hz) / rate.scale + offset_s


def _clock_key(key: dict) -> dict:
    return {name: key[name] for name in ProbeClock.primary_key}


#: `ParamSet.paramset_type` of the parameters each band is filtered by.
_PREPROCESSING_TYPE = {"ap": "preprocessing_ap", "lf": "preprocessing_lf"}
_BAND_OF = {paramset_type: band for band, paramset_type in _PREPROCESSING_TYPE.items()}
#: The band each signal is made of. Its `ParamSet.paramset_type` is the signal's own name.
_BAND_OF_SIGNAL = {"lfp": "lf", "mua": "ap"}


@schema
class PreprocessingChoice(dj.Manual):
    definition = """
    # A person's parameters for one probe in one segment, in place of the
    # default set: another threshold, or their own label for a channel.
    # `choose_preprocessing` writes it. Key: (subject, session_datetime,
    # insertion_number, system, segment_id, paramset_type, paramset_idx).
    #
    # `band` is below the divider, as the type of the parameter set decides
    # it; `insert` refuses another. The newest choice of a band holds
    # (`held_preprocessing`), by `chosen_at` and not by the set's index: an
    # older set may be chosen again.
    -> SegmentConfig
    -> paramset.ParamSet
    ---
    band      : enum('ap','lf')
    chosen_at : datetime(6)  # naive UTC
    """

    def insert(self, rows, **kwargs):
        """Refuse a band that is not the parameter set's: the AP chain's thresholds would be recorded for the LF
        band."""
        rows = list(rows)
        for row in rows:
            if _BAND_OF.get(row["paramset_type"]) != row["band"]:
                raise dj.DataJointError(f"a {row['paramset_type']} parameter set is not for the {row['band']} band")
        super().insert(rows, **kwargs)


@schema
class Preprocessing(dj.Computed):
    definition = """
    # Which channels of one probe were bad in one segment, and what the
    # filters do about each (design spec 2026-12-25-neural-signals-design.md
    # section 3). The filtered samples are not kept: `filtered_recording`
    # makes them again from this row. Key: (subject, session_datetime,
    # insertion_number, system, segment_id, paramset_type, paramset_idx).
    #
    # A row for each band by its default parameters, and one more for each
    # PreprocessingChoice. Which of them holds is `held_preprocessing`'s to say.
    # A probe that has its `by_default` row gets no other when the defaults
    # change in a later version: what was made of it stands on that row.
    #
    # With a `problem` there are no channels, and nothing can be made of the
    # probe by these parameters. The other band and the other probes have rows
    # of their own.
    -> SegmentConfig
    -> paramset.ParamSet
    ---
    band         : enum('ap','lf')
    problem = '' : varchar(255)  # why no channel was looked at, cut to fit
    software     : varchar(64)   # SpikeInterface's version
    by_default   : bool          # the set was the band's default when it was looked at
    looked_at    : datetime(6)   # naive UTC
    """

    class Channel(dj.Part):
        definition = """
        # One electrode. Key: (..., paramset_idx, electrode_config_hash,
        # probe_type, electrode).
        -> master
        -> ElectrodeConfig.Electrode
        ---
        label        : enum('good','dead','noise','out')  # out: of the brain
        interpolated : bool  # its samples are its neighbours', not its own
        overridden   : bool  # the label is a person's
        """

    @property
    def key_source(self):
        """Every probe the link stage placed, by each choice made for it, and by the default parameters of each band
        in which it has no row by a default set yet. Without the defaults registered, which a daemon pass does first,
        the choices alone."""
        from wl_xsavefile.schema import ingest

        every = SegmentConfig.proj() * paramset.ParamSet.proj()
        by_default = (every & _default_sets()) - (Preprocessing & "by_default").proj(by="paramset_idx")
        return (every & [by_default, PreprocessingChoice.proj()]) & ingest.Ingestion.proj()

    # Three-part make, as `timebase.SessionClock`'s: finding the bad channels reads files for seconds, outside any
    # transaction. DataJoint then runs `make_fetch` again and refuses the row if what it read has changed, as when
    # another daemon's link stage moved the insertion to another probe in between.

    def make_fetch(self, key: dict) -> tuple:
        """The session's folder, the probe's stream (None for an Intan), its electrode set and their sites, and the
        parameters."""
        from wl_xsavefile.schema import ingest

        session_dir = (ingest.Ingestion & {k: key[k] for k in pipeline.Session.primary_key}).fetch1("session_dir")
        config = (SegmentConfig & {k: key[k] for k in SegmentConfig.primary_key}).fetch1()
        electrodes = {k: config[k] for k in ElectrodeConfig.primary_key}
        stream = None
        if key["system"] == "spikeglx":
            serial = (ProbeInsertion & {k: key[k] for k in ProbeInsertion.primary_key}).fetch1("probe_serial")
            stream = (ProbeCensus.Probe & {k: key[k] for k in ProbeCensus.primary_key}
                      & {"probe_serial": serial}).fetch1("stream")
        sites = ((ElectrodeConfig.Electrode & electrodes) * ProbeType.Electrode).to_dicts(order_by="electrode")
        params = (paramset.ParamSet & {k: key[k] for k in paramset.ParamSet.primary_key}).fetch1("params")
        return session_dir, stream, electrodes, sites, params

    def make_compute(self, key: dict, session_dir: str, stream: str | None, electrodes: dict, sites: list[dict],
                     params: dict) -> tuple:
        """The problem or the channels (`ephys/preprocessing.py::look`). A fault of this probe's files, or of the
        parameters, is its row's; files that are gone and every fault of the machine raise and leave none."""
        from wl_xsavefile.ephys.preprocessing import look

        with reading(Path(session_dir)):
            problem, channels = look(Path(session_dir) / key["system"] / key["segment_id"], key["system"], stream,
                                     _BAND_OF[key["paramset_type"]], sites, MODELS[key["paramset_type"]](**params))
        return problem, [{**key, **electrodes, **channel} for channel in channels]

    def make_insert(self, key: dict, problem: str, channels: list[dict]) -> None:
        from spikeinterface import __version__

        self.insert1({**key, "band": _BAND_OF[key["paramset_type"]], "problem": problem[:255],
                      "software": __version__, "looked_at": datetime.datetime.now(datetime.UTC).replace(tzinfo=None),
                      "by_default": bool(_default_sets() & {k: key[k] for k in paramset.ParamSet.primary_key})})
        self.Channel.insert(channels)


def _default_params(types: Iterable[str] = tuple(_BAND_OF)) -> dict[str, dict]:
    """The default parameters of each of `types`, by default each band's. They are every probe's, so they may not label
    a channel."""
    defaults = {paramset_type: checked(paramset_type, {}) for paramset_type in types}
    for paramset_type, params in defaults.items():
        if params.get("labels"):
            raise ValueError(f"the default {paramset_type} parameters label channels, and they are for every probe")
    return defaults


def _default_sets(types: Iterable[str] = tuple(_BAND_OF)):
    """The registered default sets of `types`, as a query: found by what they hold, since an index says nothing."""
    return paramset.ParamSet.proj() & (paramset.ParamSet & [
        {"paramset_type": paramset_type, "param_hash": paramset.content_hash(params)}
        for paramset_type, params in _default_params(types).items()])


def register_default_paramsets() -> dict[str, int]:
    """The default parameters of each band and of each signal, which the `key_source` of `Preprocessing` and of `Signal`
    wait for, by type."""
    return {paramset_type: paramset.register(paramset_type, params)
            for paramset_type, params in _default_params((*_BAND_OF, *_BAND_OF_SIGNAL)).items()}


def choose_preprocessing(key: dict, band: Literal["ap", "lf"], params: dict) -> dict:
    """Have one probe in one segment (`key`, a `SegmentConfig`) filtered by a person's `params` in `band` from now on.
    What they leave out is as in the default set. The next daemon pass looks at the channels again. Returns the key of
    the `Preprocessing` row it will write. Raises NotBuilt for a reference that the design has and the code has not.

    Called outside any transaction, as `paramset.register` must be."""
    paramset_type = _PREPROCESSING_TYPE[band]
    built(MODELS[paramset_type].model_validate(params))
    where = {**{k: key[k] for k in SegmentConfig.primary_key}, "paramset_type": paramset_type,
             "paramset_idx": paramset.register(paramset_type, params)}
    row = {**where, "band": band, "chosen_at": datetime.datetime.now(datetime.UTC).replace(tzinfo=None)}
    if PreprocessingChoice & where:
        PreprocessingChoice.update1(row)
    else:
        PreprocessingChoice.insert1(row)
    return where


def held_preprocessing(key: dict, band: Literal["ap", "lf"]) -> dict | None:
    """**Which `Preprocessing` row holds** for one probe in one segment (`key`, a `SegmentConfig`): the newest choice a
    person made for the band, or else the first row made by a default set, whatever the default is today, or else the
    default set. Every later piece asks here and no other way.

    The key of that row, which may have a `problem`, or not be written yet: another row must not be used for it. None
    where there is none of these, as before a daemon pass has registered the default set."""
    where = {k: key[k] for k in SegmentConfig.primary_key}
    chosen = (PreprocessingChoice & where & {"band": band}).keys(order_by=("chosen_at DESC", "paramset_idx DESC"),
                                                                 limit=1)
    if chosen:
        return chosen[0]
    made = (Preprocessing & where & {"band": band} & "by_default").keys(order_by=("looked_at", "paramset_idx"), limit=1)
    if made:
        return made[0]
    default = (_default_sets() & {"paramset_type": _PREPROCESSING_TYPE[band]}).keys()
    return {**where, **default[0]} if default else None


def bands_waiting(session_key: dict) -> tuple[int, int]:
    """How many rows `Preprocessing` still owes the session, each of which needs its raw files: those whose job failed,
    and those not run yet."""
    owed = (Preprocessing().key_source & session_key) - Preprocessing
    # Without its default set registered, `key_source` names no row by it. It is owed all the same.
    registered = _default_sets().to_arrays("paramset_type").tolist()
    unnamed = sum(
        len((SegmentConfig & session_key).proj()
            - (Preprocessing & "by_default" & {"paramset_type": paramset_type}).proj(
                by="paramset_idx", of="paramset_type"))
        for paramset_type in _BAND_OF if paramset_type not in registered)
    failed = len(_failures(Preprocessing, owed))
    return failed, len(owed) + unnamed - failed


def _failures(table, owed) -> list[dict]:
    """The jobs of `table` that failed, of the rows `owed`."""
    # From the list of job tables, since `table.jobs` would make one that is not there.
    return [row for job in schema.jobs if job.target.full_table_name == table().full_table_name
            for row in job.errors.restrict(owed.proj(), semantic_check=False).proj().to_dicts()]


def probes_without_a_place(session_key: dict) -> list[str]:
    """Each probe the session recorded that no insertion was placed for, in words, by segment. `Preprocessing` never
    looks at it."""
    names = ("segment_id", "probe_serial")
    placed = {tuple(row[name] for name in names)
              for row in (SegmentConfig * ProbeInsertion.proj("probe_serial") & session_key).to_dicts()}
    return [f"probe {row['probe_serial'] or 'without a serial'} ({row['stream']}) of {row['segment_id']}"
            for row in (ProbeCensus.Probe & session_key).to_dicts(order_by=("segment_id", "stream"))
            if tuple(row[name] for name in names) not in placed]


def filtered_recording(key: dict) -> BaseRecording:
    """The filtered samples of one probe in one segment in one band, in float32 microvolts, by the row `key` names
    (`held_preprocessing` gives it): worked out from the raw files when they are read. Raises ValueError where the row
    has a `problem`."""
    from wl_xsavefile.ephys.chain import Labels, filtered
    from wl_xsavefile.ephys.preprocessing import open_segment

    where = {k: key[k] for k in Preprocessing.primary_key}
    band, problem = (Preprocessing & where).fetch1("band", "problem")
    if problem:
        raise ValueError(f"nothing can be made of the {band} band of {where['segment_id']}: {problem}")
    session_dir, stream, _electrodes, sites, params = Preprocessing().make_fetch(where)
    recording = open_segment(Path(session_dir) / where["system"] / where["segment_id"], where["system"], stream, band,
                             sites)
    found = {row["electrode"]: row for row in (Preprocessing.Channel & where).to_dicts()}
    rows = [found[electrode] for electrode in recording.get_property("electrode").tolist()]
    return filtered(recording, MODELS[where["paramset_type"]](**params), Labels(
        recording.channel_ids.tolist(), [row["label"] for row in rows], [bool(row["interpolated"]) for row in rows]))


@schema
class Signal(dj.Computed):
    definition = """
    # The LFP or the MUA of one probe in one segment, by one row of
    # Preprocessing (design spec 2026-12-25-neural-signals-design.md section
    # 4). No sample is here: they are in the file `path` names, in the folder
    # of the session's signals on scratch (`signal_path`), with each one's
    # session time. `open_signal` reads it. Key: (subject, session_datetime,
    # insertion_number, system, segment_id, paramset_type, paramset_idx,
    # signal_type, signal_idx).
    #
    # Made for the Preprocessing row that holds, by the lab's own parameters.
    # A row whose filters no longer hold stays, file and all, and
    # `held_signal` never names it. A change of the lab's parameters in a
    # later version makes no second signal of a probe that has one.
    #
    # Freeing the session's scratch copy takes the files and these rows
    # along, and they are made again when it is back.
    #
    # The two clocks, the probe's and the system's, are referred to because
    # every time in the file is by them: made again, each takes the signal
    # along.
    -> Preprocessing
    -> paramset.ParamSet.proj(signal_type='paramset_type', signal_idx='paramset_idx')
    ---
    kind             : enum('lfp','mua')
    problem = ''     : varchar(255)    # why there is no signal, cut to fit; the columns below are then null
    -> [nullable] ProbeClock
    -> timebase.SystemTimebase
    path = null      : varchar(512)    # in the folder of the session's signals
    digest = null    : char(64)        # the file's blake3
    n_bytes = null   : bigint unsigned # and its size
    rate_hz = null   : double          # samples a second by the probe's own clock
    n_samples = null : bigint unsigned # of each channel
    scale_uv = null  : double          # (uV) one step of the stored numbers
    edge_ms = null   : double          # values so near the file's two ends are not to be trusted; near a gap, left out
    early_ms = null  : double          # how long before a sudden step a tenth of its height is reached
    made_at          : datetime(6)     # naive UTC
    """

    class Gap(dj.Part):
        definition = """
        # What the probe did not record, in session time.
        # Key: (..., signal_idx, start_s).
        -> master
        start_s : double
        ---
        stop_s  : double
        """

    @property
    def key_source(self):
        """Each row of `Preprocessing` that holds and has no signal yet, by the lab's parameters for its signal, once
        its probe's clock and its system's are there."""
        # Each insertion with the stream of its probe in each segment, where that has its clock.
        clocked = ((ProbeInsertion.proj(serial="probe_serial") * ProbeCensus.Probe.proj(recorded="probe_serial"))
                   & "serial = recorded" & ProbeClock.proj()).proj()
        lab = _default_sets(_BAND_OF_SIGNAL).proj(signal_type="paramset_type", signal_idx="paramset_idx")
        owed = _holding() - Signal.proj(by="signal_idx", of="signal_type")
        timed = owed & [clocked.proj(at="stream"), "`system` != 'spikeglx'"] & timebase.SystemTimebase.proj()
        return (timed * lab) & [f"paramset_type = '{_PREPROCESSING_TYPE[band]}' AND signal_type = '{kind}'"
                                for kind, band in _BAND_OF_SIGNAL.items()]

    # Three-part make, as `Preprocessing`'s and for its reason.

    def make_fetch(self, key: dict) -> tuple:
        """What `Preprocessing` read and what it found; the signal's parameters; and the clocks."""
        looked = {k: key[k] for k in Preprocessing.primary_key}
        session_dir, stream, _electrodes, sites, filters = Preprocessing().make_fetch(looked)
        below = (Preprocessing & looked).fetch1("problem")
        channels = (Preprocessing.Channel & looked).to_dicts(order_by="electrode")
        params = (paramset.ParamSet & {"paramset_type": key["signal_type"], "paramset_idx": key["signal_idx"]}
                  ).fetch1("params")
        clock = None
        if stream is not None:
            method, reason, probe_s, ni_s = (ProbeClock & key & {"stream": stream}).fetch1(
                "method", "reason", "knots_probe_s", "knots_ni_s")
            clock = {"method": method, "reason": reason, "probe_s": probe_s.tolist(), "ni_s": ni_s.tolist()}
        offset_s = (core.Segment & {k: key[k] for k in core.Segment.primary_key}).fetch1("offset_s")
        rate = (timebase.SystemTimebase & {k: key[k] for k in timebase.SystemTimebase.primary_key}).fetch1()
        return session_dir, stream, sites, filters, below, channels, params, clock, offset_s, rate

    def make_compute(self, key: dict, session_dir: str, stream: str | None, sites: list[dict], filters: dict,
                     below: str, channels: list[dict], params: dict, clock: dict | None, offset_s: float,
                     rate: dict) -> tuple:
        """The signal, written, or why there is none (`ephys/making.py::make`). Files that are gone and every fault of
        the machine raise, and leave neither a row nor a file.

        The session's folder is held for as long as it is read (`archive/in_use.py`). The file has a name of its own, so
        whoever removes one that a row named until now never takes this one with it."""
        from spikeinterface import __version__

        from wl_xsavefile.ephys.making import Times, make
        from wl_xsavefile.timebase.segments import rate_fit_from_row

        if below:
            return below, None, None, None
        kind = key["signal_type"]
        name = (f"insertion{key['insertion_number']}.{stream or key['system']}.{kind}."
                f"{key['paramset_idx']}-{key['signal_idx']}.{os.getpid()}-{token_hex(4)}.h5")
        path = Path(key["system"], key["segment_id"], name)
        _clear_unnamed(key)
        found = {row["electrode"]: (row["label"], bool(row["interpolated"])) for row in channels}
        probes = ClockMap(np.array(clock["probe_s"]), np.array(clock["ni_s"])) if clock else None
        with reading(Path(session_dir)):
            problem, made = make(
                Path(session_dir) / key["system"] / key["segment_id"], key["system"], stream, sites,
                MODELS[key["paramset_type"]](**filters), found, kind, MODELS[kind](**params),
                Times(probes, rate_fit_from_row(rate).scale, offset_s), signals_dir(session_dir) / path,
                {"parameters": json.dumps({**filters, **params}), "software": f"SpikeInterface {__version__}",
                 "clock_method": clock["method"] if clock else key["system"],
                 "clock_reason": clock["reason"] if clock else ""})
        return problem, made, str(path), stream

    def make_insert(self, key: dict, problem: str, made, path: str | None, stream: str | None) -> None:
        row = {**key, "kind": key["signal_type"], "problem": problem[:255],
               "made_at": datetime.datetime.now(datetime.UTC).replace(tzinfo=None)}
        if made is None:
            self.insert1(row)
            return
        session_dir = _session_dir(key)
        try:
            # Freed since it was read, its signals' rows and files are gone, and these would be left for good. Freed
            # from here on, its rows are deleted once this transaction has ended: that waits for these.
            with reading(session_dir):
                if not (signals_dir(session_dir) / path).is_file():
                    # Freed and restored since: the folder is there again, and the signal went with the old one.
                    raise FileNotFoundError(errno.ENOENT, "the signal was removed before its row was stored", path)
                self.insert1({**row, "stream": stream, "path": path, "digest": made.digest,
                              "n_bytes": made.n_bytes, "rate_hz": made.rate_hz, "n_samples": made.n_samples,
                              "scale_uv": made.scale_uv, "edge_ms": made.edge_ms, "early_ms": made.early_ms})
                self.Gap.insert([{**key, "start_s": start_s, "stop_s": stop_s} for start_s, stop_s in made.gaps])
        except BaseException:
            (signals_dir(session_dir) / path).unlink(missing_ok=True)
            raise


#: The end of the name of each file that `Signal` writes, or began to: the process that made it.
_MADE_BY = re.compile(r"\.(\d+)-[0-9a-f]{8}\.h5(?:\.spool|\.partial)?$")


def _clear_unnamed(key: dict) -> None:
    """Remove from the folder of `key`'s segment what no row names and no process can still name: what a killed one
    left, and a signal that was refused because what it was made of had changed meanwhile."""
    folder = signals_dir(_session_dir(key)) / key["system"] / key["segment_id"]
    left = [path for path in folder.glob("*") if (by := _MADE_BY.search(path.name)) and _ended(int(by[1]))]
    # The rows after the processes: one that has ended adds none.
    for path in set(left) - _signal_files({k: key[k] for k in pipeline.Session.primary_key}) if left else ():
        path.unlink(missing_ok=True)


def _ended(pid: int) -> bool:
    """Whether the process makes no signal any more. This one makes one at a time, and has yet to begin."""
    try:
        return pid == os.getpid() or age_s(pid) is None
    except Unknown:
        return False


def _holding():
    """Every row of `Preprocessing` that holds, for the whole database at once: `held_preprocessing`'s rule, for a row
    that is there."""
    where = (*SegmentConfig.primary_key, "paramset_type")
    chosen_at = "CONCAT(chosen_at, LPAD(paramset_idx, 10, '0'))"
    looked_at = "CONCAT(looked_at, LPAD(paramset_idx, 10, '0'))"
    chosen = PreprocessingChoice.proj(at=chosen_at) * dj.U(*where).aggr(PreprocessingChoice, last=f"MAX({chosen_at})")
    by_default = Preprocessing & "by_default"
    made = by_default.proj(at=looked_at) * dj.U(*where).aggr(by_default, first=f"MIN({looked_at})")
    without_a_choice = made.proj() - PreprocessingChoice.proj(by="paramset_idx")
    return Preprocessing.proj() & [(chosen & "at = last").proj(), without_a_choice & (made & "at = first").proj()]


def held_signal(key: dict, kind: Literal["lfp", "mua"]) -> dict | None:
    """**Which `Signal` row is the one to use** for one probe in one segment (`key`, a `SegmentConfig`): that of the
    filters that hold (`held_preprocessing`), the first one made of them. The key of that row, which may have a
    `problem`, or not be made yet. None where `held_preprocessing` gives none or the lab's parameters are not
    registered."""
    looked = held_preprocessing(key, _BAND_OF_SIGNAL[kind])
    if looked is None:
        return None
    if made := (Signal & looked & {"kind": kind}).keys(order_by=("made_at", "signal_idx"), limit=1):
        return made[0]
    lab = _default_sets((kind,)).keys()
    return {**looked, "signal_type": kind, "signal_idx": lab[0]["paramset_idx"]} if lab else None


def signals_waiting(session_key: dict) -> tuple[int, int]:
    """How many signals the session still lacks, each of which needs its raw files: those whose job failed, and those
    not run yet, among them those whose probe has no clock. A band that was not looked at yet is `bands_waiting`'s to
    count."""
    owed = (_holding() & session_key) - Signal.proj(by="signal_idx", of="signal_type")
    failed = len({tuple(row[name] for name in Preprocessing.primary_key) for row in _failures(Signal, owed)})
    return failed, len(owed) - failed


#: What `signal_states` calls a probe in a segment by.
STATE_KEY = ("subject", "session_datetime", "segment_id", "probe_serial")
#: The worst first: what one recording is called that is of two insertions.
_STATES = ("waiting", "failed", "stimulated", "present")


def worst_state(states: Iterable[str]) -> str:
    return min(states, key=_STATES.index)


def signal_states(keys: list[dict]) -> dict[tuple, dict[str, str]]:
    """How the LFP and the MUA of every placed probe in every SpikeGLX segment of the sessions `keys` stand, by
    `STATE_KEY` and kind, in the words of a data file (`nwb/signals.py::STATES`): `present`, `failed` or `stimulated`, of
    the signal that `held_signal` names, and `waiting` while that is not made. A probe that is not there was not placed."""
    from wl_xsavefile.ephys.preprocessing import STIMULATED

    spikeglx = {"system": "spikeglx"}
    made = {}
    for row in (Signal & _holding() & keys & spikeglx).proj("kind", "problem", "made_at").to_dicts(
            order_by=("made_at", "signal_idx")):
        problem = row["problem"]
        made.setdefault((*(row[name] for name in SegmentConfig.primary_key), row["kind"]),
                        "present" if not problem else "stimulated" if problem.startswith(STIMULATED) else "failed")
    states: dict[tuple, dict[str, list[str]]] = {}
    for row in (SegmentConfig.proj() * ProbeInsertion.proj("probe_serial") & keys & spikeglx).to_dicts():
        its = states.setdefault(tuple(row[name] for name in STATE_KEY), {kind: [] for kind in _BAND_OF_SIGNAL})
        for kind, found in its.items():
            found.append(made.get((*(row[name] for name in SegmentConfig.primary_key), kind), "waiting"))
    return {where: {kind: worst_state(found) for kind, found in its.items()} for where, its in states.items()}


def _session_dir(key: dict) -> Path:
    from wl_xsavefile.schema import ingest

    return Path((ingest.Ingestion & {k: key[k] for k in pipeline.Session.primary_key}).fetch1("session_dir"))


def signals_dir(session_dir: Path | str) -> Path:
    """Where a session's signals are: beside its folder. In it they would be archived with it, and `free_session`
    refuses a file there that the archive lacks. It holds no manifest, so the watcher passes it by."""
    session_dir = Path(session_dir)
    return session_dir.parent / f".{session_dir.name}{SIGNALS}"


#: What `signals_dir`'s name ends in.
SIGNALS = ".signals"


def signal_path(key: dict) -> Path:
    """The file of the `Signal` row `key` names. Raises ValueError where that has a `problem`."""
    row = (Signal & {k: key[k] for k in Signal.primary_key}).fetch1()
    if row["problem"]:
        raise ValueError(f"there is no {row['kind']} of {row['segment_id']}: {row['problem']}")
    return signals_dir(_session_dir(row)) / row["path"]


def open_signal(key: dict):
    """The signal of the `Signal` row `key` names (`held_signal` gives it), as `ephys/signal_file.py::Signal`. The whole
    file is read once, to know it for the one that was written."""
    from wl_xsavefile.ephys import signal_file

    digest = (Signal & {k: key[k] for k in Signal.primary_key}).fetch1("digest")
    return signal_file.open_signal(signal_path(key), digest)


def forget_signals(where: dict) -> None:
    """Remove the rows of `Signal` under `where`, but not their files."""
    (Signal.Gap & where).delete_quick()
    (Signal & where).delete_quick()


@schema
class ClusterQualityLabel(dj.Lookup):
    definition = """
    # Key: (cluster_quality_label).
    cluster_quality_label : varchar(16)
    ---
    label_description : varchar(255)
    """
    contents = [
        {"cluster_quality_label": "good", "label_description": "single unit"},
        {"cluster_quality_label": "mua", "label_description": "multi-unit activity"},
        {"cluster_quality_label": "noise", "label_description": "artifact or noise cluster"},
    ]


@schema
class Clustering(dj.Manual):
    definition = """
    # One sort. Key: (subject, session_datetime, insertion_number, montage_id,
    # activation_id, paramset_type, paramset_idx).
    #
    # Keyed on the ACTIVATION, not the session: a sort's unit identity is a
    # product of its block set (parent spec section 8.3), so two activations
    # over different block sets produce genuinely different units and nothing
    # may imply otherwise (parent spec section 5.2). montage_id arrives through
    # Activation and is stricter than section 5.2's tree as drawn, which is
    # correct -- the montage is the grain at which unit identity holds.
    #
    # paramset_type is in the key because ParamSet is keyed
    # (paramset_type, paramset_idx); it is always 'clustering' here.
    -> ProbeInsertion
    -> request.Activation
    -> paramset.ParamSet
    ---
    # The EFFECTIVE electrode set this sort ran on. For a canonical activation
    # it is the one config its segments share; for a derivative deliberately
    # spanning montages it is their INTERSECTION -- which is an ElectrodeConfig
    # row like any other, so there is no branch here. Every
    # `-> Clustering.Electrode` below resolves against this one, which is what
    # makes Unit's peak electrode well-defined for a derivative too.
    # Design spec section 3.2.2.
    -> ElectrodeConfig
    """

    class Electrode(dj.Part):
        definition = """
        # The electrodes this sort actually ran on. Key: (..., paramset_idx,
        # electrode_config_hash, probe_type, electrode).
        #
        # This part exists to make section 3.2.2's claim a CONSTRAINT rather
        # than a convention. Before it, Unit and WaveformSet.Waveform each
        # carried their own electrode_config_hash with no foreign key back to
        # the sort, so a Unit could name an electrode from a configuration its
        # own Clustering never ran on -- and nothing would report it. They now
        # reference this part instead, so an electrode a unit names must be one
        # of the electrodes its own sort declared.
        #
        # NOT ENFORCED HERE, in the sense a foreign key cannot reach: the
        # master's `-> ElectrodeConfig` is BELOW its divider, so a part row
        # cannot inherit it into this key, and nothing at the database level
        # ties these rows to that configuration. Whatever populates this table
        # must fill it from the master's own config. The alternative -- lifting
        # the hash into Clustering's primary key -- was refused: the config is
        # a function of the activation, not identity-forming, and two sorts
        # differing only by configuration would be two rows that should be one.
        -> master
        -> ElectrodeConfig.Electrode
        """


@schema
class Curation(dj.Manual):
    definition = """
    # One curation pass over a sort. Key: (..., curation_id).
    -> Clustering
    curation_id : tinyint unsigned
    """


@schema
class Unit(dj.Manual):
    definition = """
    # One unit. Key: (..., curation_id, unit).
    #
    # spike_times is `<blob>` and is one of the fourteen attributes that made
    # upstream unusable. Spike times are stored at NATIVE precision as event
    # times, never decimated to the 500 Hz continuous rate -- parent spec
    # section 8.1.1: "anything whose value is its timing is stored as event
    # times at native precision".
    -> Curation
    unit : int unsigned
    ---
    # The peak electrode, scoped to this sort's OWN electrode set rather than
    # to any ElectrodeConfig -- see Clustering.Electrode for why.
    -> Clustering.Electrode
    -> ClusterQualityLabel
    spike_count : int unsigned
    spike_times : <blob>    # (s) session time
    spike_sites : <blob>    # electrode of each spike
    spike_depths = null : <blob>  # (um) depth of each spike
    """


@schema
class WaveformSet(dj.Manual):
    definition = """
    # Waveforms for one curation. Key: (..., curation_id).
    -> Curation
    """

    class PeakWaveform(dj.Part):
        definition = """
        # Key: (..., curation_id, unit).
        -> master
        -> Unit
        ---
        peak_electrode_waveform : <blob>  # (uV)
        """

    class Waveform(dj.Part):
        definition = """
        # Key: (..., curation_id, unit, electrode_config_hash, probe_type,
        # electrode).
        -> master
        -> Unit
        -> Clustering.Electrode
        ---
        waveform_mean : <blob>        # (uV) mean across spikes
        waveforms = null : <blob>     # (uV) (spike x sample), populated on request
        """


@schema
class QualityMetrics(dj.Manual):
    definition = """
    # Key: (..., curation_id).
    -> Curation
    """

    class Cluster(dj.Part):
        definition = """
        # Per-unit cluster metrics. Key: (..., curation_id, unit).
        -> master
        -> Unit
        ---
        firing_rate      : float
        snr              : float
        presence_ratio   : float
        isi_violation    : float
        amplitude_cutoff : float
        """

    class Waveform(dj.Part):
        definition = """
        # Per-unit waveform metrics. Key: (..., curation_id, unit).
        -> master
        -> Unit
        ---
        amplitude       : float
        duration        : float
        halfwidth       : float
        repolarisation_slope : float
        """

    class Channel(dj.Part):
        definition = """
        # Per-CHANNEL quality, parent spec section 6.6. Key: (..., curation_id,
        # electrode_config_hash, probe_type, electrode).
        #
        # Per-channel rather than per-unit, which is the whole point: a dead or
        # saturating electrode is a fact about the probe, not about any unit
        # that happened to be near it, and the per-unit parts above cannot say
        # it. Section 3.3 of the Phase 2a design named these quantities as
        # landing here; they did not, and this closes that gap.
        #
        # 50 Hz rather than 60: KU Leuven is on EU mains.
        #
        # `out` in bad_channel_label is a free brain-surface estimate -- an
        # electrode above the surface is not broken, and conflating the two
        # would discard a usable channel on the next insertion.
        #
        # impedance is nullable because it is CARRIED from wl.works'
        # electrode_reading rather than measured here, and arrives with the
        # activation request or not at all.
        -> master
        -> Clustering.Electrode
        ---
        rms_ap              : float  # (uV) RMS noise, AP band
        rms_lfp             : float  # (uV) RMS noise, LFP band
        bad_channel_label   : enum('good','dead','noise','out')
        line_noise_50hz     : float  # (uV) magnitude at EU mains
        saturation_fraction : float  # fraction of samples at rail
        artifact_fraction   : float
        impedance = null    : float  # (ohm) carried from wl.works
        # Power versus frequency for this channel. A `<blob>` like every other
        # array here -- and small enough to belong in the database by section
        # 6's rule: hundreds of floats per channel, not the ~5.5 GB per stream
        # that keeps LFP and MUA out.
        spectral_profile = null : <blob>
        """


def register_probe_type(part_number: str) -> None:
    """Declare `part_number` and every electrode of it. Idempotent.

    The geometry lookup runs FIRST and nothing is inserted until it
    succeeds. `UnknownProbeType` exists to stop a `ProbeType` existing with
    no electrodes -- "every downstream foreign key resolve[s] against an
    empty set, and nothing would report a problem" -- and inserting the
    master row before the lookup would raise that exception having already
    created exactly the row it forbids.
    """
    rows = [
        {"probe_type": part_number, **row}
        for row in geometry.electrode_rows(part_number)
    ]
    ProbeType.insert1({"probe_type": part_number}, skip_duplicates=True)
    ProbeType.Electrode.insert(rows, skip_duplicates=True)


def register_electrode_config(part_number: str, electrodes: list[int]) -> str:
    """Register the electrode set and return its hash. Idempotent.

    The hash is over the SORTED set, so an intersection computed in any order
    resolves to one identity. `paramset.content_hash` is reused by name rather
    than reimplemented -- that function's own docstring rules it, for the
    one-definition reason.
    """
    unique = sorted(set(int(e) for e in electrodes))
    config_hash = paramset.content_hash({"probe_type": part_number, "electrodes": unique})
    ElectrodeConfig.insert1(
        {
            "electrode_config_hash": config_hash,
            "probe_type": part_number,
            "n_electrodes": len(unique),
        },
        skip_duplicates=True,
    )
    ElectrodeConfig.Electrode.insert(
        [
            {
                "electrode_config_hash": config_hash,
                "probe_type": part_number,
                "electrode": e,
            }
            for e in unique
        ],
        skip_duplicates=True,
    )
    return config_hash


def link_insertions(session_key: dict) -> int:
    """Join each placed position to the probe the recording names, for one
    session: `ProbeInsertion`, `InsertionLocation` and `SegmentConfig` (design
    spec `2026-09-30-nwb-probes-design.md` section 2.3, and
    `2026-11-24-montages-design.md` section 4.7). Returns how many
    insertions' links changed.

    Written as the difference between what the positions, the reports and the
    census say now and what is linked, so it can run on every pass, in either
    arrival order, and a corrected report or position relinks: a changed
    trajectory or aim is updated in place, and a changed serial moves the
    insertion's segments.

    **A placed position links every SpikeGLX file of its serial that overlaps
    its time**, `[start_s, end_s]` (`core.PlacedPosition`), so a file that
    spans a move joins both insertions. It is linked only when the census
    placed the serial's sites -- `ProbeInsertion` needs a `Probe`, and
    `SegmentConfig` a config. A position that covers no run has no time and
    links nothing, and so does a report with no placed position. A timed
    position that overlaps no segment of its serial still creates a
    `ProbeInsertion`, with no `SegmentConfig` rows. The insertion's trajectory and aim come from the latest
    `InsertionReport` for its number, when there is one.

    **It takes back only links it could have made.** An insertion numbered by
    neither a report nor a placed position was made some other way and is left
    alone. A link taken back is deleted with `delete_quick`, which does not
    cascade: an insertion that something downstream already points at -- a
    sort -- raises instead of taking the sort with it. What `Preprocessing`
    found is another matter: a link that changes takes it along, and the next
    pass looks at the other probe (`_forget_preprocessing`)."""
    files = _signal_files(session_key)
    reports = {int(r["insertion_number"]): r for r in (InsertionReport & session_key).to_dicts()}
    positions = {int(p["insertion_number"]): p for p in (core.PlacedPosition & session_key).to_dicts()}
    times = {(row["system"], row["segment_id"]): (row["start_s"], row["end_s"])
             for row in (core.Segment & session_key).to_dicts()}
    recorded: dict[str, dict] = {}
    for part in (ProbeCensus.Probe & session_key & "electrode_config_hash IS NOT NULL").to_dicts():
        if part["probe_serial"]:
            segment = (part["system"], part["segment_id"])
            recorded.setdefault(part["probe_serial"], {})[segment] = (part["electrode_config_hash"], part["probe_type"])
    want: dict[int, tuple[str, dict]] = {}
    for number, position in positions.items():
        if position["start_s"] is None or position["probe_serial"] not in recorded:
            continue
        start, end = position["start_s"], position["end_s"]
        want[number] = (position["probe_serial"], {
            segment: config for segment, config in recorded[position["probe_serial"]].items()
            if segment in times and times[segment][0] < end and times[segment][1] > start})
    numbered = reports.keys() | positions.keys()
    changed = 0
    with dj.conn().transaction:
        for number in (ProbeInsertion & session_key).to_arrays("insertion_number"):
            if int(number) in numbered and int(number) not in want:
                where = {**session_key, "insertion_number": int(number)}
                _forget_preprocessing(where)
                (SegmentConfig & where).delete_quick()
                (InsertionLocation & where).delete_quick()
                (ProbeInsertion & where).delete_quick()
                changed += 1
        for number, (serial, segments) in want.items():
            report = reports.get(number)
            # A report names a probe: one about another serial than the position's is about another probe.
            changed += _link({**session_key, "insertion_number": number}, serial,
                             report if report and report["probe_serial"] == serial else None, segments)
    # Only now: had the change been taken back, the rows would name them still.
    for path in files - _signal_files(session_key):
        path.unlink(missing_ok=True)
    return changed


def _signal_files(session_key: dict) -> set[Path]:
    """Every file that a `Signal` row of the session names."""
    paths = (Signal & session_key & "path IS NOT NULL").to_arrays("path").tolist()
    return {signals_dir(_session_dir(session_key)) / path for path in paths} if paths else set()


def _link(where: dict, serial: str, report: dict | None, segments: dict) -> int:
    """One insertion's three kinds of row, brought to what the placed
    position's `serial`, `report` (or None) and the census say. 1 if anything
    changed, else 0."""
    changed = False

    def settle(table, want: dict | None, have: list[dict]) -> None:
        """Make `table`'s one row here `want`, or remove it when `want` is None."""
        nonlocal changed
        if want is None and have:
            (table & {name: have[0][name] for name in table.primary_key}).delete_quick()
        elif want is not None and not have:
            table.insert1(want)
        elif want is not None and any(have[0][name] != want[name] for name in want):
            table.update1(want)
        else:
            return
        changed = True

    linked = (ProbeInsertion & where).to_dicts()
    if linked and linked[0]["probe_serial"] != serial:
        # Two probes may have the same sites, and `SegmentConfig` then stays as it is.
        _forget_preprocessing(where)
    settle(ProbeInsertion,
           {**where, "probe_serial": serial, "trajectory_id": report["trajectory_id"] if report else None}, linked)
    aim = None if report is None or report["target_area"] is None else {
        **where, "area": report["target_area"], "atlas": report["target_atlas"],
        "atlas_level": report["target_atlas_level"]}
    settle(InsertionLocation, aim, (InsertionLocation & where).to_dicts())
    have = {(row["system"], row["segment_id"]): row for row in (SegmentConfig & where).to_dicts()}
    for segment in have.keys() | segments.keys():
        want = None if segment not in segments else {
            **where, "system": segment[0], "segment_id": segment[1],
            "electrode_config_hash": segments[segment][0], "probe_type": segments[segment][1]}
        if segment in have and (want is None or any(have[segment][name] != want[name] for name in want)):
            _forget_preprocessing({**where, "system": segment[0], "segment_id": segment[1]})
        settle(SegmentConfig, want, [have[segment]] if segment in have else [])
    return int(changed)


def _forget_preprocessing(where: dict) -> None:
    """Remove what `Preprocessing` found under a link that is about to change: it is of the probe linked until now.

    **A person's choice stops the change instead.** It names channels of that probe, or thresholds for it, so under
    another it would be false, and it is not a stage's to throw away. It raises, on every pass, until the person has
    deleted the choice or the correction is taken back."""
    chosen = (PreprocessingChoice & where).to_dicts(order_by=("segment_id", "band"))
    if chosen:
        first = chosen[0]
        raise ValueError(
            f"insertion {where['insertion_number']}'s link to its probe is to change, and a person has chosen "
            f"parameters for the probe as it is linked now: {len(chosen)} PreprocessingChoice row(s), the first for the "
            f"{first['band']} band of {first['segment_id']}. Delete them if the correction is right")
    forget_signals(where)
    (Preprocessing.Channel & where).delete_quick()
    (Preprocessing & where).delete_quick()


class EmptyElectrodeIntersection(dj.DataJointError):
    """No electrode is common to every configuration named.

    Raised rather than returning a zero-electrode config: design spec section
    3.2.2 refuses such an activation at request time, the way an uncoverable
    block set already is, and a zero-electrode config would let a sort be
    requested over nothing.
    """


def intersect_electrode_configs(hashes: list[str]) -> str:
    """The config holding exactly the electrodes common to every `hashes` entry.

    For a canonical activation, whose segments all share one configuration,
    this returns that same hash -- the sorted-set hash of Task 2 makes the
    single-input case an identity rather than a copy. For a cross-montage
    derivative it mints the intersection, which is an `ElectrodeConfig` row
    like any other. That is the whole of design spec section 3.2.2's claim that
    the two cases need no branch.
    """
    if not hashes:
        raise EmptyElectrodeIntersection("no electrode configurations were named")

    probe_types = set(
        (ElectrodeConfig & [{"electrode_config_hash": h} for h in hashes]).to_arrays(
            "probe_type"
        )
    )
    if len(probe_types) != 1:
        raise EmptyElectrodeIntersection(
            f"expected exactly one probe type across the configurations named, "
            f"got {sorted(probe_types)} -- an intersection across probe models is "
            f"not meaningful, because electrode numbers name different physical "
            f"sites on each. An empty list here means a named hash is not in "
            f"ElectrodeConfig at all."
        )
    part_number = str(probe_types.pop())

    shared: set[int] | None = None
    for h in hashes:
        electrodes = {
            int(e)
            for e in (
                ElectrodeConfig.Electrode & {"electrode_config_hash": h}
            ).to_arrays("electrode")
        }
        shared = electrodes if shared is None else (shared & electrodes)

    if not shared:
        raise EmptyElectrodeIntersection(
            f"no electrode is common to all {len(hashes)} configurations"
        )

    return register_electrode_config(part_number, sorted(shared))


def activate(prefix: str = DEFAULT_PREFIX) -> None:
    """Bind these tables to `{prefix}ephys`. Idempotent."""
    core.activate(prefix=prefix)
    paramset.activate(prefix=prefix)
    request.activate(prefix=prefix)
    timebase.activate(prefix=prefix)
    if not schema.is_activated():
        schema.activate(f"{prefix}ephys", create_tables=True)
