# LFP and MUA in the data file: NWB layout 8

Branch `feat/nwb-signals`. Design: `docs/superpowers/specs/2026-12-25-neural-signals-design.md`, sections 5 and 9; plan:
`docs/superpowers/plans/2026-12-27-neural-signals-4-data-file.md`, Tasks 1 to 5. It builds on
[LFP and MUA of every probe](2026-12-26-lfp-and-mua.md). Tasks 6 and 7 (the long work in a process of its own, and the whole
branch) are not in it.

| Where | What |
|---|---|
| `listing/entry.py`, `schema/ephys.py::signal_states` | Each listed probe's `lfp` and `mua` |
| `nwb/checksums.py` | A dataset is read a stretch at a time, whatever its size |
| `nwb/signals.py` | `cut` and `join`: which samples a file gets, or why none. `add_signals`: the series and the two tables |
| `nwb/assemble.py` | The file put together, and written in a process of its own |
| `nwb/gather.py` | `Gathered.signals`: one `SignalPart` for each probe and kind. `readiness` waits for the signals |
| `nwb/read.py` | `read_session(...).signals`, `signals_state`, `read_signal`, `SignalAbsent` |
| `docs/fixtures/nwb/layout-8.json`, `v8/` | The declaration, and two frozen files to test a reader on |

## The format, for wl-xcon

Everything of layout 7 is as it was. A name in `<>` is the probe's electrode group: `insertion-<n>`, or `probe-<serial>` for a
probe without a known insertion.

| Path | What |
|---|---|
| `/processing/ecephys/LFP/<group>` | ElectricalSeries, the probe's LFP |
| `/processing/ecephys/MUA_<group>` | ElectricalSeries, its MUA: the envelope of the spike band, never a count of spikes |
| both: `data` | `int16`, samples x channels. `data` x its attribute `conversion` is **volts** |
| both: `timestamps` | `float64`, one for each sample, **the file's session time in seconds**, as the trials' and the events'. They jump at a gap |
| both: `electrodes` | For each column, its row in `/general/extracellular_ephys/electrodes` |
| both: `filtering` | The filters in words |
| `/processing/wl_xsavefile/neural_signals` | A row for each probe and kind, whether the file has it or not. No row: the session recorded no probe |
| `/processing/wl_xsavefile/neural_signal_gaps` | A row for each stretch inside the file's runs without a value, longer than one sampling period |

`/processing/ecephys` is there only if the file has a signal.

**`neural_signals`**

| Column | Kind | Unit | What |
|---|---|---|---|
| `group` | text | | The electrode group |
| `signal` | text | | `lfp` or `mua` |
| `state` | text | | `present`, `partial`, `failed`, `no_samples`, `sites_differ`, `not_placed`, `stimulated` |
| `reason` | text | | Why there is none, in words. With `partial`: why one or more SpikeGLX files gave none. With `present`: always empty. |
| `series` | text | | The series' path, or empty |
| `sampling_rate_hz` | float | Hz | By the probe's own clock, as the first of its SpikeGLX files states it: about 500 for LFP, 1000 for MUA. **It is nominal**: the files' rates may differ by a few millionths. `timestamps` hold |
| `edge_ms` | float | ms | Within this of where a SpikeGLX file starts or ends, a value is there and not to be trusted. Beside lost samples, values that near are left out |
| `early_ms` | float | ms | How long before a sudden step a tenth of its height shows, and no more than that: 1.13 for LFP, 0.74 for MUA. **It is not the limit of an onset.** Ripple of more than a hundredth of the step reaches back as far as `edge_ms`: 6.03 ms for LFP, 3.10 ms for MUA. A finer onset needs the spikes or the raw data |
| `filters` | JSON text | | A list of steps in order, below |
| `reference` | text | | `global_cmr` (the median over the probe's usable channels was taken from each) or `none` |
| `clock` | text | | `session` |
| `clock_method` | text | | `sync_wave`, `file_header` or `same_as_system` |
| `clock_reason` | text | | With `file_header`: why not by the wave. Where only some of the probe's SpikeGLX files are timed so, from which session second to which: `from 3612.0 to 7201.5 s: …` |

A number is NaN and a text empty where there is no signal. The states:

| `state` | |
|---|---|
| `present` | The file has it, and nothing of it failed. Lost samples alone leave it `present` |
| `partial` | The file has it, but one or more of the probe's SpikeGLX files gave none, and `reason` says why. Its gap's `why` is `failed`. Only where that file covers less than one sampling period of the runs has it no row |
| `failed` | It could not be made |
| `no_samples` | Nothing inside the file's runs was recorded of the probe at this insertion, and `reason` says why |
| `sites_differ` | The probe's sites changed inside the file's runs, or are not in the file's electrode table |
| `not_placed` | No insertion of the probe, or none of its sites, is known, so its channels were never looked at |
| `stimulated` | The probe stimulated, and the artifacts are not removed yet |

A step of `filters` has a `kind`, and:

| `kind` | Its other keys |
|---|---|
| `align` | none: the channels, sampled one after another, were shifted to one time |
| `highpass`, `bandpass`, `lowpass` | `family` (`butterworth`), `order` (of one pass), `corners_hz` (a list), `both_ways` (`true`: forward and backward, so without delay) |
| `interpolate` | `electrodes`: the probe's own numbers (the column `electrode`) of those made of their neighbours |
| `reference` | `mode`: as the column `reference` |
| `rectify` | none: the absolute value |
| `keep_one_in` | `n`: one sample in so many was kept |

They are the words of the signal files on scratch (`ephys/chain.py::steps`, `ephys/signals.py::steps`).

**`neural_signal_gaps`:** `group`, `signal`, `start_s`, `stop_s` (float, session seconds) and `why`. A row is the whole
stretch without a value, from `start_s` up to but not including `stop_s`:

- `start_s` is one sampling period after the last value before it, and `stop_s` the time of the first value after it. Where a
  run has no value on one side, the row reaches the run's edge.
- Any stretch inside a run that is longer than one sampling period and has no value meets a row, and no value is in a row.
- Beside samples that were lost, values within `edge_ms` are left out too. So the loss itself starts and ends up to `edge_ms`
  inside its row.
- A run can outlast the recording by a millisecond, and a probe with a slow clock ends some milliseconds before the NI card. So
  a short `not_recorded` row at the end of the last run is common.
- What has no value between it is one row. Of several causes, `why` is the first of `failed`, `not_inserted`,
  `position_uncertain`, `between_segments`, `not_recorded` that is in it.

| `why` | |
|---|---|
| `not_recorded` | Samples were lost, or the probe was not recording yet, or no longer, or a SpikeGLX file had other probes and not this one |
| `between_segments` | SpikeGLX was stopped and started again |
| `failed` | The signal could not be made of this SpikeGLX file; `reason` says why |
| `not_inserted` | The probe was not at this insertion during this run |
| `position_uncertain` | The probe was put in, moved or taken out during this run, so which part belongs to this insertion is not known |

**A signal is only there while the probe was at its group's insertion.** SpikeGLX records on before a probe is put in and after
it is taken out, and the file has nothing of that: those runs are `not_inserted`. A SpikeGLX file wholly outside the insertion's
time has no say in `state`. An insertion with none of the file's runs left is `no_samples`.

Time between two of the file's runs is in neither table: the file holds nothing of it.

**Four more columns of `/general/extracellular_ephys/electrodes`:** `lfp_label`, `mua_label` (text: `good`, `dead`, `noisy`,
`outside_brain`, or empty where the file has no such signal) and `lfp_interpolated`, `mua_interpolated` (bool: the channel's
signal is its neighbours').

## How to read it

    from wl_xsavefile.nwb.read import SignalAbsent, read_session, read_signal
    session = read_session(path)
    session.signals_state                       # "listed", "no_probe", or "older_layout" for layouts 1 to 7
    info = session.signals["insertion-1", "lfp"]
    info.has_signal                             # whether read_signal gives anything: present or partial
    info.state, info.reason, info.n_samples     # and every column above; a number that is not there is None
    info.electrodes["lfp_label"]                # the electrode table's row of each column, in the columns' order
    info.gaps["start_s"]
    got = read_signal(path, "insertion-1", "lfp", channels=[4, 0], start_s=12.0, stop_s=13.0)
    got.times, got.values                       # session seconds; float32 microvolts, samples x channels
    got.electrodes, got.gaps                    # of the channels asked for, and the gaps the stretch meets

- **The reader gives microvolts.** The file itself, read by pynwb, gives volts.
- `channels` are column numbers from 0, the positions in `info.electrodes`, not the probe's site numbers. They come back in the
  order asked for.
- The stretch is `start_s` up to but not including `stop_s`. One without a sample is empty, not an error, and `got.gaps` says
  why.
- **`has_signal` is the question to ask**, not a comparison of `state` with words. A `partial` signal is read as any other.
- **`SignalAbsent`** has `state` and `reason`: a state of the table, or `older_layout`, `no_probe` or `unknown_group`. It is no
  `ReadRefused`, since nothing is wrong with the file.
- The frozen files are `docs/fixtures/nwb/v8/signals` (all `present`, with lost samples and a restart) and `signals-failed`
  (`insertion-1`'s LFP `partial` and its MUA `present`, `insertion-2`'s two `failed`). They have both clock methods. No gap
  in them is `not_inserted` or `position_uncertain`: both probes are in place throughout. `expected.json` has a digest of every signal's samples.

## The listing, for wl.works

`GET /sessions`: in `sessions[].segments[].probes[]`, each probe of a segment gains `lfp` and `mua`. No other key changes, and
none goes. Each is one of these words, or null:

| Value | |
|---|---|
| `"present"` | The signal of this recording is made |
| `"failed"` | It could not be made. The reason is in the data file, not here |
| `"not_placed"` | No insertion of the probe, or none of its sites, is known here, so its channels were never looked at |
| `"stimulated"` | The probe stimulated, and the artifacts are not removed yet. Only an Intan stimulates today, and the listing has none |
| `"waiting"` | Not made yet: it is under way, its probe's clock or its filters come first, or a job is to be tried again. Also after a person chose other filters, until the new signal is made |
| `null` | The session's scratch copy was freed, and the signals with it. What a data file has, it says itself |

An example of each, with the probe's other keys left out:

    "segments": [
      {"segment_id": "2027-04-12_01_g0_t0.nidq.bin", "start_s": 0.4, "end_s": 3601.2, "probes": [
        {"stream": "imec0", "serial": "18408400011", "problem": "", "lfp": "present", "mua": "failed"},
        {"stream": "imec1", "serial": "18408400022", "problem": "", "lfp": "waiting", "mua": "waiting"},
        {"stream": "imec2", "serial": "18408400033", "problem": "", "lfp": "not_placed", "mua": "not_placed"},
        {"stream": "imec3", "serial": "18408400044", "problem": "", "lfp": "stimulated", "mua": "stimulated"}]}]

and of a session that was freed: `"lfp": null, "mua": null` for every probe.

- They are of **one recording**, a probe in one SpikeGLX file. The words that belong to a whole data file, `partial`,
  `no_samples` and `sites_differ`, never come here.
- A word that changes changes the session's entry, so it is listed again.

## How it behaves

- **A file waits for its signals**, and for the filters before them, as for the probes' clocks. One that the recording cannot
  give has a row that says so, and holds nothing. A job that a fault of the machine stopped holds the file, and is tried again.
- **Several SpikeGLX files are joined** where the sites are the same. The numbers are kept in the largest of their steps.
  An electrode called differently in two of them has the worse label: dead, noisy, outside the brain, good.
- **A probe moved between runs** has the signals of the insertion that the file is of.
- **The description** has each signal's state under `data_types.ephys`, and a note for each that is not there.
- **A run shorter than its channel count in samples** (0.77 s of LFP on 384 channels) looks to nwbinspector like a table on its
  side, which it calls critical. That finding, for these series alone, no longer makes a file invalid.
- **A file is not begun without the room for it**, uncompressed, and a margin of a gigabyte or a twentieth
  (`archive/room.py::require_room`). **It is written in a process of its own** (`apart`), since with HDF5 2.0 a disk that fills
  during a write ends the process: the daemon then has an exception, no part of the file is left, and it is tried again. A
  correction does both for its copy. `apart` now sends its arguments without copying them.

## What each step does with a very large file

One hour of one probe's MUA, 384 channels of noise: 2.8 GB of numbers, 1.6 GB as a file. On a Mac that others were using,
2026-12-27, a process for each step:

| Step | Time | Most memory |
|---|---|---|
| Writing it | 97 s | 0.53 GB |
| Its checksums | 15 s | 0.28 GB |
| Inspecting it | 1 s | 0.24 GB |
| Publishing it: a copy, and both read | 30 s | 0.29 GB |
| Reading one second, all channels | 0.03 s | 0.06 GB |
| Reading one channel's whole hour | 1.1 s | 0.19 GB |

- By this, a file of 8 hours and 4 probes takes about an hour and a half to write, one probe at a time.
- **Inspecting grows with the length**: nwbinspector loads one series' times whole. A file of 8 hours took 0.7 GB.
- Before this branch the checksums, publishing and correcting held a whole dataset: 3.3 GB for a dataset of 1.5 GB.
- Moving, correcting and the tape's checks read a stretch at a time too (`tests/nwb/test_big_datasets.py`). A correction copies the
  whole file to change four texts in it.
- Each signal file on scratch is read once whole when the file is gathered, to compare its digest.

### With eight hours of eye samples, writing goes over 2 GB

Made-up samples of both eyes at 500 a second, the eye tracker's rate, without a database or a probe (2026-12-27). An event is a
row of a detector's table. 7.5 a second in each of 18 tables is an assumption on the high side, not a measurement. The first
process gathered the samples and holds them, and the second writes the file. Gigabytes at the most:

| Hours | Tracker | Events a second in each table | First process | Second process | File |
|---|---|---|---|---|---|
| 8 | OpenIris | none | 2.8 | 4.1 | 0.95 |
| 8 | wl-xeyes | none | 2.4 | 4.5 | 1.1 |
| 1 | OpenIris | 7.5 | 1.0 | 1.4 | 0.2 |
| 8 | OpenIris | 7.5 | 6.2 | 9.2 | 1.55 |
| 8 | wl-xeyes | 7.5 | 6.5 | 9.5 | 1.7 |

- The first process's numbers have the making up of the samples in them, and not a real session's gathering, which wasn't measured.
- **The events are the largest part**, about 4 GB in each process, since each is a dict. As one array for each column, the same
  3.9 million rows are 0.5 GB (calculated).
- Two smaller cures, tried on the samples without events and not built: the pupil gathered in float32 and the polar gaze worked
  out in stretches give 2.6 GB in the second process; the pupil handed over as a file as well gives 2.5 GB, of which up to 0.6 GB
  is the file itself, which the system can drop. Neither is enough.
- **The smallest cure that is**: gather each detector's events as columns, and hand all samples over in a file on scratch, which
  the second process writes a stretch at a time, as it does the neural signals (0.53 GB above). The first process can then let its
  samples go. What the file holds stays the same, so it needs no new layout. Not built.

## Chosen on the way, and what each costs if wrong

- **A SpikeGLX file whose signal failed is a gap** (`why` `failed`, and the words in `reason`) where another file of the same
  probe has the signal, and its `state` is `partial`. If wrong: a reader that compares `state` with `present` instead of asking
  `has_signal` leaves out a signal that is there.
- **A gap of several causes says one of them**, the first of `failed`, `not_inserted`, `position_uncertain`, `between_segments`,
  `not_recorded`. A file that failed has
  to be named, since `partial` points to it; and a restart says more than the samples lost beside it. If wrong: a restart beside
  a failed file, or samples lost beside a restart, show in no row. The raw files still have both.
- **A distance between two values is a gap from a thousandth over the sampling period on.** Probe clocks are off by far less. If
  wrong: a stretch of a few microseconds has a row, or has none.
- **Two SpikeGLX files of a probe that were filtered differently, or that overlap in time, give `failed`**, not two series. If
  wrong: such a probe's signal is not in the file until the filters are one again. Different interpolated channels are no
  difference: all are named.
- **`clock_method` is a column more than the plan has.** A probe timed by the file headers may be a third of a second out after
  eight hours, and a reader must see that. If wrong: one column too many.
- **The worse holds** where a probe's SpikeGLX files disagree on a label, a clock or an edge. If wrong: a channel good for most of
  a session is called dead in its file.
- **`SignalAbsent` is no `ReadRefused`.** If wrong: a program that catches only the second meets the first.
- **The electrode table is now declared as read** (`covered`) in layout 8. If wrong: a column more is checked in each file read.
- **The set of frozen files may be 26 MiB, not 25.** The sets of layouts 1 to 7 take 24.3 MiB, and nothing in them may change.
  The smallest two files that show what layout 8 can say take 1.5 MiB. If wrong: the repository is a megabyte larger. **The next
  layout needs a decision** on where old sets are kept.
- `PUPIL_SERIES` is left as it was: its text already differs by tracker.

- **A freed session's `lfp` and `mua` are null**, not `waiting`: freeing takes the signals' rows along, and nobody waits for
  them. If wrong: a page shows nothing where it could say `present`.
- **A probe in one recording under two insertions has the worse word**: `waiting`, `failed`, `stimulated`, `present`. If wrong:
  such a recording is called worse than one of its two signals is.

## Limits

- **A run during which a probe was put in, moved or taken out is left out whole**, on both sides, as sorting leaves it out
  (`montage/derive.py::uncertain_runs` decides for both). wl.works' times are whole minutes, so which samples belong to which
  insertion is not known. The cost is up to a whole run of a probe's LFP and MUA; the raw recording keeps it. If the time was
  wrong, correcting it to one between two runs and asking for the file again brings the signal back. A withdrawal written in
  the minute in which the last run ended, or later, leaves nothing out. One written a minute or more too early does. A later way:
  cut at the written minute less a margin, instead of leaving the run out.
- **A `failed` signal that is made later doesn't reach a file already written.** Design section 5 says it is replaced as a
  correction is, and that is not built (the plan's Task 8). The remedy is a replacement: a canonical request whose
  `selection` has `supersedes_activation_id`, the activation of the file that lacks it. It builds a new file from the signals as
  they are then. A new request without that only gives the old file's activation back.
- **Freeing scratch does not ask whether a file has copied its signals.** It waits for the signals to be made, and for the
  published file as before. A file built after a session was freed waits until the session is restored.
- **An Intan's signals cannot come yet**: nothing places an Intan's channels on electrodes, so it is `not_placed` or `stimulated`.
- **Only the writing is in a process of its own.** Gathering, the checksums and inspecting are in the daemon's, and it does
  nothing else meanwhile. Plan Task 6 is that. What was gathered is in memory twice while the file is written, once in each
  process: see the eye samples above.
- **No real recording has been through it.** Times and memory are of made noise, for one probe, and no file of 8 hours and 4
  probes was written whole.
