# LFP and MUA of every probe

Branch `feat/lfp-mua`. Design: `docs/superpowers/specs/2026-12-25-neural-signals-design.md`, sections 4, 5 and 7; plan:
`docs/superpowers/plans/2026-12-26-neural-signals-3-lfp-and-mua.md`. It builds on
[reading and filtering](2026-12-26-reading-and-filtering.md) and [the probe clocks](2026-12-25-probe-clocks.md).

| Where | What |
|---|---|
| `ephys/gaps.py` | `filled`: the stretches SpikeGLX filled in for samples it lost. `bridged`: a line across each |
| `ephys/signals.py` | `plan`: which samples are kept. `pieces`: the signal, a piece at a time |
| `ephys/signal_file.py` | `write` and `open_signal`: one signal's file, whole or not there |
| `ephys/params.py` | `LfpParams` and `MuaParams`: what may stand in an `lfp` or `mua` parameter set |
| `ephys/making.py` | `make`: one signal of one probe in one segment, written, or the reason there is none |
| `ephys.Signal` | One row for each signal of each probe and segment, and a `Gap` for each stretch it lacks |
| `ephys.held_signal(key, kind)` | **Which row to use.** Plan 4 asks here and no other way |
| `ephys.open_signal(row)` | **What plan 4 calls** for the samples and their session times |

The tables `ephys.LFP` and `ephys.MUA` are gone. Nothing wrote or read them, and no real database exists.

## How to use it

    from wl_xsavefile.schema import ephys
    ephys.activate()
    key = (ephys.SegmentConfig & {...}).fetch1("KEY")
    row = ephys.held_signal(key, "lfp")          # or "mua". None: no filters hold yet
    if row and ephys.Signal & row and not (ephys.Signal & row).fetch1("problem"):
        with ephys.open_signal(row) as signal:
            signal.electrodes                    # the columns
            signal.times(slice(0, 5000))         # session seconds, one for each sample
            signal.gaps                          # (start, stop) in session seconds
            signal.read([3, 1], slice(0, 5000))  # columns, samples: (samples, columns) in float32 microvolts

`held_signal` names a row that may not be there yet, or may have a `problem`. `open_signal` reads the whole file once,
to compare its digest; after that only what `read` asks for is loaded.

## How it behaves

- **The daemon makes them** after `Preprocessing` in the same pass, and only for a probe whose clock is there
  (`ProbeClock`). Only the lab's own parameters are used. `session_params.yaml` may not name an `lfp` or `mua` set.
- **The files are beside the session's folder**, in `.<session>.signals`. In it they would be archived with it, and
  freeing refuses a file that the archive lacks. The watcher, the kiosk's scan and the report pass that folder by.
- **Freeing scratch waits for them**, by a condition of its own, `signals_made`, which says how many failed and how many
  have not run. A force overrides it. Freeing removes the rows with the session and then the folder; a restored session
  has both made again. A folder left without its session is named by the command and by the daily report.
- **Every sample has its own session time**, by its probe's clock and then its system's. A row refers to its `ProbeClock`
  row and to its `timebase.SystemTimebase` row, so either one made again takes the signal along, and the next pass
  makes it by the new one. A `Segment` made again always did, through `Preprocessing`.
- **A gap is left out**, with `edge_ms` on each side: no sample there, no line across it. `Signal.Gap` has it.
- **At a segment's two ends** the first and the last value are taken to have stood on outside it, as beside a gap. The
  samples within `edge_ms` of an end are kept, and are not to be trusted.
- **A row that goes leaves its file until the session is freed** where the signal is no longer made: its filters were
  deleted by hand, or another set was chosen. Where the signal is made again it takes the same name and replaces the
  file: a clock made again, a restored session. A corrected link deletes its files itself.
- **A disk that fills** is an OSError, tried again after an hour. HDF5 2.0 ends its process with a segmentation fault
  there. So a signal is begun only with room for all of it uncompressed and a margin of 1 GB or 5%
  (`archive/room.py::require_room`), and its HDF5 file is written in a process of its own (`apart`), a quarter of a
  second for each. Both are for any writer of HDF5, the data file's too.
- **Which row holds** follows the filters: a person's choice of other filters makes a second signal, and the first stays
  with its file until the session is freed. A change of the lab's defaults leaves what is made.
- **A `problem`** is the recording's own: the filters' (copied), a recording that changed since, or no sample clear of the
  gaps. An LF file whose rate is not a twelfth of the AP file's, to a millionth, is a problem of the LF band's
  filters. The daily report has a section for those that are not the filters'.
- **Files that are gone and faults of the machine** raise, leave neither a row nor a file, and are tried again after an
  hour, as for `Preprocessing`.

## Measured

One hour of one synthetic Neuropixels 1.0 (384 channels, 83 GB of AP and 6.9 GB of LF), on four threads of a shared
16-core Linux workstation, on 2026-12-27:

| | LFP | MUA |
|---|---|---|
| Time | 1.3 min | 19.6 min |
| Work of all threads | 4.5 min | 82 min |
| Most memory, as built since | 2.3 GB | 2.2 GB |
| File | 0.98 GB | 1.35 GB |

- **Four probes take about 1.4 times the recording's length,** as the design expected: 11 hours for 8 hours. The daemon
  makes one signal at a time, and its other stages wait while it does. The next plan gives the long work a process of
  its own.
- **The memory does not grow with the length.** The hour was measured with pieces five times as long, which took 8.4 GB
  for each signal, as two minutes of recording did. The pieces were then cut to 12 million values. That was measured
  on two minutes: the memory in the table, at no cost in time (MUA 40 s against 42 s, LFP 2.6 s against 5.2 s, on a
  machine others were using). The system's cache of the raw file is not counted. A test holds a whole probe under
  3 GB (`tests/ephys/test_making.py`), and the plan's limit is 4.
- **The LFP and the MUA of an hour are 2.3 GB**, against 4.1 GB uncompressed. The recording was five seconds of noise and a
  slow wave, repeated, so a real one may compress otherwise. While a signal is made, its values stand in a second file
  of 32-bit numbers: about 2.8 GB for an hour of LFP and 5.5 GB for an hour of MUA.

- **Onset:** a sudden step shows a tenth of its height 1.13 ms early in the LFP and 0.74 ms in the MUA, and is on
  time at half its height. `early_ms` in each row and file.
- **A change reaches** 6.03 ms in the LFP and 3.10 ms in the MUA, to 1% (`edge_ms`).
- **A 40 Hz sine** keeps its height to 1% and its phase to 0.1 ms.
- **Beside a gap and at a segment's two ends**, from `edge_ms` on, less than 0.2 uV is left in the LFP and about 0.04 uV in
  the MUA, on channels that stand 1 mV off. At the ends of channels that stand
  5 mV off it is 0.17 and 0.06 uV.
- **How the work is cut** changes a value by half a stored step at most, and by up to 0.05 uV within `edge_ms` of the
  file's ends.

## Chosen on the way, and what each costs if wrong

- **The smallest stored step is 0.02 uV.** The median, in 32-bit numbers, moves a quiet value by up to 0.008 uV with the
  cut. If wrong: a signal under 0.6 mV at its peak is kept a little coarser than 16 bits allow.
- **A signal's low-pass may be 0.4 of its rate at most.** If wrong: another set needs the limit in `params.py` changed.
- **No `by_default` column.** Only the lab's sets exist, and the first signal made of the held filters holds. If a person
  may ever choose a signal's own parameters, a choice table is needed as `Preprocessing` has.
- **A signal of filters that no longer hold keeps its file** until the session is freed. If wrong: disk, about one
  signal's size for each such choice.
- **Correcting a probe's link deletes the files it named**, after the change is committed. A crash in between leaves
  files that no row names, until the session is freed.
- **An LF file that `Preprocessing` found and that is gone now raises.** If wrong: a job that is tried each hour and stands
  in the daily report, in place of a `problem`.
- **`bytes_freed` counts the signals' files too.**

## Known limits

- **Never tried on a real recording.** Everything here is measured on synthetic ones.
- **No Intan signal is made yet:** nothing places an Intan's probe, so it has no filters that hold. `Times`
  takes a system that is its own clock. That was tried alone and never on an Intan recording.
- A session freed by force before plan 4 has copied its signals has none, unless it is restored.

## What plan 4 needs

- `held_signal`, then the row's `problem`, `rate_hz`, `edge_ms`, `early_ms` and `Gap`; then `open_signal`.
- The file's attributes `kind`, `parameters` (the filters' and the signal's, as JSON), `filters` (each step done,
  in its order, with kind, order, corners and that it runs both ways, as JSON), `reference`, `version` (this package's),
  `software` (SpikeInterface's), `clock_method`,
  `clock_reason`, `source_rate_hz`, `rate_hz`, `scale_uv`, `edge_ms`, `early_ms`. `source_rate_hz` is the recording's.
- Each electrode's `label` and `interpolated` are in `ephys.Preprocessing.Channel`, for each band apart.
- **An NWB file must copy the samples before the session is freed.** `signals_made` waits for the signals and not for
  the file that takes them; nothing holds that yet.
- The times have a jump at each gap, so a series needs its timestamps and not a rate. An activation's part is cut by time.
