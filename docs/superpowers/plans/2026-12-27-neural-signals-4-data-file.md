# Neural Signals 4: The Data File — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** an activation's NWB file holds each probe's LFP and MUA for its blocks, says for each what was done to it or why it is
not there, and gives any stretch of it without loading the rest.

**Architecture:** `nwb/signals.py` cuts each held `ephys.Signal` to the activation's blocks and streams it into the file. Two
tables beside the series carry the reasons and the gaps. The reader gets a layout 8 branch and one new call, `read_signal`.
The long computations move to a process of their own, so that landing and publishing never wait for them.

**Tech Stack:** Python 3.13, pynwb 4.x, h5py, DataJoint 2.3 / MySQL, pytest. No new dependency.

**Spec:** `docs/superpowers/specs/2026-12-25-neural-signals-design.md`, sections 5 and 9; the reader's rules in
`docs/superpowers/specs/2026-12-08-nwb-reader-design.md`. Follows plan 3 (`docs/handoffs/2026-12-26-lfp-and-mua.md`).

## Global Constraints

- **Layout 8.** Layouts 1 to 7 and their frozen files are not touched. `docs/fixtures/nwb` stays under 25 MiB in all.
- **Never whole in memory.** A file of 8 hours and four probes is about 75 GB. Building, checking, publishing, correcting and
  reading it each stay under 2 GB. Every place that reads a whole dataset today is found and changed in Task 1.
- Times are the file's session time, float64, one for each sample. No sample is made up for a gap.
- Stored as int16 with one conversion for a series; ElectricalSeries hold volts, and our reader gives microvolts.
- A reason is a code, with words in a second field. No path, person's or machine's name in either.
- A file without signals is still a good file. A signal's `problem` never holds or refuses one; a job that a machine's fault
  stopped does hold it, as every other table's does.
- **wl-xcon gets the format and the test file before the merge** (its answers of 2026-12-26 are in the design, section 9).

## Review Focus

- A signal cut exactly at a block's edge; two blocks in one segment; a block across two segments; a block with no sample.
- Two segments of one probe whose stored steps differ, or whose sites differ.
- Two insertions of one probe; a probe with no insertion; two probes with the same site numbers: never a signal on the wrong
  electrode row.
- A disk that fills while 75 GB are written: no `.partial` left, nothing published.
- The same activation built twice gives the same checksums.

---

### Task 1: Big files through every step

**Files:** Modify `wl_xsavefile/nwb/checksums.py`, and whatever else the search below finds; test `tests/nwb/test_big_datasets.py`.

**Interfaces — produces:** `dataset_checksums` with unchanged results, hashing numeric datasets in blocks of rows.

- [ ] List every place that opens a published or built `.nwb` (`git grep -n "h5py.File\|NWBHDF5IO\|\[()\]\|\[:\]"`): checksums,
  inspection, publishing, the correction of a subject's details, the lab's annotated copy, archive and tape. Write in the
  handoff what each does with a dataset of 20 GB.
- [ ] Failing test: a file with one int16 dataset of 1.5 GB (chunked, compressible) goes through each of them in a child process whose
  peak memory stays under 600 MB; and its checksum equals the one of today's code on a small dataset of each kind.
- [ ] Implement, pass, commit `perf(nwb): a large dataset is never read whole`.

### Task 2: What goes into the file

**Files:** Create `wl_xsavefile/nwb/signals.py`; modify `wl_xsavefile/nwb/gather.py`; tests `tests/nwb/test_signal_cut.py`,
`tests/schema/test_nwb_signals.py`.

**Interfaces — produces:**
- `gather.Gathered.signals: list[SignalPart]`, one for each probe of the file and kind, in the order of `Gathered.probes`.
- `SignalPart(kind, probe, state, reason, electrodes, pieces, gaps, scale_uv, n_samples, rate_hz, edge_ms, early_ms, filters,
  clock_method, clock_reason)`; `pieces` names a signal file and a slice, and opens nothing until it is written.
- `state`, one of: `present`; `failed` (a `problem`; its words, made safe, in `reason`); `no_samples` (the blocks hold none);
  `sites_differ` (segments of one probe with other sites); `not_placed` (no insertion, so no filters hold); `stimulated`.
- `cut(times, blocks: BlockSet) -> list[slice]`, half-open as `BlockSet.contains`.
- `readiness` waits for `ephys.Signal` as for `ephys.ProbeClock`.

Segments of one probe share one stored step, the largest of theirs. A segment with a finer one is rounded to it, which costs at
most half of that step.

- [ ] Failing tests: `cut` at both edges, across blocks and with none; each state from a landed session; the electrodes' order is the
  signal's own and maps to the right row for two probes on mixed banks with swapped insertions; readiness names `Signal`.
- [ ] Implement, pass, commit `feat(nwb): which stretch of which signal a file gets, or why none`.

### Task 3: Layout 8

**Files:** Modify `wl_xsavefile/nwb/layout.py`, `wl_xsavefile/nwb/build.py`, `wl_xsavefile/nwb/probes.py`, `wl_xsavefile/nwb/signals.py`,
`wl_xsavefile/nwb/describe.py`; create `docs/fixtures/nwb/layout-8.json`; tests `tests/nwb/test_signals_written.py`,
`tests/schema/test_nwb_layout.py`.

**What the file has:**

| Path | What |
|---|---|
| `/processing/ecephys/LFP/<group>` | ElectricalSeries, `<group>` the probe's electrode group; `timestamps`, `electrodes`, `conversion`, `filtering` in words |
| `/processing/ecephys/MUA_<group>` | ElectricalSeries, the same; its description says that it is an envelope and never a spike count |
| `/processing/wl_xsavefile/neural_signals` | A row for each probe and kind, present or not: `group`, `signal`, `state`, `reason`, `series` (path or empty), `sampling_rate_hz`, `edge_ms`, `early_ms`, `filters` (JSON: kind, order, corners, both ways, in order), `reference`, `clock`, `clock_reason` |
| `/processing/wl_xsavefile/neural_signal_gaps` | `group`, `signal`, `start_s`, `stop_s`, `why`: `not_recorded` or `between_segments` |
| `/general/extracellular_ephys/electrodes` | four more columns: `lfp_label`, `lfp_interpolated`, `mua_label`, `mua_interpolated`; the label empty where none was made |

A session that recorded no probe has an empty `neural_signals`. The column descriptions carry the design's sentences on the clock,
the edges, and that an onset finer than `early_ms` needs the spikes or the raw data.

- [ ] Failing tests: values equal the signal files' to half a step and times exactly; the file opens in pynwb and passes the
  inspector with no critical finding; chunks of about 1 s by 32 channels, gzip 4 with shuffled bytes; building 600 MB of signal stays
  under 1 GB of memory; two builds give equal checksums; every other table of the file is as in layout 7.
- [ ] Implement with a chunk iterator, pass, commit `feat(nwb): layout 8, each probe's LFP and MUA`.

### Task 4: Reading it

**Files:** Create `wl_xsavefile/nwb/read_layouts/v8.py`; modify `wl_xsavefile/nwb/read.py`; tests `tests/nwb/test_read_signals.py`; frozen
`docs/fixtures/nwb/v8/`, `tests/schema/frozen_cases.py`, `docs/fixtures/nwb/README.md`.

**Interfaces — produces:**
- `NwbSession.signals: dict[tuple[str, str], SignalInfo]`, keyed by (group, "lfp" or "mua"), without samples. `SignalInfo` has the
  row of `neural_signals`, `n_samples`, `gaps` and the electrodes' rows with their labels.
- `NwbSession.signals_state`: `older_layout` for layouts 1 to 7, `no_probe`, or `listed`.
- `read_signal(path, group, signal, channels=None, start_s=None, stop_s=None) -> SignalSamples(times, values, electrodes, gaps,
  layout)`: values in float32 µV, `[start_s, stop_s)`; it raises `SignalAbsent` with `state` and `reason` where there is none. The
  times are searched on disk and never loaded whole.

- [ ] Failing tests: a stretch across a gap; channels in the order asked for; an unknown group; each state; 1 s out of an hour reads under
  20 MB and takes under 0.5 s; layouts 1 to 7 answer `older_layout`, and every older frozen file reads as before.
- [ ] Freeze v8 under 4 MB: case `signals` with two probes, one dead channel interpolated and one that could not be, a gap, and two
  activations, the second with its signals failed. Rebuild it in the Linux container.
- [ ] Commit `feat(nwb): read a stretch of LFP or MUA`.

### Task 5: The listing and the corrected documents

**Files:** Modify `wl_xsavefile/listing/`, `docs/schemas/session_listing.json`, `docs/pending-wl-works-amendments.md`,
`docs/hardware-checks.md`; tests in `tests/listing/`.

- [ ] Each probe of a segment gains `lfp` and `mua`: `made`, `failed`, `waiting` or `not_placed`, never the reason's words. The schema
  only gains keys. Failing test, implement, commit `feat(listing): whether a probe's LFP and MUA are made`.
- [ ] A hardware-checks row for the first real recording: LFP and MUA beside SpikeGLX's own view; 50 Hz; a visual response's
  onset against the spikes'.

### Task 6: Long work in a process of its own

**Files:** Modify `wl_xsavefile/daemon.py`, `wl_xsavefile/cli/main.py`, `docs/ops/`, `wl.yaml` if it names the services; tests
`tests/schema/test_daemon.py`, `tests/cli/`.

`ProbeClock`, `Preprocessing` and `Signal` read whole raw files, for hours. A pass that makes them holds up landing, the kiosk and
publishing. So `wlxsf daemon --only signals` makes these three, and `--only rest` everything else; with neither, one process does
all, as today. The two share the job tables, so no key is made twice.

- [ ] Failing tests: with a signal that takes long, a session that lands meanwhile is ingested by the other process; scratch that is
  being read is not freed; the lock that keeps two daemons apart is held for each part; two of the same part are refused; the
  report says when either has not run.
- [ ] Implement, commit `feat(daemon): the long computations run beside the rest`.

### Task 8: Replace a file whose signals were made since

Not built, and not part of this branch's merge. Design section 5: a signal that failed when a file was written, and is made later,
has the file replaced as a correction is. Today only a replacement (`supersedes_activation_id`) does that.

- [ ] A written file is stale when a signal it lacks (`failed`, or a part of a `partial`) is held as made now. The correction stage
  builds it again and puts it in the old one's place, by the same history and the same notice in `GET /nwb`.
- [ ] Failing tests: a signal that failed and is made later; one that still fails, which changes nothing; a freed session, whose
  file stays; a published file, whose shares are replaced and whose old copy is kept as a correction keeps it.

### Task 7: Whole branch

- [ ] One hour of two probes on real disk: time and memory of building, checking and publishing the file, in the handoff.
- [ ] The suite once in one process (a draft pull request); the reference-gated eye tests; the frozen rebuild in the Linux container.
- [ ] A fresh reviewer; the format and v8's files to wl-xcon, and its answer; the merge by the standing approval; tell wl.works
  the new listing keys.
