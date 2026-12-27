# The daemon: two services that must both run

**State, 2026-12-27:** built and tested with two real processes on one computer. It has not run on the server.

`wlxsf daemon` does what there is to do and ends. A timer starts it again. Its work is in two parts, each a service of
its own, because the LFP and the MUA of one session take hours and nothing else should wait for them:

| Service | What it does | A pass takes |
|---|---|---|
| `wlxsf daemon --only rest …` | Everything but the next: timing, events, eyes, probes, the listing, NWB files, the archive, freeing, behaviour | Minutes, or hours: the archive of eight hours of four probes takes about six |
| `wlxsf daemon --only signals` | Each probe's clock and bad channels, and its LFP and MUA | Nothing to do: seconds. Four probes: about 1.4 times the recording |

**Both must run.** Without `signals` no session gets an LFP or a MUA, and none is freed from scratch by itself. Without
`rest` nothing that lands is processed. `wlxsf daemon` with no `--only` does both, one after the other, as before.
Don't use it beside the two services: it is refused while either runs, and keeps both from starting while it runs.

## Setting them up

Put these four files in `/etc/systemd/system/`. The paths are examples.

`wlxsf-rest.service`:

```ini
[Unit]
Description=wl-xsavefile, everything but the neural signals
After=network-online.target
Wants=network-online.target

[Service]
Type=oneshot
User=wlxsf
WorkingDirectory=/opt/wlxsf
ExecStart=/opt/wlxsf/venv/bin/wlxsf daemon --only rest --nas-root /mnt/nas --host NAS --share SHARE --nwb-root /srv/nwb
```

`wlxsf-signals.service` is the same but for two lines. It takes no option of the other part, and says so if given one:

```ini
Description=wl-xsavefile, the neural signals
ExecStart=/opt/wlxsf/venv/bin/wlxsf daemon --only signals
```

`wlxsf-rest.timer`, and `wlxsf-signals.timer` with the other name in it:

```ini
[Unit]
Description=Start wlxsf-rest every quarter of an hour

[Timer]
OnBootSec=2min
OnUnitInactiveSec=15min

[Install]
WantedBy=timers.target
```

Then `systemctl daemon-reload` and `systemctl enable --now wlxsf-rest.timer wlxsf-signals.timer`. Both need the
DataJoint settings that the [responder](lab-host-protocol.md) has. `wlxsf ingest`, which finds what has landed, is a
command of its own and needs a timer too.

- **Both run on the same computer, the one that scratch is a disk of.** What keeps a session from being freed while it is
  read is a lock on its folder, and a network share may not pass that on.
- If they run in containers, give both the same process space (`--pid=host`) and the host's name. Otherwise neither can
  see that the other's process is gone. The job is then left alone and waits a day.
- **MySQL runs in UTC** (`default-time-zone = '+00:00'` in its settings). DataJoint stores in the server's own time when a
  job was begun. In local time an hour comes twice when summer time ends, and a job of that hour would seem an hour
  older or younger than it is.
- `Type=oneshot` has no time limit. Don't set `TimeoutStartSec`.

## How to see that they run

The daily report has a section "The daemon's two parts", and `GET /health` has `daemon_rest` and `daemon_signals`, which
wl.works shows. A pass writes a sign of life each minute, however long the step it is at. It is a fault when a part:

| Fault | Limit | It usually means |
|---|---|---|
| has never run | | Its timer was not enabled |
| gives no sign of life | 2 hours | The timer stopped, or the process hangs or cannot reach the database |
| gives one from the future | 10 minutes | This computer's clock is wrong, or that of the one that asks |
| gets no further with archiving, freeing or leaving the NAS | 2 hours | It hangs, as on a share that does not answer. These steps count each piece they read or write, so they may take as long as they need |
| is at one session's NWB file | 36 hours | It hangs. This step doesn't count what it does |
| is at any other step | 12 hours | It hangs. The longest known, one probe's MUA, takes four hours for a recording of twelve |
| has come to the end of no pass | 3 days | It is killed each time, as for want of memory, or it has more to do than it can |

`journalctl -u wlxsf-signals` has what each pass printed. "refusing to run: another wlxsf daemon is at the signals
already" is no fault: someone started it by hand. "stopped before its end: the database connection broke" is none either,
if it is rare: another pass had begun by the time it was back, so this one ended at its next step and left the work to
that one.

## Stopping and starting

- `systemctl stop wlxsf-signals.timer wlxsf-signals.service`, and the same for `rest`. It is safe at any moment. What it
  was at is begun again by the next pass, from the start: a signal that was half made is lost.
- After a crash, a kill or a restart of the server nothing needs to be done. The next pass of a part finds the jobs whose
  process is gone, and runs them again. Its output counts them: "jobs of ended processes put back".
- A new version: stop both, install, run the migrations if there are any, start both.

## What a person does by hand

- **Freeing** (`wlxsf reclaim`) is refused while a signal is made of that session, and while `rest` runs, which may be
  reading it. Try again when the pass has ended, or stop the service named. It is also refused at the last moment if its
  database connection broke during the proof and `rest` began meanwhile. `--auto-reclaim` passes over a session that is
  being read, and frees it in a later pass.
- **Restoring** (`wlxsf rehydrate`) may be done at any time. Its signals are made again by the next pass of `signals`.
- **Correcting a probe's place** may be done at any time. A signal of the old place that is being made is thrown away, and
  the next pass makes the new one.
- **Deleting a session** has no command. Stop both services first. Then delete its row in `Session` with DataJoint, its
  folder on scratch, and the folder of its signals beside that, `.<session>.signals`. With `signals` running, a signal
  that was being made gets no row, but its file may stay in that folder, and nothing removes it.
