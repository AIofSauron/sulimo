# Logging and reading a run

!!! abstract "At a Glance (Live ROS 2 Stack)"
    - **Role:** Captures lossless binary telemetry (`flight.aigplog`), human-readable phase/event timelines (`events.txt`), full runtime provenance (`bundle.json`, `resolved_run.json`), and onboard H.264 video (`camera.mkv`) with an in-memory pre-roll buffer.
    - **Live ROS 2 node & C++ library:** `logger_node` (`ros2_ws/src/aigp_nodes/`) wrapping `native/logging/` (`aigp_core`).
    - **Post-flight tooling:** `./sync-drone.sh <drone> quick` / `pull`, `onboard/export_aigplog.py`, `onboard/pad_run_report.py`, and `tools/traj/plot_flight.py`.
    - **Key references:** [Tutorial 7: Reading and Analyzing Flight Logs](../tutorials/analyzing-flight-logs.md), [After Each Fast Flight](../runbooks/after-each-fast-flight.md), [Log Replay](../testing/replay.md). *(The sections below document the binary log format, pre-roll mechanics, and post-flight diagnostics.)*

Every flight `start_sequence.py` sees becomes one numbered run directory on the board:
`flight.aigplog` (every topic, on the monotonic clock), `events.txt` (the human-readable story),
`meta.json` (what the run was asked to do and which code flew it) and `camera.mkv`. Nothing is
written while disarmed. The last `--preroll-s` of records and video are kept in memory, and at
the arm the run directory opens with that pre-roll first, so the still seconds the estimator
seeds from and the preflight verdict are in the run. After the flight, `./sync-drone.sh DRONE quick RUN`
fetches the run to the laptop and exports it to CSV, and `pad_run_report.py` reads it.

!!! warning "Reading a run after a failed or crashed flight"
    Start at [Deploy and fly, "If a flight fails or crashes, check this first"](../runbooks/deploy-and-fly.md#if-a-flight-fails-or-crashes-check-this-first):
    the day-one run's map fusion (the view correlation) has never flown, and that section says how to tell it from the log and how
    to switch to the as-flown fallback.

## Where it lives

| File | Role |
|---|---|
| `onboard/seqlib/runlog.py` | `FlightLog` (the pre-roll ring, the run's open/close, `events.txt`, `meta.json`), `provenance()` (which code flew), `KeyPoller` |
| `onboard/run_dirs.py` | `NNNN_<what>` numbering that never reuses a number |
| `onboard/topic_log.py` | `AsyncTopicLogger` (the non-blocking `.aigplog` writer) and `iter_records()` (the reader) |
| `onboard/sysid_logger.py` + `sysid_logger.yaml` | the standalone flight logger; the sequence borrows its `PrerollRing`, `CameraCapture` (the camera pipeline and `camera.mkv`) and `make_run_dir` |
| `onboard/export_aigplog.py` | `flight.aigplog` to one CSV per topic, offline |
| `onboard/pad_run_report.py` | the post-flight report |
| `sync-drone.sh` | the laptop side: the fetch, the export |

`runlog.py` is a pure move out of `start_sequence.py` (2026-09-20); `provenance` came from the
v2 branch the same way.

## How it works

```mermaid
flowchart TB
    subgraph board["Board: start_sequence.py"]
        direction TB
        PUB["Poller, Estimator, laws,<br/>camera, events"] --> FL["FlightLog.publish"]
        FL -->|disarmed| RING["PrerollRing<br/>(#8209;#8209;preroll-s + 1 s)"]
        FL -->|run open| ATL["AsyncTopicLogger<br/>writer thread"]
        RING -->|at the arm: drain| ATL
        CAM["CameraCapture<br/>EncodedRing"]
        subgraph rundir["~/flightlogs/NNNN_auto/"]
            direction LR
            AIG["flight.aigplog"]
            EV["events.txt"]
            META["meta.json"]
            MKV["camera.mkv"]
        end
        ATL --> AIG
        FL --> EV
        FL -->|close| META
        CAM --> MKV
    end
    subgraph laptop["Laptop, after the run"]
        direction TB
        Q["sync-drone.sh DRONE quick RUN<br/>(no camera.mkv)"] --> CSV["export_aigplog.py<br/>csv/&lt;topic&gt;.csv"]
        CSV --> REP["pad_run_report.py"]
    end
    rundir --> Q
```

### The run directory and its number

`run_dirs.make_run_dir(base, name)` creates `base/NNNN_<name>/`. The Jetsons have no RTC: the
wall clock restarts at the same fake time every boot, so a timestamp in a name would repeat and
sort wrongly. NNNN never restarts. The last number used is kept beside the log directory (for
`~/flightlogs`, in `~/.flightlogs_counter`), so clearing logs off the board does not reuse
numbers already on the laptop; the next number is 1 + the larger of that counter and the highest
`NNNN_` entry still in the directory. Suffixes the sequence uses (`start_sequence.open_run`):

| Suffix | When |
|---|---|
| `_auto` | the pilot armed after the verdict passed: a flight the sequence may engage |
| `_manual` | the pilot armed before the verdict passed: logged, never engaged |
| `_bench` | `--bench`: props off, no pilot, the chain logged on timers |
| `_watch` | `--watch S`: the whole stack for S seconds with no pilot and no law |
| `_walk` | `--walk S`: the drone carried by hand to map the course, read-only towards the FC. Nothing starts it since 2026-12-08 ([Walk the course](../runbooks/walk-the-course.md)) |

Other tools share the counter: `fc_backup.py` writes `NNNN_fc_backup/`, and `sysid_logger.py`
its own `NNNN[_name]/`. `--runs-dir` moves the base (default `~/flightlogs`; with `--fake`,
`<repo>/fake_runs`).

### Pre-roll, opening and closing

`FlightLog` (`runlog.py`) holds every record in a `sysid_logger.PrerollRing` of `--preroll-s`
+ 1 s while no run is open, and the recent `events.txt` lines likewise. At the arm,
`open_run` calls `FlightLog.open(name, t_armed - preroll_s)`: the run directory is made, an
`AsyncTopicLogger` opened on `flight.aigplog`, the ring drained into it in time order, and the
buffered event lines written to `events.txt`. The camera's writer is attached from the same
instant. Then `logging_started` (`<run_dir>: pre-roll N records over S s`) and every PREFLIGHT
verdict is re-logged as a `verdict_at_arm` event.

The run closes `--stop-delay-s` (1.5 s) after the disarm: `logging_stopped` with the end reason,
the camera writer detached (EOS, so the `.mkv` gets its index), the topic log drained and closed,
and `meta.json` written with the logger's statistics under `log`. The console prints
`run saved: <dir> (N records, dropped {...})`.

PREFLIGHT's `logging` check requires a record in the last second and at least `--min-free-gb`
(2.0) free in the base directory.

### `flight.aigplog`

`topic_log.AsyncTopicLogger` separates producers from storage: `publish()` appends a record to a
bounded queue (16384 records) and never blocks; one writer thread serializes it. A full queue
drops the record, its per-topic sequence number leaves a gap, and the drop is counted in the
trailer. The file is self-describing: a header (`AIGPLOG\0`, version 1), a schema record per
topic, data records with a monotonic timestamp and a sequence, and a stats trailer at close.
A topic's fields are immutable after its first record. Value types are bool, int64, float64 and
text. `iter_records()` reads it back; with `on_truncated="stop"` a file cut by a power loss
yields everything before the damage and a `truncated` record.

Topics the sequence writes (from the `pub(...)` calls): `fc_imu`, `fc_attitude`, `fc_altitude`,
`fc_status`, `fc_rc`, `fc_battery` (the [Poller](fc-link.md)), `est`, `alt`, `cmd`, `hover`,
`course`, `gate`, `anchor`, `assoc`, `mapgate`, `gatehold`, `event`, and `camera_frame` from the
camera (one record per frame, capture time on the same monotonic clock). A `--walk` adds `walk_camera`
(the calibration, whole, with its hash), `walk_frame` (every processed frame) and `walk_sight` (every
sighting with its corner pixels).

### `events.txt` and the console

`FlightLog.event(kind, detail)` writes one line `<t_mono> <kind> <detail>` to `events.txt`
(while a run is open), to the `event` topic, and to the console. `--console problems` (the
default since 2026-09-22) echoes a `check` or `verdict_at_arm` line only when it FAILs or WARNs:
a course run used to echo 22 PASS lines at PREFLIGHT and 22 more at the arm, and the one FAIL sat
among them. `events.txt` and the `event` topic keep every line either way. `--console all` is the
old behaviour.

### `meta.json`

Written at close (`start_sequence.close_run`). The keys:

- `args`: every resolved option.
- `config_provenance`: where each setting came from (which yaml layer, or the command line).
- `params_snapshot`: every key of `flight_client/params.yaml` with its value and the file that
  set it; `params_provenance`: the keys some layer changed. These replaced the prefix-filtered
  `env_snapshot` on 2026-09-24 ([Parameters](../configuration/params.md)).
- `provenance`: which code flew. `runlog.provenance()` records the git tree hash, HEAD, branch,
  a dirty flag, and the sha256 and mtime of every `flight_client/_*.so`. It exists because the
  2026-09-19 night's logs were impossible at every commit (a mixed tree after two half-landed
  pushes), and seven flights were invalidated by it. The console prints it once per session as
  `code: tree ... ; native ...`, or `tree UNKNOWN (...)` on a board with no git checkout.
- `verdict`, `engaged`, `handback`, `killed`, `land_reason`, `end_reason`, `armed_s`.
- `boxes`, `have_baro`, `override_config`, `camera_pitch`.
- `video`: frames, pre-roll frames, errors, bytes and `t0_mono_s` (file time + `t0_mono_s` =
  capture time).
- `poller` (`ticks`, `timeouts`, `imu`), `estimator_predict_max_ms`, `log` (the topic logger's
  statistics: accepted, written, dropped per topic, queue high water, topics and their fields).

### `camera.mkv`

The camera is `sysid_logger.CameraCapture`, started by `start_sequence._start_camera` with the
`camera:` section of `sysid_logger.yaml` (then `--camera-fps`, and the detector tap when
`--gate-source camera`). It captures and encodes continuously from start-up into an
`EncodedRing`; while a run is open, a `VideoWriter` muxes the frames into `camera.mkv`, starting
from the keyframe at or before the pre-roll start so the file decodes from its first frame. A
camera failure is logged as `camera_failed` / `camera_error` and never stops the flight log.
`--camera off` runs without it, `--camera test` uses `videotestsrc`. Vision itself is on
[Vision](vision.md).

### The logging in C++ (`--native-log on`, `--native-cam on`)

Stage 5 of [the C++ port](cpp-port-and-ros2.md#stage-5-in-steps) (2026-10-02); off, the default,
is what flew.

| Switch | C++ | Python face | In place of |
|---|---|---|---|
| `--native-log on` | `native/logging` (`_log_native`, `native/build.sh logging`): the pre-roll ring, the `.aigplog` sink and its writer thread, the run directory's number, `events.txt` | `seqlib.native_log.NativeFlightLog` | `seqlib.runlog.FlightLog`, `topic_log.AsyncTopicLogger`, `sysid_logger.PrerollRing`, `run_dirs.make_run_dir` |
| `--native-cam on` | `native/camera` and `native/recording` (`_camera_native`, `native/build.sh camera`; needs GStreamer's development files): the pipeline, the frame stamps, the tap, the encoded ring, `camera.mkv` | `seqlib.native_cam.NativeCameraCapture` | `sysid_logger.CameraCapture`, `EncodedRing`, `VideoWriter` |

The file format is unchanged, so `export_aigplog.py`, `pad_run_report.py` and every reader of
`flight.aigplog` read both. Each topic's schema is declared once, in `native/logging/topics.hpp`
(`seqlib.native_log.declared_topics()` returns the table). The session refuses to start when a
switch is on and its module is not built. What stays Python, and what has not been verified
(the Argus pipeline: no board), is on the port's page.

### `sysid_logger.py` on its own

The standalone logger for manual (RC) flights: read-only towards the FC (it never sends
`MSP_SET_RAW_RC`), settings from `sysid_logger.yaml` (link, output, poll rates, streams,
camera). With `--armed-only` it makes one run per flight with pre-roll, as the sequence does. Its
runs also carry `meta.yaml`, `summary.md` and `blackbox_pairing.md`. One process owns the MSP port
and the camera, so the logger service is stopped (`sudo ~/target/autolog.sh stop`) before any launch.
Its defaults record every stream the airframe has (2026-11-25). For a piloted flight the one command is `manual_flight.py`:
`--armed-only` with the flight's camera (`sysid_logger.flight_camera`, the ROS 2 bundle's `vision.camera`), checks before it
waits for the arm, a summary after each flight, and the code, the saved FC dump and the calibration copied into each run.

### On the laptop

```text
board   ~/flightlogs/NNNN_auto/            the run, whole, video included
laptop  $LOGS_ROOT/<drone>/NNNN_auto/      ./sync-drone.sh DRONE pull: every run, videos too
        $LOGS_ROOT/quick/<drone>/NNNN_auto/  ./sync-drone.sh DRONE quick RUN: one run, no .mkv
        $LOGS_ROOT/<drone>/console.log     the logger service's ~/.sysid_logger/console.log
```

`LOGS_ROOT` is `flightlogs:` in `local.yaml` if that key is set (or `sync-drone.sh --flightlogs
DIR`), else `~/Documents/AI Grand Prix/flightlogs` (`sync-drone.sh`; no environment
variable since 2026-10-02). A run is fetched by hand (the launcher `./run`, which fetched it when the
sequence ended, was removed on 2026-12-08):

- `sync-drone.sh DRONE quick RUN`: the run without `camera.mkv`, a few
  MB, into `quick/<drone>/`. Deliberately not beside the pulled runs: without rsync a pull skips
  a run folder that already exists locally, so a quick copy there would cost the video for good;
- `sync-drone.sh DRONE pull`: every run, videos too.

Both fetches export every run that has a `flight.aigplog` and no `csv/` with
`export_aigplog.py` (errors in `csv-export.err`). `pad_run_report.py RUN_DIR` then reads the
laptop copy.

### Reading a run

`export_aigplog.py flight.aigplog [--out DIR]` writes `csv/<topic>.csv` beside the log, columns
`timestamp_ns, t_mono_s, sequence` then the topic's fields, and says whether the trailer was
there. `pad_run_report.py RUN_DIR` (on the board as `~/target/pad_run_report.py`, or on the
laptop) exports first if `csv/` is missing, then prints: the filtered `events.txt` story, the
gate latch, sightings by method and the detector's `det_ms`, the anchor, the phases and height
from `cmd`, the circle, the map fusion (`assoc`), the course (`course`, `mapgate`: map fixes by
gate) and the gate hold's error and demand. For time series, the CSVs are the interface.

## Options and parameters that shape it

| Option (`autonomy.yaml` key) | Default | Effect |
|---|---|---|
| `--preroll-s` (`preroll_s`) | 10.0 | seconds of records and video kept before the arm |
| `--stop-delay-s` | 1.5 | the run closes this long after the disarm |
| `--runs-dir` | `~/flightlogs` (`--fake`: `<repo>/fake_runs`) | the base for `NNNN_<what>/` |
| `--min-free-gb` | 2.0 | PREFLIGHT's `logging` check |
| `--console` | `problems` | which check lines reach the console |
| `--camera` | `on` | `on`, `off`, `test` |
| `--bench`, `--watch S` | off | `_bench` and `_watch` runs |
| `flightlogs:` in `local.yaml` (laptop), `sync-drone.sh --flightlogs DIR` | `~/Documents/AI Grand Prix/flightlogs` | the laptop's log root; an environment variable until 2026-10-02 ([Parameters](../configuration/params.md)) |

## What flew on 0185

Gollum run 0185 (2026-09-22) was launched by `./run gollum course --config gollum_full --fly` (the Python launcher, removed 2026-12-08).
Its run folder is on the laptop at `flightlogs/gollum/0185_auto/`: `camera.mkv` (165 MB),
`flight.aigplog`, `events.txt` and the CSV export (`course.csv`, `est.csv`, `mapgate.csv`, ...).
It has **no `meta.json`**, so its `config_provenance` is not available; the configuration is
reconstructed from the console `run_console_20260922_122851.log`
([Provenance](../history/provenance.md)). The console printed `tree UNKNOWN`: the board's
tree is not a git checkout, so `provenance()` could name the native modules' hashes but not the
Python. Pre-roll was 10 s (`autonomy.yaml` `preroll_s`).

!!! note "Documentation roadmap"
    - The field list of each topic (`est`, `cmd`, `course`, `gate`, `assoc`, `mapgate`, ...), from
      a real run's `meta.json` `log.topics`.
    - A worked reading of one `pad_run_report.py` output.
    - `sync-drone.sh DRONE quick` with no RUN picks the newest `_auto|_manual|_bench`: a `_watch` run has to be named.
    - `FlightLog` opens `AsyncTopicLogger` with its defaults (flush 1 s, fsync 5 s), not the
      `sysid_logger.yaml` values (fsync 2 s); what a pulled battery can lose.
    - `sysid_logger.py`'s docstring and `sysid_logger.yaml` still describe timestamped run
      directories and a 100 Hz serial task; the code numbers them `NNNN[_name]` and Gollum runs
      at 2000 Hz.
    - Camera timestamps and the `camera_stamps.py` mapping from file time to capture time.
