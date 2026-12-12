# The replay driver and the regression baseline

Stage 0 of [the C++ port](../architecture/cpp-port-and-ros2.md) (2026-09-26, branch `ros2-port`).
The port has to be proven not to change what the stack computes, and there is no drone to fly it
on. So the Python that flew Gollum 0185 is run again, on the laptop, in a way that computes exactly
the same thing every time, and what it computes is kept as the **baseline**: every later stage has
to reproduce it (within the tolerance tiers of the design page).

| File | Role |
|---|---|
| `tools/replay/vclock.py` | the virtual clock: time moves only when the sequence sleeps |
| `tools/replay/harness.py` | the board's threads as tasks on that clock; the recorded run as the FC and the camera |
| `tools/replay/cases.yaml` | the cases: the 0185 replay and fourteen fake flights, four of them with injected faults |
| `tools/replay/golden.py` | a session's output as canonical files, and their comparison |
| `tools/replay/video_offset.py` | measures which camera frame a run's `camera.mkv` begins at |
| `tools/replay/rebuild_meta.py` | writes the `meta.json` a run that never closed did not get |
| `tools/replay/run.py` | `one`, `baseline`, `check`, `list`; `--frames-fed` records the frames the replay fed its detector; `one replay CASE --sightings FILE` takes the detector's output from a file |
| `tools/replay/v1pv2_frames.py` | the flown V1pV2 detector on a run's video, every candidate per frame, joined to a replay's map fusion (below) |
| `tools/replay/first_frame_search.py` | a meta-less run's `video.first_frame`, measured against its own sightings (below) |
| `regression/baseline/<case>/` | the flown stack's output, one directory per case: the reference every stage is held to |
| `onboard/test_replay_baseline.py` | the check, as a test |

## Why a virtual clock

`start_sequence.py` is threads on the wall clock: the MSP poller, the RC stream, the stall guard,
the gate feeder and its detector process, the 50 Hz control loop. Run twice on the same inputs,
they interleave differently and the numbers differ in the last bits by the first second and by
metres a minute later. A diff between the Python and a C++ module would then mean nothing.

`vclock.py` replaces `time.monotonic`, `time.monotonic_ns` and `time.sleep` for callers in the
flight code only (`onboard/`, `flight_client/`); the standard library keeps the real clock, so
queue and process timeouts still work. `harness.py` turns each board thread into a task on that
clock: the main thread's `time.sleep(dt)` runs every task due within `dt` in time order, with the
clock set to each task's own time. One thread, one order, the same every run.

| Board thread | Replaced by | What stays the flight code's own |
|---|---|---|
| `fc-poll` | `ReplayPoller` (the log's records at their times) / `VirtualPoller` (fakes: one request a millisecond) | `Poller._pick`, `Poller._handle`: the decode, the `fc_*` topics, the estimator callbacks |
| `msp-rc-tx` | `VirtualTransmitter`: one task per frame | `RCTransmitter.set_control`, the stale timeout and clamp (the loop body is copied) |
| `stall-guard` | a task every 50 ms | the loop body (copied) |
| `gate-feeder` | `ReplayGateSource`: "the newest frame when the worker is free" on the clock | the worker process itself (`vision_proc`, spawned as on the board) |
| GStreamer camera | `ReplayCamera`: the frame stamps; no recording | — |

Nothing in `onboard/` or `flight_client/` was changed for this.

## The cases

**`gollum_0185`**, the replay. `flight.aigplog` gives the FC's six streams, re-encoded as the MSP
replies they were decoded from (every logged value is an exact integer ratio, so decoding gives it
back bit for bit) and handed to the real `Poller._handle` at their logged times. `camera.mkv` gives
the frames, file frame k being camera frame k + 30 (below), scaled to the
960 px tap bilinearly as `tools/detector_equiv.py` does. The command line is the drone and the
profile, which is what 0185 flew since the defaults were made the flown ones
([Provenance](../history/provenance.md)); `--native-cuda allow` because the regression machine has
no CUDA toolkit (the dense stage is integer-exact against the CPU path, `native/build.sh`). What
the log does not carry about the FC (the mode ids, the rate profile, the sensor flags, the PID
profile) is in `cases.yaml`, each value with its source.

The recording is the plant: the replay's commands go nowhere, and the drone moves as it moved on
0185. Because the replay computes what the flight computed, the sequence follows the recording
through the whole course:

| | Flight 0185 | Replay |
|---|---|---|
| READY / arm seen / engage | 96.4 / 101.4 / 104.4 s | 97.1 / 101.1 / 104.4 s |
| camera pitch measured on the pad | +3.47 deg | +3.49 deg |
| start pose from gate 1 | N -0.72 E 0.71 D -0.10, -1 deg | N -0.72 E 0.68 D -0.10, -1 deg |
| liftoff | 107.387 s | 107.405 s |
| HOVER, COURSE | 113.657, 117.696 s | 113.665, 117.685 s |
| yaw handoffs | gates 1 to 6 at 124.1, 130.5, 138.0, 146.4, 152.2 s ... | 124.0, 130.4, 137.9, 146.4, 152.1 s ... |
| estimated position | | within 0.5-7 cm of the flight's every 8 s from 105 to 257 s (0.21 m at 185 s) |

The one handoff that differs is the flip-flop between gates 6 and 7 at 161-163 s, a borderline
decision the flight made four times and the replay twice. At 255.9 s the video file ends (camera
frame 4994; the log runs to 271 s), the replay flies blind, and 9 s later the corridor lands it
where the flight flew on.

**The video's first frame.** 0185 had no `meta.json`, whose `video.first_frame` names the camera
frame the file begins at. The run never closed: `events.txt` stops at 245.7 s in a run of zero
bytes, `flight.aigplog` has no trailer and `camera.mkv` is cut mid-cluster, so `close_run` never
wrote one. Snapping the file's timestamps to the `camera_frame` stamps does not
settle it: frames are 33 ms apart and a whole-frame offset snaps as well as the right one. It was
measured on the pictures instead: gate 1's elevation from the replay's detector against the
flight's own (`mapgate`) over camera frames 480-1400 agrees to 0.021 deg rms at an offset of 30
frames, and to no better than 0.15 deg at any other offset within +-80. Thirty is also where
0092's file began, and the file's 4965 frames then end at camera frame 4994.

So that it cannot happen again:

- `run.py` takes `video.first_frame` from the run's `meta.json`, and refuses to start when no
  `meta.json` says it, or when `cases.yaml` says something else. It never assumes 0.
- `tools/replay/video_offset.py RUN REPLAY_OUT --trial N` measures the offset: replay the run with
  a trial offset, and it finds the shift at which the replay's gate sightings line up with the
  flight's own `mapgate`. On 0185 it gives 30 from a trial of 0 (0.150 deg rms; next best 0.316)
  and confirms it from a trial of 30 (0.020 deg; next best 0.274).
- `tools/replay/rebuild_meta.py RUN --first-frame N --evidence "..." [--config-args "..."] --write`
  writes the `meta.json` a run never got, in `close_run`'s shape, from the run itself: the video
  block (frames, first frame, `t0_mono_s`, pre-roll frames), the verdict, the engage, the
  barometer, the override check and the camera pitch from `events.txt`, and the configuration
  from `--print-config` on this tree. Every reconstructed field names its source under
  `_reconstructed`; what the run cannot tell (the end of the flight, the poller's counters, the
  code that flew) is null. It refuses to replace a `meta.json` that is not empty. 0185's was
  written with it on 2026-09-26, with the measurement above as the evidence.

With the offset wrongly 0, as first set, the replay fed the detector each picture one second
before it was taken. On the pad that moved the camera pitch to +3.71 deg (frames of the spinning-up
motors levelled with the wrong attitude) and the height to 0.17 m, over `--liftoff-m` 0.15: the
estimator latched liftoff a second early, drifted, and the corridor landed the replay the moment
COURSE began. The pixels themselves were never the difference: on the right frames the H.264 file
and the flight's raw frames give the same gate to 0.02 deg.

Three things make the replay differ from the flight on purpose, all to make it repeatable:

- **the detector's timing is a model.** The worker starts 483 ms after the gate source is made
  (0185's own events: 104.485 to 104.968 s); when free it takes the newest frame, as on the board,
  and the result comes back a fixed 23 ms later, the median `det_ms` of 0185. So the replay's
  detector sees close to the frames the flight's did, not exactly those.
- **the budgets are off**: `DET_V2_BUDGET_MS`, `DET_V2_OBSERVE_BUDGET_MS`, `VIS_OBSERVE_BUDGET_MS`
  at 0, or the detector's output depends on the machine's speed.
- **the machine's durations read 0**: `offer_ms` and `estimator_predict_max_ms` are measured on the
  virtual clock; `det_ms` is the model's 23.


**The fake flights** are `start_sequence.py --fake` with scenarios from
`onboard/test_start_sequence.py`, chosen for what 0185 never did: `normal`, `handback`,
`disarm_mid`, `manual`, `tilt`, `bad_mask` (never ready), `course_gates12`, `course_hold`,
`course_lost_land`, `handback_reengage_course`. The fake FC's sensor noise draws from numpy's
global generator, seeded 0 per case. `--native eskf`: the C++ filter 0185 flew. Until
2026-09-26 the fakes ran `--native off`, the Python ESKF; switching them moved no number, only
the PREFLIGHT line `native modules` (two event rows, the pre-roll's record count, one verdict
entry), and the fakes' baseline was rewritten for it. They have no detector, so not `both`. `--max-session-s` is left as given; the timer `main()` arms with it runs on the
virtual clock, so the resolved configuration and its provenance are the command line's own.

Since 2026-11-17 no drone is guessed (`5378402d`), and every fake case stopped at startup on "no drone is named" until
`fake_common` named `--drone bilbo`: the calibration the baseline was made with, a laptop's default until that day. The
fakes' baseline was rewritten on 2026-11-23 for that line and for the 2026-11-18 decisions (`13d37266`, `8c9cba1f`): the
battery check's and the lost-track line's wording in every case, `link_loss`, `link_silent` and `stall_guard` as the table
below says, and the first baseline of `set_control_error`, `telemetry_stall_1s` and `telemetry_gap_6s` (17 fake cases,
`SAME` on a second run, and again on 2026-11-24 on `main` at `7297799b`). `gollum_0185`'s was not rewritten: its recording was not
on that machine, and its baseline predates 2026-11-17, so it is checked, read and rewritten where the flight logs are.

**The fakes' baseline is out of date since 2026-12-07**: PREFLIGHT lost a 1.5 s wait, so every later record moves, and `attitude_gap_6s`
has no baseline. With only that wait put back the 17 records were the old code's byte for byte, but for one reworded message. It was not
rewritten: the machine it was checked on differs from the baseline in the last bits with the old code too.

**Injected faults.** Eight cases add what the fakes cannot do on their own, declared per case
under `faults:` and injected on the clock when the sequence has been `after_s` in `phase`
(`harness.install_faults`; each logs a `fault` event, so the baseline shows where it came in):

| Case | Fault | What the sequence does |
|---|---|---|
| `link_loss` | the FC link raises `OSError` 0.3 s into HOVER | since 2026-11-18 no land and no kill, the link down for good: the poller counts the errors and retries, the sequence raises a rate-limited ERROR and holds level at the hover throttle to the end of the case (until then: KILL "serial link lost", the run closed 1.5 s later, below) |
| `set_control_error` | the transmitter's `set_control` raises for 2 s, 0.3 s into HOVER | counted and reported (rate-limited ERROR), never a kill; the transmitter holds the last frame |
| `link_silent` | every request times out for 3 s, 0.3 s into HOVER | since 2026-11-18 no land and no kill: level hold at the hover throttle from 0.5 s of stale telemetry, ERROR every 2 s, the hover law again when the replies are back (until then: LAND at 0.51 s, KILL at 2.0 s) |
| `telemetry_stall_1s`, `telemetry_gap_6s` | 1 s of silence, and a 6 s link loss that reconnects, in COURSE | level hold at the hover throttle, "telemetry back", the course resumes; `onboard/test_telemetry_stall.py` checks them on the Python and the C++ sequencer |
| `attitude_gap_6s` | only the attitude replies stop for 6 s, in COURSE (added 2026-12-07) | level hold as above, but the IMU is fresh, so the corridor and the fences are still judged and a real breach lands; `onboard/test_telemetry_stall.py` checks it |
| `stall_guard` | the control loop blocks 1.5 s, 0.3 s into HOVER | the stall guard streams its level frame at the last commanded throttle 0.52 s in; the flight lands and closes |
| `kill_course` | the operator's kill key 2 s into COURSE | KILL, closes on the disarm |

!!! note "A run that lost its FC link never closed (found and fixed 2026-09-26)"
    After `serial link lost` the sequence goes to WAIT_CLOSE, which closed the run only once
    `armed` read false. With the link dead, `armed` is the last status it delivered: armed, for
    ever, and `stop_requested` (`--max-session-s`, SIGINT) does nothing in WAIT_CLOSE. So
    the process ran until it was killed from outside and the run was never closed: no `meta.json`,
    and whatever the writers had not flushed was lost. That is how 0185's record ended too (no
    `meta.json`, `events.txt` and `camera.mkv` cut off), though its files do not say whether the
    link or the power went first. Now WAIT_CLOSE ignores the stale `armed` once the poller has
    failed, and the run closes `--stop-delay-s` (1.5 s) after the loss, `meta.json` written with
    the reason; the process exits 2. `link_loss` flies it; its `end_s: 25` stays as a guard.

**The fake-flight test on the virtual clock.** `python3 onboard/test_start_sequence.py
--virtual-clock` flies every scenario through `run.py argv` (any `--fake` command
line on the virtual clock) and applies the test's own assertions, so they judge the harness as
well as the sequence. 2026-09-26 in WSL: every scenario passes except `hovered near 0.6 m` on the
six level-law flights, which read 0.77-0.81 m against a bar of 0.75. That check is marginal on
the wall clock too, and it is not a harness defect:

| `normal`, hover height over the settled half of HOVER | m |
|---|---|
| wall clock, the test's 36 flights in parallel | 0.70-0.75 (`arm_early` failed at 0.75 in this run) |
| wall clock, flown alone, three times | 0.749, 0.759, 0.758 |
| virtual clock, fake noise seeds 0-11 | 0.757-0.779 (seed 0, the baseline's: 0.779) |
| virtual clock, the poller started 0-450 ms later | 0.773-0.779 |

The level law settles about 0.76 m in the one-second hover these scenarios fly; the wall clock's
compute and thread latency, which the virtual clock takes as zero, pull it about a centimetre
lower, and CPU load a few more. The camera scenario is skipped on the virtual clock: GStreamer runs
on the wall clock (`run.py argv` refuses `--camera` other than `off`).

**The copies are pinned.** The harness runs copies of loops it cannot call as tasks
(`Poller._loop`, `RCTransmitter._loop` and `close`, `StartSequence.stall_guard`). `harness.COPIED`
holds the sha256 of each original's source as last checked against its copy; an edit to any of
them stops the harness until the copy is re-read and the hash updated.

## What is stored

Every record the sequence publishes through `FlightLog`, including the pre-arm ring and sessions
that never open a run (so `bad_mask` has a baseline too), captured in memory and written per topic
as `<topic>.csv.gz`: `t_ns`, `sequence`, then the topic's fields, floats as `repr` (17
significant digits, so equal text is equal bits). `flights.json` holds each closed run's outcome
(engaged, handback, killed, land and end reasons, the verdict); `MANIFEST.json` the rows and
sha256 of every file and what they were computed on. For the replay the input topics (`fc_*`,
`camera_frame`) are left out: they are the recording.

**Per-step files** (`step_*.csv.gz`), the inputs and outputs of `fc_link` at every step, for
stage 1's open-loop comparison: the C++ given exactly these inputs must give exactly these
outputs, whatever the rest of the flight did.

| File | Each row | Cases |
|---|---|---|
| `step_fc_reply` | an MSP reply the poller decodes: stream, `t_sent`, the payload's bytes (hex); the decode's outputs are the `fc_*` topics and the estimator's callbacks | all |
| `step_fc_pick` | the stream the poller's scheduler (`_pick`) chose at that instant | fakes (a replay's order is the log's) |
| `step_rc_set` | a `set_control` call: roll, pitch, yaw, throttle, aux | all |
| `step_rc_frame` | a frame the RC stream sent: the stale-command flag and every channel | all |

Text that names the machine is normalised: the output, repository and flight-log paths, the free
disk space, the detector worker's pid, and the code-provenance line (its tree hash changes with every commit).

## Running

Under WSL Ubuntu 22.04 (or the board), with the system Python and numpy, the C++ built:

```
cd /mnt/c/.../Sulimo
# python3 -s everywhere below: the system numpy 1.21.5, the boards' version (no environment variable)
native/build.sh --cuda 0
# the recorded runs: `flightlogs:` in the repository's local.yaml (local.example.yaml), or --flightlogs DIR

python3 tools/replay/run.py list
python3 tools/replay/run.py check                      # every case, against regression/baseline/
python3 tools/replay/run.py check course_hold --keep /tmp/new   # one, keeping its output
python3 tools/replay/run.py check --native-fc          # every case with the FC link in C++ (stage 1)
python3 tools/replay/run.py check --native-est         # ... with the estimator in C++ (stage 2)
python3 tools/replay/run.py check --native-ctl         # ... with the control laws in C++ (stage 3)
python3 tools/replay/run.py check --native-det         # ... with the detector's orchestration in C++ (stage 4; 0185 only)
python3 tools/replay/run.py check --native-log         # ... with the session's records in C++ (stage 5)
python3 tools/replay/run.py check --native-cam         # ... with the recorded video decoded by the C++ image source (stage 5; 0185 only)
python3 tools/replay/run.py check --native-seq         # ... with the sequencer in C++ (stage 6)
python3 tools/replay/run.py check --native-all         # every switch at once; any of them combine
python3 tools/replay/run.py check gollum_0185 --flightlogs /mnt/c/.../flightlogs   # the recorded runs' root, when local.yaml has none
python3 tools/replay/run.py check CASE --extra-args "--native eskf"   # an experiment: more options, any case
python3 onboard/test_replay_baseline.py                # the fakes, as a test (skips off the baseline's platform)
python3 onboard/test_start_sequence.py --virtual-clock        # the fake-flight test's assertions on the virtual clock
python3 tools/replay/run.py argv -- --fake --law level ...     # any fake command line, console only
python3 tools/replay/run.py argv --out DIR -- --fake ...       # ... its records written as canonical files (two flights of one line can be compared)
python3 tools/replay/run.py baseline [CASE ...]        # re-write the baseline
```

A check prints `SAME` or, per differing file, the first differing row and columns. Re-writing the
baseline is for a change that is meant to move the numbers, in the same commit as that change and
saying why.

## Holding a port stage to it

A stage's switch is flown against the **same** baseline: `check --native-fc` appends
`--native-fc on` to every case's command line (the argv is in `MANIFEST.json`'s `case`, which
the comparison does not read) and the harness puts the C++ classes on the clock in place of the
Python ones (`harness.native_classes`: the pollers over `NativePoller`, the stream and the stall
guard's check as tasks around the C++ core). Each console line names the backend that flew
(`(C++ fc_link, NativeEstimator, FullNativeESKF15, NativeMapFusion, NativeFlightLaw,
NativeGeometricTracker, NativeHoverController)`), and a run that asked for the
C++ and got the Python fails instead of matching trivially. `baseline` never takes a switch: the
baseline is what flew.

| Stage | Switch | Result |
|---|---|---|
| 1 – fc_link (2026-09-26) | `--native-fc` | all 15 cases `SAME`: every topic, every per-step file (`step_fc_pick`, `step_fc_reply`, `step_rc_set`, `step_rc_frame`), `flights.json` |
| 2 – estimator + map_fusion (2026-09-26) | `--native-est` | all 15 cases `SAME`, alone and with `--native-fc`, at each of its steps 2a-2d; with the estimator's own thread (2d), twice over |
| 3 – guidance/control (2026-09-27) | `--native-ctl` | all 15 cases `SAME` after each of 3a, 3a-3c and 3a-3d, alone and with `--native-fc --native-est` |
| 4 – gate_detector, 4a-4b (2026-09-28) | `--native-det` | 0185 `SAME` (the fakes have no detector: the switch reaches the replay case only), and all 15 with all four switches |
| 5 – logging, 5a (2026-10-02) | `--native-log` | all 15 cases `SAME`. The harness taps `NativeFlightLog.publish` as it taps `FlightLog.publish`, and raises the C++ sink's queue as it raises the Python's, so no record is dropped |
| 5 – camera, 5b (2026-10-02) | `--native-cam` | 0185 `SAME`: its video decoded by `MkvSource` in place of the harness's `Video` (the fakes fly `--camera off`); all 15 with all six switches |
| 6 – sequencer (2026-10-02) | `--native-seq` | all 15 cases `SAME`, alone and with all seven switches (`--native-all`): every event's text, every `cmd`, `flights.json` with its verdicts. The console line names `SequencerCore`. `onboard/test_seq_native.py` adds 31 fake flights the baseline does not have, each flown twice through `argv --out` and compared the same way |

**2026-11-23, the 17 fake cases** (again 2026-11-24 on `7297799b`). All `SAME` on the Python stack and with every switch above,
alone and together (`--native-fc`, `-est`, `-ctl`, `-log`, `-seq`, `--native-all`; 0185 not run). Two harness records had gone stale with
the 2026-11-18 changes (`13d37266`), and both showed only under `--native-fc`, in `step_rc_set` alone:

- the sequence calls `set_control_sane` since then, which the C++ core handles without coming back through
  `set_control`, so the C++ transmitter's setpoints went unrecorded (2 rows against hundreds). `VirtualNativeTransmitter`
  now records them as `msp_rc`'s twin does, the sanitized sticks; `COPIED` pins that rule;
- the C++ stall guard applies the last commanded throttle, but the harness recorded its configured fallback (the old
  descent's 0.35 where 0.378 was applied). It records `last_throttle` now.

The frames sent (`step_rc_frame`) and every flight record matched throughout: the C++ flew the same; only the record was
wrong.

!!! note "Known limitations & future work"
    - Per-step files for the later modules (the estimator's IMU and sightings in, its state out;
      the laws' state in, their command out), each with its stage.
    - The CUDA dense stage is not held by the check: built with the kernels (nvcc 13.0 in WSL, 2026-10-09) every numeric file matched, but PREFLIGHT names the GPU, so the check is made on the `--cuda 0` build.
    - Timings of a full `check` on this laptop.

## The detector's every candidate, per frame (label source)

Three tools under `tools/replay/` turn a recorded run into the V1pV2 detector's per-frame output for
the learned-detector labels. None changes flight code.

**`run.py --frames-fed`.** `one replay CASE --out DIR --frames-fed FILE` (or `check CASE --keep DIR
--frames-fed DIR`, which writes `DIR/CASE.frames_fed.csv`) records every frame
`harness.ReplayGateSource._free` hands the detector, in order, as `t_cap,camera_frame` (t_cap as
repr, the same text as mapgate's). On 0185 the replay feeds 4534 of the file's 4965 frames;
`tools/replay/data/gollum_0185.frames_fed.csv.gz` is that list, from a check that was `SAME`.

**`v1pv2_frames.py RUN --out DIR [--mode every|schedule] [--replay-dir REPLAY]`.** Builds the detector
as the vision worker and `flight_client/test_frame_driver_native.py:run()` do (960 px tap, the run's
calibration by run number -- Gollum <= 0169 the archived file --, `--profile course --native both`,
the three budgets 0, `_frame_native = True`, mode asserted V1pV2), decodes `camera.mkv` in order
(never seeks) and writes one parquet row per candidate per frame: the classical stage's list (with
`corners4` in 1920 px and `slot_set`), every v2 candidate including the rejects (`uv8`/`vis8`/`src8`,
verdict, pose, reasons), `published`/`out_rank` marking what `observe_all` returned. Tap
coordinates go to the 1920 px frame as `2u + 0.5` (cv2.resize's pixel-centre mapping; the docstring
says why the scaled K's `CX * s` has no such term). `--mode schedule --frames-fed FILE` processes
only the replay's frames, in its order. `--replay-dir` joins each published sighting to that
replay's `mapgate.csv.gz` by t_cap and repr identity after the replay's pad-pitch retilt
(`map_status`, `map_gate`, `map_accepted`, `nis`, `nis_f`, `sig_h`, `map_join`); a frame the replay
did not feed is `not_fed`, a fed frame the fusion never logged `not_offered`. A JSON sidecar records
the commit, the params export's sha256, every `.so.build-hash`, the calibration's sha1, cv2/numpy.

**Parity (2026-10-09, WSL, system python3, numpy 1.21.5, OpenCV 4.5.4, `native/build.sh` with
`--cuda 0` for the detector_v2 module).** `run.py check gollum_0185` is `SAME` against the baseline
(mapgate 10506 rows, sha256 80db0d24...; assoc 849). The adapter in schedule mode on that frame list
gives **10506 of 10506 baseline mapgate rows identical as repr text** on (method, range_m, az_deg,
el_deg, reproj_px, nx, ny, nz), **0 extra** published sightings on a frame mapgate logged, and 54
published sightings on the 19 fed frames the fusion never logged: the first 18 (the 15 pad-pitch
frames and the frames up to the map-init one, 104.87-105.43 s) and the file's last frame (camera
frame 4994). Two details of the join are the flight code's own: offer() replaces a sighting's normal
by `n / max(|n|, 1e-9)` before mapgate is published, except for `stale`, `unused` and
`normal_tilted`; and `map_gate` is the map label (`9b` included). `tools/replay/test_v1pv2_frames.py`
asserts those counts (`--full`: every fed frame; pytest: the first 300, 625 rows); broken on purpose
(the normal rule disabled) it reads 427 exact and 198 near-misses and fails.

Built with the CUDA kernels (nvcc 13.0 is in this WSL, sm_89 on the laptop's GPU) every numeric
file of the check was also identical; only PREFLIGHT's `native modules` line, which names the GPU,
differed (`event.csv.gz` row 33 and `flights.json`), so the baseline check needs the `--cuda 0` build.

On 0185 in every mode (all 4965 frames): 58143 rows, 2.39 published per frame, 9.89 v2 candidates
per frame (67 % `reject`, 29 % `gate`, 4 % `uncertain`). Of the published sightings on fed frames
the fusion accepted 7136 (`matched` 5009, `bearing` 2127) and did not accept 3370 (`duplicate` 1166,
`normal_tilted` 998, `ambiguous` 804, `no_match` 396, `stale` 6); 1290 were on frames the replay never
fed. Only `no_match` says the sighting resolved to no gate on the course; `duplicate` and
`ambiguous` are mostly real gates the fusion would not use on that frame.

**`first_frame_search.py RUN --out DIR [--write]`.** For a run without `meta.json`: the adapter in
every mode, then each offset N (multiples of 15 from -300 to 600, then every frame within +-14 of
the best) scored on the elevation of the frame's single `hsv+edges+solvepnp` sighting against the
run's own `csv/mapgate.csv` (`outer+edges` in `csv/gate.csv` for a single-gate run), robust rms
(1.4826 x MAD; a frame where the two single fits are different gates is a several-degree outlier
that a plain rms lets dominate). cam_dt is read off the run (the t_cap - stamp offset shared to the
microsecond). Accepted at <= 0.05 deg with every other offset >= 3x; `--write` then runs
`rebuild_meta.py --first-frame N --evidence ... --write`. On 0185 it finds 30 at 0.027 deg against
0.151 for 31 (video_offset.py's replay-against-flight measure: 0.020 against 0.274).

| Run | Against | Best | rms deg | Next | rms deg | meta.json |
|---|---|---|---|---|---|---|
| Gollum 0185 | mapgate | 30 | 0.027 | 31 | 0.151 | (rebuilt with 30 before, from the evidence above) |
| Frodo 0161 | mapgate | 0 | 0.025 | -1 | 0.080 | written |
| Frodo 0168 | mapgate | 0 | 0.022 | 1 | 0.077 | written |
| Frodo 0169 | mapgate | 0 | 0.019 | -1 | 0.077 | written |
| Frodo 0178 | mapgate | 0 | 0.017 | 1 | 0.067 | written |
| Frodo 0179 | mapgate | 270 | 0.020 | 269 | 0.107 | written |
| Frodo 0193 | mapgate | 0 | 0.016 | 1 | 0.119 | written |
| Frodo 0196 | mapgate | 0 | 0.023 | -1 | 0.128 | written |
| Frodo 0142 | gate.csv | 0 | 0.022 | 1 | 0.033 | not accepted (ratio 1.5: a gate hold barely moves between frames) |
| Frodo 0145 | mapgate | 0 | 0.031 | -1 | 0.054 | not accepted (ratio 1.7) |
| Frodo 0176 | gate.csv | 0 | 0.035 | 1 | 0.085 | not accepted (ratio 2.4) |
| Gollum 0140 | mapgate | 390 | 1.125 | -- | -- | not accepted (52 frames with one ring fit; no other offset reached 50) |
| Gollum 0168 | mapgate | 0 | 0.104 | -1 | 0.172 | not accepted (live calibration: 0.108 / 0.185) |
| Gollum 0169 | mapgate | 120 | 0.117 | 121 | 0.178 | not accepted (live calibration: 0.125 / 0.184) |
| Gollum 0182 | mapgate | 256 | 0.015 | 255 | 0.024 | not accepted (54 frames; this run's cam_dt reads +20 ms) |

Why Gollum 0168/0169 sit at 0.1 deg at their best offset is not known: the calibration is not it
(the archived file fits slightly better than the live one).

## Containment: no regression against V1pV2

`tools/replay/containment.py A.parquet B.parquet [--iou 0.5] [--out report.md]` holds a candidate
detector configuration B (a V3, or the learned net routed through `v1pv2_frames.py`) to the reference
A (V1pV2) on the same run. Containment is one-sided: B may publish more, never less or worse. Per
frame, A's published sightings are paired one-to-one with B's by bounding-box IoU at 1920 px (highest
first, > 0.5), and each A sighting needs a partner with the same `map_gate` when both have one, a class
at least as strong (2 `range_trusted`; 1 a pose with the range untrusted: `pose_trusted` on a v2 row, a
normal on a classical one; 0 bearing only), and `reproj_px` no worse than A's + 1e-6 when both have a
pose. The report counts violations by kind (`frame_absent`, `missing`, `gate`, `class`, `reproj`) and
per stratum (A's range 0-3/3-6/6-10/10-15/15-18/18-30/30+ m, gates A published on the frame, A's
verdict), lists the first 20, and counts B's extra publications by `map_status`. Exit 1 on any
violation.

It can fail by exactly what it should (`tools/replay/test_containment.py`; a synthetic run under
pytest, and given the path, 0185's every-mode output):

| Self-check on 0185 every mode (11851 published sightings, 4817 frames) | Expected | Got |
|---|---|---|
| A against itself | 0 violations, 0 extras | 0, 0 |
| every 50th published row dropped from B | 237 `missing` | 237 |
| `reproj_px` + 0.01 on every range-trusted published row with a pose | 5928 `reproj` | 5928 |

!!! note "Since 2026-12-08"
    `tools/learned/` is at the tag `archive/pq2-full-research`. `--frames-dir`, `--v2-from net` and `scoreboard.py`, described
    below, read through it and need a tree at that tag.

**Variants on the same pixels.** `v1pv2_frames.py RUN --video V.mkv` or `--frames-dir DIR` (frames
named by camera frame, `004994.png`; `export_pngs()` writes that layout) runs the detector on a
materialised variant, a blurred 0185 say, while the stamps, cam_dt, calibration and first_frame come
from the run. `--frame-range LO:HI` limits the file frames. On file frames 900-919 of 0185, PNGs
exported from the mkv and read back gave the mkv's 147 rows field for field; written as JPEG q90
instead, they gave 113 (the test of it, `test_frames_dir_variant`, is at the tag too). `--frames-dir`
reads through `tools/learned/augment/variant_io.frames_from_dir`, the one reader of a variant, so a
variant stored once as a lossless mkv (`variant.json` `storage`) is read the same way as its PNGs; a
frame already 960 wide is not resized. `0185_auto~outA_t300_labels` as its 300 PNGs and as a 960-tap
FFV1 mkv made from them with the adapter's own INTER_LINEAR resize: 2798 rows, 572 published, the same
cell for cell (NaN = NaN), containment 0 / 0 both ways; the sidecar json differs only in `pixels`.

**The V3 bar in one command.** `v1pv2_frames.py ... --summary`, or `v1pv2_frames.py summary
OUT/RUN.parquet` on an existing output. On 0185 every mode: 4965 frames, 58143 rows, 11851
published (2.387 per frame), 49085 v2 candidates (9.886 per frame; reject 66.9 %, gate 29.4 %,
uncertain 3.8 %), published by map status matched 5009, bearing 2127, not_fed 1290, duplicate 1166,
normal_tilted 998, ambiguous 804, no_match 396, not_offered 55, stale 6; 7136 accepted by the map
fusion, 3370 offered and not accepted.

## A detector's output in the detector's place (`--sightings`, the scoreboard)

`run.py one replay gollum_0185 --out DIR --sightings DET.parquet` flies the replay with the detector's
output read from a file in the v1pv2_frames row schema (the `published` rows by `camera_frame`, in
`out_rank` order, as `map_fusion.Sighting`s) instead of measured. The worker still starts (its start-up
events and its start-up time are the replay's) and is never sent a frame; `harness.ReplayGateSource._inject`
keeps the detector's schedule: the frame taken when the worker is free, its result `latency_ms` later,
and with the worker's pipelining on (its start-up event says so) the same one-frame lag `vision_proc.worker`
has, round k answering frame k-1. `frame` is the fed count and `det` the row's `out_rank`.
`tools/learned/eval/scoreboard.py --sightings DET.parquet --out DIR` runs it and scores it against
`regression/baseline/gollum_0185`.

Self-check: the adapter's `--mode schedule` output of 0185 replays to the baseline in every file but
`event.csv` (the worker's two start-of-detection info lines, which come with the first frame it is
sent: 109 rows against 111). Dropping the sightings of t_cap 150-153 s (10560 -> 10171 published)
moves the longest gap between two fixes from 1.40 s to 3.03 s at 149.99 s and fixes/s 42.89 -> 41.85.

The baseline's numbers: 42.89 accepted fixes/s over the 163.75 s armed span (7023), nis p50 0.047 /
p95 1.526, |cross-track| p50 0.153 / p95 0.992 m. Its `lost_s` maximum, 18.25 s, is the tail from the
last fix (255.90 s) to the end of the log (274.15 s), the landing and after; inside the armed span the
longest gap between two fixes is 1.40 s (from 137.73 s), and the longest in COURSE is the same tail,
9.37 s to the course log's end. Gate crossings (course.csv `crossing`, max): the baseline replay reads
16; the board's counter logged 17 in flight. Stated, not reconciled.

A net's corners reach this file form through `tools/learned/eval/pose_stage.py` (`v1pv2_frames.py
--v2-from net`): the flown C++ step 4 of extract_corners, `CornerExtractor::pose_stage`, moved out
unchanged (every-mode rows of all 9930 frames of 0185 equal at tol 0 to the reference made before the
move; `run.py check gollum_0185` SAME) and reached by `NativeV2.pose_stage`. Its proof, numbers and the
first learned row: tools/learned/README.md "Evaluation".
