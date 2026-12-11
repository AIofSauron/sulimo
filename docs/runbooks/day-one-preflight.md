# Day-one preflight

!!! tip "Where this sits"
    Step 4b of [How to fly a flight test](flight-test.md), which is the ordered procedure around it.

One command on the drone's Jetson, before the first flight at the venue. It changes nothing on the machine and never arms.

```
python3 tools/preflight_day_one.py --drone gollum --run runs/planned/ml_gsc_course_tilt00_lap60.yaml   # day one's first autonomous run (Neel 2026-12-05)
python3 tools/preflight_day_one.py --drone gollum              # the flight profile, `course` (se3 in RATE, camera planned 25 deg)
python3 tools/preflight_day_one.py --drone gollum --laptop     # dry mode on a laptop: the drone's hardware checks SKIP; a pass says LAPTOP-READY, never READY
python3 tools/preflight_day_one.py --drone gollum --profile course_0185   # the ANGLE fallback (what 0185 flew)
python3 tools/preflight_day_one.py --drone gollum --all-modes  # the same, then every detector mode timed: one comparison table (below)
python3 tools/time_detector.py                                 # every mode timed on REAL 0122 / 0185 / 0200 clips, with the headroom (below)
```

`course` is the default since 2026-11-23. While Gollum's saved FC dump still has the always-on ANGLE range, "identity: FC in RATE" FAILs: that is the
team's real day-one action ([Deploy and fly](deploy-and-fly.md), "Day one on the drone"), and every other check passes.

**Before it, on the board: build the TensorRT engines the detector mode loads** (the default ml_gsc: the ML main net and GSC; v3_gsc: GSC only; v3: none) with `onboard/net_engine.py`, the exact commands in
[Deploy and fly](deploy-and-fly.md), section 1b. Engines are never copied from another machine. The drone launch refuses to start with an
engine missing and prints the build command; check 3 below FAILs the same way.

Each check is PASS, WARN, SKIP or FAIL; the exit code is non-zero on any FAIL; the JSON report (`~/preflight_day_one/report.json`, `--json`,
`--out-dir`) holds every detail, the camera still and the replay's own run. A check whose hardware is not here SKIPs with the reason (on a
laptop); on a Jetson the same absence is a FAIL.

| # | Check | PASS when |
|---|---|---|
| 1 | identity | `~/.drone_name` is `--drone`; `calibration/<drone>/` and `onboard/fc_config/<drone>/` are in the checkout |
| 2 | models | every file of the newest `tools/models_manifests/` manifest has its sha256; no file in `models/` is a rejected model (optional obsolete files absent: WARN) |
| 3 | engines | the engines the detector mode loads (v3_gsc: GSC's; ml_gsc: the main net's and GSC's; v3: none, the other row SKIPs) are there, built by this TensorRT (sidecar `trt_version`), deserialize on this GPU; the main net's engine is the stage-D build of the installed ONNX (sidecar `decoder` rtmo_dcc_cpu, `onnx_sha256` the installed `sim90_exposure_wide_epoch_1_head_only.l0.top64.dcccpu.onnx`, its `.engine.dcc` the sidecar's `dcc_cpu_sha256`). A failure prints the exact build command |
| 4 | cuda / power | recorded: CUDA device, architecture, power mode, GPU clock. 25 W is the flight's power mode (Neel 2026-11-22/23: no MAXN); any other is a WARN that the timings measured now are not the flight's (nothing is changed) |
| 5 | camera | 2 s of the flight's own camera (`native/camera`: its pipeline with the encoder and the BGRx tap, at the run's tap width). Reports the tap's rate (FAIL under 0.8 of the camera's), size, row length in bytes, clock and the pictures' age; the still saved beside the report is the tap picture the detector gets: look at it. Needs `native/build.sh camera` |
| 5b | programs | `ffmpeg` and `ffprobe` are installed (the look's evaluation, `tools/look_eval.py run`, calls them); missing on the Jetson is a FAIL, on a laptop a WARN |
| 6 | fc / serial | the FC answers read-only MSP: Betaflight, its version against the saved dump, UID, **disarmed**, ARM / ANGLE / MSP OVERRIDE modes, the dump's override mask 15, no arming blocker. Betaflight's ANGLE blocker (the drone tilted past small_angle, as it is held or propped up outside the cage, 2026-11-23) is a WARN that says so; every other blocker is a FAIL |
| 7 | probe | `mode_probe` measured now (`probe_force:=true`), never a cached verdict, for the default `ml_gsc` (`--detector-mode v3_gsc` / `v3` / `ml` / `v1pv2_gsc`, or a `--run` file in one of them, whose mode the replay then runs: SKIP, the launch probes ml_gsc only; `--all-modes` times those, row 11) |
| 8 | replay: launch | the bundled excerpt (`models/probe/day_one_0200`: frodo 0200, 30 s; not 0185) through the real graph, `drone.launch.py bench_replay:=` with the flight profile's own `native_cuda` and `probe_strict:=true`. With `course` (RATE, camera planned 25 deg) the replay runs with **bench stand-ins**, because the excerpt was flown in ANGLE with a level camera: the FC mode flags read as RATE (box 1, ANGLE, named by an unused id), `camera_tilt_planned_deg` and `course_se3_table` set to the recording's camera tilt and its table, and `DET_CAMERA_TILT_DEG` the same. Every value is literal in `tools/replay/preflight_standins.yaml` (nothing derived: Neel 2026-11-23, "NOTHING not deterministic"); the preflight only checks the excerpt's drone and camera tilt (its own `meta.json`: `args.drone`, `camera_pitch.file_deg`) against it and FAILs the replay rows when they disagree. Every `replay:` row's detail lists them and report.json records them (`meta.replay_standins`); they exist only in the preflight's replay (a generated run file in the out dir), never in a profile or a node |
| 9 | replay: results | all nodes alive; `launch_settings` values; capture -> fused p99 < 120 ms; no unexpected ERROR; the sequencer READY, then HOVER / COURSE |
| 10 | tilt table | the flight's `camera_tilt_planned_deg` has its heading table, the table is the one planned for that tilt (the startup's own pairing, `onboard/seqlib/tilt_tables.py`), and it matches the manifest's sha256: a per-tilt table's, or a paced variant's (`make_tilt_tables.py --paced`, the manifest's `paced`). With `course_se3_heading: face_gate` the row judges the table's face-gate twin instead (the same path facing the gate flown through, [Run file](run-file.md#the-heading-course_se3_heading-table-face_gate)) and says which heading flies; `table` (the day-one file's) is the table's own planned heading. The flight is `--run`'s run file over its profile (the run file's keys win), else `--profile` (SKIP when it names no tilt). The tilt itself is measured on the pad: the takeoff is refused when it differs from the planned tilt by more than `pad_tilt_tol_deg` (4 in `runs/course.yaml`; [Calibrate a drone](calibrate-a-drone.md), section 9) |
| 11 | mode timing (`--all-modes` only) | advisory, never a FAIL: each detector mode timed with `mode_probe` at 30 fps, one comparison table (below). PASS: the mode keeps up; WARN: it may not, or it could not be timed |

Checks 7-9 are one launch and need ROS 2 and the built workspace ([Deploy and fly](deploy-and-fly.md), section 1b); on the drone's Jetson a missing ROS 2, workspace or excerpt FAILs them (a SKIP would let the verdict say READY with no graph run); a busy machine fails the probe and
the latency, so stop other jobs first. The replay plays a recording in place of the FC link and the camera: no serial port is opened. Flags:
`--skip-replay`, `--advisory-probe` (a failed probe does not stop the replay's other checks; the verdict stays FAIL), `--run RUN_FILE` (the
planned run file that will fly: its `profile:` is the preflight's profile, a different `--profile` is refused, and check 10 judges its tilt
and table; the replay's stand-ins are unchanged: `ml_gsc_course_tilt00_lap60.yaml` plans the same 0 deg as the recording, and only its
table differs from the stand-in's), `--profile` (default `course`; `course_0185` needs no stand-ins), `--port`, `--trt-root` (a pip-layout TensorRT on a laptop).

**Row 9's `replay: sequencer` needs the drone's hover throttle** (`drones.<drone>.hover_throttle` in `onboard/autonomy.yaml`, or
`hover_throttle:` in the run file). The replay's sequencer will not engage on the defaults' guess, so without one it is never READY
and nothing is fused. That was Gimli at `640295b` (2026-12-08); `main` gives it Gollum's 0.215 since (Jack, 2026-12-08).
**When the row says `never READY`, its list is the first pass's**, 2 s after the start, not the last. The sequencer writes a
`verdict` event only when the verdict flips, and a `check` event only when that check's result changes
(`native/sequencer/preflight.cpp`, `report_verdict`), so a run that is never READY has one verdict line. Its list and the FAIL lines
quoted after it can name start-up transients (`camera`, `cuda dense stage`, `MSP link`) that passed a few seconds later. The checks
still failing are those whose last `check` line is a FAIL, in the replay run's `events.txt` (under `--out-dir`).

## Every mode, timed (`--all-modes`)

On site, on the Orin at 25 W, before the first flight, with nothing else running:

```
python3 tools/preflight_day_one.py --drone gollum --run runs/planned/ml_gsc_course_tilt00_lap60.yaml --all-modes
```

It runs every check above, then times each detector mode with `mode_probe` ([Every mode](mode-probe.md#every-mode-mode-2026-11-23)), one
after the other, on its own launch bundle (the flight profile, the mode's options and node parameters, as the drone launch makes it), on
the canned clip presented at 30 fps, measured now (never a cached verdict). The primary detector and GSC run **concurrently** on every
frame, as they fly (GSC's rows are used only where the primary has no range-trusted fix), so the numbers are the two under contention,
never a sum. About 20 s per mode; the engines must be built first (check 3, which under `--all-modes` checks both engines). It prints one
table and writes it into `report.json` (`mode_table`, also under `meta`):

```
mode    primary   form           primary latency p50 / p99 ms  kept up at 30 fps  GSC latency p50 / p99 ms  GSC solved / s  CPU cores  verdict
------  --------  -------------  ----------------------------  -----------------  ------------------------  --------------  ---------  --------
v3_gsc  V3        two processes  12 / 21.2                     100.0 % (300/300)  17.3 / 26.8               30              1.24       keeps up
ml_gsc  main net  one process    13.7 / 18.9                   100.0 % (300/300)  15.9 / 24.7               30              1.02       keeps up
v3      V3        one process    14.4 / 23.4                   100.0 % (300/300)  n/a (no GSC)              n/a             0.71       keeps up
```

(the laptop, 2026-11-23, RTX 4090 Laptop GPU with other jobs on it: an example of the format, not the Orin's numbers). Since
2026-12-06 the table has two more rows, `ml` (the main net alone, `n/a (no GSC)`) and `v1pv2_gsc` (V1pV2 beside GSC), after `v3`. How to read it:

- **mode**: `v3_gsc` (V3 + GSC), `ml_gsc` (the installed main net `sim90_exposure_wide_epoch_1_head_only.l0.top64.dcccpu`, decode
  `rtmo_dcc_cpu`, + GSC; the default), `v3` (V3 alone). **form**: the processes, as the launch runs them.
- **primary latency p50 / p99**: from a frame's presentation to the primary's sightings (the wait for the detector to be free included).
  The budget at 30 fps is 33.3 ms; `mode_probe` passes the primary when its p99 *processing* time is within 85 % of it (28.3 ms).
- **kept up at 30 fps**: the frames the primary processed of those presented (newest wins: a frame it was busy for is dropped). Below
  98 % it does not keep up.
- **GSC latency p50 / p99** and **solved / s**: presentation to GSC's solved rows, and its rate (it must reach 95 % of 30 / s and be fresh
  for the fusion's window).
- **CPU cores**: the detector processes' CPU over the window (at most 75 % of the online cores).
- **verdict**: `keeps up` (every check passed: row PASS), `may NOT keep up: <the first failing check>` (row WARN; all of them are in
  `mode_table.rows[].reasons` and the mode's verdict file `mode_table/<mode>/verdict.json`), `could not run: <why>` (row WARN).

**The table changes nothing.** It is advisory: a mode that does not keep up is a WARN, never a FAIL, and nothing switches the mode. The
mode that flies is the one the run file sets (`ml_gsc` in every planned file) or
`detector_mode:=` on the launch. Pick it from these numbers, write it in the run file, and keep the `report.json` beside the flight's
records. A busy machine slows every row: stop other jobs and run again before deciding on a WARN. `--probe-green-sms 8` (each probe's
CUDA work in a green context of 8 SMs) is for a laptop imitating the Orin NX's 8 SMs only; leave it off on the Orin.

The excerpt is cut with `tools/replay/make_excerpt.py RUN_DIR OUT_DIR --seconds 30` from a real run that is not 0185, and listed in the
manifest `models-2026-11-23` (and `models-2026-12-06`); it is distributed with the models, never committed.

## Time a detector on real footage, with a margin verdict (`tools/time_detector.py`)

One command on the Orin, a few minutes, changes nothing. It times every detector mode the way it flies (the run file's bundle, the
primary and GSC **concurrently**, frames at 30 fps, newest wins) on real recorded clips, and says how much room is left:

```
python3 tools/time_detector.py                                   # the day-one run file, ml_gsc + v3_gsc + v3, the four clips: ~5 min
python3 tools/time_detector.py --modes ml_gsc --net-onnx models/learned/NEW.onnx            # a new main net: its engine built here first
python3 tools/time_detector.py --modes ml_gsc --net-engine models/learned/NEW.engine        # an engine already built on the board
python3 tools/time_detector.py --gsc-engine models/learned/NEW.int8.engine --gsc-onnx models/learned/NEW.onnx   # a new GSC net
python3 tools/time_detector.py --modes v3_gsc --clips 0185_stack,0200_dense
```

- **Where and how**: on the drone's Jetson, **props off, outside the cage** (no flight time, Neel 2026-11-23), at the flight's power
  mode 25 W, nothing else running (no launch, no build: the tool lists any it sees). It only **reads** the power mode (`nvpmodel -q`)
  and the GPU clock: on a Jetson at any other mode it REFUSES (exit 3) before timing anything; it never changes the mode. On a laptop
  it says "not a Jetson", times anyway and labels every line LAPTOP: those are never the Orin's numbers.
- **The clips** (`tools/replay/timing_clips.yaml`, installed by `tools/fetch_models.sh` from manifest `models-2026-12-06`, unchanged in `models-2026-12-08`, sent by
  `sync-drone.sh push` with `models/`): `0122_probe` (the self-check's 5 s clip), `0185_stack` (the 9t/9b stack close up, then 0185's
  fastest turn), `0185_dense` and `0200_dense` (12 s each, up to 5 gates in view, gate passes and turns), all at the camera's own
  1920x1080. **TIMING ONLY**: cut from 0185 and 0200 with Neel's word (2026-12-06, "0185 and 200 footage can go onto the drone,
  absolutely"); nothing is fitted, tuned or scored on them (`probe_clip.py --timing-only` writes that into each pose file).
- **The run file** (`--run`, default `runs/planned/ml_gsc_course_tilt00_lap60.yaml`) gives every timing setting (launch arguments, node
  parameters, the models). Every mode is timed by default (`ml_gsc`, `v3_gsc`, `v3`, and since 2026-12-06 `ml` and `v1pv2_gsc`). A mode the file does not fly (v3 on an ml_gsc file) is timed on a copy with only that mode's keys changed,
  written beside the results.
- **Read it**: per mode and clip, the primary's processing p50 / p99 / max, its end-to-end latency (frame presented to sightings),
  **the headroom** to the pass line (28.3 ms = 85 % of 33.3 ms) and to the frame (33.3 ms), dropped frames (presented, not processed),
  late frames (a result more than 33.3 ms after its frame), GSC's latency and solved / s, the CPU; then every stage's p50 / p99 (main
  net: letterbox, TensorRT, decode, pose; V3: its total; GSC: net, chain). A mode PASSES when every clip passes `mode_probe`'s checks
  (the primary's p99 within 28.3 ms, >= 98 % of the frames, GSC >= 95 % of 30 / s and fresh, CPU <= 75 % of the cores); its margin is
  its smallest headroom. Exit 0: every mode passes; 1: one does not; 3: refused (power mode). `~/time_detector/<stamp>/timing.json`
  (every number, the power mode and GPU clock, the code revision, the sha256 of the run file, the clips and the engines) and
  `timing.txt` (the tables): keep them with the flight's records.
- **A new model, start to finish (on the board)**: `./sync-drone.sh gollum push` with the ONNX (and its `.json` sidecar) in
  `models/learned/` on the laptop; on the board `native/build.sh` and `ros2_ws/build.sh` if C++ changed; then
  `python3 tools/time_detector.py --modes ml_gsc --net-onnx models/learned/NEW.onnx`. The engine is built on the board by
  `onboard/net_engine.py` (its decode from the ONNX sidecar's `decoder`, or `--net-decode`), unless one built from exactly that ONNX
  (the sidecar's `onnx_sha256`) is already there; `--no-build` prints the build command instead. Building it by hand first and giving
  `--net-engine` is the same. Nothing is installed or renamed: the run file and the manifest still name the recommended model, so the
  table times the candidate and changes nothing that flies.

The format, from the LAPTOP (2026-12-06, RTX 4090 Laptop GPU in WSL, another agent's native build running beside it: an example of
the output, **not the Orin's numbers**; the default command, all 12 rows in 249 s once the engines existed):

```
mode    clip        primary proc p50/p99/max ms  e2e p50/p99 ms  headroom to 28.3 / 33.3  dropped  late  GSC p50/p99 ms  GSC /s  verdict
ml_gsc  0122_probe  9 / 21.1 / 26.1              9.2 / 21.2      +7.2 / +12.2             0/300    0     14.6 / 24.7     30      PASS
ml_gsc  0185_stack  8.8 / 18.6 / 19.6            8.9 / 18.6      +9.7 / +14.7             0/360    0     40.7 / 81.8     27.3    FAIL: gsc: solved 27.33 frames/s (need >= 28.50)
ml_gsc  0185_dense  13.2 / 23.7 / 25.2           13.3 / 23.9     +4.6 / +9.6              0/360    0     16.3 / 53.2     29.9    PASS
ml_gsc  0200_dense  14.8 / 23.3 / 25.1           14.9 / 23.4     +5.0 / +10.0             0/360    0     22 / 52         30      PASS
v3_gsc  0185_stack  7.6 / 17.4 / 20              7.7 / 17.5      +10.9 / +15.9            0/360    0     28 / 66.5       29.8    PASS
v3      0185_stack  7.9 / 24.4 / 26.5            8 / 24.4        +3.9 / +8.9              0/360    0     n/a             n/a     PASS
```

What the real clips showed that the 5 s 0122 clip does not: **GSC on the 9t/9b stack** (`0185_stack`) takes its chain 25-31 ms at
p50 on the laptop (7-11 ms on 0122), 74-82 of 360 GSC results arrive more than a frame late, and under load its rate fell to 27.3 / s
(a FAIL; 29.9 / s on a rerun). The Orin is slower than this laptop: this is the row to read first on the board.

The table changes nothing (as check 11). The numbers decide; the run file sets what flies.

Every check here runs from anywhere: outside the cage, before any flight, is where day one does it. The look at the course from there
(the flight's camera and detectors live, recorded, then every mode replayed on it) and the order of the day's commands: [Deploy and fly](deploy-and-fly.md#outside-the-cage-before-any-flight).

After each fast flight on site: [After each fast flight](after-each-fast-flight.md) (`tools/sysid/plant_compare.py`, read-only) compares the flight with the simulator's plant.

## If a flight fails or crashes, check this first

The first suspect is the map fusion: the day-one file's view correlation (`gate_map_view_corr`) is the single largest change from what flew
0185 and has never flown. Its fallback, the fusion exactly as 0185 flew it and everything else identical, is
`runs/planned/ml_gsc_course_tilt00_lap60_asflown_fusion.yaml` (`--run` it here before flying it). How to tell from the log (`mapgate.csv`
`deweight`, `nis_f`, rejects; `est.csv` jumps) and how to switch: [Deploy and fly](deploy-and-fly.md#if-a-flight-fails-or-crashes-check-this-first).
