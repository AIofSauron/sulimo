# Day-one test matrix: what has never run on hardware

Every row on this page is something the day-one path depends on that has **never run on Gollum, its FC, its camera or any Orin**.
Made on **2026-12-06** at `d377b557` from [Where the repository stands](../status.md), [Deploy and fly](deploy-and-fly.md#day-one-on-the-drone)
and the runbook each row names. Nothing has flown since **0185 (2026-09-22)**. What flies on day one (se3 in Betaflight RATE, the
ROS 2 C++ graph, the `ml_gsc` detector, the course found by walking it) has run only in the simulator and in replays of recorded
flights.

The rows are in the day's order; **Step** is the step of [Deploy and fly, Day one on the drone](deploy-and-fly.md#day-one-on-the-drone).
Fill the **Result** column on a printed copy or in the session's notes, with the run folder or report the row names, and move what
passed into [the status page](../status.md).

## Inside the flight cage, or not

**Outside** means props off, the drone held or set down outside the netting and pointed in at the course, battery in, the pilot
holding the transmitter, disarmed (Design note (2026): no flight time is spent on prep). **Laptop** means no drone at all.

**Needs the flight cage (4 rows):**

- **12** the pilot's manual flights: props on, from the start pad.
- **13** the walk of the rebuilt course: props off, carried round the course. It needs the course as it will be raced, not the pad:
  a gate moved after the walk means a new walk.
- **16** the dry run: props off, on the start pad.
- **17** the first autonomous flight: props on.

**Does not (17 rows):** 1-11 (the FC change, the board's software, the preflight, the detector timings, the look from outside the
netting, the recorder's checks), 14-15 (the walked map made into the course on the laptop, then checked on the board) and 20-23 (the analysis, on the laptop).
18 and 19 were the Python fallback's (`./run gollum course_0185`); they went with the launcher on 2026-12-08, and their numbers
are not reused.

## The matrix

| # | Test | Where | Props | Step | Result |
|---|---|---|---|---|---|
| 1 | Gollum's FC in RATE, a new `dump all` | outside | off | 1 | |
| 2 | ROS 2 Humble, colcon and ffmpeg on Gollum | outside | off | 3 | |
| 3 | This checkout pushed to the board | outside | off | 3 | |
| 4 | The C++ and the ROS 2 workspace built on the Orin | outside | off | 3 | |
| 5 | Both TensorRT engines built on the Orin | outside | off | 3 | |
| 6 | The day-one preflight on the Jetson | outside | off | 4 | |
| 7 | Every detector mode timed on the canned clip (`--all-modes`) | outside | off | 5 | |
| 8 | Every detector mode timed on real clips (`time_detector.py`) | outside | off | 5 | |
| 9 | The look: the flight's camera, FC link and detector live in the graph | outside, pointed at the course | off | 6 | |
| 10 | The look judged, every mode on the venue's frames (`look_eval.py`) | outside (the board), then laptop | off | 6 | |
| 11 | The manual-flight recorder's checks on Gollum's FC and camera | outside | off | 7 | |
| 12 | **The pilot's manual flights, recorded** | **inside** | **on** | 7 | |
| 13 | **The walk of the rebuilt course** | **inside** (the course) | off | 8 | |
| 14 | The walk's map made into the course | laptop, at the course | none | 8 | |
| 15 | The walked course pushed, and the preflight on its run file | outside | off | 8-9 | |
| 16 | **The dry run on the pad** | **inside** (the pad) | off | 9 | |
| 17 | **The first autonomous flight** | **inside** | **on** | 9 | |
| 18, 19 | (removed 2026-12-08: the Python fallback's check, dry run and flight) | | | | |
| 20 | The day's runs pulled; the blackbox read | laptop | none | after | |
| 21 | The manual runs' velocity and the plant check | laptop | none | after | |
| 22 | The plant check on the autonomous flight | laptop | none | after | |
| 23 | The estimator's simulator settings against the day's logs | laptop | none | after | |

The safeguards added on 2026-12-07 have their own checks, S1-S9: [The RATE safeguards](#the-rate-safeguards-of-2026-12-07-on-the-jetson-and-the-fc).
What no test provokes is at the end: [Watch for in every powered flight](#watch-for-in-every-powered-flight).

## Before leaving (laptop, no drone)

- `tools/fetch_models.sh`: every file of `tools/models_manifests/models-2026-12-08.txt` (the two models, the preflight's excerpt, the
  timing clips) under `models/`. The push sends the laptop's `models/`; with none there, no model reaches the board.
- `./walk-course demo`: under a minute, the map a clean walk produces ([Walk the course](walk-the-course.md)).
- `local.yaml`: `python_windows:` (or `python:`) at the `aigp` env, which `./sync-drone.sh` runs its Python steps with; on a Windows laptop,
  `wsl_distro`, through which the walked course's tables are made (14).
- If Gollum has no ROS 2 yet (2), its install needs internet on the board.

## The rows

### 1. Gollum's FC in RATE (outside, props off)

- **Do:** in Betaflight (Modes tab, or the CLI) remove `aux 5 1 4 900 2100` (ANGLE always on), save, take a new `dump all` into
  `onboard/fc_config/gollum/` and commit it. Point `fc_dump:` in the `runs/planned/*.yaml` that fly se3 at it (they name
  `2026-09-22_1_acclpf10`), then run `scenarios/setup_sim.yaml` so the simulator's FC is the new one. No tool in this repository writes
  FC settings: the team does it, with the owner's sign-off.
- **Pass:** the new dump has no ANGLE or HORIZON range; 6's "identity: FC in RATE" (the saved dump) and check 6 (the live FC) pass.
- **Not yet on hardware:** Gollum has only ever flown with ANGLE always on (its one dump, 2026-09-22). RATE has flown only on the SITL.
- **Before 14:** the walked run file is written from `runs/planned/ml_gsc_course_tilt00_lap60.yaml`'s text
  (`tools/course/walked_course.py`), so that file must name the new dump first, or the walked file names the old one.
- **Know first: this stops every run on `course_0185`.** `course_0185` flies ANGLE: its PREFLIGHT wants ANGLE active or on the override switch
  (`onboard/start_sequence.py`, "ANGLE mode"), and `runs/course_0185.yaml` says "Its ANGLE needs the FC's ANGLE range, which RATE
  removes". After this change a run built on `course_0185` fails PREFLIGHT until ANGLE is back. How it comes back (the old dump restored, or ANGLE on a range of
  its own) is the team's call, and is an FC change too.

### 2. ROS 2 Humble, colcon and ffmpeg on Gollum (outside, props off)

- **Do:** on the board, `ls /opt/ros/humble/setup.bash` and `which colcon ffmpeg ffprobe`. If any is missing: `sudo bash
  ros2_ws/install_deps.sh --jetson` (needs internet).
- **Pass:** all four found.
- **Not yet on hardware:** nothing records that Gollum has ROS 2 ([Deploy and fly](deploy-and-fly.md#day-one-on-the-drone), step 3).
  Without it 6's replay rows fail.

### 3. This checkout pushed to the board (outside, props off)

- **Do:** `./sync-drone.sh gollum push` (or `--wifi`).
- **Pass:** the board names itself `gollum`; `native modules ready on the board`; `~/ros2_ws`, `~/tools` (with the se3 tables and
  their manifest), `~/models` (no engine) and `courses/` are there.
- **Not yet on hardware:** `ros2_ws/`, the ROS 2 tools, `courses/` (since `49cc3ece`) and the timing clips have never been pushed to a
  board.

### 4. The C++ and the ROS 2 workspace built on the Orin (outside, props off)

- **Do:** on the board, from `~`: `native/build.sh`, then `ros2_ws/build.sh` (the first build takes minutes).
- **Pass:** both finish; the configure finds TensorRT and `nvcc` by itself (JetPack 6.2's paths) and builds the CUDA stages. It fails
  rather than build a graph without CUDA.
- **Not yet on hardware:** the ROS 2 graph has never been built or run on a Jetson ([status](../status.md#before-the-first-se3-flight),
  item 2). The main net's C++ is "Untested. Not built, no engine, no self-test, no flight" on the board
  ([Learned detector runtime](../learned/RUNTIME.md)); its aarch64 build is untested ([ML net in real time](../architecture/mlnet-realtime.md)).

### 5. Both TensorRT engines built on the Orin (outside, props off)

- **Do:** the two `onboard/net_engine.py build` lines of [Deploy and fly](deploy-and-fly.md), section 1b (the main net with
  `--decode rtmo_dcc_cpu`; GSC with `--precision int8`).
- **Pass:** each engine and its sidecar written by the board's `trtexec`; 6's check 3 (engines) passes. An engine from another machine
  is refused.
- **Not yet on hardware:** no engine has been built on an Orin. GSC's engine on a Jetson is "untested" ([Use GSC](use-gsc.md)).

### 6. The day-one preflight on the Jetson (outside, props off)

- **Do:** `python3 tools/preflight_day_one.py --drone gollum --run runs/planned/ml_gsc_course_tilt00_lap60.yaml`
  ([Day-one preflight](day-one-preflight.md)).
- **Pass:** every check passes except "identity: FC in RATE" until 1 is done. Check 5's still shows the course through the netting.
  Check 6 reads the FC over read-only MSP (disarmed; the ANGLE arming blocker of a drone held tilted is a WARN). Checks 7-9 are the
  first run of the C++ graph on the board: `mode_probe` measured now, the bundled 0200 excerpt through `drone.launch.py bench_replay:=`,
  capture to fused p99 under 120 ms, the sequencer READY then HOVER / COURSE. Check 10 passes for the 0 deg paced table.
- **Not yet on hardware:** run only with `--laptop` and in WSL. Keep `~/preflight_day_one/report.json` with the day's records.

### 7. Every detector mode timed on the canned clip (outside, props off)

- **Do:** the command of 6 with `--all-modes`, nothing else running on the board.
- **Pass:** advisory; the table changes nothing. `ml_gsc` "keeps up" (the primary's p99 processing within 28.3 ms, at least 98 % of the
  frames, GSC at least 95 % of 30 / s). A WARN is the owner's call: the mode that flies is the run file's.
- **Not yet on hardware:** `mode_probe` has not run on an Orin ([Mode probe](mode-probe.md)). `ml_gsc` at 25 W is a prediction: GPU
  about 18 / 24 ms central / pessimistic under overlap ([decisions 2026-11-23](../history/decisions.md#2026-11-23)).

### 8. Every detector mode timed on real clips (outside, props off)

- **Do:** `python3 tools/time_detector.py` (about 5 min), the board at 25 W (it refuses any other power mode and never changes it).
- **Pass:** exit 0, every mode PASS on every clip. Read `ml_gsc` on `0185_stack` first: on the laptop, GSC on the 9t/9b stack was the
  tightest row (27.3 solved / s under load, a FAIL; 29.9 on a rerun). Keep `~/time_detector/<stamp>/timing.json`.
- **Not yet on hardware:** new on 2026-12-06 (`70e54c3d`); laptop only.

### 9. The look (outside the cage, pointed at the course, props off)

- **Do:** on the board, `source /opt/ros/humble/setup.bash && source ~/ros2_ws/install/setup.bash`, then
  `ros2 launch aigp_nodes look.launch.py run:=runs/planned/ml_gsc_course_tilt00_lap60.yaml look_s:=120`. The camera mounted 0 deg up;
  the drone set down still for the first 2 s, then pointed the way the drone will see the course ([The look](deploy-and-fly.md#the-look)).
- **Pass:** every 5 s the console counts the frames that saw a gate, and the count rises with gates in view. `~/flightlogs/NNNN_look/`
  holds `camera.mkv`, `flight.aigplog` and `look_rows.jsonl`. The FC link stays read-only: no RC frame, and an armed FC ends the look.
- **Not yet on hardware:** the first time the graph's camera source runs on the Argus camera, `fc_link_node` meets a real Betaflight
  (so far only a fake FC on a pseudo-terminal, [ROS 2](../architecture/ros2.md)), the Fast DDS local-only profile runs on the board
  (2026-12-05), and `ml_gsc` sees the venue live.

### 10. The look judged (outside: the board, then the laptop)

- **Do:** on the board with nothing else running, `python3 tools/look_eval.py run ~/flightlogs/NNNN_look --drone gollum --label
  "Orin 25 W"`; after `./sync-drone.sh gollum pull`, on the laptop `python3 tools/look_eval.py sheet ~/look_eval/NNNN_look`.
- **Pass:** each mode keeps up on these frames as on the canned clip. On the contact sheet: no outlines on the netting, no rows far
  beyond the gates, and every gate in view outlined by some mode.
- **Not yet on hardware:** there has been no look.

### 11. The manual-flight recorder's checks on Gollum (outside, props off)

- **Do:** `python3 ~/target/manual_flight.py --check`, any time after 3.
- **Pass:** every check PASS: nothing else holds the MSP port or the camera, the FC answers and is disarmed, every stream replies (esc
  needs bidirectional DShot, which is on on Gollum), the camera's frames arrive at the configured rate.
- **Not yet on hardware:** run only against the fake Betaflight (2026-11-25).

### 12. The pilot's manual flights, recorded (INSIDE the cage, props on)

- **Do:** erase the blackbox flash (Configurator's Blackbox tab, or `flash_erase`); the drone on the start pad, in the start box,
  gate 1 in view, camera 0 deg up. On the board `python3 ~/target/manual_flight.py`, with nothing else running (no ROS 2 graph). The pilot
  flies what [Piloted plant flight](piloted-plant-flight.md) lists: 10 s armed and still on the pad first, then
  speed, held tilt, hard accelerations, brakes and turns, down to the landing voltage. Ctrl-C after the last pack.
- **Pass:** `RECORDING READY`; one `~/flightlogs/NNNN_manual/` per flight with its 10 s before the arm. After each disarm, each
  stream's achieved rate is about the fake FC's (imu 43.9, rc 20, attitude 10, motor, status, esc and battery 5, altitude 2 Hz). The
  blackbox fill is printed: the first log's size over its length is the flash's real capacity (estimated at 2-3 min at 2 kHz).
- **Not yet on hardware:** the recorder has run only against the fake Betaflight. The FC is in its mode after 1 (RATE), which is what
  `plant_compare` wants.

### 13. The walk of the rebuilt course (INSIDE the cage, on the course, props off)

- **Do:** first `./walk-course gollum prep` from the laptop (the checks and the push; outside is fine). Then, props off, the camera
  0 deg up, the drone in the start box nose north: start the recording on the board ([Recording a walk](walk-the-course.md#recording-a-walk);
  `./walk-course` no longer records, 2026-12-08). Leave it still for 10 s, carry it through the gates in order
  ([The walk](walk-the-course.md#the-walk)): about 3 s still in front of each gate, 3-4 m out, then behind it, turning on the spot in
  six steps of 60 deg. Stay within about 15 m of what you look at; stop close in front of and under the 9t/9b stack. End it standing
  still. The sightings are then made outside this repository, and `./walk-course gollum map RUN` solves the run.
- **Pass:** on the map ([Reading the map](walk-the-course.md#reading-the-map)): 11 gates, none flagged `few sightings`, a path that
  crosses no wall; `re-solved against the board's own fixes` well under 1 % in range and about 2 deg in normal.
- **On hardware:** one real walk, 0212 on Frodo, recorded and detected outside this repository and solved by it (the prep has run only against a fake board). Synthetic walks: 11 of 11 gates, about
  2 cm. Flight 0185's real sightings map to 0.099 m ([Course mapping](../architecture/course-mapping.md)). A 9t seen only from
  14-18 m can merge into 9b.

### 14. The walk's map made into the course (laptop, at the course)

- **Do:** `./walk-course gollum course` ([From the map to the course](walk-the-course.md#from-the-map-to-the-course-day-one)). On a
  Windows laptop its tables are made through WSL.
- **Pass:** every landmark named as a PQ1 opening, with no refusal; the course's offset from PQ1's survey as a whole under 0.5 m and
  3 deg (else a WARN: did the walk start in the start box, nose north?); each gate's printed shift is what a rebuilt course would have.
  It writes `courses/pq1_walked_NNNN/` and `runs/planned/ml_gsc_pq1_walked_NNNN_tilt00_lap60.yaml`, then check 10 passes on that file.
  On a refusal, walk again (13) before leaving the course. Commit the course and its run file.
- **Not yet on hardware:** synthetic only: PQ1 with every gate moved 0.15-0.30 m and gate 5 turned 4 deg, all 11 named within 4 cm and
  0.2 deg ([decisions 2026-12-06](../history/decisions.md#2026-12-06)).

### 15. The walked course on the board (outside, props off)

- **Do:** `./sync-drone.sh gollum push`, then on the board `python3 tools/preflight_day_one.py --drone gollum --run
  runs/planned/ml_gsc_pq1_walked_NNNN_tilt00_lap60.yaml`.
- **Pass:** as 6, and check 10 (`course`, tilt table) passes on the walked file: its map, spline and se3 table are the course's by
  sha256.
- **Not yet on hardware:** the one-course check (`49cc3ece`) has run only in tests and on the laptop.

### 16. The dry run on the pad (INSIDE the cage, props off)

- **Do:** on the board, the drone on the pad in the start box: `ros2 launch aigp_nodes drone.launch.py
  run:=runs/planned/ml_gsc_pq1_walked_NNNN_tilt00_lap60.yaml`, without `fly:=true`
  ([Deploy and fly](deploy-and-fly.md#day-one-on-the-drone), step 9.1).
- **Pass:** the banner and the sequencer's session line say `DRY RUN`. PREFLIGHT says `READY`. The `camera_pitch` line is `OK`: the
  pad measures the camera on gate 1, within 4 deg of 0. Then `WAIT_ARM`. The pilot arms and gives the override; RAMP, TAKEOFF,
  HOVER, COURSE and LAND run on their timers with the motors at idle, ending with `dry run landing timer`; the pilot disarms. Override
  off in any phase hands the sticks back. The run's `bundle.json` records `flight` as dry, and the walked course.
- **Not yet on hardware:** the C++ sequencer's PREFLIGHT against a real FC, the RC stream into a real Betaflight, the pad's camera
  pitch and start pose through the real lens on the walked map. In Gazebo at 15 deg, gate 1 needed `--pad-max-reproj-px 2.5` against
  the start pose's 1.0 px ([status](../status.md#before-the-first-se3-flight), item 3); the 0 deg Gazebo runs read -0.7 to -0.8 deg, OK.

### 17. The first autonomous flight (INSIDE the cage, props ON)

- **Do:** net or cage, the pilot on the transmitter (override off hands the sticks back, disarm is the kill). The command of 16 with
  `fly:=true` typed at the end; the console's `drone` line says `PROPS ON`.
- **Pass:** both laps and the landing on the table (57.0 s a lap, 121 s in all, peak 3.8 m/s): 23 of 23 gates (gate 1 three times, the
  stack counted twice), LAND, no strike, no hand-back needed. Then 20, 22 and 23 on its run folder. **If it fails or crashes**, read
  [Deploy and fly, "If a flight fails or crashes, check this first"](deploy-and-fly.md#if-a-flight-fails-or-crashes-check-this-first)
  first: the map fusion's view correlation has never flown, and its fallback
  `runs/planned/ml_gsc_course_tilt00_lap60_asflown_fusion.yaml` flies the fusion exactly as 0185 did, everything else identical.
  **On the venue course** (`pq1_walked_frodo_0212`, 2026-12-08) the same fallback is `runs/planned/ml_gsc_pq1_walked_frodo_0212_tilt00_lap60_asflown_fusion.yaml`
  (the fusion as flown). If GSC misbehaves, type `detector_mode:=ml` on the run file (the main net alone); if the main net does, V1pV2 with
  GSC needs a run file of its own since 2026-12-10 ([Flying another detector](use-gsc.md#flying-another-detector)). Dry run the one you may need before the day's first flight: a fallback that has never started is not one.
- **Not yet on hardware, all at once:** se3 and RATE on a real drone; the C++ graph flying; `ml_gsc` live in flight; HOVER keeping
  gate 1 in view; the 9t/9b stack at this pace; se3's command delay (0.03 s is the SITL's; the drone's is unmeasured) and its RATE
  feedforward lead against the real link ([status](../status.md#before-the-first-se3-flight), items 2 and 5); the estimator's
  simulator settings (item 4); the map fusion's view correlation ([decisions 2026-12-06](../history/decisions.md#2026-12-06)). Simulator evidence: 4 Gazebo runs of this run file, 23 of 23 inside, least margin +0.17 to +0.19 m at
  9t ([decisions 2026-12-05](../history/decisions.md#2026-12-05)); on a world with every gate moved, the walked course 23 of 23 and PQ1's
  unmoved map 19 of 23 with a strike at 9t ([decisions 2026-12-06](../history/decisions.md#2026-12-06)).

### 18, 19. Removed (2026-12-08)

They were the Python fallback's check, dry run and flight (`./run gollum course_0185`, then `--fly`). The launcher was removed on
2026-12-08 and `onboard/start_sequence.py` is kept only as a test reference, so there is nothing to run here. The numbers are not
reused. The course law in ANGLE is still resolved for the ROS 2 graph by the run files built on `runs/course_0185.yaml`
(`runs/planned/ml_gsc.yaml`, and `v3.yaml`, `v3_gsc.yaml`, `ml.yaml`, `v1pv2_gsc.yaml`, the same run since 2026-12-10); none of them is in
this matrix.

### 20. The day's runs pulled; the blackbox read (laptop)

- **Do:** `./sync-drone.sh gollum pull` (every run, videos and all). Download the blackbox with Configurator; to align it,
  `python3 onboard/pair_blackbox.py RUN --blackbox-arm-us A --blackbox-disarm-us D`, with the arm and disarm read in Blackbox Explorer.
- **Pass:** each run folder complete; the blackbox's real capacity noted for the next day's rate.

### 21. The manual runs' velocity and the plant check (laptop)

- **Do:** `python3 -s tools/sysid/piloted_velocity.py RUN` for each `NNNN_manual` (ROS 2 and the built `ros2_ws`: WSL on a laptop).
- **Pass:** `plant_compare`'s coverage says ENOUGH, or its `MISSING:` list says what to fly next.
- **Not yet on fast data:** run only on Gollum's slow piloted runs 0081-0086 (under 4 m/s, tilt under 20 deg, no battery stream). The
  plant is extrapolated above about 4 m/s.

### 22. The plant check on the autonomous flight (laptop)

- **Do:** `python3 tools/sysid/plant_compare.py flightlogs/gollum/RUN --out ~/plant_compare_RUN`
  ([After each fast flight](after-each-fast-flight.md)).
- **Pass:** read-only: drag, thrust scale, hover throttle, pack resistance and the attitude loop against the plant file, each
  flagged `OFF` or not. Refitting stays the team's step.
- **Not yet on hardware:** no se3 flight exists to compare.

### 23. The estimator's simulator settings against the day's logs (laptop)

- **Do:** measure the accelerometer's age on a real log of today's FC (`acc_lpf_hz` 10). The flight runs `ESKF15_ACC_LAG_S 0`, as 0185
  flew (2026-12-06); a non-zero lead waits for this measurement ([status](../status.md), "Open, and whose call";
  [decisions 2026-12-06](../history/decisions.md#2026-12-06): the method, e.g. a deliberate throttle step in the pad hover, and the
  analytic filter delay as a reference only). `gate_map_main_sigma_hv measured` is judged on a replay of 0185, which needs no
  hardware (`gate_map_near_field_m` is 0 since 2026-12-06: [decisions](../history/decisions.md#2026-12-06)).
  The gyro's age (`ESKF15_IMU_LAG_S`, flown 0 and 0 now; the simulator's 0.005) is open the same way.
- **Pass:** a measured age with its uncertainty, for the owner to decide on (and a replay A/B of 0 against it on that log).

## The RATE safeguards of 2026-12-07, on the Jetson and the FC

Added on 2026-12-07 with the fixes of that day ([decisions](../history/decisions.md#2026-12-07)). Each has passed on the laptop against
a fake FC or the simulator's Betaflight; none has met a real Betaflight or an Orin. **All props off.** Do S1 after row 4, S2 and S3 after
row 6, S4-S7 during the dry run (16), and repeat S2-S6 on **every** airframe: they test that drone's FC.

To watch the graph from a second shell on the board, start it where the graph's own processes run, or it sees nothing (the graph is
localhost-only):

```
source /opt/ros/humble/setup.bash && source ~/ros2_ws/install/setup.bash
cd ~/ros2_ws/install/aigp_nodes/share/aigp_nodes/config/fastdds_local
ros2 topic echo --no-daemon /fc/link --field rc_sent
```

`rc_sent` is the frame being sent, in microseconds: roll, pitch, throttle, yaw, then the aux channels.

| # | Check | Do | Pass | Result |
|---|---|---|---|---|
| S1 | V3's GPU code gives what the CPU gives | in `~/ros2_ws/build/aigp_core`, run `./test_v3_cuda`, `./test_v3_lane`, `./test_v3_gpu_comps` and `./test_net_refine` | no `FAILED`, and the `ZeroCopy` cases run, not `SKIPPED`. The laptop cannot run these: its RTX 2060 (architecture 75) lacks an instruction the kernels use (80 and up) | |
| S2 | This FC's rates, receiver map, PID profile and hover throttle | read PREFLIGHT in the dry run | `PASS rate curves: BETAFLIGHT` with the full-stick rates the CLI shows, `PASS receiver map: AETR1234`, the PID profile and a measured hover throttle. A FAIL says what to set; `throttle_limit_type = OFF` and `motor_output_limit = 100` are not checked: read them in the dump | |
| S3 | Nothing is sent to an FC that is already armed | override switch OFF; the pilot arms; then start the dry run; after 10 s the pilot disarms | the event `the FC is already armed: sending nothing until the pilot disarms`, and `/fc/link`'s `frames_sent` 0 and `open` false until the disarm (echo it without `--field`); the stream starts after it. Not with the override ON: an FC that has had no MSP frame since boot goes to RX_FAILSAFE ([FC link](../architecture/fc-link.md), run 0018) | |
| S4 | **The level hold pushes the right way** | in HOVER or COURSE of the dry run, freeze the control loop with `pkill -STOP -x guidance_node`, and hold the drone tilted by hand; then `pkill -CONT -x guidance_node` | within about 0.2 s: the event `control loop stalled: levelling on the FC's attitude at the hover throttle`; tilted right, roll goes under 1500; left, over; nose down, pitch goes under 1500; nose up, over; level, both near 1500; yaw 1500. The Configurator's Receiver tab shows the same. **A wrong sign here means no RATE flight** | |
| S5 | A dry run's throttle never leaves idle | watch `rc_sent`'s third number through S4 and every phase | never above idle (`idle_throttle`), while the sticks move | |
| S6 | 0.2 s is longer than the Jetson's own jitter | after the dry run, with nothing frozen, search `events.txt` for `control loop stalled` and `levelling on the FC's attitude` | none. If there is one, look at the load first; `--rate-stall-s` is the setting | |
| S7 | The measured camera tilt reaches the detectors | `ros2 topic echo --no-daemon --once /est/camera_tilt` (rad) after the `camera_pitch` line | the file's tilt plus that line's correction | |
| S8 | A hover with no gate source still has its camera | a run yaml with `law: hover`, `gate_source: none`, `gate_map: false`, launched with `detector_mode:=none`, dry | `image_source_node` starts on the Argus camera and PREFLIGHT's camera check passes. The laptop has no Argus camera and no `jpegenc` | |
| S9 | `accel_scale` is the right way up | after `./cal` on the new drone, compare `drones.<name>.accel_scale` with the fit in `calibration/<name>/` | each number is 1 / the fit's: an axis that reads high gets a number under 1 | |

The camera, GSC and launch changes of 2026-12-08 ([decisions](../history/decisions.md#2026-12-08)) have met no Orin either. Props off, on
every new board: S10 in the preflight (row 6), the others around the dry run (16).

| # | Check | Do | Pass | Result |
|---|---|---|---|---|
| S10 | The flight's own camera pipeline, and the sensor mode | `tools/preflight_day_one.py`, its camera row and the still it saves; `Camera mode` in the Argus banner | the tap at the camera's rate, 960x540, clock `monotonic`, the picture upright, in colour and not sheared; the sensor mode is the 1920x1080 one ([Calibrate a drone](calibrate-a-drone.md), step 7). Note the row length it prints: 3840 is no padding | |
| S11 | The camera comes back after Argus fails | in HOVER or COURSE of the dry run, `sudo systemctl restart nvargus-daemon` | `camera_failed`, then `camera_restarted` with the time it was away; the dry run goes on; `camera.mkv` plays to the end and its times only rise. If it never comes back, the flight is as it was before this change: on the estimate alone. If Argus hangs in the stop, the node's camera thread hangs with it: write it down | |
| S12 | A cold Argus gives its first picture within 10 s | the first launch after a power-up, `events.txt` | one `camera_started` and no `no picture for` | |
| S13 | GSC's time per frame, and the timing check is steady | `tools/time_detector.py` at 25 W (row 8); `mode_probe` five times (`probe_force:=true`) | GSC no slower than the same clip on the build before (`batch-2`), and the five verdicts agree | |

In the first powered flight (17), read the COURSE line of `events.txt`: it says how long the bridge from the hover point was and what trim
the hover handed over. Look at the first 3 s of COURSE before anything else.

## Watch for in every powered flight

No test provokes these; each has run only in the simulator, a replay or a fake. Note the run, the time and what the console said
whenever one happens (in 12, 17 or 19).

| What | What it should do | Where it was checked | Seen (run, time) |
|---|---|---|---|
| No accepted gate fix for a while | fly on, dead-reckoned inside the corridor and the fence box, a loud ERROR; never land for it (`course_lost: fly_on`, `course_lost_land_s: 0`) | fakes and the simulator (owner, 2026-11-18) | |
| The map fusion LOST | leave LOST only when one assignment of a frame's rows wins for 3 frames, then a normal update (`3ab537f4`) | Gazebo with a 9-12 s blind spell injected: 35 exits, all onto the truth | |
| FC telemetry stale in the air | in RATE, levelled on the FC's attitude at the hover throttle (zero rates if the attitude is the stale one); in ANGLE, level sticks; a rate-limited ERROR, the law resumes when it is back (`8c9cba1f`, 2026-12-07). With the IMU fresh the fences and the corridor still land | the sequencer's tests and fakes | |
| A command gap; MSP or serial errors | the last valid frame repeated; after 0.2 s in RATE the stall guard levels on the FC's attitude at the hover throttle (in ANGLE after 0.5 s, level at the last throttle); MSP errors counted, the port reopened on a serial error | the fake FC on a pseudo-terminal | |
| The fence box or the 4 m corridor | land (unchanged since 0185) | the simulator; the 0185 replay ends on the corridor rule | |
| A main-net or v2 fit whose range is refused | its bearing goes out with no normal (Fix 1, `runs/course.yaml`) | Gazebo, wrong-gate main-net rows 7 to 0; the 0185 replay | |

## Not on day one's list

Checked elsewhere, or for later, so not rows here: the camera 25 deg up and its 31.0 s table (`runs/planned/ml_gsc_course.yaml`, after
the plant is refitted); the course map walked with a 25 deg camera (walks are at 0 deg); `DET_NET_BORDER_PX` (Fix 2, off); the
rolling-shutter correction (off, not flown); the hover ceiling of the Python hover law (status, finding 4).

The RC stream's rate: [status](../status.md#before-the-first-se3-flight) item 2 and [The full stack in the simulator](sim-full-stack.md)
say 200 Hz; `runs/course.yaml` and `runs/course_0185.yaml` set `rc_hz: 100`. Read the rate the run's bundle records in 16, and correct
whichever page is wrong.
