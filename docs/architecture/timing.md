# Timing

How old each piece of information is when the loop acts on it, in the full-stack simulator
(se3 in RATE on the Betaflight SITL, Brian's plant, Gazebo with the
venue look, the camera stage, V3: the runs of 2026-11, flown by `tools/sim_runs/full.sh`, which is at the tag
`archive/pq2-full-research`) and, where the board's log has it, on Gollum in run 0185.
`sim/tools/timing.py B --root DIR` prints the table for a sim run; a scenario with `timing` in its `score:` runs it after every flight.

All numbers below are **measured** over COURSE. The sim columns are 0052 (before the two stage
changes of 2026-11-04) and 0054 (after); 0185 is the board, the Python stack that flew PQ1.
The C++ ROS graph on a Jetson (Gimli, on the bench, 2026-12-08) is in
[its own section](#the-c-ros-graph-on-gimli-2026-12-08).

## The vision path: the pose to the fused fix

| Hop | 0185 board | 0052 sim | 0054 sim | How it is measured |
|---|---|---|---|---|
| the pose sent to Gazebo -> rendered | — | 14 | 13 | stage CSV: `t_render - t_truth` |
| rendered -> at the relay | — | 41 | 36 | `t_arrive - t_render`: a 2656 x 1562 picture (12.4 MB) over gz-transport |
| at the relay -> out of the camera stage | — | 101 | 55 | `t_out - t_arrive`: the queue, the wait for the pose, the stage's work (52 / 42) |
| **capture -> handed to the detector** | **22** | **157** | **105** | `camera_frame`: `t_handoff_s - (stamp + cam_dt)` |
| the detector | 16 | 39 | 32 | `det_ms` |
| DDS, the frame queue, the wait for the control tick | 75 | 16 | 12 | the remainder of the medians |
| **capture -> fused** | **113** | **212** | **149** | `mapgate`: `t_mono_s - t_cap` |
| pictures a second reaching the detector | 30 | 17.8 | 21.8 | |

Medians, ms. p95 of capture -> fused: 157 (0185), 277 (0052), 209 (0054).

- **The stamps are right; only the age is wrong.** `t_cap` equals the true pose time to the ms
  (`fixes.py`'s best shift 0-5 ms), and the ESKF rewinds 1.2 s (`REWIND_BUF_S`), past the worst
  fix seen (366 ms). So a late fix is fused at its true epoch. What the delay costs is that the
  estimate between fixes is dead reckoning for longer.
- **The sim is slower than the board, and the excess is before the detector.** On the board the
  camera hands a frame over 22 ms after the exposure. In the sim, Gazebo's transport of a large
  render (36-41 ms) and the camera stage (42-52 ms of work) add 80-130 ms. The stage's work grows
  with the motion: about 3 ms per exposure instant, and a fast turn needs 16-64 instants.
- **The board's 75 ms of "rest" was the Python stack** (the vision worker process, its queue, the
  20 ms loop). The ROS graph's is 12-16 ms. The C++ stack on the Jetson has not been timed.
- **Changed 2026-11-04:** the stage keeps only the newest picture while it is busy
  (`stage_queue`, default 1; it was 2), and the GPU stage reads its counters once per picture
  instead of once per instant (output identical: `test_camera_stage.py` 26/26).

## The control path

| Hop | 0052 | 0054 | How it is measured |
|---|---|---|---|
| the IMU sample's age when stamped | 5 | 5 | `fc_imu` gyro laid on the plant's body rates; MSP round trip p50 0.7 ms |
| the estimate behind the truth | -3 | 6 | the shift that lays `est` velocity on the truth's (0 within the fit's noise) |
| the control tick period | 20.0 (p95 20.1, max 25) | 20.0 (max 22) | `cmd.csv`; 0185: 20.0 (p95 20.5, max 25) |
| the sticks -> the FC's channel | 12 | 18 | `link.py`: the throttle sent laid on MSP_RC; 32-43 ms on the real drone (0185) |
| se3's roll rate -> the plant's | 31 | — | `course.csv` `wr_cmd` laid on the plant's `wx`: the tick, RC, Betaflight's rate loop, motors, airframe |
| the plant's publish period | 1.0 | 1.0 | `/sim/motors` |

The rate-loop fit needs a full course; on 0054's 8 s it is not meaningful (it reads 149 ms, the
edge of the search).

## The lockstep simulator (the default since 2026-11-04)

On this laptop the real-time SITL froze 7-96 times a run (10-60 ms each) as the host's load varied,
and three of seven runs crashed on it (0051 flipped on the climb-out; 0056, 0057 left the hover).
The simulator now flies Betaflight's lockstep build: `sim_node` steps the plant and the SITL one 8 kHz
gyro tick at a time, at most `RTF` (0.5) x real time, and publishes the plant's time as `/clock`;
every other node runs on it. A stall of the host stops time for the whole graph, so the FC is never
starved: 0059-0061 had 0 freezes. `sim_node` is then also the FC link, on fc_link's own cores
(`PollSched`, `TxCore`, the codec, `fc_topics.hpp`); `fc_link_node`'s threads and serial driver are
covered by `LOCKSTEP=0` and the drone.

Under lockstep the work done in wall time (the stage, the detector) costs only `RTF` x as much sim
time, so the latencies are set to the board's instead:

| | 0059 (none set) | 0061 (set) | 0185 board |
|---|---|---|---|
| capture -> fused, median | 71 ms | 112 ms | 113 ms |
| sticks -> the FC's channel | 18 ms | 37 ms | 40 ms |
| se3's roll rate -> the plant's | 7 ms | 28 ms | — |

The detector node holds each frame's sightings to capture + 0.10 s (`hold_s`), and the lockstep link
delays each RC frame 10 ms (`stick_delay_s`). The added link delay is not additive: 22 ms took the
measured delay from 18 to 53 ms (0060), 10 ms to 37 (0061).

## The C++ ROS graph on Gimli (2026-12-08)

Gimli's Jetson Orin (JetPack 6.2, 25 W), `main` at `640295b` built on the board, `detector_mode:=ml_gsc`,
each run with the logger's bag off (`aigplog` only) and on (`sink:=rosbag2 bag_on_drone:=true`). Measured by
Alexander (2026-12-08); `tools/ros2/graph_timing.py analyze` per run, `compare` across runs. Two kinds of run:

- **Bench replay**, 3 off + 3 on: `drone.launch.py bench_replay:=<case.json> probe:=false`, the preflight's own
  case (Frodo's `day_one_0200`: 30 s of its FC log played by `log_replay_node`, its camera mkv by `image_source`).
  The run file adds `hover_throttle: 0.21` (Frodo's) as a stand-in: at `640295b` Gimli had no hover throttle, and
  without one the sequencer never engages, so the estimator never fuses (`main` has given Gimli Gollum's 0.215
  since: Jack, 2026-12-08, `onboard/autonomy.yaml`). The analysis stops at the recording's last IMU
  record; after it the link is silent and the run lands on a stale estimate, which is the recording ending.
- **Live, unarmed**, 2 off + 2 on, 90 s each: Gimli's camera and its FC on `/dev/ttyTHS1`, a dry run with
  `bench: true` (FC disarmed, ARM never sent, throttle at idle) and `hover_throttle: 0.215`. No gate was in
  view, so nothing was fused: the sequencer engaged, held idle in RAMP for 40 s waiting for gate 1's camera
  pitch, then ended the run. The control loop, guidance and the estimator ran throughout.

In the replay the FC records are the recording's, so the IMU period and the MSP round trip there are Frodo's
link, not Gimli's. Every latency at the logger is an upper bound: the logger is one single-threaded process.
The method, the commands and the analysis scripts are in `diagnostics/2026-12-08_gimli_graph_timing/`.

### From the detector's input to the fused fix (bench replay)

Pooled over the 3 runs each way, accepted first rows; ms, p50 / p95 / p99 / max:

| Hop | bag off (n 2033) | bag on (n 2040) | How it is measured |
|---|---|---|---|
| **capture -> fused** | **60.1** / 66.2 / 70.0 / 120.3 | **60.0** / 66.3 / 71.7 / 120.9 | `mapgate`: `t_mono_s - t_cap` |
| the frame's stamp -> handed out (the mkv's decode) | 12.7 / 16.1 / 16.8 / 19.6 | 12.7 / 16.0 / 17.1 / 17.9 | `camera_frame`: `t_handoff_s - stamp` |
| the detector | 23.4 / 29.8 / 32.5 / 43.9 | 23.4 / 29.4 / 33.2 / 44.5 | `det_ms` |
| the rest: DDS, the detector picking it up, the fusion | 1.1 / 1.9 / 5.6 / 12.7 | 1.2 / 2.2 / 6.9 / 23.2 | handed out -> fused, less `det_ms` |
| rows over 120 ms / over 150 ms | 1 / 0 | 1 / 0 | |

The parts add up: 22 (`cam_dt_ms`) + 12.7 + 23.4 + 1.1 ≈ 60. The rows near 120 ms are GSC's (its own
out-of-sequence window is 150 ms; the preflight warns at 120, 0.8 x 150). Fusion itself (`offer_ms`) is
0.4 ms p50, 0.7-1.2 p99. The main net's frame: p50 23.0-23.3, p99 32.8-33.7, max 45-60 ms against the 33.3 ms
`frame_deadline_ms`; 23-30 of 863 frames cut at the deadline, 6-11 over it, 7-8 camera frames never seen (the
image topic is keep-last 1). GSC solved 842-848 of 865 frames and published 0-4 rows: the primary had already
ranged the rest.

### Gimli's camera (live)

- 30.0 frames a second, interval p99 35.4-35.7 ms, max 38.7; no frame missing; the detector never saw 0-1 a run.
- **The stamp is the hand-off, not the exposure.** `camera_frame` is written at the pipeline's
  `identity name=stamp`, right after `nvarguscamerasrc` (`native/camera/gst_camera.cpp`), and its stamp is the
  buffer's PTS: `t_handoff_s - stamp` is 0.03 ms p50, 0.1 p99. The exposure -> stamp delay is in no record. The
  estimator's `t_cap = stamp + cam_dt` relies on `cam_dt_ms` -22, measured on **Gollum** from gyro against optical
  flow ([decisions, 2026-09-19](../history/decisions.md#2026-09-19)); it has not been measured on Gimli. Each ms it
  is wrong puts a fused fix v ms off along the track at speed v: 5 cm per 10 ms at 5 m/s.
- **The detector's picture takes a different branch.** The tap is `tee -> queue -> nvvidconv` to BGRx at 960 x 540,
  then `handle_tap` copies it to BGR pixel by pixel on the CPU, then `image_source`'s `publish` copies it into a
  1.5 MB `sensor_msgs/Image` that goes out over DDS. The sightings reach the logger 55.7-56.7 ms p50
  (p95 62.1-62.5) after `t_cap` (bag: `/vision/sightings` header -> receipt), which is 34-35 ms after the stamp.
  The detector's own share is 25.2-26.1 ms (`det_ms`), which leaves about 8.5 ms for the tap branch, the copies
  and DDS. That figure is by subtraction of medians; the hops were not timed one by one. The same remainder is
  about 1 ms in the replay, where the mkv source hands out the decoded frame directly.
- With a gate in view, capture -> fused on Gimli's camera would be about 22 + 34.5 + 0.5 ≈ 57 ms p50, more if
  a real gate costs the detector more. That is inferred, not measured: no gate was in view.

### The detector and GSC on live frames (no gate in view)

| ms | replay (6 runs) | live (4 runs) |
|---|---|---|
| main net frame p50 / p99 / max | 23.0-23.3 / 32.8-33.7 / 45-60 | 25.6-26.6 / 34.0-36.0 / 62-70 |
| letterbox p50 | 6.0-6.4 | 5.6-5.7 |
| TensorRT p50 | 10.5-10.9 | 11.3-11.5 |
| decode and publish (`pose_publish_ms`, the DCC on the CPU) p50 | 4.5-4.6 | 7.0-8.1 |
| frames cut at 33.3 ms | 23-30 of 863 (3 %) | 59-177 of 1371-1463 (4-13 %) |
| GSC chain p50 / p99 | 30 / 49-57 | 32 / 40-41 |
| GSC frames with a group not admitted or cut late | 508-521 of 842-848 (60 %) | 1145-1305 of 1369-1464 (84-89 %) |
| GSC rows published | 0-4 | 0 |
| GPU busy, mean / p99 (`tegrastats`) | 33-35 % / 93-99 % | 28-31 % / 92-97 % |

What pushes the main net over its 33.3 ms budget more often on live frames is the CPU decode, 3 ms slower on the
room's frames. The cause was not isolated; more candidates in the clutter is the likely one. GSC has about 5
candidate groups a frame in both and runs out of time on most frames: 58-79 % of its groups are never admitted,
and in the room 538-687 more a run are cut late (29-53 in the replay). A cut frame is published with what was
finished by the deadline, and the image topic keeps only the newest picture, so being over budget costs frames,
not added latency.

### The control path

| | replay (Frodo's recorded link) | live (Gimli's FC) | How it is measured |
|---|---|---|---|
| IMU period p50 / p99, ms | 5.0 / 15.3 | 5.1 / 6.4-6.7; over 20 ms once in 2 of 4 runs, in PREFLIGHT | `fc_imu` arrivals (200 Hz) |
| MSP round trip p50 / p99 / max, ms | 1.4 / 10.5 / — | 1.1-1.2 / 2.0-2.3 / 5.6-6.3 | `fc_imu`: `t - t_sent` |
| control tick p50 / p99 / max, ms | 20.0 / 20.7-21.7 / 24.8 | 20.0 / 20.2-21.0 / 25.2 | `cmd`; 1 tick over 25 ms in 8306 live, 0 in the replay |
| the estimate's age at the tick p50 / p99, ms | 2.5-4.0 / 10.5-15.2 | 3.3-4.8 / 5.8-8.4 | bag: the newest `/est/state` at each `/seq/status` |
| guidance behind the tick, ticks p99 / max | 0 / 2 | 0 / 1 | bag: `/guidance/status` `loop_n` against `/seq/status` |
| `/est/fusion` behind the tick | 0 | 0 | the same |
| `/seq/status` -> `/cmd/sticks` p50 / p99, ms | 0.6 / 3.0-4.1 | 0.5 / 2.2-2.6 | bag: the same tick's stamp |

- `/est/state` goes out on every IMU sample, and guidance takes the newest (keep-last 1), so each 20 ms tick
  flies on an estimate 3-5 ms old. Gimli's live link is cleaner than the recording's: no IMU gap over 20 ms
  while the loop ran.
- Fixes arrive about 60 ms after the exposure, about three ticks late. They are fused on arrival at their own
  epoch (the ESKF rewinds 1.2 s), so their age costs dead-reckoning time, not a wrong epoch. p99 is 70-72 ms,
  about 50 ms inside the preflight's 120 ms bar.
- Neither the vision path nor the bag moved the tick: 50 Hz, p99 within 1.7 ms of 20 ms in every run.
- Two live runs had one 60-65 ms gap in the IMU stream, in PREFLIGHT, 0.2 s before the camera pipeline started.
  The next sample's round trip was 1.1 ms, so the poll went out late; the FC was not slow. There was none
  while the loop ran.
- The estimator's decimated `est` log record pauses for about 2 s at a time in PREFLIGHT while `/est/state`
  keeps flowing. That is a pause in the record, not a stall; `graph_timing.py` times the record from the
  first tick on.

### The control path at `loop_hz` 100, `rc_hz` 200 (the same afternoon)

`runs/course.yaml` sets `loop_hz: 100` and `rc_hz: 200` since 2026-12-08 (Alexander; 50 and 100 until then). Same board,
same build, same runs: 6 bench replays and 4 live unarmed runs, bag off and on. The morning's four live runs were analysed
again with the same `graph_timing.py` as the baseline. Method and per-run numbers: `diagnostics/2026-12-08_gimli_loop100_rc200/`.

| live (Gimli's FC) | 50 / 100 (morning) | 100 / 200 | How it is measured |
|---|---|---|---|
| control tick p50 / p99 / max, ms | 20.0 / 20.2-21.0 / 23.0-25.2 | 10.0 / 10.9-11.4 / 14.6-15.6 | `cmd` |
| ticks over 1.25 ticks / over 2 ticks | 0-1 / 0 of ~2080 | 11-20 / 0 of ~4150 | the same |
| RC frames sent a second | 100.0 | 200.0 | bag: `/fc/link` `frames_sent` |
| MSP round trip p50 / p99 / max, ms | 1.1-1.2 / 2.0-2.3 / 5.6-6.3 | 1.1-1.4 / 2.2-2.6 / 5.2-6.7 | `fc_imu`: `t - t_sent` |
| IMU period p50 / p99, ms | 5.1 / 6.4-6.7 | 5.1 / 6.6-6.9 | `fc_imu` arrivals |
| the estimate's age at the tick p50 / p99, ms | 3.3-4.8 / 5.8-8.4 | 2.0-4.9 / 6.1-7.9 | bag |
| `/seq/status` -> `/cmd/sticks` p50 / p99, ms | 0.5 / 2.2-2.6 | 0.5 / 3.0-3.2 | bag |
| guidance behind the tick, ticks p99 / max | 0 / 0-1 | 0 / 1 | bag |
| CPU mean p50, % | 35-41 | 37-41 | `tegrastats` |

- **The tick holds 100 Hz.** Its jitter is the same in ms as at 50 Hz (p99 about 1 ms over, the worst about 5 ms over), so
  against the tick it doubled: the worst tick was 1.56 ticks, and none reached 2. In the replays: 10.0 / 11.0-12.0 /
  14.5-15.5 ms (the morning's 20.0 / 20.7-21.7 / 22.6-24.8), 6-18 of ~2390 ticks over 1.25 ticks, none over 2.
- **The link carries 200 RC frames a second.** The MSP round trip moved at most 0.3 ms at p50 (one run of four), and the IMU
  still comes at 200 Hz. About 260 polls and 200 RC frames a second is ~460 of the FC's 2000 serial ticks.
- **Live, the main net went over its 33.3 ms budget more often:** 267-353 frames cut of 1377-1457 (the morning's 59-177 of
  1371-1463). The CPU decode grew (`pose_publish_ms` p50 / p95 7.8-9.2 / 14.1-15.3 against 7.0-8.1 / 12.1-13.2); the letterbox
  and TensorRT did not. In the replays, on the same frames as the morning's, nothing changed (24-36 frames cut, the morning's
  23-30; decode p50 4.5-4.6 both; capture -> fused 60 ms p50). Whether the live change is the room's frames, which were not the
  morning's, or the busier CPU was not isolated. A cut frame costs a frame, not latency.
- In the bag-on replays the logger-side tick -> sticks p99 is 86-101 ms (the morning's 63-72): the logger's stall at the run's
  open now holds more than 1 % of the replay's ticks. Guidance's lag there reached 4-5 ticks at most (40-50 ms; the morning's
  2, 40 ms), p99 0.
- The morning's first session-start finding recurred in one live run (`l2_off`: "no RATE flight on default rate curves").
  It was fixed later that day (see "Found at session start").
- **Not measured:** the sticks -> FC channel delay at 200 Hz, and whether Betaflight applies an override on each MSP frame
  ([The FC link](fc-link.md)'s TODO). The simulator profiles (`runs/gazebo*.yaml`) and `course_0185` still run 50 / 100, and se3's
  `predict_s` 0.03 was tuned in the simulator at 50 Hz. Three Gazebo flights of `course` at 100 / 200 tracked as at 50 / 100
  (2026-12-08, [status](../status.md#2026-12-08-the-audits-tier-3)).

### The bag on and off

- **No measurable effect on the timing.** Capture -> fused p50 60.1 vs 60.0 ms, p99 70.0 vs 71.7; the detector
  23.4 both; the tick's p99 20.8 vs 21.5 (replay) and 20.2-21.0 vs 20.5-20.6 (live); CPU mean p50 35-40 % vs
  39-41 % (live).
- **The logger stalls once, at the run's open**, while it writes the pre-roll (6.6-9.3 s of messages) into the
  bag: nothing reaches it for 220-340 ms. Only the logger waits. The tick, guidance and the estimator carry on
  (the tick's max over each whole run is 23-25 ms), and the bag lost nothing (its `/fc/imu` count equals the
  log's `fc_imu` count in both live runs). The logger-side tick -> sticks p99 of 63-72 ms in the replays is
  this one stall, spread over a short run.
- Size: 9.9 MB per 51 s live run, about 12 MB a minute.
- **The bag makes the logger a subscriber of `/seq/guidance_cmd`, `/seq/est_cmd` and `/seq/status`**
  (`BAG_TOPICS`, `logger_node.cpp`). The sequencer's session gate waits for "guidance is listening" as
  `get_subscription_count() >= 1` (`sequencer_node.cpp`, `session()`), so the logger alone passes that gate.
  See the next section.

### Found at session start

Both are in the code at `640295b` and still on `main` at `a085be1`: the sequencer's session gate and `beat()`,
`guidance_node.cpp`, `fc_link_node.cpp` and `logger_node.cpp` are the same in both. The first is fixed on `alex_dev`
(Alexander, 2026-12-08: "Make the fix for it"; `diagnostics/2026-12-08_begin_flight_rate_curves`). The second is not.

1. **A BEGIN_FLIGHT that reaches guidance before its `/fc/link` has the rate curves can switch off landing on a
   guidance error for the whole flight.** `flight()` sends BEGIN_FLIGHT as the session starts. In RATE, if guidance's own
   `/fc/link` subscription has no MSP_RC_TUNING yet, guidance's `make_hover` throws and guidance keeps `refused_`
   until its next command. The sequencer's copy having the curves is not enough: with the session held until it did
   (round 1 of the fix), guidance still refused, 0.39-0.46 s after the link opened. On the loop's first ticks (WAIT_ARM) the sequencer's
   `beat()` sees the refusal, sets `handled_error_n_` to the maximum and calls `request_land`. `request_land` does
   nothing outside TAKEOFF..COURSE. Nothing resets `handled_error_n_` until the next flight, so
   ENTER_TAKEOFF builds the hover law and the flight flies, but a later guidance error (for example "the
   estimator's state is N s old") never lands it. Guidance still answers every tick, so the "guidance silent"
   check does not fire either; the transmitter's stall guard flies. Seen in 1 of 10 runs (`l1_off`: `FAIL
   guidance: no RATE flight on default rate curves: MSP_RC_TUNING: 0 bytes, want 23`, 0.41 s after the link
   opened). In the replays the same error path landed the drone on the next tick (`r1_on`: "the estimator's
   state is 2.3 s old" at loop 1309, LAND 19 ms later).
   **Fixed (2026-12-08, `guidance_node.cpp`):** at BEGIN_FLIGHT in RATE without the curves guidance logs
   `hover law: waiting for the FC's rate curves` and builds the law from the first `/fc/link` that carries them.
   If they never come, ENTER_TAKEOFF refuses, and in TAKEOFF the sequencer lands. On Gimli, unarmed, bag off:
   - HEAD's guidance refused in 7 of 7 start-ups;
   - the fix refused in none of 6, and built the law from the FC's curves in all 6 (in 4 after waiting 22-178 ms).
2. **With the bag on, BEGIN_FLIGHT can go out before guidance listens, and is lost** (`/seq/guidance_cmd` is
   reliable but volatile). Seen in both live bag-on runs. The bag has the command at the session's start,
   0.34-0.35 s after the logger's first message, and guidance logged neither outcome ("hover law: rate curves
   from FC" or the refusal). Every other run logged one of the two: the 5 bag-off runs, and the 3 bag-on
   replays, whose sessions started 1.07-1.08 s after the logger's first message. This is the loss the session
   gate was added for (2026-10-02). The first flight still gets its law: ENTER_TAKEOFF builds it again
   (`guidance_node.cpp`, `on_cmd`).

## Not measured

- The C++ stack in flight on the Jetson: the Gimli numbers above are on the bench, the FC disarmed, and the
  live runs had no gate in view.
- The exposure -> stamp delay of Gimli's camera (`cam_dt_ms` is Gollum's), and the hops of the camera's tap
  branch one by one.
- The camera's own video, as a timing load. `main`'s `drone.launch.py` writes each run's `camera.mkv` by default since
  Batch 2 (`530051e`: `record_video:=true`, about 1 MB a second; `image_source_node` copies the encoded stream).
  `640295b`, which these runs built, has no such argument, so they recorded none. A logging run with video was made on
  Gimli later that day (`diagnostics/2026-12-08_gimli_video_logging`), but it was not timed.
- The SITL's own stalls are counted by `freeze.py`, not timed per hop: 12-28 freezes of 10 ms or
  more a run under real-time scheduling, the longest 45-60 ms. 0051 flipped on the climb-out
  after one.

## Options not taken

- A smaller Gazebo render would cut the transport and the stage's work, but changes the picture
  the detector sees (Neel's).
- A delay added in the sim to match the board cannot work while the sim is the slower one.
