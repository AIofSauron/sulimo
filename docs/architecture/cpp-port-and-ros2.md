# The C++ port and ROS 2

The stack that flew Gollum 0185 is one Python process and one Python worker, with three C++
extension modules underneath. The `ros2-port` branch (done 2026-10-02, since merged; the C++ graph is
the default since 2026-11-11, [The ROS 2 graph](ros2.md)) changed that in two steps: **first the whole
stack was ported to C++**, module by module, each one switched in beside its Python original;
**then the finished C++ library was wrapped in ROS 2 (rclcpp) nodes**. This page is the design of
both, written before the work (its tense is the plan's): what the stack is today, where it is cut into modules, what each module's interface is
(written so it becomes a ROS message without change), how the port is proven not to regress, the
order of the stages, and the ROS 2 node graph at the end.

The design was phase 1 of the plan (survey, interview, design; 2026-09-25). Since then the port
has been built stage by stage on `ros2-port`: the [stage table](#stage-order) says what is done
and what each stage was held to. Stages 0 to 6 are done, and so is the glue the guidance and estimator nodes need
(`Guidance`, `FusionHost`); the ROS 2 stages (R0 to R4) are not.

!!! warning "No board, nothing flight-verified"
    There is no drone any more. The bar for every stage is "computes the same thing as the stack
    that flew 0185" (its Python and its three C++ modules, as they ran), measured on the recording
    of 0185 and on scripted fake flights. The target
    machine is a laptop under **WSL2 Ubuntu 22.04**; the code stays buildable for a JetPack 6
    board, but nothing on this page will have flown.

## Why, and in what order

What ROS 2 is for here (the interview, 2026-09-25):

- **tooling and visibility**: Foxglove, `ros2 topic`, bags that other tools read;
- **simulation**: Gazebo Harmonic closing the loop where the board used to;
- **modularity**: a module is a node with a message interface, not a set of fields on
  `StartSequence`;
- **rigorous timestamps and message passing**: every sample carries its stamp in a header, and
  modules exchange data through topics instead of shared objects under one lock.

The order was settled in the same interview: **C++ first, then ROS 2**. An earlier idea (a thin
ROS shell around the Python first, the detector first) was dropped. The reasons: a port done
inside the running Python process can be proven module by module against the stack that flew,
with the same tests that already prove the ESKF; and a ROS node written around a finished,
already-proven library is a thin wrapper that cannot change the numbers.

## The stack today

Board: Jetson Orin NX, JetPack 6.2 (Ubuntu 22.04, CUDA 12.6), system `python3.10`, numpy 1.21.5,
NVIDIA's OpenCV 4.8. No ROS anywhere in the repository. Build is `native/build.sh` (g++ and nvcc,
vendored pybind11 2.13.6 and Eigen 3.4.0, `-ffp-contract=off`); deploy is `sync-drone.sh push`;
launch was `./run` (removed 2026-12-08), which started `onboard/start_sequence.py` detached on the board
([Overview](overview.md)).

### Threads and processes

| Thread (in `start_sequence.py`'s process) | Does | Rate |
|---|---|---|
| `fc-poll` (`onboard/seqlib/link.py`, `Poller`) | MSP request/reply; IMU into the ESKF's predict under `est.lock`; attitude into `update_level_fc` | IMU 200, attitude 50, status 5, rc 5, altitude 2, battery 1 Hz |
| `msp-rx` (`onboard/msp/msp.py`, `MSPLink`) | the serial reader, `/dev/ttyTHS1` held exclusive at 460800 | — |
| `msp-rc-tx` (`onboard/msp/msp_rc.py`, `RCTransmitter`) | resends the latest `set_control(roll, pitch, yaw, throttle)` | 100 Hz |
| main (`StartSequence.control`) | the phase machine, vision fusion (`_poll_map`, under `est.lock`), the control law, the RC setpoint | 50 Hz timer |
| GStreamer (`onboard/sysid_logger.py`, `CameraCapture`) | Argus 1080p30 to H.264 `camera.mkv`, plus a 960x540 BGR tap | 30 fps |
| `gate-feeder` (`onboard/seqlib/sources.py`) | the newest tap frame and the attitude at its capture, to the worker over an `mp.Pipe` | the detector's rate |
| `aigp-topic-log` (`onboard/topic_log.py`) | the `.aigplog` writer | — |

The worker process `onboard/vision_proc.py` runs the V1pV2 detector (C++ cascades and CUDA
underneath, but `gate_detector.py`'s 6.4k lines, the `gate_*_v2.py` modules and
`Sighting.from_observation` are Python) and sends back lists of `map_fusion.Sighting`.

### What is C++ already

| Module | Source | Python original |
|---|---|---|
| `_eskf15_native` | `native/eskf/` | `flight_client/eskf15.py` |
| `_gate_native` (the v1 cascade) | `native/detector/` | parts of `gate_detector.py` |
| `_gate_v2_native` (v2 stages, CUDA mask) | `native/detector_v2/` | `gate_segment_v2.py`, `gate_corners_v2.py`, `gate_verdict_v2.py`, `gate_localize_filter_v2.py` |

Everything else on the flight path is Python, about 19k lines. The largest files are
`gate_detector.py` (6.4k), `start_sequence.py` (3.1k), `sysid_logger.py` (2.1k) and
`gate_corners_v2.py` (2.0k).

### The hard spots

The design has to go around these, and each one is named again where a seam handles it:

1. **One lock, `est.lock`.** The poller thread predicts the filter under it; the main thread
   fuses vision under it and reads the pose under it.
2. **IMU predict inline on the poll thread.** The estimator's cost is paid inside the MSP poll
   loop (`meta.json`'s `estimator_predict_max_ms` exists because of it).
3. **Two writers on the RC setpoint**: the control tick and the stall guard, which streams a
   level frame at the last throttle when the control loop stops.
4. **The `StartSequence` god object**: about 60 fields that the phases, the laws and the
   watchdogs read and write.
5. **Unlocked cross-thread reads** (`Poller.last`, the gate source's counters read by the
   control thread).
6. **Log schemas that differ** between `sysid_logger.py` and `start_sequence.py`, and are
   defined by the order of a `pub(...)` call rather than declared.
7. **Wall-clock budgets in the vision path**: `VIS_OBSERVE_BUDGET_MS` (25), `DET_V2_BUDGET_MS`
   (30) and `DET_V2_OBSERVE_BUDGET_MS` (35) in `flight_client/params.yaml`. They make a
   detector's output depend on how fast the machine was that frame.

## Module seams

Seven modules. Each is a C++ library with a plain struct interface now and an rclcpp node later;
each struct mirrors the ROS message it becomes, field for field, so the node is a copy and a
publish. Units and frames are the ones the Python uses today: SI, NED world (`map_ned`), FRD
body (`base_link_frd`), time in seconds on the session's monotonic clock.

```mermaid
flowchart LR
    FC(["Betaflight FC"])
    CAMHW(["camera"])
    subgraph lib["C++ library (one namespace per module)"]
        direction LR
        fcl["fc_link"]
        cam["camera"]
        det["gate_detector"]
        est["estimator + map_fusion"]
        gui["guidance / control"]
        seq["sequencer"]
        log["logging"]
    end
    FC <--> fcl
    CAMHW --> cam
    fcl -- "ImuSample, FcAttitude" --> est
    cam -- "Image + stamp" --> det
    fcl -- "FcAttitude (at capture)" --> det
    det -- "Sighting[]" --> est
    est -- "EstimatorState" --> gui
    seq -- "Phase, Reference mode" --> gui
    gui -- "StickCommand" --> fcl
    fcl -- "FcStatus, FcRc, FcBattery" --> seq
    est -- "EstimatorState" --> seq
    fcl & cam & det & est & gui & seq -.-> log
```

### 1. `fc_link`

The MSP driver, the poller, the RC transmitter, the stale-command neutralise and the throttle
clamp. About 1.1k lines of Python (`msp.py`, `msp_rc.py`, `seqlib/link.py`, `seqlib/consts.py`).

| Direction | Struct | Fields (from `seqlib/link.py`'s `pub` calls) |
|---|---|---|
| out | `ImuSample` | `stamp`, `t_sent`, `acc_counts[3]` (int16, FC board axes), `gyro_counts[3]` |
| out | `FcAttitude` | `stamp`, `roll_deg`, `pitch_deg`, `yaw_deg` |
| out | `FcAltitude` | `stamp`, `alt_m`, `vario_mps` |
| out | `FcStatus` | `stamp`, `armed`, `mode_flags`, `arming_disable_flags` |
| out | `FcRc` | `stamp`, `channels[]` (uint16, Betaflight function order) |
| out | `FcBattery` | `stamp`, `voltage_v`, `amps`, `mah` |
| in | `StickCommand` | `stamp`, `roll`, `pitch`, `yaw` (each in [-1, 1]), `throttle` (fraction), `aux[]` |

The raw counts stay raw at this seam: the axis map (`--imu-axes x,-y,-z`) and the scales (512
counts per g, 16.4 counts per deg/s) belong to the estimator, as they do now. The transmitter's
safety rules (its docstring, [The FC link](fc-link.md)) move whole: no command within
`command_timeout_s` gives neutral sticks, minimum throttle and AUX1 low; `max_throttle` clamps
whatever is asked; an exception stops the stream so the FC fails safe.

Hard spot 3 is settled here: **one writer**. The stall guard becomes the transmitter's own
second timeout (a level frame at the last throttle after the control-loop timeout, before
`command_timeout_s`), not a second thread writing the setpoint.

### 2. `camera`

An **image-source interface** with three implementations: playback of a `camera.mkv` (frames
at their recorded capture times), the Gazebo camera, and Jetson Argus through GStreamer (kept,
not testable without a board). Out: the 960x540 BGR tap image and its capture stamp on the
session clock. Recording (`camera.mkv`, the encoded pre-roll ring) moves to the logging module.

| Struct | Fields |
|---|---|
| `Image` | `stamp` (capture), `frame` (index), `width`, `height`, `encoding` (`bgr8`), `data` |

### 3. `gate_detector`

Image plus the FC attitude at capture in, `Sighting[]` out: the V1pV2 path of
`vision_proc.py`. The largest port, because the orchestration around the existing C++ stages is
Python (`gate_detector.py` 6.4k lines, the `gate_*_v2.py` glue, `Sighting.from_observation`).

| Struct | Fields (from `map_fusion.Sighting` and the `gate` topic) |
|---|---|
| `Sighting` | `t_cap`, `frame`, `det`, `pos_body[3]`, `normal_body[3]` + `has_normal`, `range_trusted`, `range_sigma_m` (NaN = none), `reproj_px`, `area_px`, `method`, `opening_center` |
| `SightingArray` | `stamp` (= `t_cap`), `frame`, `det_ms`, `sightings[]` |

The budgets (hard spot 7) become explicit config fields; `0` means none, as today. Every
identity test runs with them at 0.

### 4. `estimator` + `map_fusion`

Kept **together**, because fusion mutates the filter: a sighting is fused at its capture time by
rewinding the ESKF to that epoch over its IMU buffer and replaying forward (`rewind_scope`,
`apply_at`), and the association (`MapFusion.offer`, `Reloc`) reads and resets the pose. Splitting
them across a message boundary would turn one exact rewind into a race.

| Direction | Struct | Fields |
|---|---|---|
| in | `ImuSample`, `FcAttitude` | from `fc_link` |
| in | `SightingArray` | from `gate_detector` |
| out | `EstimatorState` | `stamp`, `p[3]`, `v[3]` (NED), `q[4]` (FRD to NED), `rpy[3]`, `acc_bias[3]`, `gyro_bias[3]`, `sigma_p`, `sigma_v`, `at_rest`, `armed` (the `est` topic) |
| out | `MapGateResult` | per sighting: `t_cap`, `status`, `gate`, `accepted`, `bearing`, `method`, `range_m`, `az_deg`, `el_deg`, `reproj_px`, `nis`, `nis_f`, `deweight`, `sig_h`, `n_hyp`, `reloc`, `det_ms`, `offer_ms`, `n[3]` (the `mapgate` topic) |
| out | `AssocStatus` | `n_offered`, `n_accepted`, `n_bearing`, `n_reloc`, `lost_s`, `sig_h`, `n_hyp` (the `assoc` topic) |

Hard spots 1 and 2 are settled inside this module: it owns its own lock (or, in ROS, one
single-threaded callback group), and IMU arrival only **queues** a sample; the predict runs on
the estimator's own thread, not the poller's.

### 5. `guidance` / `control`

`geo_tracker`, `course_path` and `course_progress`, `pq1_spline`, the yaw laws
(`aigp.traj.yaw`, `yaw_plan`), `aigp.control.kernels`, `hover_controller`, `gate_hold`: state
in, `StickCommand` out. The Python already has the interface in `flight_client/aigp/types.py`,
and it is kept:

| Struct | Fields (`aigp/types.py`) |
|---|---|
| `ControlState` (`State`) | `t`, `p[3]`, `v[3]`, `rpy[3]`, `w[3]`, `z_up`, `vz_up`, `sigma_p`, `u_hover` |
| `Reference` | `p[3]`, `v[3]`, `a[3]`, `yaw`, `yaw_rate`, `s`, `mode` (`FULL`, `VELOCITY`, `LEVEL`), `done` |
| `Command` | `sticks[3]`, `throttle`, `att_ref[2]`, `w_cmd[3]`; `diag` becomes the typed `course`, `hover`, `gatehold` and `alt` diagnostics |

`rpy` stays its own field rather than a quaternion, for the reason `types.py` gives: under
`--att-source fc` the roll and pitch are the FC's and the yaw the ESKF's.

### 6. `sequencer`

The phase machine (PREFLIGHT, WAIT_ARM, ARMED_IDLE, RAMP, TAKEOFF, HOVER, COURSE, GATE_HOLD,
CIRCLE, LAND, HANDBACK, MANUAL, DONE and the bench, watch and sysid phases), the kill, the PREFLIGHT
checks, the watchdogs (tilt, telemetry stall, link loss, disarm, override off) and the safety
decisions ([The flight sequence](flight-sequence.md)). It is last in the port because it is the
god object (hard spot 4): porting it means first splitting `StartSequence`'s fields between the
modules above, which the earlier stages do as they take their pieces out.

| Struct | Fields |
|---|---|
| `PhaseEvent` | `stamp`, `phase`, `previous`, `reason` |
| `Event` | `stamp`, `kind`, `detail` (the `event` topic and `events.txt`) |
| `SequencerStatus` | `stamp`, `phase`, `engaged`, `override`, `armed`, `verdict_ready` |

### 7. `logging`

The `.aigplog` sink (`topic_log.py`'s format, unchanged, so `export_aigplog.py` and
`pad_run_report.py` keep working), the pre-roll ring, the run directory and `meta.json`, and the
video recording taken from `camera`. Hard spot 6 is settled by **declaring** each topic's schema
once, from the structs above, in one place both loggers use. Later, rosbag2 is the second
selectable sink ([ROS 2](#the-ros-2-node-graph)).

### Configuration

Python still resolves every layer (`autonomy.yaml`, the profile, the attempt file, the command
line, `params.yaml`; [Configuration layers](../configuration/layers.md)) and hands each C++
module a **typed config struct** of resolved values. No C++ module reads a YAML file or an
environment variable. In ROS the same resolved values become node parameters, and the provenance
(`config_provenance`, `params_provenance` in `meta.json`) is kept.

## Verification: proving the port does not regress

The repository already has the method ([Regression](../testing/regression.md),
`tools/detector_equiv.py`, `flight_client/test_eskf15_native.py`); the port extends it. **The
reference is what flew 0185**: the stack as it ran on Gollum that day, its Python together with
the C++ modules it used (`_eskf15_native`, `_gate_native`, `_gate_v2_native`), captured in the
stage-0 baseline (`regression/baseline/`). A module is judged against that, not against a
pure-Python original of something that flew as C++. The Python stays in the repository as the
readable version, and the Python of each module the port replaces is the oracle its
differential tests run beside.

```mermaid
flowchart TB
    A["1. per-module differential tests<br/>(pytest, pybind11)"] --> B["2. recorded-flight replay<br/>(0185, deterministic)"]
    B --> C["3. open-loop per step<br/>(Python state in, C++ step out)"]
    C --> D["4. tolerance tiers<br/>(bit, 1e-12, decisions exact)"]
    D --> E["5. closed-loop fake flights<br/>(seqlib/fakes.py, scripted)"]
    E --> F["6. Gazebo closed loop<br/>(after the ROS stage)"]
```

1. **Per-module differential tests.** Each C++ module is exposed to Python through pybind11, as
   the ESKF is today. pytest feeds identical inputs to the flown code and the C++ and compares every
   output: inputs recorded from real runs (0185 and others) and randomized and edge inputs.
2. **Recorded-flight replay.** A single-threaded, deterministic replay driver feeds a run's
   logged inputs (`fc_imu`, `fc_attitude`, `fc_status`, and the frames of `camera.mkv` at their
   `t_cap`) in timestamp order through the Python and through the C++, and dumps every output
   topic: `est`, `mapgate`, `assoc`, `course`, `cmd` and the phase events. A diff is a regression.
3. **Open-loop per step, not accumulated trajectories.** A closed loop amplifies last-bit float
   differences until two correct implementations disagree by metres. So each step's C++ output is
   computed from the **Python's** state at that step and compared; a real bug shows at the step
   it happens.
4. **Tolerance tiers.**
    - **Bit-identical** where the operation order can be kept. The ESKF already is:
      `-ffp-contract=off`, no fast-math, no `-march=native` (`native/build.sh`).
    - **≤ 1e-12 relative** where numpy's reductions or BLAS order differently.
    - **Discrete decisions exact**: phase transitions, gate accept/reject and its reason,
      associations, gate crossings, watchdog trips.
    - Budgets off (`VIS_OBSERVE_BUDGET_MS`, `DET_V2_BUDGET_MS`, `DET_V2_OBSERVE_BUDGET_MS` at
      0) for identity runs, as the regression of the `params-yaml` branch did.
5. **Closed-loop fake flights.** `seqlib/fakes.py` (`FakePilot`, `FakeLink`,
   `FakeMapGateSource`), scripted to cover what 0185 never hit: link loss, override off, a lost
   track, the stall guard, land, kill. Each is flown with each backend; the phase timeline, the
   gates passed and the watchdog trips must be the same.
6. **Gazebo closed loop**, once the ROS stage exists: the course flown in simulation, judged by
   `pad_run_report.py` on the exported CSVs. This one compares against the baseline's behaviour,
   not its numbers.

The corpus is **0185 plus the fake flights**. 0185 has no `meta.json`; its configuration is the
one reconstructed in [Provenance](../history/provenance.md).

## Stage order

Leaves first, so each stage's inputs come from modules already proven:

| Stage | Content | Done when |
|---|---|---|
| **0 – baseline** | The WSL environment (gcc, CMake, OpenCV, the vendored pybind11 and Eigen, a CUDA-in-WSL check, else the CPU stub `mask_cuda_stub.cpp`); a CMake build of `native/` beside `build.sh`; the deterministic replay driver; golden dumps of the flown stack on 0185 and on the fake flights, committed as the regression baseline | the CMake and `build.sh` modules give the same digests; the golden dumps reproduce twice. **Done 2026-09-26**: the three `.so` files byte-identical (the CMake copy was deleted on 2026-12-08, long out of step with `build.sh`); 11 cases reproduce bit for bit ([The replay driver](../testing/replay.md)); no CUDA toolkit in WSL, the CPU stub |
| **1 – fc_link** | driver, poller, transmitter with the single-writer stall guard | differential tests on the MSP loopback (`test_msp_loopback.py`'s fake FC); fake flights identical. **Done 2026-09-26**: `native/fc_link/`, `--native-fc on` ([The FC link](fc-link.md#the-c-link-native-fc-on)); `test_fc_link_native.py` and `test_msp_loopback.py --native` pass; `run.py check --native-fc`: all 15 cases identical to the baseline |
| **2 – estimator + map_fusion** | the rest of the Python `Estimator` and `MapFusion` around the existing ESKF core | replay: `est`, `mapgate`, `assoc` within the tiers. **Done 2026-09-26**: steps 2a-2d below, `--native-est on` ([Estimation](estimation.md#the-whole-estimator-in-c-native-est-on)); every step's differential test bit-identical; `run.py check --native-est`: all 15 cases identical, alone and with `--native-fc`. The fakes now fly the C++ filter that flew (`--native eskf`), their baseline rewritten for the PREFLIGHT line alone |
| **3 – guidance/control** | tracker, path, spline, yaw laws, kernels, hover, gate hold | open-loop per step on 0185; `course`, `cmd` within the tiers. **Done 2026-09-27** (the anchor's bookkeeping aside, below): steps 3a-3d below, `--native-ctl on` ([Control](control.md#the-control-laws-in-c-native-ctl-on)); every law bit-identical beside its flown class after every call; `run.py check --native-ctl`: all 15 cases identical, alone and with `--native-fc --native-est` |
| **4 – gate_detector** | the V1pV2 orchestration around the existing C++ stages | `tools/detector_equiv.py` on 0185 frames, budgets off: sightings identical. **4a and 4b done 2026-09-28** (4c below is optional): `--native-det on` ([Vision](vision.md#the-per-frame-orchestration-in-c-native-det-on)); `test_detector_frame_native.py` on all 4965 frames of 0185: every observation bit for bit (8368 classical, 2793 v2, 690 partial fits, 151 stacked-pair, 11 tall-blob and 1740 far demotions); `run.py check --native-det`: 0185 identical, and all 15 cases with all four switches |
| **5 – camera + logging** | image-source interface (mkv, Gazebo, Argus), `.aigplog` sink, pre-roll, run directory | `export_aigplog.py` of both backends' logs gives the same CSVs. **Done 2026-10-02** (steps 5a and 5b below; the Gazebo source comes with the ROS stages): `--native-log on`, `--native-cam on` ([Logging](logging.md#the-logging-in-c-native-log-on-native-cam-on)); `test_log_native.py` (the `.aigplog` files byte for byte, the exporter's CSVs equal) and `test_camera_native.py` pass; `run.py check --native-log`: all 15 cases identical; `check gollum_0185 --native-cam`: identical; all 15 with all six switches (`--native-fc --native-est --native-ctl --native-det --native-log --native-cam`) |
| **6 – sequencer** | the phase machine and watchdogs | fake flights: same phase timeline, same trips. **Done 2026-10-02**: steps 6a-6b below, `--native-seq on` ([The flight sequence](flight-sequence.md#the-sequencer-in-c-native-seq-on)); `run.py check --native-seq`: all 15 cases identical, alone and with all seven switches (`--native-all`); `onboard/test_seq_native.py`: the references by the numbers, and 31 more fake flights each flown with the Python sequencer and with the C++ one, every record of every topic equal |

### Stage 2 in steps

What flew is a hybrid: `native/eskf` holds the state, the predict, the correction, the rewind
buffer and the landmark, normal and pad updates, and the Python reference's own methods are bound
onto it for the orchestration (`apply_at`, `rewind_scope`, the stale drop, `reanchor`,
`update_yaw`, `update_level_fc`, `seed_from_rest`, `set_armed`, the update log). `MapFusion` and
the board's `Estimator` wrapper are Python. `gate_hold.py` also fuses into the filter, through its
Python API (a callable `pos_body`, `rewind_scope`), so that API stays whatever moves beneath it.
One switch, `--native-est on`, grows with the steps; each step is held to the baseline before
the next starts:

| Step | Content | Held to |
|---|---|---|
| 2a | the filter's remaining orchestration in C++: the scope and `apply_at`, the stale drop, `reanchor`, `mark_reset`, `update_yaw`, `update_level_fc`, `update_at_rest`, `update_zupt`, `seed_from_rest`, `at_rest_residual`, `set_armed`, `euler`, `R` | differential tests against the flown class; `check --native-est` |
| 2b | `MapFusion`, `Reloc`, `Noise`, `implied_pose` in C++ over the C++ filter; the records as the Python's dicts, key for key | the same, plus per-frame `offer` against the Python on 0185's frames |
| 2c | the `Estimator` wrapper (unit conversion, the pad-update cadence, the `est` record, the rest window's statistics) | the same |
| 2d | hard spots 1 and 2: the estimator owns its lock, the IMU sample is queued and predicted on the estimator's thread | the replay (every read drains the queue first, so the numbers cannot move); the fake flights on the wall clock |

Numerics to watch, all measured against the flown code rather than assumed: CPython's own
`math.hypot` (not libm's), `np.argsort` on 11 scores (numpy sorts that few by insertion, so ties
keep index order), `np.mean` along axis 0, and every `x ** 2` on a Python float (libm `pow`).

### Stage 3 in steps

`native/control` (`_control_native`), faces in `onboard/seqlib/native_ctl.py`, one switch,
`--native-ctl on`, independent of the other two:

| Step | Content | Held to |
|---|---|---|
| 3a | the kernels, the plant layer (rate curves both ways, sticks, the thrust map, the battery's hover throttle), `YawReference`, the yaw plan's lookup, the level law (`FlightLaw`, which ten of the fifteen cases fly) | `onboard/test_control_native.py`; `check --native-ctl` |
| 3b | the course law: `CoursePath`'s per-tick lookups over the tables the Python builds once, `CourseProgress`, the four yaw sources, `GeometricTracker` | the same: a toy airframe flown round the PQ1 course by both trackers (every yaw law, fixes and sightings, re-engages, NaN and absurd estimates); 0185 and the four course fakes |
| 3c | the hover law (`HoverController`) and the references it flies (`CircleReference`, `CircleFollower`, `StepReference`) | the same; every case (the hover law flies TAKEOFF, HOVER, LAND and the course's lost-track hold) |
| 3d | the gate hold's references (`GateHold`, `LineSlew`, `YawSlew`), the anchor's state taken as values | the same (no case flies GATE_HOLD; the test flies acquire to re-hover) |

Not in stage 3: `gate_hold.GateAnchor`'s bookkeeping (the latch's mean, the noise matrix, the
two-member partial's 2x2 solve). It is estimator work, its filter updates already C++ under
`--native-est`; porting it bit for bit means matching numpy's BLAS `dgemv` and LAPACK
`det`/`solve` on 2x2 and 10x3 arrays. The per-step open-loop comparison of the table above is
met by the differential tests, which compare state after every call rather than accumulated
trajectories.

Numerics beyond stage 2's, measured against the flown code: CPython raises where C does not
(`math.cos(inf)`, a float division by zero, `float_pow` overflow), and the port raises the same
exception; numpy 1.21's `np.clip` turns a scalar NaN bound into ±inf (`_methods._clip`) but
propagates an array one; `np.interp`'s `binary_search_with_guess` and its exact-station rule.

### Stage 4 in steps

What flew is already mostly C++: the classical cascade (`_gate_native`), and v2's segmentation,
corners, verdict and localize filter (`_gate_v2_native`, frame-pipelined on 0185). What is
Python is the orchestration between them in `gate_detector.observe_all`'s `V1pV2` branch, about
550 lines. Stage 4 moves it into `_gate_v2_native` (which already links the classical core's
sources), behind one switch, `--native-det on`:

| Step | Content | Held to |
|---|---|---|
| 4a | v2's half: `_v2_observation` (the pose into the body frame, the pose-less back-projection, the range sigma), `detect_and_observe_v2`, the localize demotion, the publish gate (`_observation_verified`), the cap (`_v2_cap`) | twin detectors on 0185's frames, every field of every observation bit for bit; `check --native-det` |
| 4b | the classical half's glue (the shared strong mask, the budgeted observe loop, the partial fit, whose `np.linalg.lstsq` is the same LAPACK `dgelsd` called with numpy's own workspace and `rcond`) and the merge: the stacked-pair and tall-blob demotions, `_merge_v2_into`, the far bound; `observe_all` in one C++ call | the same |
| 4c | the frame pipeline's hand-off in C++ (the polled frame's corners and verdicts never leave C++), and `map_fusion.Sighting.from_observation` | the same, with pipelining on as 0185 flew it. **Optional, not done**: after 4b the corners still cross into Python and back once a frame (a binding artifact, as the flown filter's own round trip was; nothing the flight reads is lost in it). It is a speed change, and it belongs with R1, where the detector node runs PipelineV2Async and FrameV1pV2 with no Python between them. **Done with R1, 2026-10-02, without the pipelining**: `gv2::FrameDriver` (`native/detector_v2/frame_driver.cpp`) is one frame in, the frame's sightings out, with `Sighting.from_observation` in C++; `flight_client/test_frame_driver_native.py` holds it to the Python detector on 2,500 frames of 0185 (5,918 sightings, bit for bit). It runs each frame synchronously |

### Stage 5 in steps

Two switches, independent of each other and of the four before them. Off, the default, is the
Python that flew.

| Step | Content | Held to |
|---|---|---|
| 5a | the log, `native/logging` (`_log_native`), behind `--native-log on`: `TopicLogger` (`topic_log.AsyncTopicLogger`: the bounded queue, the writer thread, the `.aigplog` format unchanged byte for byte), `LogReader` (`iter_records`), `PrerollRing`, `make_run_dir` (`run_dirs.py`'s numbering and counter), `FlightLog` (the ring until a run opens, then the file; `events.txt`). The face is `onboard/seqlib/native_log.py` (`NativeFlightLog`) | `onboard/test_log_native.py`: the same records through both, the files equal byte for byte up to the trailer, `export_aigplog.py`'s CSVs equal; `check --native-log` |
| 5b | the camera, `native/camera` and `native/recording` (`_camera_native`), behind `--native-cam on`: the `ImageSource` interface; `MkvSource`, a recorded `camera.mkv` by camera frame number (`tools/replay/harness.py`'s `Video` in C++); `GstCamera` (`sysid_logger.CameraCapture`: the pipeline, the stamp at the `stamp` identity, the raw tap); and the recording, `EncodedRing`, `VideoWriter` and `VideoRecorder`, which is the logging module's and is fed the encoded frames. The face is `onboard/seqlib/native_cam.py` (`NativeCameraCapture`) | `onboard/test_camera_native.py`; `check --native-cam`, where the replay's video is decoded by `MkvSource` |

Hard spot 6 is settled in 5a: `native/logging/topics.hpp` declares every topic's schema once (the
name, the fields in order, each field's kind), read back from the logs the flown stack wrote.
The test holds the table to every schema in 0185's log and the baseline's runs. `fc_rc` is
declared by rule: one int64 per channel the FC reports. The C++ nodes publish through the table
and the ROS messages follow it.

`native/common/pyfmt.hpp` is Python's text for numbers and strings (`repr` of a float, `:.nf`,
`:g`, `repr` of a str, `json.dumps` of a str), so a TEXT field, `events.txt` and the trailer's
JSON are the bytes the Python wrote. The sequencer's event text (stage 6) is written with it.

What stays Python under the switches, and why:

- **The clock readings.** Every stamp is read in the face (`mono()`, `time.monotonic_ns()`) and
  handed to the C++, so the replay's virtual clock reaches the C++ log as it reaches `FlightLog`.
- **The console echo** (Python's `print`, in order with everything else the session prints) and
  **`meta.json`**, which is `json.dump` of the sequence's own dict with the sink's statistics in it.
- **The `camera_frame` record's publication**: the C++ camera stamps the frame and calls back,
  the face publishes into the session's log (the Python `CameraCapture` did the same from
  GStreamer's streaming thread).
- **The Gazebo image source**: it is a ROS subscription and comes with R1 and R3.

A value of no logged type (a numpy scalar, an int past 64 bits) is written as the Python's own
`int()`, `float()`, `bool()` and `str()` of it give, taken when it is published; as a topic's
first value it is the same `TypeError`.

!!! warning "Not verified"
    - The Argus pipeline (`nvarguscamerasrc`, `nvv4l2h264enc`) is carried over as text and has
      never run: there is no board.
    - The live camera is compared on `videotestsrc` by properties (every frame stamped on the
      monotonic clock with the same record, the same tap, a `camera.mkv` whose pre-roll starts
      at a keyframe and decodes to the frames counted), not number for number: two live runs
      never see the same frames.
    - `MkvSource` is held to the harness's `Video` pixel for pixel, on a file made by the test
      and on 0185's `camera.mkv`; that holds where Python's `cv2` and the C++ link the same
      OpenCV (Ubuntu 22.04's 4.5.4 in WSL).

### Stage 6 in steps

`native/sequencer` (`_sequencer_native`), behind one switch, `--native-seq on`, independent of
the six before it. Off, the default, is the Python that flew.

| Step | Content | Held to |
|---|---|---|
| 6a | the control tick (`StartSequence.control`'s loop body: the inputs, the keyboard, the session and the pilot, the watchdogs, every phase's logic, the output and the `cmd` record); the phase machine (`set_phase`, `kill`, `request_land`, `cut`, `warn_once`, `banner`); the references (`hover_ref`, `vz_ref`, the hover throttle at the battery's voltage, the speed cap, the dry run's fence report); and the state all of that owns | `onboard/test_seq_native.py`; `check --native-seq` |
| 6b | PREFLIGHT's verdict (which checks run, in what order, the text of each, what is reported when a result changes), the flight loop (`flight`), the manual flight (`manual`), the control loop's timing (`control`) | the same |

Hard spot 4, the god object, is settled here. `SequencerCore` owns the sequencer's fields (about
forty: the phase and its time, `thr`, `z_ref_up`, the flags, timers and latches of
`_reset_flight`, the verdict). Everything else the tick touches belongs to another module and is
reached through `Host` (`native/sequencer/sequencer_core.hpp`): an interface of typed questions
and commands, grouped by module (the session, the FC link, the estimator, the vision fusion, the
laws), each answer a struct shaped like the message it becomes. That interface is the ROS seam:
the sequencer node answers the same questions from the other nodes' topics.

In the Python process `StartSequence` is the host. `seqlib.native_seq.make_class(StartSequence)`
returns a subclass whose sequencer fields are properties onto the core and whose `_h_*` methods
answer it, each a few lines over what the flown class already has. The host's own methods
(`command`, `_poll_map`, `enter_course`, `close_run`) read and write `self.phase`, `self.thr`
and `self.z_ref_up` as before and reach the C++ state; nothing of theirs is changed.

**The event text** is written in C++ with `native/common/pyfmt.hpp`, character for character:
the baseline compares the `event` topic's details. Where the Python interpolated an option
without a format (`{a.max_tilt_deg}`), its text depends on the option's Python type, so the face
hands that text over (`Config::text`).

One fidelity detail: a check the Python decided with a numpy comparison (`IMU at rest`)
stored numpy's bool in the verdict, which `meta.json` and the baseline's `flights.json` write as
the text `"True"`. The core carries that as a flag (`Verdict.ok_numpy`) and the face gives the
value back as numpy's bool, so the files stay equal.

Small refactors of `start_sequence.py` made for it, none changing what it computes: `flight()`
is `_begin_flight()` (the flight's estimator, laws and plan) and the loop; the cuda check is a
method (`_cuda_status()`); `main()` picks the class. `tools/replay/run.py argv --out DIR` writes
any fake command line's records as the baseline's canonical files, which is how the test flies
one command line twice and compares.

What stays Python under `--native-seq on`, as the host:

- **The laws' glue**: `command`, `command_course`, `cascade_sticks`, the lost-track hold's entry
  and yaw sweep, `enter_course`, `enter_takeoff`, `enter_circle`, `enter_sysid`,
  `enter_gate_hold`.
- **The fusion's glue**: `_poll_map`, the pad's camera pitch and start pose, `start_gate` and
  `start_map`.
- **The session**: `open_session`, `open_run` and `close_run` with `meta.json`,
  `close_session`; and argument parsing.

The laws' and the fusion's glue is what a guidance node and an estimator node need in C++. It
exists in C++ too, held to the Python beside the flight rather than switched in: the next
section.

### The glue the nodes need (after stage 6)

Two classes, written after stage 6 (2026-10-02), each the one object a ROS node will own
without Python:

| Class | Where | What `StartSequence` did that it does |
|---|---|---|
| `ctl::Guidance` | `native/control/guidance.cpp` (`_control_native.Guidance`) | `command`: which law flies this tick (the course law, the lost-track hold, the hover cascade, the level law), its throttle, its sticks for the FC's mode (`cascade_sticks`) and its record (`alt`, `hover`, `course`); `command_course`: the tracker's step into a throttle (the thrust map, the slew) and sticks, the `yaw_gate` events; the `--course-lost hold` (its entry with the course's trim, the yaw sweep, the resume); the law parts of `enter_takeoff`, `request_land` (land from where the estimate is) and `enter_course` (the reset and the integral seed); the circle's and the sysid's step; `attitude` (roll and pitch from the FC under `--att-source fc`, yaw always the ESKF's); HANDBACK's level-law throttle |
| `eskf::mf::FusionHost` | `native/eskf/fusion_host.cpp` (`_eskf15_native.FusionHost`) | `start_map`: the fusion's state for a flight; `_poll_map`: per frame of sightings, the pad's pitch measurement (`pad_pitch`'s bisection, the median and the IQR of `--pad-pitch-frames` frames), the re-tilt, the start pose from gate 1 and its check against `--start-max-*`, the offer, the `mapgate` record of every sighting, the `reloc`, `lost_exit` and `map_fixes` events; then the lost-fix landing rule and, every tenth tick, the `assoc` record; the refusal banners; the start LOST at a liftoff without a start pose |

`Guidance` owns the laws and the state the sequence kept around them (the feed-forward, the
course's last tick, the hold); the sequencer's own state (the phase, `thr`, `z_ref_up`, the hover
throttle at the battery's voltage) comes in with every call, as a message from the sequencer node
will carry it. `FusionHost` works on the C++ filter and `MapFusion` of stage 2.

**The flight in this process still runs `StartSequence`'s Python glue.** The C++ classes are held
to it by the twin method (`flight_client/test_detector_frame_native.py`'s): every flight runs as
it always does, on the virtual clock, under the C++ sequencer (whose host methods are where the
glue is called), and beside it the C++ class is driven through the same calls with its own second
set of objects, and compared after every call, bit for bit:

| Twin | Beside the flight | Compared |
|---|---|---|
| `seqlib.native_guidance.shadow` | a `Guidance` with a second level law, hover law, tracker (its path, progress and plan), circle and step reference | each tick's sticks and throttle; every `alt`, `hover` and `course` record's values and types; the `yaw_gate`, `course_hold` and `course_resume` events' text; the state of the level law, the hover law, the tracker and its progress, the feed-forward and the hold |
| `seqlib.native_fusion.shadow` | a second C++ estimator and map fusion behind a `FusionHost`, fed the same IMU samples, FC attitudes and copies of the same frames of sightings | every `mapgate` and `assoc` record's values and types; the `map_init`, `start_pose`, `camera_pitch`, `reloc` and `map_fixes` events and the refusal banners; the landing asked for; the accepted ranged fixes; the pad's state; the two filters' whole state (p, v, q, the biases, P) |

A difference raises and ends the flight. Results (2026-10-02): `onboard/test_guidance_native.py`,
42 flights, 26,992 ticks compared, all the same, the recorded 0185 among them (8,309 ticks of
the course law on the real flight's estimate); `onboard/test_fusion_native.py`, every flight the
same, 43,631 ticks compared, 0185 among them (the real detector's sightings, the pad's pitch
from gate 1). The flights are the fake scenarios of `test_seq_native.py` and of the regression
cases. After the change `run.py check --native-all` is still 15 of 15 `SAME`.

What is still Python, and why:

- **The gate hold and the single gate's anchor.** `gate_hold.GateAnchor` is Python (stage 3 left
  its bookkeeping), so GATE_HOLD and `_poll_gate`'s anchor branch stay with the Python host. The
  map is what 0185 flew.
- **The course path's construction at COURSE entry** (the approach joined onto the race path:
  scipy's `BPoly`). `Guidance.enter_course` is handed the tracker with its tables. For the
  guidance node it exists in C++ as well: `ctl::build_course` and `build_progress`
  (`native/control/course_build.cpp`), the same quintic in the Hermite basis, so equal to
  rounding and not bit for bit (`flight_client/test_course_build_native.py`: 40 paths, at most
  1.8e-12 apart).
- **`enter_course`'s long `info` events** (the path's description, the gains), `enter_circle`'s
  view check and the entries' other console text.
- **The session**: `open_session`, `open_run` and `close_run` with `meta.json`, `close_session`;
  and argument parsing.
- **The traceback of a raising course law.** The C++ raises what the law raises and the caller
  lands on the hover law, as the Python's net does; the `traceback` events are Python's own
  frames and have no C++ form.

Each stage lands with its pybind11 switch (a `--native`-style flag, as the ESKF has), its
differential tests, a replay diff of zero within the tiers, and fake flights identical. The Python
process keeps running throughout: after stage 6 it is the sequencer's host, and still parses the
arguments, opens the session and flies the laws' and the fusion's glue.

## The ROS 2 node graph

Stages R0–R4 come after stage 6. ROS 2 **Humble** from apt, colcon, the workspace at
`ros2_ws/src/` in this repository, **rclcpp** for every node.

```mermaid
flowchart LR
    subgraph c1["container: vision (composable, zero-copy)"]
        direction TB
        src["image_source<br/>mkv | gazebo | argus"] -- "/camera/image" --> detn["gate_detector"]
    end
    fcn["fc_link"]
    estn["estimator<br/>(+ map_fusion)"]
    guin["guidance"]
    seqn["sequencer"]
    logn["logger<br/>aigplog | rosbag2"]
    sim["gazebo_sim<br/>(topic level)"]

    fcn -- "/fc/imu, /fc/attitude" --> estn
    fcn -- "/fc/attitude" --> detn
    detn -- "/vision/sightings" --> estn
    estn -- "/est/state" --> guin
    estn -- "/est/state" --> seqn
    fcn -- "/fc/status, /fc/rc, /fc/battery" --> seqn
    seqn -- "/seq/status" --> guin
    guin -- "/cmd/sticks" --> fcn
    sim -. "replaces FC and camera" .- fcn
    c1 & fcn & estn & guin & seqn -.-> logn
```

| Stage | Content |
|---|---|
| **R0** | `ros2_ws/src/aigp_msgs`: the structs above as `.msg` files; the clock and frames conventions. **Done 2026-10-02**: 26 messages, 2 services |
| **R1** | one rclcpp node per module around the finished library; `image_source` and `gate_detector` composed in one container so images pass by pointer. **Done 2026-10-02**: `ros2_ws/src/aigp_nodes`, configured by one bundle file (`tools/ros2/bundle.py`) |
| **R2** | an rclpy bridge inside `start_sequence.py` while it still orchestrates (allowed only until the sequencer is a C++ node). **Done 2026-10-02**: `--ros-bridge on`, publish only |
| **R3** | the Gazebo topic-level sim node. **Done 2026-10-02**: `sim_node` (the plant, the fake FC, the pilot, the faults), and Gazebo Harmonic as the renderer in front of the real detector |
| **R4** | the rosbag2 sink and a bag-to-CSV exporter; replay, fake and Gazebo runs compared to the stage-0 baseline. **Done 2026-10-02**: `sink:=rosbag2`, `tools/ros2/bag_to_csv.py`, `tools/ros2/fly.py` and `compare.py`; the 14 fake cases and the recorded 0185 flown in the graph |

What was built, how to run it and what the comparison showed: [The ROS 2 graph](ros2.md). The
sections below are the design as it was decided before the build; where the build differs, that
page says so (the configuration is one bundle file rather than ROS parameters; the session clock
is `CLOCK_MONOTONIC` unless `use_sim_time` is set).

### Messages

`aigp_msgs` carries one message per struct, each with a `std_msgs/Header` (stamp and
`frame_id`) in place of the struct's `stamp`. Standard messages are used where they fit without
losing information: `sensor_msgs/Image` for the tap. `sensor_msgs/Imu` is **not** used for the
raw FC sample, because it has no place for raw counts or `t_sent`; a converted `sensor_msgs/Imu`
can be published beside it for viewers.

```text
# aigp_msgs/msg/StickCommand.msg
std_msgs/Header header
float64 roll        # [-1, 1]
float64 pitch       # [-1, 1]
float64 yaw         # [-1, 1]
float64 throttle    # fraction of full, clamped by fc_link's max_throttle
uint16[] aux

# aigp_msgs/msg/Sighting.msg
float64 t_cap
int32 frame
int32 det
float64[3] pos_body         # FRD, m
bool has_normal
float64[3] normal_body
bool range_trusted
float64 range_sigma_m       # NaN: the fraction-of-range model
float64 reproj_px
float64 area_px
string method
bool opening_center
```

### QoS

| Topic | Reliability | History | Why |
|---|---|---|---|
| `/fc/imu`, `/fc/attitude` | best effort | keep last 50 | high rate; the estimator's buffer does the smoothing, a late sample is worse than a lost one |
| `/camera/image` | best effort | keep last 1 | the detector wants the newest frame; the rest are dropped, as today |
| `/vision/sightings` | reliable | keep last 10 | each set is fused at its capture time; losing one loses a fix |
| `/cmd/sticks` | reliable | keep last 1 | the newest command only; `fc_link` neutralises a stale one |
| `/est/state`, `/seq/status` | reliable | keep last 1 | the consumers need the current value |
| `/seq/events` | reliable, transient local | keep last 100 | a late subscriber (the logger, Foxglove) still gets the story |

### Clock

The node clock everywhere. `seqlib/clock.py`'s `mono()` is the seam: every timestamp in the
Python already goes through it, so the rclpy bridge swaps it for the node clock in one place.
Hardware stamps (the MSP `t_sent`, the camera's capture time) are converted to the node clock at
the driver's edge and never later. `use_sim_time` for Gazebo and for bag replay.

### Frames

NED and FRD everywhere, as the Python: `map_ned` for the world, `base_link_frd` for the body,
`camera_optical` for the camera. Static TFs to ENU/FLU (`map`, `base_link`) exist only for
viewers such as Foxglove and RViz; no node computes in them.

### Logging

Both backends stay selectable: `.aigplog` is cheaper on the hot path and is what every existing
tool reads; rosbag2 is for the ROS tooling. A bag-to-CSV exporter writes the same
`csv/<topic>.csv` files `export_aigplog.py` writes, so `pad_run_report.py`'s inputs are unchanged.

### The simulator

Gazebo Harmonic at the **topic level**: the sim node publishes `/fc/imu`, `/fc/attitude`,
`/fc/status` and `/camera/image`, consumes `/cmd/sticks`, and emulates Betaflight's ANGLE mode
(stick to tilt demand, throttle to thrust). The MSP link is not simulated; `fc_link` is replaced,
not fooled.

## Decisions

From the interview of 2026-09-25 (branch `ros2-port`):

| Question | Decision |
|---|---|
| Why ROS 2 | tooling and visibility, simulation, modularity, rigorous timestamps and messages |
| Order | the whole stack to C++ first, then ROS 2 |
| Port style | module by module into a C++ library with pybind11 bindings, switched per module by a flag; the Python process keeps running; rclcpp nodes wrap the finished library |
| Reference | what flew 0185 (Python and its C++ modules), as the stage-0 baseline records it; the Python versions are kept permanently as the readable version and the differential tests' oracle |
| Port order | fc_link, estimator + map_fusion, guidance/control, gate_detector, camera + logging, sequencer |
| Params | Python resolves every layer and hands C++ a typed config struct; in ROS, node parameters. As built (2026-10-02): one bundle file made by `tools/ros2/bundle.py`, its path each node's only parameter |
| Install | ROS 2 Humble from apt, colcon; native, no containers |
| Language | rclcpp for every node |
| Layout | `ros2_ws/src/` in this repository |
| Logging | aigplog and rosbag2, selectable; a bag-to-CSV exporter |
| Clock | node clock; `mono()` is the seam; hardware stamps converted at the driver; `use_sim_time` |
| Frames | NED/FRD everywhere; static TF to ENU/FLU for viewers |
| Simulator | Gazebo Harmonic at the topic level |
| Transition | rclpy allowed inside `start_sequence.py` until the sequencer is a C++ node |
| Hardware | no board; WSL2 Ubuntu 22.04 on the laptop; still buildable for JetPack 6 |
| CUDA | CUDA-in-WSL confirmed in stage 0, else the CPU stub |
| Camera | an image-source interface: mkv playback, Gazebo, Jetson Argus (kept, untested); recording moves to logging |
| Environment (2026-10-02) | no environment variable of ours anywhere: the stack, the tests, the tools and the builds take options, and what is per machine (the flight logs' root, the laptop's Python) is in the repository's gitignored `local.yaml` (`tools/localcfg.py`). The interpreter's own (`PYTHONNOUSERSITE`) and ROS's setup stay |

!!! note "Open engineering notes"
    - Whether the estimator node's single callback group can hold the 200 Hz IMU and the
      sightings' rewind within a control period on the laptop; measured in stage 2.
    - ~~How the stall guard's timeout is chosen once it lives in `fc_link`~~ Stage 1 kept what
      flew: `--stall-s` checked every 50 ms, then `--cmd-timeout-s` (2.0) behind it, both now
      inside the transmitter.
    - The v1 detector's place: the V1pV2 path uses it, so it is ported, but whether v1 alone
      stays a selectable detector.
    - CUDA under WSL2 (`nvidia-smi` exists on Windows; the toolkit in WSL is unconfirmed).
