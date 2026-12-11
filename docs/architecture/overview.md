# Architecture overview

Two ways fly a run on the drone's Jetson (rewritten 2026-12-06):

- **The default: the ROS 2 C++ graph** (owner, 2026-11-11; [The ROS 2 graph](ros2.md)). One committed run file determines the run:
  `ros2 launch aigp_nodes drone.launch.py run:=runs/planned/<name>.yaml` ([One run file](../runbooks/run-file.md)), a dry run
  (props off) unless `fly:=true` is typed. se3 (the geometric tracker on a timed min-snap table) flies in Betaflight **RATE**; the
  detector mode is **`ml_gsc`** (the ML main net and GSC). Day one's first flight is `runs/planned/ml_gsc_course_tilt00_lap60.yaml`
  ([Where the repository stands](../status.md)). No Python is on the live path. It has flown since 2026-12-08: nine
  flights on the venue course, five on Gimli and four on Legolas (the two `flown-2026-12-08-*` tags).
- **A test reference: `onboard/start_sequence.py`**, the one Python process (with C++ extension modules) that flew Gollum 0185
  (the course law in Betaflight ANGLE with the `V1pV2` detector). It is no longer launched: its launcher `./run` was removed on
  2026-12-08, and the file is kept as the reference the C++ sequencer is tested against (`onboard/test_seq_native.py`). It has no
  se3 tracker and refuses an se3 profile.

In both, the pilot owns arming and the MSP override switch at every moment; the code never raises ARM.

## The ROS 2 graph (the default)

```mermaid
flowchart LR
    fc["fc_link_node<br/>MSP on the serial port"] -- "IMU, attitude, status" --> est
    cam["ml_gsc_node<br/>camera, main net + GSC<br/>(TensorRT, one process)"] -- "sightings" --> est["estimator_node<br/>15-state ESKF + map fusion"]
    est -- "pose" --> guid["guidance_node<br/>se3 on the min-snap table"]
    seq["sequencer_node<br/>PREFLIGHT to LAND"] --> guid
    guid -- "sticks (RATE)" --> fc
    fc --> FC["Betaflight FC<br/>RATE, mask 15"]
    pilot(["Pilot<br/>arm, override"]) --> FC
    log["logger_node<br/>flight.aigplog"]
```

| Node | What it does | Page |
|---|---|---|
| `fc_link_node` | the MSP driver, the poller and the RC stream to the FC | [The FC link](fc-link.md) |
| `ml_gsc_node` | the camera, the ML main net and GSC in one process, two CUDA streams (`detector_mode ml_gsc`, the default; `ml` runs `ml_vision_node` alone; `v3_gsc`, `v1pv2_gsc` and `v3` run `vision_node` with or without `gsc_node`; [The detectors](../detectors.md)) | [The main net in C++](mlnet-realtime.md), [Use GSC](../runbooks/use-gsc.md) |
| `estimator_node` | the 15-state ESKF and the map fusion, one node (a fix is fused at its capture time through a rewind) | [Estimation](estimation.md) |
| `guidance_node` | the control laws: se3 on the course's table | [Mapping and guidance](mapping-guidance.md), [Control](control.md) |
| `sequencer_node` | PREFLIGHT's verdict, the phase machine, the watchdogs | [The flight sequence](flight-sequence.md) |
| `logger_node` | the run record, `flight.aigplog`, with `bundle.json` and `resolved_run.json` beside it | [Logging and reading a run](logging.md) |

Every node is a thin rclcpp shell over the C++ library in `native/`, the same code the Python process reaches through its
`--native-*` switches. The run file builds on a profile (`runs/course.yaml` for the course) and fixes every launch argument and node
parameter ([Configuration layers](../configuration/layers.md)).

## The Python process (a test reference, what 0185 flew)

`onboard/start_sequence.py` is what the launcher `./run` started on the board until 2026-12-08. Nothing launches it now: the tests
fly it against the fake FC and the replay.

- **The main process**: the control loop, the MSP poller, the RC stream thread, a stall guard, the camera (Argus admits one process)
  and the logger.
- **The vision worker** (`onboard/vision_proc.py`), started with the `spawn` context: the detector in a process of its own (as a
  thread its GIL stalled the IMU at 46 Hz, Gollum 0087-0099, 2026-09-19).
- **The C++**: `_eskf15_native`, `_gate_native`, `_gate_v2_native` (with the CUDA dense mask stage), built on the board by
  `native/build.sh`.

Its configuration is four layers resolved on the board (`autonomy.yaml`, the profile, an attempt file, the command line) plus
`flight_client/params.yaml` ([Configuration layers](../configuration/layers.md)).

## Course mapping (offline)

The gate map made without a survey, on the laptop after a walk or a flight (`tools/slam/gate_slam.py`); on day one the rebuilt course
is walked and its map is the flight map: [Course mapping (SLAM)](course-mapping.md), [Walk the course](../runbooks/walk-the-course.md).

## Frames and units

From `start_sequence.py`'s docstring (METHOD 3.4): the estimator is forward-right-down; the FC
board is x forward, y left, z up, so `--imu-axes x,-y,-z` maps it. Accelerometer 512 counts per
g, gyro 16.4 counts per deg/s. Spawn yaw is 0: the nose is placed along gate 1's through-axis
(world north). `MSP_SET_RAW_RC` is in receiver channel order (AETR with `map AETR1234`);
`MSP_RC` reads back in Betaflight's function order (roll, pitch, yaw, throttle, aux).

## The code, by directory

| Directory | Holds |
|---|---|
| `ros2_ws/` | the ROS 2 graph: `aigp_msgs`, `aigp_core` (the C++ library for the nodes), `aigp_nodes` (the nodes and launch files) |
| `runs/`, `runs/planned/` | the profiles; the run files that determine a graph run |
| `onboard/` | the Python sequence and everything that touches the FC, the camera and the record |
| `onboard/seqlib/` | the sequence's parts, moved out of `start_sequence.py` on 2026-09-20: options and config layering (`args.py`), the run file (`run_file.py`), the FC link (`link.py`), geometry, the run log, the camera source, the fakes |
| `onboard/msp/` | the MSP driver and FC tools |
| `flight_client/` | estimation, vision, mapping, the course law, parameters |
| `flight_client/aigp/` | the shared hierarchy: estimator and controller interfaces, types, the yaw laws, control kernels, rotations, the registry of names |
| `native/` | the C++ and its vendored pybind11 2.13.6 and Eigen 3.4.0 |
