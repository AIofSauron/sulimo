# The flight graph's nodes

Six executables make a flight in the default detector mode (`ml_gsc`). This page says, for each, what it does, which part of the
run's bundle it reads, and every ROS parameter it declares. Its topics, and every other executable, are in
[The ROS 2 graph](../architecture/ros2.md#every-executable).

Written by hand on 2026-12-09 from the sources named in each section; the values in the "day one" columns are from the bundle of
`runs/planned/ml_gsc_course_tilt00_lap60.yaml`. Nothing generates this page: when a node gains a parameter, add it here.

## Where a node's settings come from

A node is started with one file, the run's bundle (`bundle:=PATH`; `tools/ros2/bundle.py` makes it from the run file:
[Configuration: the bundle](../architecture/ros2.md#configuration-the-bundle)). It reads its settings from three places:

| Kind | Where | Can a launch change it |
|---|---|---|
| **section** | the node's section of the bundle (`fc`, `est`, `guidance`, `seq`, `log`, `vision`), read with yaml-cpp | no: it is not a ROS parameter. Change the run file |
| **bundle** | `node_params.<node name>.<key>` in the bundle, declared as a ROS parameter whose default is the bundle's value | yes, and the node logs a warning naming both values. A key missing from the bundle is a refusal to start: a code default is never used (`include/aigp_nodes/bundle_params.hpp`) |
| **launch** | a plain ROS parameter with its default in the code | yes. These do not change what flies: a statistics file, a test hook, the simulator's pacing, a recorded input |

Two parameters are common:

| Parameter | Type | Kind | What |
|---|---|---|---|
| `bundle` | string | launch, required | the bundle's path. Empty is a refusal (`include/aigp_nodes/common.hpp`, `load_bundle`). Every node |
| `dev_defaults` | bool, false | launch | true lets a node start on a bundle that has no `node_params` at all, on the code's defaults: for a unit test. Every node that reads `node_params` |

`python3 -s tools/ros2/bundle.py --run FILE --print` shows what a run file puts in each of them; the run's `bundle.json` records it,
and each node logs the `node_params` it used as a `node_params` event.

## `fc_link_node`

The only process that opens the FC's serial port. It polls Betaflight over MSP and publishes what it reads, and streams the RC
command from `/cmd/sticks` to the FC through the clamp, the stale-command neutralise and the stall guard (in RATE, the levelling of
`rate_level.hpp`).

- Source: `ros2_ws/src/aigp_nodes/src/fc_link_node.cpp`. Node name `fc_link`.
- Bundle sections: `fc` (the port, the baud rate, the poll rates, the RC stream, `stall_s`, `guard_throttle`, Betaflight's mode
  names) and `guidance.law` (the level law the stall guard holds in RATE).
- [Its row](../architecture/ros2.md#every-executable); the link itself: [The FC link](../architecture/fc-link.md).

| Parameter | Type | Kind | Day one | What |
|---|---|---|---|---|
| `port` | string | bundle | `""` | the serial port. Empty: the bundle's `fc.port`. A launch points the link elsewhere with it, such as a Betaflight SITL's UART (`tcp:127.0.0.1:5762`) |
| `read_only` | bool | launch, false | | true: MSP requests only. No RC stream is started, `/cmd/sticks` and `/seq/status` are not subscribed, and the FC is never armed or overridden from here (the look) |

## `estimator_node`

The 15-state ESKF and the map fusion: it predicts on every IMU sample, fuses each gate sighting at its capture time, and publishes
the state the guidance flies on.

- Source: `ros2_ws/src/aigp_nodes/src/estimator_node.cpp`. Node name `estimator`.
- Bundle sections: `est` (the axes, the constants and noises, the map's openings, the fusion's settings, the host's), `params`
  (`ESKF15_IMU_LAG_S`, `ESKF15_ACC_LAG_S` and the filter's other keys), `seq` (`loop_hz`, `fake`) and `vision.cam_dt_s`.
- [Its row](../architecture/ros2.md#every-executable); the filter: [Estimation](../architecture/estimation.md).

| Parameter | Type | Kind | Day one | What |
|---|---|---|---|---|
| `state_source` | string | bundle | `filter` | `filter` or `truth`. `truth` puts `/sim/truth` on `/est/state` and is refused unless the bundle is a `--fake` one (the simulator) |
| `fuse_on_arrival` | bool | bundle | `true` | each sighting frame is fused when it arrives, not at the next control tick; either way at its capture time |
| `frame_deadline_ms` | double | bundle | `33.3` | the detectors' frame deadline. The node refuses to start when a row's path from capture to fusion under it does not fit the out-of-sequence window, or is over half the rewind buffer. 0 is off; a negative value is a refusal |

## `ml_gsc_node`

Detector mode `ml_gsc` in one process: the camera (`image_source_node`), the main net (`gate_detector_node` built with the net,
TensorRT) and GSC (`gsc_node`), on the same frame. The main net's sightings go out the moment its frame is done and never wait for
GSC.

- Source: `ros2_ws/src/aigp_nodes/src/ml_gsc_node.cpp`, which includes `gate_detector_node.cpp`, `image_source_node.cpp` and
  `gsc_node.cpp`. Four node names in the one process: `ml_gsc` (parameters only), `image_source`, `gate_detector`, `gsc`.
- Bundle sections: `vision` (the camera's pipeline, the detector's whole configuration), `log.preroll_s` (the video's pre-roll),
  and for GSC four keys of `est`: `settings.oosm_s` (a `gsc_oosm_ms` above it is a refusal to start), `host.camera_tilt_rad`,
  `cam_offset` and `gates`.
- [Its row](../architecture/ros2.md#every-executable); [The main net in C++](../architecture/mlnet-realtime.md);
  [Use GSC](../runbooks/use-gsc.md).

The process, node `ml_gsc`:

| Parameter | Type | Kind | Day one | What |
|---|---|---|---|---|
| `gsc_green_sms` | int | bundle | `0` | diagnostics: the whole process in one CUDA green context of this many SMs. 0 is off; a negative value is a refusal |

The camera, node `image_source`:

| Parameter | Type | Kind | Day one |
|---|---|---|---|
| `restamp` | bool | bundle | `true` |
| `tap_width` | int | launch; default the bundle's `vision.tap_width` | |
| `source` | string | launch, `gst` | |
| `path`, `log` | string | launch, empty | |
| `first_frame` | int | launch, -1 | |
| `start_s` | double | launch, 0.0 | |
| `image_topic` | string | launch, `/sim/camera/image_raw` | |
| `clock_topic` | string | launch, `/clock` | |
| `distort_map`, `record_dir` | string | launch, empty | |
| `record_tap`, `record_video` | bool | launch, false | |
| `video_preroll_s` | double | launch; default the bundle's `log.preroll_s`. Declared only when `record_video` is true | |
| `rec_t0`, `t_start` | double | launch, -1.0 | |
| `test_source` | bool | launch; default the bundle's camera `test_source` | |
| `stage`, `stage_csv` | string | launch, empty; simulator builds only | |
| `stage_readout_ms`, `stage_exposure_ms` | double | launch; default the stage file's; simulator builds only | |
| `stage_sensor`, `stage_match_flight_sharpness` | bool | launch, true; simulator builds only | |
| `stage_seed` | int | launch, 0; simulator builds only | |
| `stage_queue` | int | launch, 1; simulator builds only | |
| `stage_model` | string | launch, `drone`; simulator builds only | |
| `pose_topic`, `truth_topic` | string | launch, `/model/drone/pose`, `/sim/truth`; simulator builds only | |

The main net, node `gate_detector`:

| Parameter | Type | Kind | Day one |
|---|---|---|---|
| `net_engine` | string | bundle | `""` |
| `net_topk` | int | bundle | `64` |
| `net_dcc_threads` | int | bundle | `3` |
| `cuda_graph` | bool | bundle | `true` |
| `net_refine` | bool | bundle | `false` |
| `net_refine_foreign_bar` | double | bundle | `0.1` |
| `net_refine_max_range_m` | double | bundle | `14.0` |
| `net_refine_sigma_raw_px` | double | bundle | `2.3` |
| `net_refine_sigma_refined_px` | double | bundle | `0.9` |
| `frame_deadline_ms` | double | bundle | `33.3` |
| `hold_s` | double | bundle | `0.0` |
| `v3_cuda`, `v3_classical_thread` | bool | bundle | `true`, `true` |
| `repo` | string | launch, empty | |
| `det_stats`, `ml_stats` | string | launch, empty | |

`frame_deadline_ms` (0 off) caps the net stage's work on a frame; an overrun is counted, never an error. `v3_cuda` and
`v3_classical_thread` are V3's, read in every mode.

GSC, node `gsc`:

| Parameter | Type | Kind | Day one |
|---|---|---|---|
| `gsc_onnx` | string | bundle | `models/learned/gsc_e2l_640x384.qb_int8.onnx` |
| `gsc_engine` | string | bundle | `models/learned/gsc_e2l_640x384.qb_int8.int8.engine` |
| `gsc_fp16` | bool | bundle | `true` |
| `gsc_threads` | int | bundle | `4` |
| `gsc_max_hz` | double | bundle | `30.0` |
| `frame_deadline_ms` | double | bundle | `33.3` |
| `gsc_jpeg_q` | int | bundle | `0` |
| `gsc_near_owner` | bool | bundle | `true` |
| `gsc_policy` | string | bundle | `frame` |
| `gsc_owner_wait_s` | double | bundle | `0.5` |
| `gsc_max_age_ms` | double | bundle | `40.0` |
| `gsc_frame_slack_ms` | double | bundle | `33.333` |
| `gsc_oosm_ms` | double | bundle | `-1.0` |
| `gsc_cam` | string | bundle | `""` |
| `gsc_e2g_bg_max` | double | bundle | `0.5` |
| `cuda_graph` | bool | bundle | `true` |
| `gsc_fast_solve1` | bool | bundle | `false` |
| `gsc_fast_ncand` | int | bundle | `0` |
| `gsc_fast_preempt`, `gsc_fast_print_pre`, `gsc_fast_ref_sub` | string | bundle | `8,64`, `4,16`, `1,2` |
| `gsc_fast_preempt_check`, `gsc_fast_print_check` | bool | bundle | `false`, `false` |
| `gsc_green_sms` | int | bundle | `0` |
| `repo` | string | launch, empty | |
| `gsc_stats`, `gsc_dump`, `gsc_att_log` | string | launch, empty | |
| `gsc_att_rec_t0`, `gsc_att_t_start` | double | launch, 0.0. Declared only when `gsc_att_log` is set | |

What each GSC switch does, and which are settled: [Use GSC](../runbooks/use-gsc.md).

## `guidance_node`, with `se3_tracker`

Turns the estimate into the stick command: the level law, the hover law, and on the course the law the run names. For
`course_law: se3` that is the geometric controller `traj::Se3Tracker` (`native/control/traj/se3_tracker.hpp`) on the run's
trajectory table, which the node builds at COURSE entry; the tracker is a class inside this process, not a node of its own.

- Source: `ros2_ws/src/aigp_nodes/src/guidance_node.cpp`. Node name `guidance`.
- Bundle sections: `guidance` (`cfg`, the level law, the hover gains, the circle and sysid references, and `course`: the law, the
  path as tables, the map's crossings, and under `course.se3` the table and the tracker's gains) and two keys of `seq`
  (`descent_mps`, `stall_s`).
- [Its row](../architecture/ros2.md#every-executable); [Mapping and guidance](../architecture/mapping-guidance.md);
  [Control](../architecture/control.md).

It declares no parameter but `bundle`: every gain and every table comes from the bundle, so nothing about the law can be changed on
a launch's command line.

## `sequencer_node`

The flight's state machine (PREFLIGHT, the arm, RAMP, TAKEOFF, HOVER, COURSE, LAND) on a thread of its own. It commands the
guidance and the estimator, and writes to `/cmd/sticks` only a zero frame, at a kill and at the session's close.

- Source: `ros2_ws/src/aigp_nodes/src/sequencer_node.cpp`. Node name `sequencer`.
- Bundle sections: `seq` (the sequencer's whole configuration, the override check's settings, `preroll_s`, `max_session_s`),
  `guidance.has_hover`, `est.gate_map`, `est.gate_source`, `est.host`, and `vision.camera.fps`.
- [Its row](../architecture/ros2.md#every-executable); [The flight sequence](../architecture/flight-sequence.md).

| Parameter | Type | Kind | What |
|---|---|---|---|
| `wall_per_sim_s` | double | launch, 1.0 | the wall seconds of one second on the graph's clock: the service waits are wall timeouts around a span of the graph's time. `gazebo.launch.py` sets it when the simulator is paced |
| `exit_when_done` | bool | launch, true | the node ends when the session does |
| `test_hooks` | bool | launch, false | true subscribes `/seq/test/stall`, the regression cases' stall fault (the control loop blocks) |

It reads no `node_params`, so it has no `dev_defaults`.

## `logger_node`

Writes the run: the pre-roll ring, the run directory, `flight.aigplog`, `events.txt`, `meta.json` and the copy of the bundle
(`bundle.json`). It records no video; the camera node does.

- Source: `ros2_ws/src/aigp_nodes/src/logger_node.cpp`. Node name `logger`.
- Bundle sections: `log` (`runs_dir`, `preroll_s`), `seq.console`, `argv`, and the whole file, which it copies into the run.
- [Its row](../architecture/ros2.md#every-executable); [Logging](../architecture/logging.md).

| Parameter | Type | Kind | Day one | What |
|---|---|---|---|---|
| `sink` | string | bundle | `aigplog` | `rosbag2` adds the rosbag2 writer beside the `.aigplog`; any other value is the `.aigplog` alone |
