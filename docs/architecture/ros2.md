# The ROS 2 graph

The stack as ROS 2 nodes: stages R0 to R4 of [the C++ port](cpp-port-and-ros2.md), done
2026-10-02 on the branch `ros2-port`. Every node is a thin rclcpp shell over the C++ library of
stages 1 to 6 (`native/`), the same code the Python process flies under its `--native-*`
switches. Nothing was rewritten for ROS, and no Python flies in the graph.

`start_sequence.py` is unchanged and still what the drones run. The graph has flown in
simulation and on a recorded flight; it has not flown a drone (there is no board).

## Where it lives

| Path | What |
|---|---|
| `ros2_ws/src/aigp_msgs` | R0: 26 messages and 2 services, one per struct of the module seams |
| `ros2_ws/src/aigp_core` | the C++ library for the nodes: `native/`'s sources (not copies) minus the Python bindings, with `native/build.sh`'s numerics flags |
| `ros2_ws/src/aigp_nodes` | R1 to R4: the nodes, the launch files, `scripts/gz_pose.py` |
| `ros2_ws/install_deps.sh`, `ros2_ws/build.sh` | the apt packages (run once, with sudo); the colcon build |
| `tools/ros2/bundle.py`, `vision_cfg.py` | the configuration bundle |
| `tools/ros2/fly.py`, `compare.py` | fly the regression cases in the graph and compare them with the baseline |
| `tools/ros2/bag_to_csv.py` | a run's rosbag2 bag as the CSVs `export_aigplog.py` writes |
| `tools/ros2/gazebo_world.py` | the course as a Gazebo world, from the bundle |
| `tools/ros2/sim_camera.py` | the drone's calibrated camera in the simulator: the pinhole Gazebo renders, the relay's distortion map, the projection the labels use (2026-10-09, below) |
| `tools/ros2/gt_corners.py`, `gz_pose_log.py` | ground-truth gate corners for simulated frames, as the learned detector's labels; Gazebo's own rendered pose |
| `tools/ros2/validate_sim_camera.py`, `test_gt_corners.py` | the camera checked against Gazebo's pictures (dots, ChArUco); the offline tests |
| `tools/ros2/sim_run.py`, `test_sim_run.py` | a Gazebo recording as a recorded run (`gazebo/NNNN_sim_X`: camera.mkv, meta.json, csv/, labels, the replay case); a flown run re-shot in the sim (`mirror`); `run.py` on either (2026-10-10, below) |
| `tools/ros2/venue_measure.py`, `venue_assets.py`, `venue/`, `test_venue.py` | the venue look: the gate's colour, print, floor, backdrop and floor signs measured from 0185; the gate, backdrop and signs as glTF |
| `tools/ros2/render_poses.py`, `parity.py` | Gazebo's pictures at a flown run's estimated poses (`--t-exp-ms`: motion blur from sub-poses; `--sensor`); sim against real through V1pV2, per range bin |
| `tools/ros2/sensor_sim.py`, `test_sensor_sim.py`, `venue/sensor_fit.json` | Gollum's sensor (tone curve, PSF, noise, clipping, chroma resolution) fitted through the codec to 0185 (the fit reads `tools/learned/augment`, at the tag `archive/pq2-full-research`, as do `blur_check.py` and the Blender studies named below) |
| `tools/ros2/realism_probe.py`, `test_realism_probe.py` | sim-is-solid (iii): real-vs-sim gate crops at matched ranges, a logistic and a small CNN, 5-fold AUC |
| `native/sim/quad_plant.hpp`, `.cpp` | the simulator's quadcopter (2026-10-03): a rigid body with four rotors under Betaflight 4.4's ANGLE mode; its unit tests are `ros2_ws/src/aigp_core/test/test_quad_plant.cpp` |
| `native/sim/plant.hpp` and `rigid_body`, `rotor`, `motor`, `battery`, `aero`, `contact` | the first-principles quadcopter that is to replace it ([The simulator](simulator.md); 2026-10-26, not yet wired into `sim_node`); its tests are `test_plant.cpp`, its broken variants `test/mutate_plant.sh` |
| `tools/ros2/plant/<drone>.yaml` | a drone as that quadcopter: what nothing else in the repository says, each value marked measured or estimate (`gollum.yaml`) |
| `onboard/seqlib/ros_bridge.py` | R2: the Python process's records as ROS messages (`--ros-bridge on`) |
| `runs/gazebo.yaml` | the profile the Gazebo launch flies |

## Build and run

ROS 2 Humble on Ubuntu 22.04 (WSL2 on the laptop), from apt:

```bash
sudo ros2_ws/install_deps.sh                 # once: ROS 2 Humble, colcon, Gazebo Harmonic, ros_gz, rosbag2
ros2_ws/build.sh --base ~/aigp_ros2          # colcon; --base: build/, install/, log/ off the Windows disk
source ~/aigp_ros2/install/setup.bash
```

A launch takes a `start_sequence.py` command line (`args:=`) or a bundle made from one
(`bundle:=`):

```bash
# the simulator in place of the FC and the camera
ros2 launch aigp_nodes sim.launch.py args:="--fake --law level --gate-source fake --fake-pilot normal --camera off --cells 4 --runs-dir /tmp/runs"

# Gazebo renders the gates, the real detector measures them
ros2 launch aigp_nodes gazebo.launch.py args:="--fake --profile gazebo --runs-dir /tmp/runs"

# a recorded run: its FC inputs and its camera.mkv through the real detector
python3 -s tools/ros2/fly.py replay gollum_0185 --out /tmp/ros_runs

# the drone (never run: no board); a dry run unless fly:=true is typed
ros2 launch aigp_nodes drone.launch.py args:="--drone gollum --profile course_0185"
```

`sink:=rosbag2` on any launch adds a bag to the run directory.

## The nodes

As the code has them on 2026-12-08 (`ros2_ws/src/aigp_nodes/src/`, its `CMakeLists.txt` and
`launch/aigp_launch_common.py`; the table of 2026-10-02 it replaces had only the V1pV2 gate path).
The flight graph is `drone.launch.py`'s, six processes: `fc_link_node`, the gate path,
`estimator_node`, `guidance_node`, `sequencer_node` and `logger_node`. In the default mode,
`ml_gsc`, the gate path is one process, `ml_gsc_node` (`ml_gsc_combined:=true`, the default in
every launch file since 2026-11-12).

```mermaid
flowchart LR
    subgraph gp["ml_gsc_node (one process: the default gate path)"]
        direction TB
        src["image_source<br/>gst | mkv | topic | gz"]
        det["gate_detector<br/>(the main net, TensorRT)"]
        gsc["gsc<br/>(GSC's net + CUDA solver)"]
        src -- "/camera/image<br/>(intra-process)" --> det
        src -- "/camera/image<br/>(intra-process)" --> gsc
        det -- "its frames, in process<br/>(GSC's cascade rule)" --> gsc
    end
    fc["fc_link<br/>or sim_node<br/>or log_replay"]
    est["estimator<br/>(+ map fusion)"]
    gui["guidance"]
    seq["sequencer"]
    log["logger<br/>aigplog (+ rosbag2)"]

    fc -- "/fc/imu, /fc/attitude" --> est
    fc -- "/fc/attitude" --> det
    gp -- "/vision/sightings" --> est
    est -- "/est/state, /est/camera_tilt" --> gp
    est -- "/est/state, /est/mapgate" --> gui
    est -- "/est/state, /est/fusion" --> seq
    fc -- "/fc/*" --> seq
    fc -- "/fc/attitude, /fc/altitude, /fc/link" --> gui
    gp -- "/vision/cuda_status, /camera/frames" --> seq
    seq -- "/seq/status (every tick)" --> gui
    seq -- "/seq/status" --> est
    seq -- "/seq/status (the stall guard)" --> fc
    seq -- "/seq/guidance_cmd" --> gui
    seq -- "/seq/est_cmd, services" --> est
    gui -- "/guidance/status" --> seq
    gui -- "/cmd/sticks" --> fc
    seq -- "/seq/run" --> log
    log -- "/log/status" --> seq
    gp & fc & est & gui & seq -. "/seq/events, /log/records, /fc/*, /camera/frames" .-> log
```

### The gate path, by detector mode

`gate_nodes()` (`aigp_launch_common.py`) starts the gate path that the run file's
`detector_mode` names (`DETECTOR_MODES` in `onboard/seqlib/run_file.py`). The topics are the same
in every form.

| `detector_mode` | Detector | Processes |
|---|---|---|
| `ml_gsc` (the default) | the main net + GSC | `ml_gsc_node`; with `ml_gsc_combined:=false`, `ml_vision_node` + `gsc_node` |
| `ml` (2026-12-06) | the main net alone | `ml_vision_node` |
| `v3_gsc` | V3 + GSC | `vision_node` + `gsc_node` |
| `v1pv2_gsc` (2026-12-06) | V1pV2 + GSC | `vision_node` + `gsc_node` |
| `v3` | V3 | `vision_node` |
| `none` | the bundle's own `--gate-detector`, no GSC | `vision_node`; `image_source_node` alone when the bundle has a camera and no detector (`drone.launch.py`) |

GSC has two ways to get the primary detector's frames for its cascade rule (`gsc_policy`):
- **Two processes:** `gsc_node` reads them off `/vision/sightings`.
- **`ml_gsc_node`:** the main net hands each published frame to GSC in process
  (`GateDetectorNode::on_publish` calls `GscNode::primary_frame`, the same function the
  subscription calls).

`mode_probe` is not a node of the graph. With `ml_gsc` and `probe:=true` (the default on
`drone.launch.py`), the launch runs it once before the graph is built. It times the form that will
run on a canned clip at the camera rate. Its verdict is advisory unless `probe_strict:=true`
([Mode probe](../runbooks/mode-probe.md)).

### Every executable

**The flight stack**

| Executable | Owns | In | Out |
|---|---|---|---|
| `fc_link_node` | the serial port: `SerialLink`, `PollThread`, `TxThread` over `TxCore` (the clamp, the stale-command neutralise, the stall guard; in RATE the levelling of `aigp_nodes/rate_level.hpp`). The RC stream starts once the FC says it is disarmed; the mode names, the rate profile and the receiver map are asked until answered. `read_only:=true` (the look, 2026-11-23): MSP requests only, no RC stream, nothing subscribed | `/cmd/sticks` (and the guard's beat), `/seq/status` | `/fc/imu`, `/fc/attitude`, `/fc/altitude`, `/fc/status`, `/fc/rc`, `/fc/battery`, `/fc/link` |
| `estimator_node` | `eskf::Core`, `EstimatorCore`, `MapFusion`, `FusionHost`. A sighting frame is fused when it arrives, at its capture time (`fuse_on_arrival`, default true since 2026-11-17). `state_source:=truth` (a `--fake` bundle only): `/est/state` carries `/sim/truth` | `/fc/imu`, `/fc/attitude`, `/vision/sightings`, `/seq/status`, `/seq/est_cmd`; `/sim/truth` under `state_source:=truth` | `/est/state` (after every IMU sample), `/est/fusion` (every tick), `/est/mapgate`, `/est/assoc`, `/est/camera_tilt` (latched: the file's tilt plus what the pad measured, for the detectors and GSC), `/est/filter_state` (the filter's own state, under `state_source:=truth` only), `/log/records`; services `~/rest_window`, `~/seed` |
| `guidance_node` | `ctl::Guidance` and the laws; builds the course path at COURSE entry (`ctl::build_course`) | `/seq/status`, `/seq/guidance_cmd`, `/est/state`, `/est/mapgate`, `/fc/attitude`, `/fc/altitude`, `/fc/link` (the FC's rate profile) | `/cmd/sticks`, `/guidance/status`, `/seq/cmd` (the tick's `cmd` record as a message), `/log/records` (`cmd`, `alt`, `hover`, `course`) |
| `sequencer_node` | `seq::SequencerCore` on a thread of its own, the node as its `Host` (answering from the newest message of each topic) | `/fc/status`, `/fc/attitude`, `/fc/altitude`, `/fc/rc`, `/fc/battery`, `/fc/link`, `/est/state`, `/est/fusion`, `/guidance/status`, `/log/status`, `/vision/cuda_status` (latched; `--native-cuda require` refuses without it), `/camera/frames`; `/seq/key`, `/seq/stop`, `/seq/end`; `/seq/test/stall` with `test_hooks:=true` | `/seq/status`, `/seq/phase`, `/seq/guidance_cmd`, `/seq/est_cmd`, `/seq/run`, `/log/records`; on `/cmd/sticks` only a zero frame, at a kill and at the session's close; calls `estimator/rest_window`, `estimator/seed` |
| `logger_node` | `aigplog::FlightLog`: the pre-roll ring, the run directory, `flight.aigplog`, `events.txt`, `meta.json`, `bundle.json`; the rosbag2 writer (`sink:=rosbag2`). It records no video (`image_source_node`, below) | `/log/records`, `/seq/events`, `/fc/imu`, `/fc/attitude`, `/fc/altitude`, `/fc/status`, `/fc/rc`, `/fc/battery`, `/camera/frames`, `/seq/run` | `/log/status` |

**The gate path**

| Executable | Owns | In | Out |
|---|---|---|---|
| `image_source_node` | a `cam::ImageSource`: `GstCamera` (`source:=gst`, the bundle's pipeline), `MkvSource` (`mkv`), a relay of a `sensor_msgs/Image` topic (`topic`), or Gazebo's own transport (`gz`, built where gz-transport13 is). `record_video:=true` (gst only) writes the camera's encoded stream into the open run's `camera.mkv`. `look.launch.py` always sets it (from its start); `drone.launch.py` sets it by default since Batch 2 (2026-12-08), the file starting `video_preroll_s` (the log's `preroll_s`) before the run opens, and `record_video:=false` leaves it out | `/log/status` (for `record_video`); with `topic` / `gz`, the simulator's picture, `/clock` and the camera stage's pose topics | `/camera/image`, `/camera/frames` |
| `gate_detector_node` | `gv2::FrameDriver`: the C++ detector, V3 or V1pV2 by the bundle's `--gate-detector`; V3's GPU stages with `v3_cuda:=true` (the default since 2026-11-17) | `/camera/image`, `/fc/attitude`, `/est/camera_tilt`, `/est/state` (the ESKF's roll and pitch where `--att-source` is not `fc`; the motion hint) | `/vision/sightings`, `/vision/cuda_status` (latched: whether it runs on the GPU) |
| `ml_detector_node` | `gate_detector_node.cpp` built with `AIGP_WITH_ML`: the main net on TensorRT (`native/gate_net`'s `LearnedFrameDriver`, then `gv2::NetStage`). Built and installed, but no launch file starts it on its own: its class runs inside `ml_vision_node` and `ml_gsc_node` | as `gate_detector_node` | as `gate_detector_node` |
| `vision_node` | `image_source_node` + `gate_detector_node` in one process, the picture passed by pointer | the two's | the two's |
| `ml_vision_node` | `image_source_node` + `ml_detector_node` in one process (between two processes a third to a half of the 1.5 MB tap frames were lost) | the two's | the two's |
| `gsc_node` | GSC, the out-of-frame net (TensorRT), and its CUDA solver, on the newest frame at its own rate (`gsc_max_hz`); C++ since 2026-11-09 ([Use GSC](../runbooks/use-gsc.md)) | `/camera/image`, `/est/state`, `/est/camera_tilt`, `/vision/sightings` (the primary detector's frames) | `/vision/sightings` (rank-k partial rows; only frames that have a GSC row) |
| `ml_gsc_node` | `image_source_node` + `ml_detector_node` + `gsc_node` in one process (2026-11-11): the two nets on two CUDA streams of one context, the main net's at the highest priority | the three's, less what passes in process | the three's |

**In place of the FC link, the camera or the sequencer**

| Executable | Owns | In | Out |
|---|---|---|---|
| `sim_node` | the topic-level simulator (below): the plant, an emulated Betaflight, the scripted pilot. Replaces `fc_link` and, with `vision:=map` or `corners`, the camera. With `fc:=betaflight` a Betaflight SITL flies the plant, the real `fc_link_node` talks MSP to it, and `sim_node` publishes no `/fc/*` | `/cmd/sticks`, `/seq/phase`, `/seq/status` | the `/fc/*` topics, `/vision/sightings` (`vision:=map`, `corners`), `/sim/truth`, `/sim/plant`, `/sim/motors`, `/sim/corner_views`, `/clock` (when it paces the graph), `/seq/key` (the pilot's key), `/seq/test/stall` (the stall fault) |
| `log_replay_node` | a recorded run's FC records, at their recorded times (`replay.launch.py`, `drone.launch.py`'s `bench_replay:=`, a replayed look) | `/cmd/sticks` | the `/fc/*` topics, `/seq/end` (the recording ended), `/clock` (`time_scale` other than 1) |
| `look_node` | the sequencer's stand-in in `look.launch.py` (2026-11-23): opens the run `look`, seeds the estimator from a rest window, writes every sightings array to `look_rows.jsonl`, ends the run at once if the FC reports ARMED. That graph has no guidance and no `/cmd/sticks` publisher | `/est/state`, `/est/fusion`, `/fc/rc`, `/fc/status`, `/fc/imu`, `/log/status`, `/camera/frames`, `/vision/sightings` | `/seq/run`; `/seq/status` and `/seq/est_cmd` only with `fuse_map:=true` (a piloted flight's replay, 2026-11-25); calls `estimator/rest_window`, `estimator/seed` |
| `gz_pose.py` | `/sim/truth` into Gazebo's `set_pose` (`gazebo.launch.py`) | `/sim/truth` | |

**Not in a graph:** `mode_probe` (the self-check, above); `ml_detector_run`, which runs the
main net offline on a recorded `camera.mkv`, without ROS; `ml_gsc_bench` and `v3_gsc_bench`
(offline GPU timing). `scripts/learned_detector_node.py`, the Python the C++ main net was held
to, was removed on 2026-12-08: it is at the tag `archive/pq2-full-research`.

### The launches

| Launch | Graph |
|---|---|
| `drone.launch.py` | the flight graph above. `bench_replay:=CASE.json`: `log_replay_node` and the run's `camera.mkv` (`source:=mkv`) in place of the FC link and the camera |
| `look.launch.py` | `fc_link_node` with `read_only:=true` (or none: `fc:=none`), the gate path with `record_video:=true`, the estimator, the logger, `look_node`; no guidance, no sequencer |
| `sim.launch.py` | `sim_node` in place of the FC link and the camera; `fc:=betaflight`: the SITL, the real `fc_link_node`, and `sim_node` as the plant and the pilot's radio |
| `gazebo.launch.py` | `sim_node` (`vision:=none`), `gz_pose.py`, `gz sim`, the clock bridge, and the gate path with the image source on Gazebo's pictures |
| `replay.launch.py` | `log_replay_node` and the gate path on the run's `camera.mkv` |

Every event of every node goes out on `/seq/events`; the logger writes `events.txt` and the
console line, so one console tells the story as `start_sequence.py`'s does. `drone.launch.py` shows only
what is done, the lap times and the warnings and errors (`launch/quiet_console.py`) unless `verbose:=true`.

### Hard spots, as the graph settles them

- **One writer of the filter** (hard spots 1 and 2): `fc_link` only publishes the sample; the
  estimator node predicts, fuses and owns the lock. The IMU, the attitude, the sightings and the
  control tick share one callback group; the rest-window service has its own, so PREFLIGHT's two
  seconds of standing still do not stop the samples.
- **One writer of the RC frame** (hard spot 3): `/cmd/sticks` has one publisher in flight,
  guidance. The sequencer publishes on it only a zero frame, at a kill and at the session's close
  (`sequencer_node.cpp`). The stall guard is the transmitter's (`TxCore`), fed the control loop's tick from
  `/seq/status`.
- **The god object** (hard spot 4): `SequencerCore` asks its `Host`; the node answers from the
  newest message of each topic and sends the entries as one-shot commands.
- **The schemas** (hard spot 6): a `LogRecord` carries a record in the log's declared schema
  (`native/logging/topics.hpp`); the logger writes exactly what the Python process logs.

### The control tick across the seams

The sequencer's loop runs at `--loop-hz` on its own thread. Each tick ends by publishing
`/seq/status`: the phase, the references (`z_ref_up`, `vz_ref`), the hover throttle at the
battery's voltage, the throttle where no law flies, whether a law flies this tick. On it:

- **guidance** runs `Guidance::command`, publishes `/cmd/sticks`, the `cmd`, `alt`, `hover` and
  `course` records, and `/guidance/status` (the law's throttle, the course's progress, the hold);
- **the estimator** sets the pad ZUPT's flag, offers the fusion (`FusionHost::poll`) any sighting
  frame not yet fused, runs the lost-fix rule, writes the `assoc` record and publishes
  `/est/fusion`. Since 2026-11-17 (`fuse_on_arrival`, default true) a sighting frame is fused
  when it arrives, at its capture time, rather than at the next tick
  ([Use GSC](../runbooks/use-gsc.md)); `fuse_on_arrival:=false` fuses at the tick only.

The sequencer reads both answers on its next tick. So the law's throttle and the fusion's state
that the phase logic sees are **one tick old** (20 ms at 50 Hz), where in the Python process they
are this tick's. That is the price of the seams, and why a ROS run is compared with the baseline
by behaviour, not bit for bit. The commands themselves are not late: guidance flies on the tick's
own status.

PREFLIGHT's rest window and seed are service calls (`estimator/rest_window`, `estimator/seed`),
made from the sequencer's thread while the executor spins.

An order (`/seq/guidance_cmd`, `/seq/est_cmd`, `/seq/run`) is sent once. One sent before its
subscriber is matched is lost, so the session does not start until every stream has reported and
every node the sequencer commands is listening; after 30 s without that it refuses to start.
(Found the hard way: a flight whose first order, `BEGIN_FLIGHT`, went out before guidance was
matched had no hover law at COURSE entry.)

### When a node stops

In one process a crash ends everything at once. In the graph each node can stop alone, so each
loss has an owner:

| What stops | Who notices | What happens |
|---|---|---|
| the sequencer's loop (stalled or dead) | the transmitter (`TxCore`'s stall guard, in `fc_link`) | no `/seq/status`, so no command from guidance: while the phase is airborne and the last command's tick is older than `--stall-s`, the stream is a level frame at the last commanded throttle (`max(idle, hover - 0.05)` only if none was ever sent), not the stale rule's zero throttle; airborne, a silent controller repeats the last frame (2026-11-18). **In RATE** (2026-12-07) centred sticks hold the bank, so after `--rate-stall-s` (0.2) the transmitter levels on the FC's own attitude at the hover throttle (landing: at the throttle the landing had reached), and sends zero rates when that attitude is over 0.2 s old (`aigp_nodes/rate_level.hpp`). It never touches the override switch or ARM: the pilot's |
| guidance | the transmitter, then the sequencer | the same guard flies; the sequencer sees `/guidance/status` fall behind its ticks, logs `FAIL` and goes to LAND; the flight ends at the touchdown |
| the estimator | guidance | in RATE a state older than `--rate-stall-s` is levelled on the FC's attitude in the same way until it is back; a state older than 4.5 x `--stall-s` is not flown on: guidance sends no frame (the guard flies) and reports the error; the sequencer lands. The threshold is past the telemetry watchdog's kill, so a silent FC link, which starves the estimator too, is still judged by the sequencer as in the Python |
| the FC link | the sequencer | `/fc/attitude` or the IMU stops for `--stall-s`: no law flies, level at the hover throttle (in RATE levelled on the attitude while that is fresh, else zero rates), never a landing for it. The tilt is judged while the attitude is fresh, the fences, the speed and the corridor while the IMU is |
| the camera or the detector | the estimator's fusion | no sightings: the lost-fix rule (`--gate-lost-s`, `--course-lost-*`), as in the Python |
| the logger | nobody in flight | the flight goes on unlogged; PREFLIGHT refuses to start without it |

The guard's beat is the command's arrival (`/cmd/sticks`, stamped with the control tick), so one
rule covers a stalled sequencer and a dead guidance.

## Configuration: the bundle

No node reads a YAML layer, a parameter file or an environment variable. `tools/ros2/bundle.py`
runs `start_sequence.py`'s own parser on a command line (autonomy.yaml, the profile, the attempt
file, the options, `params.yaml`) and writes one JSON file with a section per node: the same typed
configurations the in-process C++ modules are handed. Every node takes one parameter, `bundle`,
and reads its section with yaml-cpp.

| Section | For | Content |
|---|---|---|
| `seq` | sequencer | `seqlib.native_seq.config(a)`: the sequencer's `Config`; the override check's result; the run directory and pre-roll |
| `fc` | fc_link, sim, replay | the port, the poll rates, the RC stream, the stall guard; Betaflight's mode names |
| `est` | estimator | the filter's constants and noises, the map's openings, the fusion's settings, `FusionHost`'s |
| `guidance` | guidance | `GuidanceCfg`, the level law, the hover gains, the circle and sysid references; for `--law course` the race path as tables, the map's crossings, the tracker's gains |
| `vision` | image source, detector | only with `--gate-source camera`: the camera's pipeline, the detector's whole configuration (`tools/ros2/vision_cfg.py`, built in an interpreter of its own with the flight's parameter layers, as the vision worker is) |
| `sim` | sim | the `--fake-*` options: the plant's hover throttle, the pilot's script, the mask |
| `params`, `provenance`, `argv` | logger | every parameter with its source; the command line |

The logger copies the bundle into each run directory (`bundle.json`), which is the run's record
of what it was asked to do.

Not supported by the bundle yet: a course yaw plan file (`--course-yaw plan`, `plan_occl`); it
refuses.

## Clock and frames

Stamps are on the **session clock**: `CLOCK_MONOTONIC`, the clock the stack has always stamped
with and the one the serial driver and the camera stamp hardware events on, unless
`use_sim_time` is set, in which case the node clock. NED world and FRD body everywhere
(`map_ned`, `base_link_frd`).

## The simulator

`sim_node` is the topic-level simulator: it replaces the FC link, it does not fool it.

- **Plant**: one of two, by `plant:=auto` (the default): the **quadcopter** when the bundle
  carries one, which it does for a run that names a drone with a plant file
  (`tools/ros2/plant/<drone>.yaml`; the Gazebo launch flies Gollum), else the **toy**. The
  regression cases name no drone and fly the toy. `plant:=toy` or `quad` forces one.
- **The toy**: a rigid body in NED/FRD. ANGLE mode: roll and pitch follow the stick through a
  first-order lag, yaw rate is the stick through the FC's rate curve, thrust is
  `g * (throttle / hover throttle)^exp` along body up, with a linear drag. It moves in three
  dimensions. The Python fake FC (`seqlib/fakes.py`) only rises.
- **The quadcopter** (`native/sim/quad_plant.hpp`, 2026-10-03): four rotors in a QUADX on a
  rigid body, stepped every 1 ms whatever the node's timer does, flown by an emulation of
  Betaflight 4.4.3's ANGLE mode with the drone's own FC gains:
    - **The FC**: the angle loop as `pidLevel` (the rate setpoint is the angle error x
      `angle_level_strength` / 10, the target the stick x `level_limit`), yaw through the
      rate curve, the rate PID with Betaflight's scalings (P 0.032029, I 0.244381, D 0.000529
      on the gyro; `d_min` is the D), the PID sums limited, the QUADX mix scaled into range
      (AIRMODE off), the throttle from `min_check` up, the motor idle. Since 2026-10-14 evening
      the `nominal` set also flies Betaflight 4.4.3's throttle path and mixer as Gollum's dump sets
      them (`fc_terms` in the plant file, each term a switch in `quad_plant.hpp`'s `Betaflight`,
      off in `--sim-plant legacy`, which is the plant above bit for bit): the throttle curve
      (`rc.c` `rcLookupThrottle`, thr_mid 54 / thr_expo 68), thrust_linear 40 (`pid.c`), TPA in D
      mode, 80 % past 1300 (`pidUpdateTpaFactor`), AIRMODE (`mixer.c` `applyMixerAdjustment`, and
      `core.c`'s I-term rule from 25 % throttle) and dynamic idle at 2900 rpm (`mixer.c`, the
      rotors' speed from the plant's thrust and `rpm_hover`).
    - **The motors**: each a first-order lag (`MODEL_TAU_A`, 0.05 s) to
      `(m g / 4) (o (V / hover_v_ref)^hover_v_exp / o_hover)^thrust_map_exp`, the stack's own
      thrust map through the drone's hover throttle, capped at `twr`.
    - **The body**: `I w' = tau - w x I w`; the drag of params.yaml's V5 vehicle model, as the
      estimator's model has it (`-MODEL_KQ |v_h| v_h` in the body's horizontal plane,
      `-MODEL_DZ v_z` along body z).
    - **The battery**: the resting voltage less the internal resistance's drop, the current
      from thrust^1.5 through the hover current. The stack's hover law reads that voltage, as
      on the drone.
    - **Contact**: the pad holds it level and still; a gate's frame (the four members round
      the opening, the size Gazebo draws: the bundle's `sim.gate`) is solid. A sphere of the
      prop circle touching a member is a **strike**: an event (`strike`, in `events.txt`),
      after which the motors stop and it falls.

  Where the numbers come from: the stack's configuration (the hover throttle at `hover_v_ref`,
  `thrust_map_exp`, `--cells`), the FC dump PREFLIGHT reads (the PID profile, the rate
  profile, `min_check`, `dshot_idle_value`, `bat_capacity`), params.yaml (the lag, the drag)
  and the plant file (the rest). For Gollum the plant file's measured values are run 0090's
  battery (24.74 V resting, 23.19 V and 19 A in the hover); mass, inertia, arm, the rotors'
  yaw torque, the thrust ceiling (`twr` 4) and the prop circle are an 8-inch quad's
  **estimates**. Not modelled: `thrust_linear`, TPA, anti-gravity, throttle boost,
  feedforward, the D boost, the gyro and D-term filters, ground effect, wind, a hard landing.
- **Radio and pilot**: ARM on AUX1, MSP OVERRIDE on AUX5, `seqlib.fakes.FakePilot`'s scripts
  against `/seq/phase`. The RC stream is `fc_link`'s own `TxCore`, so the clamp, the stale
  command and the stall guard behave as on the serial link.
- **Sensors**: the IMU as raw counts in the board's axes with the fake FC's noise, the attitude
  as Betaflight reports it, the barometer, the pack (the toy's a constant 4S; the quad's its
  own battery).
- **Vision** (`vision:=map`): the map's openings seen from the **true** pose, 30 Hz, 1 % range
  noise, 0.1 s late. The estimator is closed-loop on it.
- **Faults** (`fault:=kind:phase:after_s[:seconds|key]`): the regression cases' four:
  `link_loss`, `link_silent`, `stall` (the sequencer's loop blocks, through a test hook that
  exists only with `test_hooks:=true`), `key`.

### Gazebo

`gazebo.launch.py` adds Gazebo Harmonic as a renderer. `tools/ros2/gazebo_world.py` writes the
world from the bundle: the map's eleven openings as gates of the real gate's size (the measured
PBR gate in the venue's light and backdrop, `look:=venue`, the default since 2026-10-10; red boxes
with `look:=plain`), and the drone as a kinematic model with a camera that has the detector's own intrinsics, tilt and lever
arm. `gz_pose.py` puts the model where `/sim/truth` says the plant is; the image source takes
the picture off Gazebo's own transport (`source:=gz`; through `ros_gz_image` and `source:=topic`
until 2026-10-09, still `image:=bridge`); `vision_node` runs the real detector on it. Gazebo's physics is
not used, and nothing runs on Gazebo's clock. A picture is stamped by Gazebo with the simulated
time it was rendered at; the image source turns that into the session time at which Gazebo's
clock (`/clock`, bridged) read that value, so the capture time is right whatever the rendering
took and whatever Gazebo's real-time factor.

Gazebo's world is x north, y west, z up (NED turned half a turn about north), and the model's
link x forward, y left, z up.

The same world shows [the generic quadrotor model](quad-model.md)'s flight of the timed spline
(`tools/quad/fly.py gazebo`, 2026-10-08), with a chase camera and an overview added.

`runs/gazebo.yaml` is the profile: the course law on the map fusion over the whole course (to
gate 2 until 2026-10-03), with
Gollum's calibrated camera at the board's 960-pixel tap (`DET_CALIB: 1`, `gate_tap_width: 960`,
since 2026-10-09, below; until then `DET_CALIB: 0`, the ideal 640 x 360 pinhole) and the camera's
tilt from the file, at the drone's 30 frames a second (10 until 2026-10-02). The launch flies it
as Gollum (`drone:=gollum`, added to `args` when they name no drone; since 2026-10-03): Gollum's
hover throttle, 6S pack and FC gains, and the quadcopter plant made from them. Until then it
named no drone and flew the toy at a hover throttle of 0.38 on a 4S pack.

Under WSL, Gazebo renders through Mesa's D3D12 driver on a Windows GPU; no `/dev/dri` is needed.
On a laptop with two GPUs that is Windows' default adapter, the integrated one, unless told
otherwise: `gpu:` of the committed `tools/ros2/gz_child.yaml` (`NVIDIA`) sets
`MESA_D3D12_DEFAULT_ADAPTER_NAME` for the `gz` process alone (the launch prints it). `~/.gz/rendering/ogre2.log` names the
device a run rendered on (`Device Name: D3D12 (...)`).

### The real camera in the sim, and ground-truth corners

Since 2026-10-09 (increment B1a of the simulator track) the Gazebo profile sees through
Gollum's calibrated camera, and every simulated frame can be labelled with its true gate
corners.

**What changed.**

- `runs/gazebo.yaml`: `DET_CALIB: 1` (which also turns on `DET_EDGE_REFINE`,
  `DET_PUBLISH_PARTIAL`, `DET_C2BLOOM`, as on the drone), `gate_tap_width: 960`. The detector runs
  on Gollum's K, distortion, tilt and lever arm (`calibration/gollum/camera_intrinsics.json`:
  fx 1267.53, fy 1263.89, cx 975.22, cy 514.24 at 1920 x 1080, radtan k1 0.0770 k2 -0.2625
  p1 -0.0029 p2 0.0002 k3 0.2298, tilt -2.2 deg, lever arm (0.12, 0.02, 0.013) m).
- `gazebo_world.py` renders an **undistorted pinhole** (`sim_camera.render_pinhole`): square
  pixels at f = 1267.53, the principal point at the centre, the real picture's undistorted
  field (37.57 deg left, 36.66 right, 22.00 up, 24.19 down) with each half-angle 10 % wider:
  **2230 x 1272, hfov 82.67 deg**. Gazebo's `<distortion>` is not used (its p1/p2 sign and centre
  convention are not verified against OpenCV's).
- `image_source_node` distorts it: `distort_map:=` (a file `gazebo_world.py --distort-map` writes)
  holds, for each pixel of the distorted 1920 x 1080 output, where its ray lands in the pinhole
  render (Newton's method on `cv2.projectPoints`' model, so the map is the exact inverse;
  `cv::remap`, linear). Then the board's own step: the 1920 x 1080 picture halved to the 960 tap
  (`INTER_LINEAR`). The stamp is untouched by either. `record_dir:=` writes every distorted
  1920 x 1080 picture as `f<frame>_sim<Gazebo ns>_t<session ns>.png`, on writer threads.
- `source:=gz` takes the picture off Gazebo's transport. Through `ros_gz_image` and FastDDS's
  default transports the 2230 x 1272 picture (8.5 MB) reached the relay at about 6 of the 30
  rendered a second; with a 64 MB shared-memory segment about 15 a wall second (every frame of a
  sim second); off Gazebo's transport all 30. The gz source is compiled only where
  gz-transport13 is found.
- The drone model carries a PosePublisher (`/model/drone/pose`, every simulation step), the pose
  the camera is rendered from.

**Conventions** (written down in `sim_camera.py`, checked by `test_gt_corners.py`): NED world;
the body quaternion rotates FRD into NED; `camera_tilt_deg` is up-positive (Gollum's -2.2 looks
2.2 deg below the body's x axis), the optical axis in the body (cos t, 0, -sin t), exactly the
inverse of `gate_detector._camera_to_body`; the lever arm is FRD from the body origin, the camera
centre p + R lever; in Gazebo's FLU link the sensor sits at (ox, -oy, -oz) with pitch -t (a
positive turn about FLU's y tips the nose down); pixels are OpenCV's (integer at the centre), so a
W x H pinhole of field h has f = (W/2)/tan(h/2) and its centre at ((W-1)/2, (H-1)/2), which is
what Gazebo renders (the dot check below would show a half-pixel error as 0.50 px RMS).

**Ground-truth corners** (`gt_corners.py`): a pose series (`/sim/truth` as
`bag_to_csv.py --all` writes it, `tools/quad`'s `flight.npz`, or `gz_pose_log.py`'s CSV)
interpolated to each frame's render time (Hermite on the position with the velocity, slerp on the
attitude; `--interp hold` for Gazebo's piecewise-constant pose), the map's eleven openings (lap 0,
9t and 9b stacked), the gate (2.69875 m outside, 1.4986 m opening, 0.10 m deep) and the camera
above: 8 corners per gate in distorted 1920-pixel coordinates, inner TL TR BR BL then outer, each
square image-canonical (`gate_corners_v2._pick_tl_tr_br_bl`'s rule). v 2 seen; v 1 in the picture
but behind any of the 44 bars (an analytic segment-box test) or on a gate seen from behind
(`--rear-v 2` to count those seen); v 0 outside the picture, NaN. Every gate with a corner in the
picture is written, so every frame is complete (`complete` 1 in `truth.csv`). The output is
`labels_sim_<scenario>.parquet` in the archive's `LABELS_SCHEMA` (column for column, checked
against `tools/learned/label/schema.py` itself; `source` and `verified` `sim`) and `truth.csv`.
`--readout-s` models a rolling shutter (each corner at its row's time); Gazebo renders a global
one, so it is 0 by default.

**Which depth face the real labels mark is not known.** `--face`: `toward` (the default: the
face on the camera's side), `front`, `back`, `mid`, or `silhouette` (the outer square on the near
face, the opening on the far one). A uniformly red frame shows the silhouette: through the opening
the bars' inner sides are seen, so the visible opening edge is the far face's; at 2.7 m from
gate 1 the near and far inner corners are 17-20 px apart at 1920.

**Which pose, in the closed loop.** `gz_pose.py` moves Gazebo's drone from `/sim/truth` at 50 Hz
through a service call, so a picture shows the last pose that landed before it was rendered. On a
recorded flight to gate 2 (1,588 frames), `/sim/truth` interpolated at each frame's session stamp
against Gazebo's own pose at its render step: the camera centre 0.2 cm apart at the median, 2.9 cm
at the 95th percentile, 4.6 cm at most; the corners 0.13 px at the median, 3.16 px at the 95th
percentile, **34.6 px at most** (26,021 corners). Label a closed-loop recording from Gazebo's pose:
`gz_pose_log.py` beside the flight, then `gt_corners.py --truth gz_pose.csv --interp hold --frames
DIR --clock sim`. The overlays of that flight's labels sit on the rendered corners, the occluded
ones (gate 2's right side behind gate 1's bar) marked v 1.

**Validation** (2026-10-09, WSL2 Ubuntu 22.04, Gazebo Sim 8.15.0, RTX 4090 Laptop GPU through
Mesa D3D12; `validate_sim_camera.py`, the pictures through the relay that flies):

| Check | Result | Bar |
|---|---|---|
| dots: 187 emissive spheres (12 mm) 6-7 m ahead, 12 poses along a short rolled, pitched and yawed path, centroids against the projection | **RMS 0.075 px**, largest 0.21 px, mean offset (+0.002, +0.001) px, 1,572 of 1,572 matched | RMS <= 0.5 px |
| the same pictures against a deliberately wrong camera | cx + 0.5 px: 0.50 px; no distortion in the labels: 3.2 px; no lever arm: 8.8 px; the tilt's sign flipped: 10.0 px (capped) | the check can fail |
| ChArUco (the archive's 7 x 5 DICT_5X5_100 board at 0.20 m squares) from 36 poses, through the archive's `tools/survey/calibrate_camera.py --images-dir` (OpenCV 5.0) | 36 of 36 views used, reprojection 0.084 px; **fx 1267.85 (+0.025 %)**, fy 1264.23 (+0.027 %), cx 975.70 (+0.48 px), cy 514.08 (-0.16 px); **k1 0.0755 (-0.0015)**, k2 -0.2588 (+0.0036), p1 -0.0029, p2 0.0003, k3 0.2267 (-0.0031) | fx +-0.3 %, k1 +-0.01 |
| `test_gt_corners.py` (offline, 18 tests): the outer square head-on at 5 m 684.15 x 682.19 px (ideal lens) and 689.56 px wide through Gollum's (= `cv2.projectPoints` to 1e-6 px), slots, rear view, gate 2 behind gate 1, out of the picture, IPPE_SQUARE round trip (0.012 mm, under 1e-4 deg), the map's inverse to 2.5e-4 px (float32), a rendered dot through `distort_image` within 0.05 px, Hermite/slerp, hold, the rolling shutter, the parquet's schema | pass | |

Two closed-loop flights of the profile to gate 2 (`--course-stop-after-gate gate_1`), each to its
stop at s 20.3-20.4 m with both gates counted sighted: the relay delivered 30.1 and 30.3 frames a
second from arming to landing (no interval over 0.2 s; the second while recording every picture),
the detector 10.5 / 16.4 ms a frame at the median (25.7 / 38.1 at the 95th percentile), 1,893 of
1,978 and 1,872 of 1,960 map fixes accepted. The estimate against the truth in COURSE: horizontal
median 0.076 m both, 95th percentile 0.227 / 0.240 m, largest 0.234 / 0.250 m, vertical within
0.039 / 0.044 m; the tracker's cross-track largest 0.143 / 0.245 m (the ideal pinhole's flights of
2026-10-03, above: horizontal median 0.06 / 0.07 m, largest 0.23 / 0.25 m). PREFLIGHT's camera
check failed on its first pass in both (`not running`: no picture yet, Gazebo still starting) and
passed on the next.

The gates, light and backdrop of these two flights were the plain look (emissive red boxes,
ambient 0.8, no shadows, a grey backdrop); the venue look below replaced them as the launch's
default on 2026-10-10.

### A sim recording as a recorded run

`tools/ros2/sim_run.py` (2026-10-10, increment B1b) turns a Gazebo recording into the layout the
replay tools read, under the recorded runs' root (`local.yaml`'s `flightlogs:`):

    python3 -s tools/ros2/sim_run.py package --run RUNS/0002_auto --frames REC/frames \
        --gz-pose REC/gz_pose.csv --scenario gate2_flight        -> gazebo/9001_sim_gate2_flight/
    python3 -s tools/ros2/sim_run.py replay gazebo/9001_sim_gate2_flight --out DIR
    python3 tools/replay/v1pv2_frames.py gazebo/9001_sim_gate2_flight --drone gollum --out DIR

- `camera.mkv`: the relay's pictures (`record_dir:=`) as H.264 at the board's encoder settings
  (`native/camera/gst_camera.cpp`: `nvv4l2h264enc` at 8000 kb/s, an IDR every 30 frames, SPS/PPS
  in band; 0185's file: Constrained Baseline, level 4.0, yuv420p, no B-frames, one reference,
  Matroska at 1/1000) through libx264 with the same profile, level, rate, GOP and references.
  **Each picture's PTS is its own session stamp** less the first's. ffmpeg 4.4 cannot write
  per-frame timestamps finer than its image demuxer's 1/25 s grid (tried: the concat demuxer's
  `duration` lands on 40 ms steps, up to 19.95 ms off), so the H.264 stream is put into Matroska by
  `sim_run.write_mkv` itself, each block at its millisecond stamp: on the recorded flight
  1,588 frames, **PTS within 0.500 ms of the stamps** (the rounding), IDR at 0, 30, 60, ...
  (`ffprobe`), OpenCV decodes all 1,588 in order.
- `meta.json`: the logger's, plus `video` (rebuild_meta.py's keys: frames, `first_frame` 0 -- the
  pictures are camera frames 0..N, refused with a gap --, t0_mono_s, bytes, preroll_frames),
  `drone`, `calibration` (the file and its sha1), `args.cam_dt_ms` (the bundle's -22) and `sim`.
- `csv/` (`onboard/export_aigplog.py`), `gz_pose.csv`, `labels_sim_<scenario>.parquet` and
  `truth.csv` (gt_corners.py from Gazebo's own pose, `--interp hold --clock sim`), and
  `replay_case.yaml`: the run as a `run.py` replay case. `--profile gazebo` refuses without
  `--fake`, so the case flies `--profile course_0185` with the two keys of the Gazebo profile that
  change what the sequence does on these inputs (`--camera-pitch file --hover-alt 1.35`), the
  fake FC's box ids, rate profile, sensors and PID profile (`seqlib/fakes.py`), the detector's
  latency from the run's own `assoc` det_ms median. `sim_run.py replay` hands it to
  `tools/replay/run.py` unchanged (its `CASES` pointed at the run's file; `tools/replay/cases.yaml`
  lists the flown runs).
- Sim runs are numbered from **9001**: `v1pv2_frames.py` keys Gollum's calibration by run number
  (runs up to 0169 flew the archived fx 1280.079 file).

**Acceptance.** On 9001 (the recorded flight to gate 2 above): `v1pv2_frames.py`, unchanged (the
adapter branch's), ran over all 1,588 frames: 5,637 rows, 2,650 published (1.67 a frame), v2's
verdicts 98.1 % gate. `run.py one replay` flew the case: PREFLIGHT passed, ARMED_IDLE, RAMP,
TAKEOFF, HOVER, COURSE, the nose handed gate 1 -> 2 -> 3, LAND at "stop reached at s 20.3 m, 2
gate(s) counted (sighted)" -- the flight's own end, 22,182 records, 1,246 frames decoded.
`test_sim_run.py` (5 tests): 65 synthetic pictures with a dropped frame and jitter come back at
their millisecond stamps exactly, the codec settings equal 0185's file's, decoded in order to
within 2 px; breaking the stamps (33 ms a frame) fails it by 54 ms.

`sim_run.py mirror` re-shoots a FLOWN run in the sim: the run's own `flight.aigplog`, events and
CSVs, the sim's `camera.mkv` at the flight's camera_frame stamps with the flight's `first_frame`,
the sim's labels, and the run's own case from `cases.yaml` pointed at it -- the recorded FC inputs
with the sim's pixels. The parity below is built on it.

### The venue look

`look:=venue` (`gazebo.launch.py`, `gazebo_world.py --look`), from 2026-10-10. Everything in it
is measured from 0185 by `tools/ros2/venue_measure.py` and built by `tools/ros2/venue_assets.py`
into `tools/ros2/venue/`.

**The gate's colour** (`gate_albedo.json`): the bar pixels of every sighting the replay's map
fusion MATCHED to a gate (v1pv2_frames.py's parquet of 0185 joined to its replay, `map_status`
matched, published, a classical quad, range up to 15 m: 3,169 sightings, 1.26 M pixels sampled
on the four members with 10 % of a member's width off each edge, through the homography from the
gate's face to the quad):

| | H (OpenCV, 0-180) | S | V | sRGB |
|---|---|---|---|---|
| all bar pixels, median | 3 | 228 | 118 | (118, 23, 12) |
| per-sighting medians: mean / sd | 2.5 / 0.66 | 226.6 / 11.3 | 116.5 / 17.1 | |
| per-sighting medians: IQR | 2-3 | 223-234 | 108-126 | |
| the panel (red class, 86 % of pixels) | 3 | 233 | 118 | (118, 21, 10) |
| the print, on the rectified face | 0 | 19 | 122 | (122, 113, 113) |

By range the bar median holds H 3, S 236 -> 224 and V 121 -> 110 from 0-3 m to 10-15 m. **The
texture** (`gate_face_observed.png`): the face rectified to 1024 x 1024 from 150 close (2.5-8 m),
nearly frontal outer-quad sightings, their per-pixel median -- the "AI-GP" logo across the top
member, the checker columns on the sides, the sponsors' line on the bottom -- then split panel /
print at the saturation's Otsu threshold (138; print 16.0 % of the members) and painted the panel's
measured median and the print's (`gate_face.png`). **No printed number panel was seen** on 0185's
gates: the print is the logo and the sponsors. The face the course approaches carries it as read;
the back face carries the same, reading correctly from behind -- what is really printed on a back
face is not known.

**The gate** (`gate.gltf`): glTF 2.0, PBR metallic-roughness (metallic 0, roughness 0.8, the
texture as base colour), the map's sizes (2.69875 m square, a 1.4986 m opening, 0.10 m deep),
edges in the print's colour (0185's edges catch the light as a pale line), and the stand: two
near-black feet 1.75 in high, 0.60 m along the through-axis. Gate 9's top frame (`gate_top.gltf`,
no stand) sits on the bottom one: the map's two openings 2.699 m apart.

**The floor and the backdrop** (`venue_panorama.json`, `venue_panorama.jpg`): every 5th frame of
0185 (970 with an estimate) put on an equirectangular sphere (4096 x 2048) by the board's estimated attitude at
its capture time and the pad's camera tilt (+1.27 deg), rotation only, **the map's gates projected
at the estimated pose and grown 40 % masked out** (no gate in the backdrop for a detector to take
for one of the course's; the banners, signs, people, desks and lamps stay), the mean per pixel;
seen from -8 to +30 deg of elevation (6.9 % holes there, inpainted), the rows above and below the
nearest 20 seen rows' mean colour. It hangs on an inward sphere of 45 m round the course's middle
at 1.35 m, emissive (unlit, `cast_shadows` off). The floor's colour: the lower picture's pixels
off the gates above 0.8 m of height, HSV (30, 94, 21), sRGB (21, 21, 13).

**The light.** Ambient 0.3, shadows on; one directional light from above tipped 10 deg (the
ceiling's lamps), casting the shadows, and four fills from the quarters 45 deg up, no shadows; per
unit gain 0.3 and 0.75. The measured colours are what the camera saw under the venue's light, so
they are albedos under a light that returns them: a vertical face receives the same within +-12 %
whatever its heading, and the floor's colour is its measured one divided by its irradiance. **The
gain was measured once**, on the first parity pass (below): at gain 1 the rendered panel came out
at V 85 against the real 112, which is ogre2 returning 0.488 of albedo x nominal irradiance; the
face then needs 1.83, so the directional lights carry `LIGHT_GAIN` 2.11 (in `<intensity>`: an SDF
colour is clamped to 1). One scalar, from the panel's brightness alone; nothing else was fitted.

### Parity against 0185

0185 re-shot in the sim and both put through the same detector, the same way:

1. `render_poses.py --run gollum/0185_auto`: Gazebo (the venue look) at every one of the video's
   4,965 camera frames (30-4994), the camera put where the board ESTIMATED it at the frame's capture
   time (`est.csv` at the camera_frame stamp + cam_dt; the first 112 frames, before the estimator,
   at its first record; 30-49, which have no camera_frame record, on the frame interval), with
   the pad's measured tilt (+1.27 deg: the world's -2.20 plus 3.47 put into the rendered body pose,
   the camera's centre kept). Each picture is the first rendered 0.05 s of sim time after the
   pose was acknowledged (checked against 0.25 s: identical). With it, the labels: the map through
   the real camera at the same poses (15,912 gate labels).
2. `sim_run.py mirror`: gazebo/9002 (light gain 1) and 9003 (gain 2.11): 0185's own log, events
   and CSVs with the sim's `camera.mkv` (PTS within 0.5 ms of the flight's stamps, first_frame 30).
3. `run.py one replay` of each (the adapter branch's run.py, `--frames-fed`) with 0185's own case:
   the recorded FC inputs, the sim's pixels. **The sim replay measured the pad pitch at +3.49 deg
   (9003; +3.50 on 9002) against the real replay's +3.49**, from 15 frames of gate 1 at 8.1 m: the
   rendered camera stands where the real one stood. Both fed 4,534 frames.
4. `v1pv2_frames.py --replay-dir` (unchanged) on the real and the sim run, then `tools/ros2/parity.py`.

A candidate belongs to the gate whose projected outer square holds its centre, binned by that
gate's range; "gate-frames" are gates with all four outer corners in the picture (so 0-3 m, where
the frame overflows the picture, is empty). The bars are 5 pp. Real / sim, 9003:

| bin (m) | gate-frames | detection % (bar) | published / frame | v2 gate % (bar) | v2 uncertain % | v2 reject % (bar) | corner residual px | match % (bar) |
|---|---|---|---|---|---|---|---|---|
| 0-3 | 0 / 0 | - | 0 / 0 | - | - | - | - | - |
| 3-6 | 750 | 98.0 / 98.3 (+0.3, pass) | 0.18 / 0.18 | 94.0 / 99.9 (+5.9, **fail**) | 0.2 / 0.0 | 5.8 / 0.1 (-5.7, **fail**) | 22.9 / 0.30 | 75.4 / 78.9 (+3.6, pass) |
| 6-10 | 2,297 | 98.4 / 98.7 (+0.3, pass) | 0.53 / 0.56 | 90.9 / 97.5 (+6.7, **fail**) | 2.4 / 1.0 | 6.7 / 1.5 (-5.3, **fail**) | 16.0 / 0.40 | 79.8 / 77.1 (-2.7, pass) |
| 10-15 | 1,824 | 57.8 / 61.3 (+3.5, pass) | 0.27 / 0.25 | 73.1 / 81.6 (+8.4, **fail**) | 5.3 / 2.8 | 21.5 / 15.7 (-5.9, **fail**) | 13.5 / 0.38 | 72.3 / 82.2 (+9.9, **fail**) |
| 15-18 | 1,932 | 25.3 / 30.1 (+4.9, pass) | 0.11 / 0.15 | 75.5 / 81.5 (+6.0, **fail**) | 1.8 / 2.8 | 22.7 / 15.7 (-7.0, **fail**) | 8.8 / 0.88 | 76.3 / 66.1 (-10.2, **fail**) |
| 18-30 | 4,310 | 51.6 / 64.0 (+12.4, **fail**) | 0.47 / 0.59 | 80.9 / 96.0 (+15.1, **fail**) | 3.8 / 0.2 | 15.4 / 3.8 (-11.6, **fail**) | 13.5 / 1.30 | 2.3 / 2.9 (+0.6, pass) |
| no gate | | | 0.75 / 0.50 | | | | | |

The corner residual is against the projection at the ESTIMATED pose: in the sim that is the truth,
so 0.3-1.3 px is the detector's own corner error on a clean picture; in the real frames it is the
estimate's error seen as pixels (9-23 px), not the detector's -- the column is not a parity
measure for the real side, and no real ground truth exists to make it one.

| Image statistics | real | sim 9002 (gain 1) | sim 9003 (gain 2.11) | bar |
|---|---|---|---|---|
| ring H, S, V (per gate-frame medians, range <= 15 m, n 491) | 3.0, 221.5, 112.0 (sd 1.6, 53.6, 17.1) | 3.0, 243.0, 85.0 | 3.0, 235.0, 116.0 (sd 0.3, 6.2, 5.0) | within 1 sd: 9002 V **fails** (-1.6 sd), 9003 all pass |
| ring V by range 3-6 / 6-10 / 10-15 m | 122 / 114 / 108 | 85 / 85 / 85 | | |
| background V overlap (64 bins, off the gates grown 30 %) | | 0.564 | 0.505 | 1 = identical |
| background V median | 42 | 38 | 38 | |

**Where the sim is off, and the likely cause** (9003):

- **Lighting: was off, is not the cause of what remains.** At gain 1 the panel rendered at V 85
  against 112 (-1.6 sd); at the measured gain it renders at 116 (+0.2 sd). The detection table
  barely moved between the two (every bin within 0.6 pp detection, 2.1 pp verdicts), so the panel's
  brightness was not what the bins were measuring.
- **The sim's gates are too clean: v2 accepts 6-15 pp more of them and rejects 5-12 pp fewer,
  every bin.** Of v2's rejects on a gate at 6-10 m the real has 195 (150 `printed_on_red`, 45
  `no_hole`), the sim 40 (37, 2); at 18-30 m the real 454 (246 `no_hole`, 184 `printed_on_red`),
  the sim 112 (14, 94). A real far gate's opening often does not read as a hole and its print
  reads as a separate object; the sim's does neither. The sim picture has no noise (0185 flew a
  pinned 2 ms exposure at high gain), no motion blur and no ISP; its print is two flat colours with
  hard edges; the per-gate-frame spread of the ring's S and V is a ninth and a third of the real's
  (6.2 vs 53.6, 5.0 vs 17.1). **Likely cause: the missing sensor model first, the texture's flat
  print second** -- not the light. The same explains the far detection (+12.4 pp at 18-30 m).
  **Tested since, and refuted for the sensor model**: with it the verdict mix did not move and
  `no_hole` stayed at 16-19 ("Parity with the sensor model, the blur and the signs", below).
- **The backdrop is too quiet: v2's rejects away from every gate are 6,599 in the sim against
  31,572 real, and published sightings away from every gate 0.50 a frame against 0.75.** The
  backdrop is a mean over 970 frames on a sphere 45 m out: the clutter is smeared (people,
  desks, the A-frame "AI-GP" banners on the floor near the gates, the red banners on the walls),
  and nothing stands between the drone and the walls. The background's V histogram overlaps the
  real's by 0.51 (median 38 against 42). **Likely cause: the backdrop.** The banners and signs as
  objects near the course would be the next step (`v2+pnp`, `hsv+partial`, `hsv+solvepnp` lead
  the off-gate published sightings in both). **Done since** ("The floor signs"): +570 off-gate rejects, not
  31,572.
- **Match rate at 10-18 m (+9.9 / -10.2 pp)** goes both ways in neighbouring bins; the map
  fusion's matching depends on the estimate the replay builds from the pixels, which in the sim is
  consistent with the pose it was rendered at by construction. Not attributed.

What passes: detection at 3-18 m (within 0.3-4.9 pp), match rate at 3-10 m and 18-30 m, the ring's
chroma within 1 sd on all three channels (9003). What fails: v2's verdict mix in every bin, far
detection, match at 10-18 m, and the background (no bar was set for the overlap; 0.51 is low).

### The floor signs

The A-frame banners ("AI-GP", red) and the sponsor signs (JobsOhio, ANDURIL, DCL, white) stand on
the floor round the course; the panorama had them only as smears 45 m out.
`venue_measure.py signs --run gollum/0185_auto` finds them in 0185's own frames (every 5th): blobs
of the two colours (OpenCV HSV: red h < 12 or > 170, s > 110, v > 70; white s < 45, v > 140) away
from the map's gates (each outer square grown 1.4x), 300 px or more, not cut by the picture's
edge, with the drone off the pad. Each blob's foot is put on the floor through the board's
estimated pose (the bottom-centre pixel's ray to pd = 0, 1.5-22 m out); its width from the bottom
corners' rays and its height from the top, kept if 0.3-2.5 m by 0.25-1.3 m. Feet are clustered per
colour on 1.5 m, a cluster kept if seen in 6 or more frames, placed at the median foot, facing the
median position it was seen from, its texture cropped from its biggest view; a crop more than 20 %
blown out (a lamp, a window) is dropped. 380 sightings, 41 clusters, **11 signs** (4 red, 7 white):
`venue/signs.json`, `venue/signs/`. `venue_assets.py` makes each a two-sided panel standing on the
floor; `gazebo_world.py` places them in the venue look (`--no-signs` to leave them out). Seen
against 0185's frames from the poses the signs were found in they stand where the real ones do to
the eye, sizes right, two of the white ones edge-on where the real one faces the camera.

**Approximate by construction**: the place is as good as the estimate (0.2-0.5 m) and the floor
assumption; a sign is a flat card where the real ones are A-frames; the panorama still carries
their smears behind them; people, desks, the scissor lift and the wall banners are not objects.

### The sensor model

`tools/ros2/sensor_sim.py` puts Gollum's sensor on a Gazebo picture, offline, in `render_poses.py`
after the lens remap and before `sim_run.py`'s H.264 (`--sensor tools/ros2/venue/sensor_fit.json`,
or `sensor_sim.py apply` on pictures already rendered). The model is
`tools/learned/augment/sensor.py`'s (written on `learned-detector-blur` 31428d0, in this tree since
the learned-detector merge 071a261); its constants are vendored with the source named, and the fit
imports `sensor.py` and `edge_width.py` from `tools/learned` here (copied nothing; `blur_modules()` refuses a tree whose
`sensor_params.json` differs from the vendored numbers):

- the render is taken as the camera's display-referred output (the venue look's colours are 0185's
  file values), so `lin = T^-1(render)`, T the fitted tone curve, lin = beta + (1 - beta) y^gamma,
  gamma 1.2412, beta 0.0153;
- in linear light: a Gaussian PSF, then Poisson-Gaussian noise sigma^2 = a_pre lin + b_pre, then T,
  each channel clipped to 0..255 (an identity sensor returns the picture unchanged: tested);
- **not modelled**: the auto-exposure's gain-dependent darkening (0185 pinned 2 ms; its gain, 1-16,
  is not logged), rolling shutter, white balance, the ISP's denoiser and sharpener as such (the PSF
  stands in for the net sharpness).

**The fit** is through the codec, because both of 0185's numbers were measured after it
(`sensor_sim.py fit`, then `check-run`; the docstring has the procedure). `fit` takes 14 stretches
of 60 consecutive frames of the sharp pass-2 render through the model, `sim_run.encode` (the
board's settings) and back, and measures them with `sensor.py`'s own noise fitter on 40 frames and
`edge_width.py`'s `w_grad` on 855 edges of gates at rest: it bisects the PSF on the width with no
noise, then a_pre, then the PSF again with the noise on. Stretches, not stills: encoded as stills
every frame costs an I-frame and the noise is quantised away (a_pre 4.26 measured 0.0007 that
way). **The stretches still understate a whole run**: packaged as one stream, the run kept about
twice the noise the clips predicted (a_pre 0.433: clips 0.0044, the packaged gazebo/9004 0.0089;
most likely x264's rate control settling at a lower quantiser on the sim's simple pictures over a
long run, not checked). So `check-run` sets a_pre on the whole run: the whole 2 ms sub-pose render
through the model, encoded once, measured on the same 40 frames.

| | value |
|---|---|
| PSF sigma | **1.816 px** |
| pre-codec a | **0.046** linear DN per linear DN, b 0 (sigma 2.1 DN at a linear level of 100); whole-run trials 0.433 -> 0.00893, 0.11 -> 0.00560, 0.046 -> 0.00376 |
| the packaged picture's a (gazebo/9006), re-measured with `sensor.py`'s fitter | **0.00376**, -9.6 % of the target (bar 20 %); with `fit-noise`'s own seeking sampler 0.00420, against 0185's 0.0109 through the same sampler |
| the target | **0.00416**: 0185's a on the same 40 frames, decoded in order |
| rest edge width, packaged run | **2.82 px** on the label quads (620 edges); 0185 on the same quads 3.03 (149 edges), on the detector's quads 2.94 (the blur branch); the clips read 2.91 at a_pre 0.433 -- less noise, a narrower measured edge. 0.08-0.2 px short, not refitted |

**The target is not sensor_params.json's 0.01816.** `sensor.py fit-noise` picks its frames by seeking
to `linspace(0, CAP_PROP_FRAME_COUNT - 10, 40)`, and 0185's `camera.mkv` reports a garbage frame
count (-2.8e17 through this OpenCV), so those seeks are not the frames meant; rerun here the same
CLI code gives 0.0109, not 0.0182. Measured on frames that are known, in order, 0185 reads 0.00416.
Reaching 0.0182 on the clips took a_pre 215 (sigma ~ 150 DN, a picture of snow; measured 0.0179).
For the blur branch to look at: its noise fit on any run whose mkv has no frame count.

### Motion blur from sub-poses, and the blur generator against it

`render_poses.py --t-exp-ms T` renders each frame as N sub-poses over [t_cap - T/2, t_cap + T/2]
(the board's estimated trajectory interpolated in time, `RunPoses.at_time`), N = clamp(ceil(L_max /
0.5 px), 2, 16) with L_max the largest image displacement over the exposure (a 16 x 9 grid, rotation
plus translation at the nearest gate's depth), each distorted, averaged in linear light (T^-1), then
the sensor or T back (`exposure.csv`: N and L_max per frame). The physical way, so it cross-checks
`tools/learned/augment/blur.py` (warp-accumulate of ONE sharp picture over the camera's motion)
independently of any real-footage exposure question.

`tools/ros2/blur_check.py`: 0185's 300 highest-rate frames (the estimate's |omega| over +-5 ms;
median 51 deg/s, 90th percentile 59 -- 0185 turns slowly), rendered sharp and with sub-poses at the
same t_exp; `blur.py` (numpy path, noise off, the same T, the frame's labels as its gate planes,
omega and v from the same trajectory in the camera frame at the exposure's midpoint, t_sweep = t_exp)
applied to the sharp render. Per frame, inside the labelled gates' boxes (215 frames with one) and
on the outer squares' sides (161 frames with a measurable edge):

| t_exp | L_max px med | mean abs diff, blur.py vs sub-poses, med / p90 (8-bit) | the same, sharp vs sub-poses | edge width, blur.py - sub-poses, med / p90 px | sharp - sub-poses | sub-pose width med |
|---|---|---|---|---|---|---|
| 1 ms | 2.2 | 0.26 / 0.43 | 0.28 / 0.46 | +0.11 / +0.21 | -0.10 / -0.00 | 1.96 |
| 2 ms | 4.3 | 0.26 / 0.43 | 0.63 / 0.97 | +0.11 / +0.23 | -0.41 / -0.19 | 2.27 |
| 8 ms (stress: 44 of the frames, N capped at 16) | 17.4 | 0.30 / 0.48 | 3.63 / 6.29 | +0.05 / +0.14 (abs 0.07 / 0.18) | -3.09 / -2.31 | 4.96 |

The residual difference, 0.26-0.30 of 8 bits, is the same at every exposure and about the 1 ms
sharp-against-sub-poses figure (0.28), so it is a floor of the comparison itself (N renders averaged
are supersampled and requantised), and `blur.py` reaches it: at 8 ms, where the smear is 17 px and
the sharp picture is 3.6 off, `blur.py` is 0.30 off, and its edges are within 0.05 px (median) of
the physical ones. At 1 and 2 ms its edges are 0.11 px WIDER than the physical render's, a constant
that does not grow with the smear -- most likely the warp's bilinear resampling, not the exposure
geometry. At 1 ms (2 px of smear) the pixel difference cannot tell sharp from blurred. 8 ms is
outside 0185's exposure and was added as a stress case; 0185's fastest frames turn at only ~50 deg/s,
so 2 ms is 4 px of smear.

### Parity with the sensor model, the blur and the signs

The same 0185 re-shoot, the same detector and `parity.py`, three more packages (WSL `~/par/`):
**9005** the 2 ms sub-pose render with the signs, no sensor; **9004** the same with the clip-fitted
sensor (a_pre 0.433: noise twice 0185's); **9006** with the whole-run sensor (a_pre 0.046; the
pass the numbers below are from). Real / sim, pass 2 (9003, the table above) -> 9006:

| bin (m) | detection % (bar 5 pp) | v2 gate % | v2 reject % | match % |
|---|---|---|---|---|
| 3-6 | 98.0 / 98.3 -> 98.1 (pass) | 94.0 / 99.9 -> 99.7 (**fail**) | 5.8 / 0.1 -> 0.3 (**fail**) | 75.4 / 78.9 -> 78.8 (pass) |
| 6-10 | 98.4 / 98.7 -> 98.8 (pass) | 90.9 / 97.5 -> 97.4 (**fail**) | 6.7 / 1.5 -> 1.5 (**fail**) | 79.8 / 77.1 -> 78.3 (pass) |
| 10-15 | 57.8 / 61.3 -> 60.3 (pass) | 73.1 / 81.6 -> 80.2 (**fail**) | 21.5 / 15.7 -> 14.9 (**fail**) | 72.3 / 82.2 -> 74.3 (+2.0, **now passes**) |
| 15-18 | 25.3 / 30.1 -> 30.2 (+5.0, pass) | 75.5 / 81.5 -> 83.6 (**fail**) | 22.7 / 15.7 -> 12.4 (**fail**) | 76.3 / 66.1 -> 67.3 (**fail**) |
| 18-30 | 51.6 / 64.0 -> 60.6 (+9.0, **fail**) | 80.9 / 96.0 -> 96.0 (**fail**) | 15.4 / 3.8 -> 3.8 (**fail**) | 2.3 / 2.9 -> 3.1 (pass) |

| extra | real | 9003 (pass 2) | 9005 (blur, signs) | 9004 (+ sensor, 2x noise) | 9006 (+ sensor) |
|---|---|---|---|---|---|
| v2 `no_hole` rejects on a gate at 18-30 m | 331 | 16 | 16 | 19 | 18 |
| false sightings: published off every gate, per frame | 0.75 | 0.50 | 0.52 | 0.50 | 0.50 |
| false sightings: share of everything published | 31.4 % | 21.8 % | 22.5 % | 21.9 % | 21.8 % |
| false sightings offered to the map that it matched to a gate | 36.6 % | 46.1 % | 44.5 % | 46.4 % | 46.1 % |
| v2 rejects off every gate | 31,572 | 6,599 | 8,459 | 6,923 | 7,171 |
| corner residual 18-30 m, px (sim: against the truth) | 13.5 | 1.30 | 1.22 | 1.82 | 1.72 |
| background V overlap | | 0.500 | 0.506 | 0.576 | 0.560 |

(These parity runs count `no_hole` on the common frames by the candidate's own gate's range, so
pass 2 reads 331 / 16 here where the earlier all-frames count read 246 / 14.)

**What the sensor model did**: the far bin's detection gap closed from +12.4 to +9.0 pp and the
10-15 m match rate came inside its bar; the detector's corners on a sim gate got 0.4-0.5 px worse
at 18-30 m; the background's histogram moved towards the real one (0.50 -> 0.56). **What it did not
do**: v2's verdict mix is where it was in every bin (accepts 6-15 pp too many, rejects 5-12 pp too
few), and `no_hole` at 18-30 m stays at 16-19 against 331 even with twice 0185's noise (9004). So
the sim's gates are not too clean in the noise-and-blur sense: whatever makes a real far gate's
opening fail to read as a hole is not in the picture model. Candidates not tested: the opening
filled by what stands behind it (the next gates, people, the banners: in 0185 a far gate's
opening often frames another red gate), the print's real texture (flat two-colour here), the
estimate's 0.2-0.5 m error moving the real gates off their labels (the real corner residual is
13.5 px at 18-30 m).

**The signs**: +1,860 v2 rejects off every gate without the sensor (9005: 8,459 against 6,599), and
+570 with it (9006: 7,171) -- the noise and the PSF hide part of them -- against the real 31,572.
Published false sightings did not move (0.50-0.52 a frame against 0.75). Eleven flat signs are a
small part of what the real frames hold off the gates (people, desks, the lift, the wall banners,
the windows).

**In the closed loop** the sensor model is in since 2026-10-14, in the camera stage ("The camera stage" below); before it, it was not: it would go in
`relay()` between the remap to the sensor's picture and the resize to the 960 tap (the camera's
order: the ISP, then the board's halving), as a port of `sensor_sim.Sensor` or a Python relay node
between `source:=gz` and the detector. The sub-pose blur costs N renders a frame (median 3, up to 16
at 2 ms on 0185) and is offline only.

**Still not done**: the sensor model in the closed loop (above); the auto-exposure's gain darkening;
a rolling shutter in the render (the labels model one, `--readout-s`); the PSF refitted at the
whole-run noise (the packaged rest width is 2.82 px against 2.94); the outdoor matrix (one
Blender Cycles cell so far, below).

### The far gate's missing hole: the camera's chroma resolution

The one parity failure that mattered for the net's far recall: v2 `no_hole` rejects on a gate at
18-30 m, real 331 against 18 on 9006. Diagnosed from the real side first.

**What the real rejects are.** 246 real v2 `no_hole` rejects at 18-30 m (counted by the labelled
gate's range, `parity.assign`) in 238 frames: 113 on the pad (gate 2 at 26 m, seen obliquely, all
of them) and 133 in flight (gate 1 63, gate 6 27, gate 3 21, gate 2 14, gate 4 6, gate 8 2).
60 of them, spread over the run, were cropped and classified by eye:

| what breaks the hole | count | where |
|---|---|---|
| A: the far gate 2 on the pad, a second, wider candidate of it whose mask grows axis-aligned spurs into warm clutter at its foot (bollards, crates) and dark-area speckle; the same gate is a `gate` candidate in the same frame | 31 | 28 on the pad, 3 in flight |
| D: a gate behind a gate, the two merged into one ragged blob | 14 | flight |
| B: a nearer gate's post, or a lit white pole, across the far gate: the ring reads as a C | 11 | flight |
| C: a dark occluder (a pillar, a stand) in front | 4 | flight |

`img/no_hole_real_vs_sim.jpg`: twelve of them (A x4, D x3, B x3, C x2), each real beside the same
frame of 9006 (the candidate's box in green). In flight, D and B are about 44 % and 34 %.

**What the verdict actually rejects them on** (`gate_verdict_v2.judge_all`'s full reasons on every
real one, 509 candidates with the duplicates): `no_hole_aspect` (thin, > 2.2) 269, `ring_not_red`
(red_ring < 30) 226, `solid_red` 117, `no_hole_range_disagree` 54, `no_hole_reproj` 52. The real
candidates' red_ring is 26 median (p10 4); 9006's few are 67. The real ring is **not red enough** at
range, and the fragments are thin: the geometry (A-D) decides which blob forms, the ring's colour
decides the verdict.

**The ring's colour by range** (outer quads published on both sides, the same gate-frames, 60 per
bin; the median over a band of the ring of r - max(g, b)):

| range (m) | 3-6 | 6-10 | 10-15 | 15-18 | 18-30 |
|---|---|---|---|---|---|
| real 0185 | 94 | 95 | 78 | 55 | 52 |
| sim 9006 | 96 | 96 | 95 | 85 | 66 |
| 9006 + chroma blur 3 px | 97 | 94 | 86 | 74 | 59 |
| 9006 + chroma blur 6 px | 92 | 88 | 76 | 64 | 51 |
| 9006 + chroma blur 10 px | 87 | 78 | 68 | 58 | 40 |

The real ring loses its red from 10 m out; the sim's held it to 15 m. The brightness is not the
difference (the edge widths agree to 0.2 px in every bin: real 3.00 / 2.96 / 2.92 / 2.80 / 2.62 px,
9006 3.17 / 3.10 / 3.16 / 3.06 / 2.79); the **colour** is resolved more coarsely than the
brightness, as an ISP's chroma processing and a 4:2:0 path do. `sensor_sim.chroma_blur` blurs Cr and
Cb (OpenCV YCrCb of the 8-bit picture) by a Gaussian, luma untouched; sigma 6 px (full resolution)
is the one that follows the real curve (`sensor_fit.json` `chroma_sigma_px`; a_pre and the PSF not
refitted).

**Reproduced on the same frames** (the 238, rendered as for 9006, the detector on the frames
directory, no codec; real 113 pad / 133 flight):

| what was added | pad no_hole | flight no_hole | v2 candidates per gate-frame, flight | gate detected, flight |
|---|---|---|---|---|
| nothing (control) | 0 | 4 | 1.03 | 64 % |
| B: the panel edges lit white (`venue_assets.py --edge white`) | 0 | 4 | 1.03 | |
| dark-level noise matched to the real floor (high-pass luma 3.9, R-G 6.3; real 3.96 / 6.38, 9006 0.50 / 0.66) | 0 | 8 | 1.06 | |
| chroma blur 6 px | 0 | 36 | 1.57 | 36 % |
| chroma blur 6 px + the dark noise | 0 | 38 | 1.65 | |
| real | 113 | 133 | 1.11 | 24 % |

**Then the whole run: 9007** (`9007_sim_0185_venue_sensor_chroma`: 9006's frames through the sensor
with the chroma blur, mirrored, replayed, `parity.py`; WSL `~/par/parity_pass5`):

| bin (m) | detection % r/s (bar 5 pp) | v2 gate % | v2 reject % | match % |
|---|---|---|---|---|
| 3-6 | 98.0 / 97.2 (pass) | 94.0 / 98.4 (pass; 9006 failed) | 5.8 / 1.2 (pass; failed) | 75.4 / 77.3 (pass) |
| 6-10 | 98.4 / 98.7 (pass) | 90.9 / 95.7 (pass; failed) | 6.7 / 2.8 (pass; failed) | 79.8 / 77.3 (pass) |
| 10-15 | 57.8 / 58.0 (pass) | 73.1 / 77.6 (pass; failed) | 21.5 / 19.1 (pass; failed) | 72.3 / 74.0 (pass) |
| 15-18 | 25.3 / 28.9 (pass) | 75.5 / 83.1 (**fail**, +7.6) | 22.7 / 12.7 (**fail**, -10.1) | 76.3 / 72.0 (pass; failed) |
| 18-30 | 51.6 / 55.5 (+4.0, **now passes**) | 80.9 / 80.5 (pass; failed) | 15.4 / 12.3 (pass; failed) | 2.3 / 3.7 (pass) |

| extra | real | 9006 | 9007 |
|---|---|---|---|
| v2 `no_hole` rejects at 18-30 m (parity's count: the candidate's range) | 331 | 18 | 278 |
| the same by the labelled gate's range: pad / flight | 113 / 133 | 0 / 13 | 4 / 127 |
| flight, by gate | 1: 63, 6: 27, 3: 21, 2: 14 | 1: 7, 2: 5 | 1: 66, 2: 23, 10: 16, 4: 12, 6: 7 |
| false sightings published off every gate, per frame | 0.75 | 0.50 | 0.46 |
| v2 rejects off every gate | 31,572 | 7,171 | 5,806 |
| corner residual 18-30 m, px (sim: against the truth) | 13.5 | 1.72 | 5.79 |

So the **in-flight** `no_hole` count is reproduced (127 against 133, gate 1 leading on both sides)
and the verdict mix passes in four bins of five, where 9006 failed it in all five; the far bin's
detection comes inside its bar. 36 of 9007's 128 gate-frames are real ones too (the estimate's
0.2-0.5 m error puts a sim gate elsewhere in the picture, so a frame-for-frame match is not
expected). **Not reproduced**: the pad (113 against 4) -- category A needs the venue's clutter at
gate 2's foot, which the sim does not have -- and 15-18 m's verdict mix. The sim's own false
sightings went down (the blurred colour also blurs the signs' red).

**The ring width** is not the cause. A member is 0.600 m; at the 960 tap (fx 633.8) that is 380 / R
px -- 21.1 px at 18 m, 14.6 at 26, 12.7 at 30 -- the same on both sides (the edge widths above). The
opening is 950 / R px (52.8 at 18 m, 31.7 at 30) and the outer side 1711 / R, so the segmenter's
`opening_resolvable_side_px` (70) is crossed at 24.4 m on both sides alike. What crosses a threshold
at range is the ring's colour, against `red_ring_min` (30).

**Not done here**: the chroma blur in the closed loop (`image_source_node`); a chroma NOISE model
(real chroma is coarse AND noisy, the next section); the pad's clutter.

### Can a classifier tell a sim gate from a real one (sim-is-solid iii)

`tools/ros2/realism_probe.py`: the same gate in the same frame, published as a classical outer quad
on both sides (0185 and the sim re-shoot), so the range is matched by construction; a 64 x 64 crop
of 1.4x the quad's extent; every 3rd frame, the pad left out (one view for 870 frames). Real = 0,
sim = 1, one of each per pair (balanced); 5-fold, grouped by 150-frame blocks so a pair and its
neighbours never straddle train and test. Logistic regression on 46 simple features, and a
three-block CNN (CPU). `--ring`: everything but the gate's ring set to grey.

| crops | pairs | logistic AUC | CNN AUC (sd over folds) | CNN by range 3-6 / 6-10 / 10-15 / 15-18 / 18-30 |
|---|---|---|---|---|
| 9006, whole crop | 1175 | 1.000 | 1.000 (0.000) | 1.00 / 1.00 / 1.00 / 1.00 / 1.00 |
| 9006, ring only | 1175 | 0.999 | 0.643 (0.254) | 0.56 / 0.64 / 0.82 / 0.60 / 0.62 |
| 9007, whole crop | 1152 | 1.000 | 0.999 (0.001) | 1.00 / 1.00 / 1.00 / 1.00 / 1.00 |
| 9007, ring only | 1152 | 1.000 | 0.885 (0.073) | 0.99 / 1.00 / 0.97 / 0.77 / 0.88 |

**The bar (<= 0.80) is missed by every variant**: a sim crop is perfectly separable from a real one.
One feature alone does it (single-feature AUC, 9007): whole crop, the saturation bin S 96-128
(**1.000**: real 8.8 % of pixels, sim 28.8 %), the hue bin 22-45 deg (0.999: real 7.3 %, sim
28.9 %), hues 112-180 deg (0.99: real 6.5 %, sim 0), the 99th-percentile gradient (0.989: real 572,
sim 252), the high-pass noise (0.981: real 16, sim 9.2). Ring only: the hue bin 157-180 deg (0.999:
real 2.5 % of ring pixels, sim 0) -- the real ring's hue spreads about red (sd 2.8 deg against the
sim's 0.1, `parity.py`'s ring chroma), the sim's is one value. So, in order: **the backdrop** is a
warm, mid-saturation, soft panorama where the real hall is grey, desaturated and full of hard edges;
**the real picture has chroma noise** everywhere, the ring included, and the sim has none (the
chroma blur made the ring-only CNN's job easier: 0.64 -> 0.89); **the lit white poles and gate
edges**. `img/realism_probe_9007.jpg`: the real crops the CNN calls most sim (soft, far,
grey-backed), the sim crops it calls most real (close, the backdrop's lit windows), then the most
real (white lit poles, sharp clutter) and the most sim (far gates on the blurred panorama).

**What would move it, not done**: chroma noise with the real's spectrum (low-frequency, blotchy:
the floor's R-G high-pass is 6.4 against 0.7); the backdrop's colour and resolution (a sharper,
neutral panorama, or real geometry for the hall's near clutter); the lit poles as objects.

### The outdoor tier: Blender Cycles at a run's poses

`tools/ros2/blender_outdoor.py` renders offline in Blender 4.2.3 LTS (Cycles; installed in WSL at
`~/blender-4.2.3-linux-x64`, not a package) with the sim's own pieces: the gate is
`venue_assets.gate_mesh` (the panel, its print `gate_face.png`, the edges, the stand; `gate_top` for
gate 9's upper frame) at `gt_corners.load_gates`' openings; the camera is `sim_camera.Camera` from
the run's bundle, rendered as the same undistorted pinhole Gazebo renders (Gollum 2230 x 1272, f
1267.5) and distorted by the same `distort_map`; the poses and the camera tilt are `render_poses`'
(`venue_measure.RunPoses`); the labels are `gt_corners.Labeller` + `write_parquet` at those poses;
the sensor is `sensor_sim.Sensor` with the fit's PSF and chroma blur and the noise OFF (the fit's
noise is the hall's gain; daylight at base gain is not measured). One file, two roles: python3 runs
the driver, `blender -b -P` the scene. `test_blender_outdoor.py` pins the frame conventions (NED to
Blender's x north, y west, z up; OpenCV's camera to Blender's), and the 6-frame smoke render was
checked by drawing the labels on it (every corner on the panel's).

The light: a sun lamp at the asked elevation and azimuth (measured clockwise from gate 1's
through-axis; 90 = from the course's right), 0.53 deg across, plus a Nishita clear sky with its disc
off and its sun put where the lamp is (checked: the sky's radiance at 30 deg up is 9.3 toward the
lamp, 2.0-2.3 away). Their ratio is set, not guessed: a probe render of a white horizontal plane
gives the sky's irradiance (2.916 in Blender's units) and the lamp's per unit strength (0.2247), and
the lamp is set to 6x the sky's on the horizontal (strength 77.9), a clear sky at 45 deg. The
ground is a 2 km plane with a procedural grass material (two greens and a straw tone mixed by
noise, a bump) -- no blades. The exposure is fixed for the cell: six frames rendered scene-linear
put the median luminance at 0.18 with EV -3.68.

**The first cell**: `0185_auto~bl_sun45side_grass`, sun 45 deg up from the course's right (azimuth
89.7 deg NED: the east), clear, grass, 300 frames spread evenly over 0185's flight (file frames
870-4964, after the pad), CUDA, 64 samples + OpenImageDenoise; 971 gate labels. Stored as the
blur branch's variant form (`augment/variant_io`): `frames.mkv` (FFV1, lossless, intra-only;
97 MB) + `variant.json` (the light, the exposure, the sensor, the storage record) + the labels
parquet + `poses.csv`, read back bit-identical against the PNGs on 12 frames before they were
deleted. Where: WSL `~/variants/0185_auto~bl_sun45side_grass/` (outside every tree; 99 MB).
`img/outdoor_cell_sun45side_grass.jpg`: six frames, the labels green, V1pV2's published sightings
cyan (on a gate) and magenta (off every gate).

V1pV2 on the cell (the adapter's `v1pv2_frames.py --frames-dir`, on the PNGs), the same 300 frames
real and indoor-sim for reference:

| | 3-6 m | 6-10 m | 10-15 m | 15-18 m | 18-30 m | v2 gate / reject % | published off every gate, per frame |
|---|---|---|---|---|---|---|---|
| real 0185 | 98 % | 97 % | 58 % | 44 % | 46 % | 30 / 67 | 0.80 |
| sim 9007 (indoor) | 94 % | 98 % | 59 % | 49 % | 46 % | 57 / 38 | 0.58 |
| outdoor, sun 45 side-lit, grass | 75 % | 62 % | 23 % | 13 % | 5 % | 38 / 57 | 0.50 |

(gate-frames with every outer corner in the picture: 53 / 106 / 133 / 79 / 252.) Side-lit, the gate
faces get no direct sun and read as a dark maroon against a bright green ground and a bright sky:
the detector loses most far gates and a quarter of the near ones. **What this does not establish**:
that a real side-lit gate looks like this. The print's albedo is the hall's observed colour used as
an albedo (`gate_albedo.json`: V 112 in the hall's light), not a measured reflectance; the grass is
a texture, not a lawn; there is no camera AE (the exposure is fixed), no daylight noise, no flare.
Nothing real has been recorded outdoors to compare against.

**The cell as stored now** (re-rendered after the learned-detector merge f0b6769): the frames are the
committed sample (`augment/variant_sample_0185.json`: camera frames 461-4994, 30 per tenth of the
eval span, 300), so every frame is also the 1920 sample.
- **Stored form**: variant_io's (D-121). `frames_960.mkv` (FFV1 at the adapter's 960 tap, 281 MB)
  is verified frame for frame against the 1920 PNGs (300 of 300, 0 differing). `sample_1920/`
  holds the 300 PNGs, and `variant.json` carries `albedo_note`: the print's albedo is the hall's
  observed colour, with no outdoor measurement behind it.
- **Sensor**: the chroma noise of the section below is on (the luma noise stays off). As in 9009, it is the hall's fit,
  and too strong.
- **Where**: `external-training-data/tools/learned/data/variants/0185_auto~bl_sun45side_grass/` (1.5 GB),
  beside the ladder sets. The first cell (frames spread over the flight, `frames.mkv`) is replaced
  there, and its WSL copy deleted. The exposure for these frames came to EV -3.50.
  The detection table above is the first cell's. Re-run on this cell (V1pV2 on `sample_1920/`,
  scored against the cell's own labels; real 0185 on the same 300 frames against the venue labels):

  | | 3-6 m | 6-10 | 10-15 | 15-18 | 18-30 | v2 gate / reject % | off-gate published / frame |
  |---|---|---|---|---|---|---|---|
  | real 0185 | 100 % (n 52) | 99 (122) | 58 (121) | 31 (100) | 50 (262) | 30 / 67 | 0.73 |
  | outdoor cell | 98 | 97 | 50 | 26 | 34 | 18 / 80 | 0.62 |


  This cell detects far better than the first (98 / 97 / 50 / 26 / 34 % against 75 / 62 / 23 / 13 / 5 %).
  It differs in three ways: the frame set (the committed sample starts on the pad at 461, the first
  cell after it at 870), the chroma noise, and the exposure (EV -3.50 against -3.68). Which of them
  makes the difference has not been separated.

### Chroma noise (9009), and the real-plate mode (9008)

**The chroma noise** (`sensor_sim.chroma_noise`, `sensor_fit.json` `chroma_noise`): after the chroma
blur, Cr and Cb each get white noise blurred by a grain `sigma_px`, times a std that depends on the
8-bit luma (linear between levels 12 / 36 / 64 / 104 / 164). Measured with sensor.py's own patch
statistics (`chroma_stats`: 16 px patches, the flattest half by the LUMA's texture, the median 5-point
Laplacian residual variance of Cr and Cb per luma bin, at full resolution and 4x down), on the
fit's 40 noise frames of 0185 (Cr / Cb variance, 8-bit units):

| | Y 0-24 | 24-48 | 48-80 | 80-128 | 128-200 |
|---|---|---|---|---|---|
| real 0185, full res | 0.38 / 0.08 | 2.04 / 0.20 | 3.20 / 0.29 | 2.50 / 0.22 | 0.47 / 0.07 |
| real 0185, 4x down | 2.83 / 0.42 | 10.75 / 1.25 | 15.81 / 1.83 | 14.92 / 1.74 | 3.79 / 0.35 |
| 9006 / 9007, full res | 0.00 / 0.00 | 0.00 / 0.00 | 0.02 / 0.01 | 0.03 / 0.02 | 0.06 / 0.05 |
| 9009 (the fit, whole run), full res | 0.72 / 0.12 | 1.69 / 0.19 | 3.84 / 0.31 | 4.13 / 0.37 | 0.19 / 0.08 |
| 9009, 4x down | 4.81 / 0.76 | 8.05 / 1.03 | 18.10 / 1.94 | 19.37 / 2.07 | 1.82 / 0.41 |

The real chroma is coarse-grained: its variance GROWS 5x on a 4x downsample, where white noise would
lose 16x. `chroma-fit` (5 of the fit's clips, through the codec; grain 0.7 / 1.0 / 1.4 px, amplitudes
scaled on the 4x scale) chose 0.7 px (full-resolution log-rms error 0.265 / 0.282 / 0.386); Cr's std
is 4-18 8-bit units before the codec, Cb's 1-12. Packaged as **9009** (9007's frames with it,
streamed through `sensor_sim.py package`, replayed, `parity.py`; `~/par/parity_cnoise`).

**It overshoots, and is NOT accepted as the package of record**:
- The luma noise instrument (sensor.py's per-channel a on the same frames) reads 0.01146 against
  0.0042 real (9007: 0.0039). The two instruments disagree: the real per-channel flats (each
  channel's own flattest half) carry almost none of the chroma variance that the luma-flat patches
  show. So most of the real "chroma noise" is coarse colour variation that a per-channel flat test
  rejects as texture, not pixel noise. A grain of 0.7 px puts it where both instruments see it.
- The pad's camera-pitch check fails on 9009's replay (IQR 0.58 deg; 9007 0.15). V1pV2 was run with
  the replay's measured pitch (`--pad-pitch-deg 3.417`), and the map association reads 0 in parity.
- no_hole at 18-30 m is 788 against the real 331. By the labelled gate's range: pad 445 / flight 333
  against 113 / 133. v2's far-bin reject rate is 36.4 % against 15.4 %.
- What it got right: v2 rejects off every gate 29,905 against 31,572 (9007: 5,806), and the verdict
  mix passes 3-18 m in every bin (9007 failed 15-18 m).

The next fit has to be JOINT: the per-channel a, the two chroma scales and the far bin's no_hole
together, with a coarser grain and a lower amplitude. Each trial is a whole-run package.

**The real-plate mode** (`tools/ros2/real_plate.py`, validation only, never training):
- **The plate**: each of 0185's own frames.
- **Removing the real gates.** About each sim gate, take the band its estimate's error allows
  (0.35 m at its range, 6-120 px), minus its opening shrunk by the same. In that band, the
  gate-like pixels (red-dominant or near-white), grown 3 px, plus the real labels' rings (any
  verdict) grown 6 px, are inpainted (Telea, at 960).
- **Compositing the sim gates.** The 9007 render with 9007's sensor, through an alpha: the gates'
  exact silhouette (`venue_assets.gate_mesh` at the map's openings, near-plane clipped, filled in
  the pinhole and distorted as the picture is; `test_real_plate.py`: IoU 0.96 with the labelled
  ring at 8 m, the far opening open), blurred by the PSF.
- **Packaging.** The whole run is streamed into `sim_run.mirror` (no PNGs on disk) as **9008**.
- **What it cannot do.** The plate goes through H.264 twice. A real occluder in front of a gate
  is painted over. The band removes the lit white poles beside gates (category B of the no_hole
  study). Where the estimate is off by more than the band, the real gate shows twice (the early
  pad frames).

| bin (m) | detection % r/s | v2 gate % r/s | v2 reject % r/s | match % r/s |
|---|---|---|---|---|
| 3-6 | 98.0 / 97.6 | 94.0 / 94.3 | 5.8 / 4.7 | 75.4 / 76.9 |
| 6-10 | 98.4 / 98.4 | 90.9 / 93.5 | 6.7 / 5.4 | 79.8 / 74.9 |
| 10-15 | 57.8 / 58.8 | 73.1 / 80.0 (**fail**) | 21.5 / 14.7 (**fail**) | 72.3 / 77.6 (**fail**, +5.3) |
| 15-18 | 25.3 / 29.3 | 75.5 / 88.5 (**fail**) | 22.7 / 9.4 (**fail**) | 76.3 / 68.3 (**fail**) |
| 18-30 | 51.6 / 58.3 (**fail**, +6.8) | 80.9 / 90.8 (**fail**) | 15.4 / 7.9 (**fail**) | 2.3 / 2.8 |

| | real | 9007 | 9009 (+ chroma noise) | 9008 (real plate) |
|---|---|---|---|---|
| false sightings published off every gate, per frame | 0.75 | 0.46 | 0.47 | **0.61** |
| v2 rejects off every gate | 31,572 | 5,806 | 29,905 | 18,278 |
| background V overlap (parity) | | 0.578 | 0.658 | **0.908** |
| no_hole 18-30 m by the labelled gate: pad / flight | 113 / 133 | 4 / 127 | 445 / 333 | **90** / 45 |
| no_hole on the 238 study frames: pad / flight | 113 / 133 | 0 / 38 | 59 / 64 | 13 / 20 |

So the backdrop accounts for:
- **The pad's no_hole.** 90 against the real 113, where every sim before had 0-4. Category A (gate
  2 fragmenting into the clutter at its foot) is the real clutter, now present.
- **Part of the false sightings and off-gate rejects** (0.61 a frame and 58 % of the real rejects,
  from 0.46 and 18 %).
- **Not the in-flight no_hole.** 45 against 133. 9007's 127 came from the chroma blur on the sim's
  own surroundings. Here the band also removes the white poles and gate edges (B), and the far
  verdict mix moves away from the real one.

**The probes** (whole crop / ring only; pairs 1,152 / 1,090 / 1,178; best single feature):

| crops | logistic | CNN (sd) | best single feature, AUC |
|---|---|---|---|
| 9007 whole | 1.000 | 0.999 (0.001) | saturation 96-128: 1.000 |
| 9009 whole | 1.000 | 0.998 (0.003) | saturation 96-128: 0.994 |
| **9008 whole (real plate)** | 0.999 | **0.961** (0.048) | hue 157-180: 0.913; p99 gradient 0.907 (real 572, sim 357) |
| 9007 ring | 1.000 | 0.885 (0.073) | hue 157-180: 0.999 |
| **9009 ring** | 0.992 | 0.921 (0.056) | hue 135-157: **0.847** (hue 157-180: 0.802) |
| 9008 ring | 1.000 | 0.939 (0.040) | hue 157-180: 0.994 |

The bar (<= 0.80) is still missed everywhere. The backdrop was the whole-crop separator: with the
real plate, no single feature exceeds 0.91 where it was 1.000. What remains is on the gate:
- its hue spread: the real ring has 2.5 % of its pixels at hue 157-180, the sim's 0;
- its sharpness and noise: p99 gradient 572 vs 357, high-pass 16 vs 11.8.

The chroma noise takes away the ring's single-feature tell (0.999 -> 0.847), but not the CNN's.

### Predictive validity: do configs rank on the sim as on the real flights

`tools/ros2/sim_validity.py` is the measurement the sim exists for. It scores single-parameter
detector configs on a sim package with the same scorer the V3 agent ranks them with on the real
flights, then compares the two rankings with Kendall's tau-b.
- **The scorer** is `tools/replay/v3_labels.py` (Session.records, diff with recall), taken by path from
  the V3 worktree (`--v3-tree`, default `sulimo-v3-ref`). Its commit is read from the worktree's files
  and recorded in every result (16351b2 for every number here). The adapter is that tree's
  `v1pv2_frames.py --param K=V`, budgets off. J = C6 + 0.5 C3 + 0.5 IR - 100 FP/frame. dJr is the
  FP-free part against the default config, with a paired block bootstrap CI.
- **The sim's labels** are the package's own ground truth in the real labels' form. An instance
  nearer than 18 m is `pnp`, a farther one `rejected`, as the real labeller stops at 18 m. The table
  goes through pyarrow throughout, so missing corners stay NaN as in the real labels; a pandas
  round trip turned them into nulls and broke the scorer.
- **`run`** takes `--configs` (TSV: name, then K=V pairs; the first row is the default). **`tau`**
  takes `--real` (TSV: name, dJr, lo, hi) and prints tau-b with the two rankings side by side.
  `test_sim_validity.py` checks tau-b against scipy on a tied case (0.9129).

The harness was first run on two configs chosen only to exercise it (below).

**The ten V3 configs (2026-10-10).** The V3 agent sent ten single-key `DET_V3_T_*` moves from its
stage-1 sweep, spanning its real dJr range. The real dJr is pooled over nine flights (not 0185),
scored with v3_labels 16351b2, `v1pv2_frames.py` at 5b1eb07, and the detector at e6f3f56's sources;
the V3 tree is unchanged from those. Each config ran on the whole of each package. **No package
reaches the 0.7 bar**:

| config (default) | real dJr | 9007 dJr [CI] | 9008 (real plate) | 9009 (+ chroma noise) |
|---|---|---|---|---|
| `SEG_HYST_MIN_R` 96 (80) | +0.0104 | +0.0009 [-0.0014, +0.0034] | +0.0012 [-0.0006, +0.0033] | +0.0033 [-0.0008, +0.0082] |
| `REF_HALF_W_PX` 6.4 (8.0) | +0.0056 | +0.0031 [+0.0010, +0.0054] | +0.0016 [-0.0002, +0.0035] | **-0.0071** [-0.0108, -0.0040] |
| `REF_MIN_CONTRAST` 20 (25) | +0.0020 | +0.0029 [+0.0010, +0.0053] | +0.0013 [+0.0003, +0.0025] | +0.0012 [-0.0006, +0.0032] |
| `SEG_MIN_AREA_PX` 80 (100) | 0 (identical) | 0 (identical) | 0 (identical) | 0 (identical) |
| `SEG_MAX_ASPECT_WITH_HOLE` 9.6 (8.0) | 0 (identical) | 0 (identical) | 0 (identical) | 0 (identical) |
| `SEG_BAND_TOL` 0.2 (0.25) | -0.0017 | -0.0003 [-0.0018, +0.0010] | +0.0010 [-0.0003, +0.0028] | +0.0013 [-0.0012, +0.0042] |
| `REF_MIN_CONTRAST` 30 (25) | -0.0031 | -0.0009 [-0.0029, +0.0009] | -0.0023 [-0.0044, -0.0006] | -0.0002 [-0.0018, +0.0015] |
| `SEG_HYST_MIN_R` 64 (80) | -0.0072 | **+0.0033** [+0.0008, +0.0065] | -0.0007 [-0.0027, +0.0013] | -0.0106 [-0.0171, -0.0048] |
| `MASK_CHROMA_MIN` 0.42 (0.35) | -0.0104 | -0.0021 [-0.0054, +0.0002] | -0.0036 [-0.0080, -0.0002] | +0.0015 [-0.0003, +0.0030] |
| `MASK_RED_DOM_MARGIN` 24 (30) | **-0.0736** | +0.0032 [-0.0006, +0.0074] | +0.0007 [-0.0039, +0.0052] | **-0.0383** [-0.0486, -0.0254] |
| **Kendall tau-b against real** | | **0.227** | **0.545** | **0.318** |

How to read this:
- **The sim effects are small.** They are 3-20x smaller than the real ones, and most of their CIs
  include 0. So the middle of every sim ranking is noise. With 10 configs, tau-b itself is uncertain
  by about +-0.25.
- **Where the CIs exclude 0, the signs agree** with real in 2 of 3 configs on 9007, 3 of 3 on 9008
  and 2 of 3 on 9009.
- **The real plate ranks best.** That backs the reading above that the backdrop is a real part of
  the gap.
- **Only 9009 reproduces the real effect that dominates the ranking**, the red-dominance margin at
  24 (real -0.074, from C6/C3 at 6-10 m: corner precision). 9007 and 9008 show nothing there; 9009
  gives -0.038. A lower margin moves the mask's edge where the chroma is noisy. Only 9009 has chroma
  noise at or above the real level (its fit overshoots), so it is the only package where that margin
  bites. The same noise breaks `REF_HALF_W_PX` (real +, 9009 -).
- **The sim's default C6 / C3 / IR** (9007 0.409 / 0.341 / 0.962) are not comparable with the real
  pooled ones (0.595 / 0.520 / 0.954): those are other flights, labelled by hand-checked PnP rather
  than ground truth.

Scripts: the configs and the real column are `v3_configs.tsv` / `v3_real.tsv` in the session
scratchpad. The results are `sv_<package>/results.json` there, and `sim_validity.py tau` prints each
table.

**9010 and the thirty configs: the finding.** The ten-config result justified exactly one more
package: **9010**, the real plate (9008) with a chroma noise meant to match both 0185's luma noise
measure and its full-resolution Cr/Cb by level within 20 %. The validity run was then repeated
with 30 configs from the V3 agent's completed arm-off sweep: the first ten, plus 20 spread by rank
over the rest, from `LOC_RANGE_RATIO` 1.0 (real -0.097) to `SEG_HYST_MIN_R` 96 (+0.010). Eight
of them score exactly 0 on the real flights. **Neither package reaches 0.7**:

| package | tau-b, 30 configs [95 % CI over configs] | without the 8 at exactly 0 in both (22) | sign agreement, real CI excludes 0 | where the sim's CI excludes 0 too |
|---|---|---|---|---|
| 9008 (real plate) | **0.412** [0.048, 0.753] | 0.364 [-0.014, 0.725] | 11 of 14 | 7 of 7 |
| 9010 (real plate + noise) | **0.424** [0.096, 0.730] | 0.429 [0.073, 0.736] | 10 of 14 | 4 of 5 |

`sim_validity.py tau` computes the CI by resampling the configs with replacement (2000 draws, seed 0).

So **the sim's role stays validation of mechanisms, not ranking**:
- **It gets the direction of an effect right** wherever both sides are sure: 7 of 7 on 9008, 4 of 5
  on 9010.
- **It reproduces the one large structural effect.** `LOC_RANGE_RATIO` 1.0 is -0.12 on both packages
  against -0.10 real.
- **It cannot order the many small ones.** Their sim effects are 3-20x smaller than real and mostly
  inside their CIs.
- **It still misses the second-largest real effect.** The red-dominance margin at 24 is -0.074 real;
  on 9010 it is -0.003 [-0.008, +0.003]. Only 9009, with chroma noise on the whole frame, showed it
  (-0.038). In 9010 the noise is on the composited sim gate only, so that effect plausibly lives in
  the background's chroma (not separated).

**How 9010's noise was fitted (two models, neither meets all three targets):**
- **The coordinator's model first** (`sensor_sim.py rgb-fit`, `rgb_noise`; one attempt, three
  whole-run passes, `venue/sensor_fit_rgb_attempt.json`). This is per-channel noise in linear light,
  by level, with B, G and R fitted to 0185's own per-channel flats (sensor.py's estimator, one
  channel at a time). On the 40 noise frames, 0185's R variance is 5.1 / 7.5 / 5.1 linear DN² at
  levels 30 / 54 / 78, against G 1.8 / 2.8 / 2.1 and B 1.6 / 1.7 / 1.4. The camera's noise is
  mostly in R. That explains the luma measure's blindness to it: the measure takes the median over
  the three channels' patches pooled.

  | pass | luma a / 0185 | R / 0185, levels 30-78 | Cr x1 / 0185, Y24-80 |
  |---|---|---|---|
  | 0 | 1.03 | 0.05-0.08 | 0.04-0.06 |
  | 1 | 1.31 | 0.10-0.12 | 0.07-0.10 |
  | 2 | 1.50 | 0.27-0.38 | 0.20-0.30 |

  Through the codec, the luma measure rises faster than R and Cr do.
- **Then the fallback that was agreed** (`venue/sensor_fit_9010.json`): 9009's Cr/Cb table rescaled
  per level by sqrt(0185 / measured), twice, on whole runs, and the luma noise `a_pre` set to 0.
  Measured with `sensor_sim.py measure-run` (the run through the sensor alone, encoded once):

  | | luma a / 0185 | Cr x1 / 0185 by luma bin (0, 24, 48, 80, 128) | Cb x1 / 0185 |
  |---|---|---|---|
  | first rescale | 2.36 | 2.12, 1.08, 0.90, 0.61, 0.49 | 1.41, 0.89, 1.06, 1.15, 0.98 |
  | second (9010's) | **3.56** | 1.58, **0.81, 0.97**, 1.71, **1.14** | 1.60, **1.15, 0.95, 0.80, 0.98** |

  - The luma measure misses by 3.6x. That is what the chroma noise alone gives through the codec
    with `a_pre` at 0, so it cannot be lowered further.
  - Cr is within 20 % at three of five levels, Cb at four.
  - The whole-run instrument is unstable at the 20 % level: Cr at Y80 went from 1.54 to 4.28 for a
    1.6x variance step. Further passes would chase it, so I stopped there.

**9010 against real** (parity; 9008 for comparison):
- The pad pitch check passes (IQR 0.12 deg).
- The verdict mix is 9008's: pass at 3-10 m; fail at 10-30 m (v2 gate +6 to +11 pp).
- no_hole at 18-30 m: 160 (9008: 166; real 331).
- False sightings per frame: 0.59 (0.61; real 0.75).
- Background V overlap: 0.934 (0.908).
- no_hole on the 238 study frames, pad / flight: 10 / 12 (9008: 13 / 20; real 113 / 133).

**The package source.** `~/render_0185_b2` in WSL (the 2 ms sub-pose render, 4965 frames, 3.2 GB) is
the source of every 0185 package (9006-9010). It is not scratch, and its README says so. It was
deleted once by mistake on 2026-10-10 and re-rendered with the same command.

The two test configs:

| package | default C6 / C3 / IR | `DET_MERGE_IOU` 0.4: dJr [CI] | `DET_V2_MAX_SIGHTINGS` 5: dJr |
|---|---|---|---|
| 9007, whole run | 0.409 / 0.341 / 0.962 | -0.0014 [-0.0029, -0.0002] | 0 (identical output) |
| 9009, whole run | 0.350 / 0.221 / 0.957 | -0.0012 [-0.0020, -0.0006] | 0 (identical output) |
| 9008, whole run | 0.412 / 0.343 / 0.963 | -0.0013 [-0.0030, -0.0001] | 0 (identical output) |

The adapter crashed once (SIGSEGV, after writing its outputs) on 9008 on the loaded machine. A failed
run is now retried once and its outputs deleted, never reused. `tau` was exercised on both results
with made-up real numbers only, to check it runs.
### The racing line on the stack, without pictures (`racing.launch.py`)

**Removed 2026-12-08:** `racing.launch.py` and `tools/sim_racing/` are at the tag `archive/pq2-full-research`. What follows is the
record of what they did.

`ros2 launch aigp_nodes racing.launch.py bundle:=B.json rung:=truth|corners|shadow|map` (2026-10-14,
simulator only; `tools/sim_racing/fly_rung.sh` makes the bundle and keeps the run): no Gazebo, the
plant on the wall clock as in `sim.launch.py`. `rung:=truth` flies the sequencer and the course law on
`/sim/truth` (`estimator_node state_source:=truth`, refused unless the bundle is `--fake`);
`rung:=corners` replaces the map fake with `sim_node vision:=corners`, the true corners of every gate
through a calibrated camera into the stack's own PnP and publish rules (`native/sim/corner_sensor`,
`camera_file`, `camera_tilt_deg`, `vision_fps`, `vision_latency_s`, `corner_noise_px`, the what-if
`corner_normal_tilt_z`); `rung:=shadow` is both: the law on the truth, the filter on the corners,
published apart on `/est/filter_state`. `/sim/plant` and `/sim/corner_views` are logged. The profile
is `runs/gazebo_racing_line_50deg.yaml`; the findings, the commands and what is not done are in
`diagnostics/2026-10-14_sim_racing_line_rungs/README.md`.

### The camera stage (2026-10-14)

Gazebo renders an ideal pinhole. The drone's camera is different: it has the lens of
`calibration/gollum/camera_intrinsics.json`, it reads its rows out top first over 9.8 ms, it
exposes for 2 ms (the flown pin, PQ1 `onboard/sysid_logger.yaml:130` `exposuretimerange='2000000
2000000'`), and the stage exposes the same 2 ms. **Match flight sharpness** (`stage_match_flight_sharpness`, on by default
for every drone; 2026-12-06, one setting since 2026-12-07): real flight frames lose sharpness beyond what motion blur explains,
cause unknown; this setting makes the sim's frames as sharp as real flight frames (fitted on flight 0135). It is separate from
motion blur, which the stage models from the camera's motion during the exposure. On the pad the real camera is not softer than
the stage and hover shows no vibration, but Gollum's flight frames carry extra edge spread with no rotation too (so not an
exposure), of a mechanism not pinned. Per frame the stage adds an extra Gaussian, x and y apart, its variance drawn from 0135's
measured distribution (0185 held out) and scaled by the drone's speed (`tools/ros2/plant/flight_sharpness_fit.json`, one file for
every drone, `camera_stage.hpp` `FlightSharpness`). Only `stage_match_flight_sharpness:=false` turns it off; with it on, a missing
or unreadable fit file, or `stage_sensor:=false`, makes the launch refuse to start. The effective setting is printed at start and
recorded in the bundle's `launch_settings` (`stage_match_flight_sharpness`: the fit's path and sha256). Hover-against-pass frames
at one speed would pin the mechanism. The 3.5 ms stand-in of part of 2026-12-06 is withdrawn. The exposure moves
blur, not brightness: `diagnostics/2026-12-06_sim_exposure_flown/`. Before: 3.5 ms for part of
2026-12-06, 2 ms from 2026-10-18 and 0.1 ms
until then, from an `exposure_fit.py` reading that under-reads the ladder 10-30x. The ISP
hands its 4:2:0 picture to the 960 tap. **The
camera stage** puts all of that between Gazebo and the detector, so that the detector cannot tell
a sim frame's geometry or timing from a real one. It is off by default: `gazebo.launch.py
stage:=true` turns it on, and nobody else's runs change.

**Where it runs, and why.** It runs in `image_source_node` (`stage:=FILE`, the file that
`gazebo_world.py --stage` writes), in C++ with the per-pixel work on CUDA (`native/sim_camera/`,
`cuda/camera_stage_cuda.cu`). There is a CPU reference in `camera_stage.cpp`, and Python bindings
(`_sim_camera_native`) wrapped by `tools/ros2/camera_stage.py`. It is not a node of its own
because the relay already owns the picture's stamp and the tap. A Python relay would cost a DDS
copy of a 2656 x 1562 picture each frame, and it would need the GIL beside the transport thread
that delivers Gazebo's pose. The CPU stage takes about 1 s a frame. On the GPU the warp takes
2.8-7.4 ms and the sensor 2.9 ms, which comes to 8-9 ms a frame on the course (logged). The CPU
version stays as the reference the GPU is tested against.

What it does, per picture:

1. **The render is wider than the picture.** The pinhole is 2656 x 1562 at f 1267.53. That is the
   field the real lens sees, found by unprojecting the image border with `cv2.undistortPoints` as
   `yaw_plan._fov_rad` does, plus the old 10 % margin and 5 deg more on every side
   (`STAGE_MARGIN_DEG`). The extra margin is room for the rows' motion.
2. **Each picture gets its pose and its motion.** The relay keeps 3 s of Gazebo's rendered poses
   (`/model/drone/pose`) and of `/sim/truth`. It takes the pose at the picture's sim stamp, and
   the truth sample at that position (0.00 mm on every flight below). When several samples share
   one pose (the drone at rest), it takes the newest one sent before the render. `/sim/truth` now
   carries `w_body` (`sim_node.cpp`), so the camera's motion is the plant's own. That motion is
   the body rate and the CG velocity, plus their rates from the neighbouring samples, carried to
   the camera centre through the lever arm (`camera_motion_full`). It is **second order**: the
   camera turns by omega tau + alpha tau^2 / 2 and moves by v tau + a tau^2 / 2. With first-order
   motion, the two frames of the 50 deg racing line where the attitude rate changes at ~3000 deg/s^2 were
   0.74 and 0.95 px off at the median, against 0.2 px everywhere else.
3. **The depth comes from ray-casting the known scene, not from Gazebo.** Gazebo's depth camera
   was too slow at this size. Colour alone ran at 30.5 messages/s at 1.0x real time; colour plus
   the depth camera ran at 9.6/s at 0.31x, and `rgbd_camera` at 6.5/s. So the stage ray-casts the
   world it was given: 638 triangles (the gate meshes, the signs, the floor) and the backdrop
   sphere.
4. **The rolling shutter and the exposure are one warp.** Each output pixel (u, v) of the real
   lens is exposed at tau = ((v + 0.5)/H - 0.5) R + e. This is `rolling_shutter.py`'s convention:
   the middle row is at the stamp, and R is the readout time. The stage finds the render pixel that
   shows the same world point at tau. It does this with a z-buffered forward splat of the render's
   triangles (as `blur.py`'s `RS_ZBUFFER` does), followed by a per-row fixed point. Where a near
   edge uncovers background, the hole is filled from the background. The exposure is N instants
   spread evenly over [-T/2, T/2], each no more than 0.5 px of the picture's largest travel apart
   (N = ceil(L / 0.5) + 1, at most 64). They are averaged in linear light, using the fitted tone
   curve T.
5. **The sensor is `sensor_sim`'s model, ported.** It applies, in order:
   - the PSF (1.82 px);
   - Poisson-Gaussian noise with a_pre 0.046 (counter-hashed Box-Muller, so it is reproducible per
     seed and frame);
   - the tone curve T;
   - the 6 px chroma blur;
   - the ISP's 4:2:0, done as a 2 x 2 Cr/Cb mean and a bilinear upsample in OpenCV's 8-bit YCrCb.
     OpenCV's own `BGR2YUV_I420` is not used: it keeps each block's top-left pixel and aliases
     (checked on 4.5.4).

   The noise goes on before any codec. a_pre was fitted so that, after the codec, the picture
   matches 0185's file, and the board's detector reads the picture before the encoder.
6. **The tap and the stamp are the board's.** The tap is `cv2.resize` INTER_LINEAR to 960 x 540.
   The stamp is the rendered pose's `/sim/truth` time minus `cam_dt` (-22 ms), so that `stamp +
   cam_dt` is the middle row's time, as on the board. The bundle's camera file is the real one.

Launch arguments: `stage_readout_ms` (default 9.8), `stage_exposure_ms` (the stage file's: 2 ms, the flown pin (3.5 ms for part of 2026-12-06, withdrawn: the flight frames' extra edge spread is not exposure-shaped); 0.1 before 2026-10-18), `stage_sensor`
(true), `stage_match_flight_sharpness` (true, every drone: match flight sharpness, above), `stage_seed` (the noise's
and match flight sharpness's draws). With `record_dir:=`, the relay writes `stage.csv` beside the pictures: per
frame, the match, the motion, N, the travel, the holes, the time taken and match flight sharpness's draw (`sharpness_var_x`,
`sharpness_var_y`, px^2; 0 when off).

`render_poses.py --stage` runs the same stage offline at a flown run's poses, with two
differences. The motion there is the estimate's, first order over +-5 ms, because the estimate's
attitude is linear between records. And 4:2:0 is off, because `sim_run.py`'s H.264 is already
4:2:0.

**The detector now gets each frame's motion the way the board gives it.** With `DET_RS_CORRECT`,
`gate_detector_node` builds each frame's `MotionHint` as `seqlib/motion_hint.py` does on the
board: the bias-corrected body rate averaged over the readout window at five instants, and the
CG's velocity in the body at the capture time. It reads both from `/est/state`; `w_body` there is
the FC's gyro less the ESKF's bias. Until now the node passed no hint, so `DET_RS_CORRECT` did
nothing in the graph. On the flight in the closed-loop table below, all 3,000 frames got a hint.
Against `/sim/truth` in COURSE, the hint's rate was within 0.82 deg/s at the median (1.55 at the
95th percentile) and its velocity within 0.06 m/s (0.30).

#### Acceptance

These checks run on the 50 deg racing line (`<simgeom>/line50/flight.npz`) with
`tools/ros2/camera_stage_check.py`, except the lens check, which uses `validate_sim_camera.py`.
The pictures (`rolling_shutter_exact_vs_stage_vs_global.jpg`, `exposure_blur_reference_vs_stage.jpg`) were removed from the
tree on 2026-12-07; they are in `diagnostics/2026-10-14_sim_camera_realism/` at commit `7af5a9f`.

| check | measured | bar |
|---|---|---|
| lens: 187-dot wall, 12 poses, the stage's 2656 x 1562 render through the relay's map (`validate_sim_camera.py dots --stage`) | **RMS 0.075 px**, largest 0.21 px, mean offset (0.002, 0.002) px, 1572 of 1572 dots matched | RMS <= 0.5 px |
| depth: ray cast against Gazebo's depth camera, 10 racing-line poses with a gate at 2-15 m (`depth`) | median relative error 0.8-6 x 10^-6, p99 <= 3 x 10^-5; over 1 % on <= 2 x 10^-6 of the non-edge pixels; the sky agrees on 100 % | |
| rolling shutter, 9.8 ms (`shutter`): the stage against an exact render of 540 two-row bands, each rendered at its own row time with exposure 0. The 8 fastest frames of the line with a gate at 3-6 m (332 deg/s and 13.3 m/s at the fastest); per-corner shift by phase correlation | **201 corners: median 0.19, p90 0.46, largest 1.12 px.** Corners of gates at 3-6 m (38): median 0.31, largest 1.12 px. A global shutter on the same frames: median 3.48, largest 32.4 px | |
| the same at 4.9 ms (a 60 fps what-if; the IMX477's real readout at 60 fps is not known) | 199 corners: median 0.18, p90 0.44, largest 1.15 px. Global shutter: median 1.65, largest 15.3 px | |
| exposure blur (`exposure`): the stage against 48 renders over the exposure, averaged in linear light, on 4 frames. Mean absolute difference at the edges, in 8-bit levels | 0.1 ms (0.9-1.4 px of travel): stage 0.55-1.35, sharp 0.14-1.14. 1 ms (8.6-14.4 px): stage 1.01-1.34, sharp 1.04-13.0. 2 ms (17.8-28.9 px): stage 1.27-1.43, sharp 2.44-18.7. The comparison's own floor (the stage with no exposure against `cv2.remap` of the same render) is 0.45-0.52 | |

What these show:

- **The rolling shutter is reproduced to a fifth of a pixel at the median.** Leaving it out costs
  18x more.
- **The exposure blur lands within about 1.0-1.4 levels of the physical one, however large the
  smear.** The sharp picture is up to 19 levels off.
- **At 0.1 ms the blur is no better than no blur at all.** With about 1 px of smear, the stage's
  3-4 bilinear instants sit 0.2-0.8 levels further from the 48-render mean than the sharp picture
  does. That is under one level of 255, at the comparison's floor.

`test_camera_stage.py` has 22 tests. They pin these closed forms: 800 deg/s rotation, 15.6 m/s
parallax, the readout's sign and middle row, the occluder's disocclusion, the exposure instants,
the sensor against `sensor_sim`, the noise variance (a x level), 4:2:0, second-order motion, and
the GPU against the CPU. Each was broken on purpose and the breaks were caught:

| break | tests that failed |
|---|---|
| readout reversed | 9, including the sign check (before 2026-10-14 it was only symmetric; it now pins row 2 at -30.9 px) |
| alpha dropped | 1 |
| 4:2:0 as top-left decimation | 3 |
| GPU noise variance doubled | 1 |

#### Against 0185: the photometric check

0185 was re-shot through the stage: `render_poses.py --stage` at the board's estimated poses for
all 4,965 frames, mirrored as `gazebo/9011_sim_0185_venue_camera_stage`. Three videos went
through this tree's `v1pv2_frames.py` (V1pV2) and then `parity.py`:

- the real 0185;
- 9007, the package of record before the stage (the distort map, then `sensor_sim` with the
  chroma blur);
- 9011, the stage.

All three use the same labels (the map at the estimated pose) and the same frames. There was no
replay, so there is no match column. `parity.py` now also measures the ring's red dominance on
each side's own published outer quads (`ring_red`). The labels' quads are not used for it: on the
real side they are the estimate's, 9-23 px off, and at 18-30 m that reads the real ring 7 levels
less red than it is.

Real / 9007 / 9011:

| bin (m) | detection % (bar 5 pp) | v2 gate % | v2 reject % | ring r - max(g, b), the detector's own quads (60 gate-frames a bin) |
|---|---|---|---|---|
| 3-6 | 98.0 / 97.2 / 97.3 | 94.0 / 98.4 / 98.3 | 5.8 / 1.2 / 1.7 | 97 / 92 / 92 |
| 6-10 | 98.4 / 98.7 / 98.6 | 90.9 / 95.7 / 95.8 | 6.7 / 2.8 / 2.8 | 91 / 88 / 88 |
| 10-15 | 57.8 / 58.0 / 58.2 | 73.1 / 77.6 / 78.1 | 21.5 / 19.1 / 18.8 | 78 / 77 / 77 |
| 15-18 | 25.3 / 28.9 / 29.0 | 75.5 / 83.1 / 82.2 (**fail**) | 22.7 / 12.7 / 13.4 (**fail**) | 54 / 63 / 63 |
| 18-30 | 51.6 / 55.5 / 55.8 | 80.9 / 80.5 / 82.7 | 15.4 / 12.3 / 12.3 | 53 / 55 / 56 |

| image statistic | real | 9007 | 9011 |
|---|---|---|---|
| ring H, S, V (per gate-frame medians, <= 15 m, n 491) | 3.0, 221.5, 112.0 (sd 1.6, 53.6, 17.1) | 3.0, 224.0, 113.0 (sd 0.1, 16.7, 4.9) | 3.0, 224.0, 113.0 (sd 0.2, 17.0, 5.0) |
| background V overlap / median | median 42 | 0.581 / 42 | 0.581 / 42 |
| v2 `no_hole` rejects at 18-30 m | 331 | 278 | 200 |
| false sightings off every gate, per frame | 0.75 | 0.46 | 0.45 |
| v2 rejects off every gate | 31,572 | 5,806 | 5,824 |
| luma noise a, 40 frames after the codec (`sensor_sim.py measure-package`) | 0.00416 | 0.00382 (0.92x) | 0.00384 (0.92x) |
| R-channel noise variance at linear 30 / 54 / 78 / 102 / 150 / 174 DN | 5.1 / 7.5 / 5.1 / 3.1 / 0.7 / 0.3 | 0.2 / 0.4 / 0.5 / 1.2 / 1.6 / 1.8 | 0.2 / 0.4 / 0.5 / 1.2 / 1.6 / 1.7 |
| Cr variance (x1) at Y 24 / 48 / 80 | 2.04 / 3.20 / 2.50 | 0.00 / 0.01 / 0.01 | 0.00 / 0.01 / 0.01 |

**How far from real, and in which direction.** 0185 flies slowly: 51 deg/s at its fastest
frames. On it the stage changes almost nothing; 9011 is within 0.3 pp of 9007 on detection in every bin, and within 2.2 pp on the verdicts. The
gaps that remain are 9007's, and nearly all of them **flatter the detector**:

- v2 accepts 2-7 pp more gates and rejects 3-9 pp fewer. At 15-18 m both packages are outside
  the bar.
- At 15-18 m the sim's ring is 9 levels redder than the real one.
- The sim's frames hold 40 % fewer false sightings and a fifth of the off-gate rejects. The
  venue's clutter (people, desks, banners) is not in the world; see
  `real_vs_sim_before_vs_stage_0185.jpg` (removed from the tree 2026-12-07:
  `git show 7af5a9f:diagnostics/2026-10-14_sim_camera_realism/real_vs_sim_before_vs_stage_0185.jpg > out.jpg`).
- The pooled luma noise matches (0.92x), but it is spread across the levels the wrong way. The
  sim is 3-25x too clean in the dark levels, where the background is, and 2-6x too noisy in the
  bright ones.
- The sim has no chroma noise at all. The real camera has a Cr variance of 2-3 in the mid-greys.

The one thing that moved is `no_hole` at range, from 278 to 200 against the real 331: the stage
is harsher than 9007 there, and further from real. That comes from the stage's lens and shutter
resampling, not from a fit.

On the racing line the stage does matter: the shutter alone is worth 3.5 px at the median and
32 px at worst. There is no real racing-speed footage to check it against, so the photometry
there is still 0185's.

#### Closed loop, stage off and on

The whole course from `runs/gazebo.yaml`, one flight per row, run with `ros2 launch aigp_nodes
gazebo.launch.py args:="--fake --profile gazebo ..."` and `stage:=true` for the stage. The
learned net ran as `detector:=learned` (described below). Gazebo's timing differs from run to
run.

| detector, stage | COURSE s | how it ended | s reached (m) | crossings | fixes/s (ranged) | detector frames/s, ms median | estimate vs truth, horizontal median / p95 / max (m) | camera latency median (ms) |
|---|---|---|---|---|---|---|---|---|
| V1pV2, off | 84.4 | struck gate 9b's right post at 3.28 m/s, then LAND off the corridor | 112.9 | 9 | 45.1 (33.9) | 28.6, 19.1 | 0.071 / 0.380 / 1.28 | 27.2 |
| V1pV2, on | 93.1 | struck gate 10's right post at 3.34 m/s, then LAND on the speed cap | 126.6 | 9 | 41.4 (31.3) | 28.0, 20.2 | 0.077 / 0.360 / 0.98 | 62.3 |
| V1pV2, on, `DET_RS_CORRECT` | 76.8 | struck gate 9t's right post at 1.88 m/s, then LAND on the speed cap | 106.8 | 8 | 40.2 (29.8) | 26.3, 25.2 | 0.098 / 0.611 / 1.42 | 54.0 |
| V3, off | 93.0 | struck gate 10's right post at 3.64 m/s, then LAND on the speed cap | 126.6 | 9 | 45.4 (34.0) | 27.6, 20.4 | 0.064 / 0.191 / 1.29 | 29.2 |
| V3, on | 82.1 | struck gate 9b's left post at 1.57 m/s, then LAND off the corridor | 112.4 | 9 | 40.0 (31.6) | 27.8, 22.5 | 0.082 / 0.382 / 5.0 | 58.7 |
| learned, off | 81.4 | struck gate 9b's left post at 1.64 m/s, then LAND on the speed cap | 112.8 | 9 | 16.2 (11.7) | 10.6, 54.1 | 0.081 / 0.210 / 4.80 | 27.1 |
| learned, on | **194.9** | **the whole course**: the stop at s 274.3 m, landed, no strike | 274.3 | 12 | 15.8 (11.3) | 10.5, 52.8 | 0.074 / 0.444 / 1.15 | 53.3 |

What the table shows:

- **Seven flights cannot separate stage on from stage off.** Every flight but one ended at gate
  9t, 9b or 10, the double gate of "Gate 9b: a finding about the flight stack" above. The one
  whole course (learned, stage on) is a single sample.
- With the stage on, fixes a second are 2-12 % lower: V1pV2 45.1 -> 41.4, V3 45.4 -> 40.0,
  learned 16.2 -> 15.8.
- With the stage on, the relay's stamp-to-handoff latency roughly doubles, from 27-29 to 53-62 ms
  at the median. The stamp is the capture time either way, so the estimator still rewinds by the
  right amount. Where the extra wait goes has not been broken down; the stage's own frame takes
  8-9 ms.
- **The learned net runs at 10.5 frames a second** in `learned_detector_node.py`: its TensorRT
  engine, in Python, sharing this laptop's GPU with other jobs. On a flight to gate 2 with a
  quieter GPU it ran at 22 a second. Its fixes a second are about a third of V1pV2's.
- The estimate's horizontal error at the 95th percentile is 0.2-0.6 m in every flight. The
  4.8-5.0 m maxima come after the strikes.

**The learned detector in the graph.** (2026-11-09: it is now C++, `ml_detector_node`; see [the main net in C++](mlnet-realtime.md). What follows is the Python node it replaced, kept as the record.) It ran as `ros2_ws/src/aigp_nodes/scripts/learned_detector_node.py`,
launched with `gazebo.launch.py detector:=learned pythonpath:=...`. `gate_detector_node` has no
frame driver for `--gate-detector learned`, and now refuses that mode when it is constructed. The
Python node runs the vision worker's map-mode path (`GateDetector(backend="hsv")`, `observe_all`,
`Sighting.from_observation`) on the bundle's worker parameters. `vision_cfg.py` writes those
parameters into a learned bundle as `worker_params`. The node publishes `/vision/sightings`
exactly as the C++ node does. To run it you need:

- `--run-config runs/archive/learned_replay_trt.yaml`;
- `_gate_net_native` built with `--trt-root /opt/trt103`;
- the engine copied into the gitignored `models/learned/`;
- `pythonpath:=/opt/ort116:/opt/trt103`.

**GSC, the out-of-frame net, in the graph (2026-11-08; the Python node below, since 2026-11-09 the C++ `gsc_node`).** gsc_node.py
runs GSC (E2 L's dense gate-surface cells, then the frozen A3 flight-form chain of
checkpoint/2026-11-05) on the newest camera frame and publishes its rows on `/vision/sightings`
beside the main net's. A GSC row gives a pose from whatever part of a gate is visible when the frame
edge cuts it: a full fix (`Sighting.part_k` 3) with its own covariance, or only the directions it
measures (`part_k` 1 or 2) with theirs (`part_u` body-frame directions, `part_r` the k x k
covariance, `part_alias` a 9t/9b alias, `part_member` the stack member named from the image). It
owns only the gates nearer than anything the main net ranges in the same frame (the near-owner
rule). The estimator fuses these rows only with the partial update on (`--gate-map-preset gpn`,
see [Estimation](estimation.md)); otherwise it drops them with a warning.

- Launch (as first built, 2026-11-05; the Python nodes are gone since 2026-11-09, below): `replay.launch.py detector:=learned
  gsc:=true pythonpath:=<onnxruntime>` (image_source_node, learned_detector_node.py and gsc_node.py), with a bundle made with
  `--run-config runs/candidates/offline_best_2026-11-05.yaml`. The E2 L ONNX then was the FP16 `models/learned/gsc_e2l_640x384.onnx`
  (15.5 MB, md5 a0dc88d25b91a68bfd4e0ae51114b23b), OBSOLETE since 2026-11-17: GSC is qb INT8 everywhere,
  `models/learned/gsc_e2l_640x384.qb_int8.onnx` (`gsc_onnx:=` default). Today `detector_mode:=ml_gsc` (or `v3_gsc`, `v1pv2_gsc`) starts GSC.
- The chain is `tools/amodal_corners/gsc/gsc_frame.py`: the batch chain's stages run on one picture
  in memory. On the batch's own cells it reproduces the batch rows exactly (frodo 0200 and gollum
  0127, `gsc_frame_parity.py chain`); with the ONNX on onnxruntime the published rows match in
  number and decision with centres within a few mm (`gsc_frame_parity.py net`).
- In process (no DDS): `gsc_frame_parity.py net` for the rows, `gsc_fpm.py` for the node's
  near-owner rule and partial fields, `gsc_replay.py ... --native-est` for the C++ fusion.
- **Rate (2026-11-09).** The chain runs on the C++ core: `native/gsc` (`native/build.sh gsc`, `_gsc_native`), driven by
  `tools/amodal_corners/gsc/gsc_native_chain.py`. The core draws numpy's own random numbers (`native/gsc/np_random.hpp`: PCG64,
  Lemire's bounded integers, Floyd's / the tail-shuffle choice, checked draw for draw in `test_gsc_frame.py`). Its RANSAC strata
  use numpy's LAPACK (`dgesdd`) and numpy 1.21's quantile, so the rows are the Python chain's: on the batch's cells, 0 decision
  differences and published centres equal on 0200 (2713 = 2713 rows) and 0127 (752 = 752); `gsc_frame_parity.py chain --native`.
  The groups of a picture run in parallel: `gsc_workers` Python threads, each C++ call releasing the GIL. Inside a call,
  `gsc_inner_threads` threads take the independent items: the IPPE draws, the MSAC supports, the speculative refines, the E2h
  seeds, the print aliases. Every item writes its own slot and the slots are combined in the serial order, so the result does
  not depend on the thread count.
- The net is an FP32 TensorRT engine (`onboard/net_engine.py build gsc_e2l_640x384.onnx --precision fp32 --builder python`;
  FP32 there means no TF32). Its cells match torch's to float rounding: on 0200 and 0127, 0 picture decision differences and
  published centres within 0.07 mm. FP16 and an FP16-trunk / FP32-decoder engine both fail that check: on 0200, 51 and 30
  pictures change decision and centres move up to 9.5 m. `GscNet` refuses an engine whose sidecar is not FP32
  (`allow_fp16=True` / `--allow-fp16` takes one anyway, for measuring that).
- **Process.** The net and the chain run in a process of their own (`gsc_worker.py`), with the picture passed in shared memory.
  Inside the ROS node, the chain's Python glue queued for the GIL behind rclpy's executor: the node's process held about 1.5
  of 32 cores, and a picture took p50 55 / p95 222 ms. In its own process it runs as it does offline.
- **Measured, laptop (i9-13950HX, RTX 4090 Laptop), frodo 0200, the main net on its own FP32 engine.** Per picture solved:
  - net (resize, JPEG round trip, TRT, decode) p50 11.7 / p95 20.3 ms;
  - chain p50 33 / p95 70 ms;
  - the node's compute p50 56 / p95 112 ms;
  - capture -> decision p50 110 / p95 182 ms (images arrive about 30 ms after the capture).
  The Python chain took about 1.5 s.
- **CUDA path (opt-in, 2026-11-09).** `native/gsc/cuda/` puts the MSAC supports, the LM refines and the print scores on the
  GPU, batched per stage wave ("GPU proposes, CPU certifies": every discrete choice taken from a GPU number has an error bound,
  and inside it the CPU recomputes the item in FP64; every kept or published refine is recomputed on the CPU). The RNG stays on
  the CPU. `native/build.sh gsc` builds it when nvcc is present (`GATE_V2_CUDA_ARCHS`, default "87 89"; `--cuda 0` builds the CPU
  stub); `NativeChain(cuda=True)` (`_gsc_native.set_cuda(True)`; GSC_CUDA=1 until 2026-11-11) selects it. Its output is byte-identical to the CPU path's on 0200 and 0127
  (chain and TRT net), and `test_gsc_frame.py` checks it. It is slower here: chain p50 43.9 / p95 79.9 ms against the CPU's
  35.4 / 67.0 (16 latency-bound launches a picture, about 2.7 ms each; 43 % of refines fail certification and run on the CPU).
  The default stays CPU. Not yet done: one batched refine launch per picture.
- **The row-age check.** A frame's rows are published only when fresh. With the estimator's out-of-sequence fusion on
  (`--gate-map-oosm-s`, 0.15 s in the gpn preset; [Estimation](estimation.md)) fresh means at most that window after the capture:
  `gsc_oosm_ms` -1 (the default) takes the bundle's `est.settings.oosm_s`, and a value above it is refused at start. Without it:
  at most `gsc_max_age_ms` (40) after the capture, or at most `gsc_frame_slack_ms` (one frame) after the main net's row of the same
  picture arrived. Staler rows are dropped and counted (`n_stale`, `n_stale_rows`; `gsc_stats:=FILE` writes the counts and every
  frame's timings). The check drops GSC rows only; the main net's are never dropped. The fusion's own late rule stays as it is.
- **The tap.** The node resizes the detector's 960 px tap to 640 px. The batch, and the scoring, resized the 1920 px frame. On
  441 frames of 0200 this changes 34 pictures' decisions (rows 675 against 682); where the decisions agree, centres differ by
  p50 4.6 mm, p90 3.4 cm. GSC wants its own 640 px tap from the full frame (open).

- **The C++ node (2026-11-09; replaces gsc_node.py and gsc_worker.py, which are deleted).** `ros2_ws/src/aigp_nodes/src/gsc_node.cpp`
  has no Python on the per-frame path ([GSC in real time](gsc-realtime.md)):
  - the net: `native/gsc/net`, TensorRT's C++ runtime with an engine built on the device from the ONNX when the engine file
    is missing (FP16 at first; qb INT8 everywhere since 2026-11-17, `gsc_e2l_640x384.qb_int8`). The picture's INTER_AREA resize, the canvas and the decode run on the GPU, with one sync per picture. There is no
    JPEG round trip (`gsc_jpeg_q:=` puts one back).
  - the chain: `native/gsc`, with its decision layer in C++ (`gsc_chain.hpp`) and the real-time FP32 GPU solver
    (`gsc_fastpath.hpp`).
  - the node: a net thread on the newest frame, a solver thread on the newest netted frame (the net of frame n+1 overlaps the
    solve of frame n, each on its own CUDA stream), and a publisher thread that applies the fusion-input policy (it waits for
    the primary's row of the same frame) and the row-age check.
  - the fusion-input policy, `gsc_policy:=frame` (the default; 2026-11): GSC runs on every frame, in parallel with the
    primary (V3 or the main net), and its rows go to the fusion only on frames where the primary published no range-trusted
    sighting. `gsc_policy:=owner` is the earlier near-owner rule. Offline (`score_modes.sh --policy frame`) the any-gate gaps
    are the same as owner's, with one wrong row fewer in v3_gsc.

  Built by colcon where nvcc and TensorRT are: the board needs nothing; a laptop gives `-DAIGP_TRT_ROOT=DIR` (`ros2_ws/build.sh`).
  Measured on frodo 0200 in ml_gsc (live replay, laptop, the main net on its FP32 engine; `ACCEPTANCE.md` line 6):
  - Every frame is solved (1613 of 1618), against 870 of 1304 for gsc_node.py.
  - Capture -> rows p50 65-69 / p95 127-146 ms. Most of this is the wait for the main net's row of the same frame: the
    compute is p50 17 ms.
  - 95-97 % of the published rows are fused.
  - The any-gate worst gap is 1.400-1.466 s (CPU in process 1.433, gsc_node.py live 1.498).
  - 5-7 gaps over 0.25 s (in process 5, gsc_node.py live 8). The main net alone in the same live graph has 10 gaps and a
    2.10 s worst gap. Live, it delivers 1072-1284 valid fixes against 1741 in process, and that loss is where the extra gaps
    come from.
  - With the net/solver overlap and `gsc_policy:=frame`: 1631 of 1637 frames solved, worst gap 1.433 s and 5 gaps over
    0.25 s (both equal to the CPU chain in process), 97 % of the published rows fused, compute p50 16 / p95 31 ms.
- **The detector modes (2026-11-09).** `detector_mode:=v3|v3_gsc|ml_gsc` in gazebo.launch.py and replay.launch.py
  ([the runbook](../runbooks/sim-full-stack.md#the-detector-modes-2026-11-09) has the table). GSC runs beside V3 as beside the
  main net: gsc_node.py reads the primary's ranged rows off /vision/sightings whichever node published them, matching its frame
  by stamp within 1 ms (the C++ node stamps capture + cam_dt through a double). The bundle carries the worker's parameter rows
  for every detector (vision_cfg.py `worker_params`), which gsc_node.py applies. The main net runs on TensorRT in every live
  graph (learned_detector_node.py `net_runtime`); `onboard/net_engine.py build` now copies the model's own sidecar fields (the
  label convention, the measured biases) into the engine's, so an engine built at install time loads without hand edits.

**Not done.**

- There is no real racing-speed footage to check the stage's rolling shutter or blur against. The
  checks above are against exact renders only.
- The 60 fps readout is a what-if.
- The noise's shape across levels and the chroma noise are not fitted. 9009's chroma noise
  overshot and stays off.
- H.264 is not in the closed loop. That is right for the loop, because the board's detector reads
  the picture before the encoder; the packages get H.264 from `sim_run.py`.
- The lens acceptance ran through the relay's distort map at the stage's render size. That is the
  stage at rest (the GPU source map equals it to 6 x 10^-5 px), not the moving stage. The ChArUco
  check was not rerun.
- `GpuStage` does not compute `max_shift_px`; only the CPU stage does.
- With one flight per row, the on/off comparison is anecdotal. Measuring it would take several
  flights per row, with Gazebo given the GPU to itself.

## A recorded run through the graph

`replay.launch.py` (`fly.py replay CASE`) is the ROS side of [the replay driver](../testing/replay.md):
`log_replay_node` publishes the recording's FC records at their recorded times moved onto the
session clock, `vision_node` plays `camera.mkv` at its recorded capture times on the same
mapping and detects, and the rest of the graph flies. The recording's pilot arms and gives the
override through the recorded status. It is open loop and runs in real time. When the recording
ends, the link goes silent and the session is ended (`/seq/end`), as the Python replay's inputs
run out.

## Logging

The logger writes what `start_sequence.py` writes: `runs/NNNN_<name>/flight.aigplog`,
`events.txt`, `meta.json`, with the pre-roll. `meta.json` carries the verdict, the flags, the
reasons and the log's statistics; the configuration is `bundle.json` beside it. The run's
`camera.mkv` is recorded on the drone only, by the node that owns the camera (`image_source_node`,
`record_video:=true`, the default of `drone.launch.py` since 2026-12-08), with `camera_video.json`
beside it naming its first frame.

With `sink:=rosbag2` the run directory also gets `bag/`: every topic of the graph as its ROS
message (sqlite3), with the same pre-roll. It is off by default everywhere, and `drone.launch.py`
refuses it unless `bag_on_drone:=true` is given as well: measured on the laptop over one 45 s
simulated course (17,000 records), the logger node spent 2.8 s of CPU writing `flight.aigplog`
and 6.0 s writing both, and the bag was 10.1 MB beside the 2.0 MB log -- it holds every topic as
a full CDR message, the 200 Hz `/est/state` included, and the logger subscribes to each topic a
second time for the serialized form. Unmeasured on the board. `tools/ros2/bag_to_csv.py RUN/bag` writes
`csv/<topic>.csv` in `export_aigplog.py`'s format (`timestamp_ns, t_mono_s, sequence`, then the
fields), from the same messages the logger turned into records; `--all` adds every other topic,
flattened.

## The Python process on the graph (R2)

`start_sequence.py --ros-bridge on` publishes every record it logs as ROS messages too, on the
graph's topic names (`/log/records`, `/seq/events`, `/fc/imu`, `/est/state`, `/seq/cmd`,
`/est/mapgate`, ...), so Foxglove and rosbag2 see the flying Python process as they see the
nodes. It publishes only. The bridge taps `FlightLog.publish`, hands each record to a bounded
queue and returns; a thread of its own builds the messages. A full queue drops the record for
ROS and counts it; an exception ends the bridge, not the flight. Off by default, and with it off
nothing is imported.

## Verification

The Python process is held to the baseline bit for bit and still is: after everything here,
`tools/replay/run.py check` and `check --native-all` are 15 of 15 `SAME`.

A ROS run flies on the wall clock, across message seams, so `tools/ros2/compare.py` compares
behaviour with the baseline of the same command line:

| Check | What must be equal |
|---|---|
| phases | the sequence of phases |
| verdict | PREFLIGHT's checks: the same names, the same order, the same PASS / WARN / FAIL |
| events | the count of each decisive kind (`engage`, `liftoff`, `KILL`, `handback`, `map_init`, `start_pose`, `map_fixes`, `logging_started`, `logging_stopped`, `fault`, `FAIL`, `course_hold`) |
| flight | `meta.json` against the baseline's `flights.json`: engaged, handback, killed, the end reason, the land reason. The reasons are compared as text with their measured numbers masked: a wall-clock run reads `telemetry stalled 0.50 s` where the baseline reads `0.51 s` |
| schema | every topic the baseline logged is logged, with the same fields in the same order |
| timing | each phase's duration beside the baseline's: reported, not judged |

Results (2026-10-02, WSL2):

| Run | Result |
|---|---|
| The 14 fake cases, `fly.py all` | no `DIFF` in any: phases, verdict and schema `SAME` in all 14; events and flight `SAME` in 13. `course_hold` differs where the plant decides: the simulator's drone flies the course, the baseline's fake FC does not move horizontally, so the baseline's hold ends outside the fence and the simulator's resumes and finishes. Marked `plant`, not `DIFF` |
| The recorded 0185, `fly.py replay gollum_0185` | all five `SAME`, judged strictly: the same phases to the same landing (`4.0 m off the path`), the same kill when the recording ends, 22 checks. COURSE lasted 147.8 s against 147.6 s. The detector node measured all 4,942 frames; the pad's camera pitch came out +3.53 deg against +3.49 deg |
| Gazebo, `gazebo.launch.py` | flown to the end, twice running: PREFLIGHT, the start pose from gate 1 at 7.5 m (the opening's centre is 7.45 m from the camera), takeoff, the course through two gates, both counted as sighted, to its stop at s 20.3 m, the landing at the touchdown. The estimate against the simulator's truth (the bag's `/est/state` and `/sim/truth`): in COURSE horizontal median 0.09 m, largest 0.34 m, vertical within 0.07 m, yaw within 1.0 deg; the tracker's largest cross-track 0.21 and 0.44 m (0.16 m on the simulator's own sightings). Software rendering in WSL, 10 frames a second, each picture 73 ms from capture to the detector (median). Gazebo's server segfaults at shutdown here, after the run is closed |
| Gazebo on the GPU, 30 frames a second (2026-10-02, a laptop with an RTX 5070 Ti and an integrated AMD GPU) | first the profile as it was: 10 frames a second rendered on the integrated GPU (D3D12, not software), the same flight to s 20.3 m, horizontal median 0.08 m, largest 0.43 m. Then on the RTX 5070 Ti, flown twice at 30: the same flight to s 20.2 m; 28.1 and 26.7 frames a second arrived, every interval under 0.2 s, PREFLIGHT's camera check passed at 30; the detector 3-9 ms a frame. The estimate's error is **larger at 30 than at 10**, both times: horizontal median 0.10 / 0.09 m, 95th percentile 0.42 m, largest 0.64 / 0.65 m (against 0.34 m at 10 on the same GPU), the cross-track's largest 0.30 / 0.36 m (0.15 m). The largest error falls at the same point at either rate, 13.2-13.6 s into COURSE, after the nose goes to gate 3. Every rate drops 6-11 % of frames: a dropped frame is a 0.2 s gap at 10, 67 ms at 30. The segfault at shutdown remains. The cause is below the table |
| The detector's C++ frame driver | `flight_client/test_frame_driver_native.py`: 2,500 frames of 0185, 5,918 sightings, every field bit for bit against the Python detector |
| The course path in C++ | `flight_client/test_course_build_native.py`: 40 paths, largest difference 1.8e-12 (scipy's Bernstein basis against the Hermite one) |
| The bridge | a fake flight with `--ros-bridge on` and a listener beside it: all 9,590 records the session published arrived on `/log/records` (the run's file holds 9,575 of them; the rest came after it closed), and every typed topic arrived with its record's count |
| rosbag2 | `fly.py all --sink rosbag2`: 14 of 14 as above, with the bag written. For `normal`, `bag_to_csv.py`'s files against `export_aigplog.py`'s of the same run: the same headers; every record of the `.aigplog` is in the bag's CSV with equal values (9,674 of 9,675), except the logger's own `logging_started` event, which never crosses a topic; the bag holds two more records of each slow FC topic at the pre-roll's edge |
| A node killed in flight | in the simulator, 3 s into COURSE. Guidance killed: the guard's frame within `--stall-s`, `FAIL`, LAND, touchdown, the run closed; the largest descent rate 1.2 m/s. The estimator killed: guidance refuses the stale state, the guard descends, the sequencer lands and closes the run |
| `fc_link_node` | `tools/ros2/test_fc_link_node.py`: the node on a pseudo-terminal against the MSP loopback's fake FC. Every stream at its poll rate with the values decoded, the mode names and rate profile, `/cmd/sticks` as an RC frame, the throttle clamp, the stale-command neutralise, the stall guard's level frame in ANGLE and in RATE, ARM never high, nothing sent to an FC that boots armed, late replies asked for again, a dry run held at idle, and PREFLIGHT (the estimator, guidance, sequencer and logger nodes beside it) failing unusable rates or a wrong receiver map |
| `gate_detector_node`, `estimator_node` (2026-12-08) | `tools/ros2/test_vision_rows.py`: each node alone on hand-made messages. With `att_source: fc` a frame of sightings carries the FC's roll and pitch at the capture time, with `eskf` none; a partial row with NaNs is dropped and the other row of its frame is fused |
| The quadcopter (2026-10-03) | `test_quad_plant` (gtest, 8 cases, Gollum's numbers): it hovers on the stack's hover law at 23.19 V and 19 A; ANGLE settles on 0.3 x 55 deg in roll and pitch, 90 % between 0.2 and 1.0 s, overshoot under 15 %; yaw follows the rate curve; full throttle is the ceiling, level; at 11 deg nose down with the height held it reaches the V5 drag's 6.2 m/s; the pad holds it and the accelerometer reads 1 g there; a flatter pack sinks on the same throttle; through a gate's opening it passes, 1.05 m to the side it strikes the post and falls |
| Gazebo on the quadcopter, as Gollum (2026-10-03, two flights) | the course to s 20.3 m both times, the same phases, no strike; liftoff at throttle 0.22. The estimate against the truth: horizontal median 0.06 / 0.07 m, largest 0.23 / 0.25 m; cross-track largest 0.16 / 0.17 m (on the toy 0.08 / 0.10 m). The pack read 23.15-23.20 V and 18.7-19.3 A from takeoff to landing (run 0090's 23.19 V and 19 A are the plant's inputs). In HOVER the height's spread was 0.024 and 0.009 m and the drift 0.020 and 0.024 m (on the toy 0.013 and 0.012 m): four seconds, too short to set beside Gollum's own 0.03-0.07 m (runs 0155-0160). The tilt in COURSE reached 6.4 and 7.3 deg (on the toy 6.8) |

### Why the estimate is worse at 30 frames a second

Measured 2026-10-02 on the Gazebo runs above, from their bags (`/vision/sightings`,
`/est/mapgate`, `/est/state` against `/sim/truth`):

- **Flying through gate 2** (COURSE + 12.0 to 13.0 s, the true range 0.5-1.6 m) the gate fills the
  picture, and the classical cascade's near-field construction (`hsv+nf-corner-outer`,
  `gate_detector.py` "near-field regime") still publishes it, bearing-only. Those bearings are
  **25-58 deg** off the true ray to the opening's centre: the corner it builds from is not the
  one it takes it for. 42 of the 47 bearings more than 10 deg off at 30 frames a second are this
  method, 31 of them within 2 m of the gate.
- **The map fusion takes them.** A bearing's transverse sigma is 0.6 m plus the map's 0.5 m
  (`map_fusion.Noise`), and the ranged fixes on gate 3 have stopped (the last at COURSE +
  11.5-12.0 s), so the filter's own sigma grows: a 0.3-0.7 m pull passes the association. The
  near-field construction marks every one unreliable and describes it as a steering cue ("steer
  hard that way"); `map_fusion` treats every `nf-` sighting as an opening-centre bearing.
- **The rate multiplies it.** With the fix deweighting off (`--gate-map-tau-c 0`, the flown
  setting since 2026-09-18) each of them carries full weight, so the 31 of a second at 30 frames
  pull the estimate 0.60 m where the 9 at 10 pull it 0.30 m. The ranged fixes on gate 3 bring it
  back at COURSE + 13.5 s.

Every ranged sighting is as good at 30 as at 10 (4 cm median against the truth, 0.2 m 95th
percentile, at either rate). The 22 ms `cam_dt` the detector stamps a Gazebo frame with moves
them by millimetres: median 0.042-0.047 m at the stamp against 0.039-0.040 m at the render
time, the 95th percentile lower at the stamp. Two flights at 30 test the cause, one change each:

| 30 frames a second | horizontal error: median, 95th pct, largest | cross-track largest | sigma_h at gate 2 |
|---|---|---|---|
| as the profile flies (two flights) | 0.10 / 0.09, 0.42, 0.64 / 0.65 m | 0.30 / 0.36 m | 0.24-0.44 m |
| `--gate-map-tau-c 1.0` (the deweighting back on) | 0.11, 0.15, 0.20 m | 0.11 m | 0.80-0.91 m |
| the `+nf-` sightings dropped in the detector node (a patch for the test, not kept) | 0.06, 0.23, 0.24 m (at COURSE + 15.5 s, approaching gate 4) | 0.08 m | 0.26-0.36 m, and no fix at all for 0.5 s |

Not decided: whether the map fusion should refuse near-field bearings (or bearings on a gate
predicted closer than the localize filter's 2 m), or the deweighting come back. The deweighting
was turned off on replays of real flights (0081-0085), and it widens the filter's sigma through
the whole course.

### The whole course in Gazebo

From 2026-10-03 `runs/gazebo.yaml` flies the whole course, both laps, 23 gate passes, as
`runs/course.yaml` does, on the quadcopter as Gollum. reference flights of 2026-10-03 (`8a54272`),
each with a different rule for the map fusion's bearings, ended where the column says:

| The map fusion's bearings | Where it ended | Why |
|---|---|---|
| every near-field sighting refused | landed lost at s 111 m, after gate 10 | climbing to gate 9t (at 4.09 m, over 9b) the only sightings were near-field ones, and 2-6 deg good from 2-4 m; refused, the estimate dead-reckoned 0.35 m/s off and passed `--gate-map-lost-sigma` |
| every one fused (as 0185 flew, and the default) | **struck gate 9t's left post** at 0.88 m/s | the good ones brought the estimate back to 0.17 m; within 1.5 m of the gate the bad ones pulled it 0.6 m off; steered on that, the drone did not pass through and drifted into the post |
| near-field sightings refused within 2 m of any gate | **struck gate 9t's left post** at 1.14 m/s | the near-field ones were refused as meant; three `hsv+centroid` bearings, the blob's centroid, 0.9 m from the gate and 38 deg off, moved the estimate 0.7 m |
| **any bearing matched to a gate within 2 m not fused** | crossings 0-22 handed through, gate 9 on both laps; **struck gate 10's right post** at 1.43 m/s, at s 257 m of 267 | four `v2+corners+mixed` bearings on gate 10 at 2.1-2.3 m, 18 deg off, moved the estimate 0.4 m across; the accurate fixes on gate 1, 15 m ahead, did not bring it back (a cross offset that far off looks like a heading error); it passed 0.5-0.66 m off centre, where 0.48 m clears |
| the same, flown again | **the whole course**: both laps, the stop at s 274.6 m, landed, no strike. COURSE 196.6 s; the estimate against the truth: horizontal median 0.12 m, 95th percentile 0.54 m, largest 1.70 m (COURSE + 172 s); the tracker's cross-track largest 1.92 m; tilt to its 10 deg, speed to 3.2 m/s; 309 bearings held back | |
| the same, with **Gollum's calibrated camera at the 960 tap and the venue look** (2026-10-10, one flight) | the nose handed through crossings 0-10 (the nose on gate 10 at s 106.3 m); **struck gate 9b's top bar** at 1.61 m/s, at s 111.2 m, then LAND on the speed cap | the estimate drifted LOW on the descent from 9t to 9b: 0.01 m off vertically at 9t, 0.52 m entering 9b (it believed 1.55 m up, the drone was at 2.07 m; the opening's top edge is at 2.14 m). Accepted fixes on 9b in that window: 108 `hsv+partial`, 28 `v2+pnp+trusted+outer`, 5 `v2+pnp+inner`. Not looked into further |

The calibrated-camera flight's numbers, COURSE to the strike (80.0 s): the relay 29.7 frames a
second (no interval over 0.2 s, largest 102 ms); **the detector 27.2 ms a frame at the median, 57.7
at the 95th percentile** (the plain look's flights to gate 2: 10.5 / 16.4 -- the venue's backdrop
and print give it more to look at); 6,300 map rows, 4,100 accepted; **the estimate against the
truth: horizontal median 0.064 m, 95th percentile 0.304 m, largest 0.565 m; vertical median 0.013
m, largest 0.527 m**; the tracker's cross-track largest 0.312 m. Gates passed: 9 (crossings 0-8,
gate 1 to 9t), the strike on the tenth. One flight: whether the plain look's camera would have
passed 9b here is not known.

The rules in the other rows were taken out on 2026-10-25: they rest on these simulator
flights alone (one of two completed the course) and have not been checked on a real flight's
log, so the map fusion fuses every sighting, as 0185 flew. On this stack the whole course in
Gazebo is expected to strike gate 9t, as the second row did.

Every bearing the fusion matched, fused or not, over eight of those flights with the estimate
within 0.5 m of the truth, by the estimate's range to the gate it was matched to (over 10 deg off
/ all). It is Gazebo's: a rendered gate, an ideal lens.

| Method | 0-2 m | 2-3 m | 3-4 m | 4-5 m | 5-8 m | over 8 m |
|---|---|---|---|---|---|---|
| `v2+corners+mixed` (v2's two-corner centre) | 144 / 148 | 34 / 34 | 0 / 1 | 3 / 3 | 61 / 62 | 0 / 1210 |
| near-field (`+nf-`) | 223 / 361 | 0 / 82 | 14 / 55 | 7 / 85 | 0 / 39 | 0 / 7 |
| `hsv+centroid` | 29 / 29 | - | 0 / 3 | - | - | - |
| `v2+pnp+mixed` | 13 / 13 | 1 / 1 | - | - | 0 / 92 | 0 / 1 |
| `hsv+bbox-only` | 13 / 17 | 0 / 67 | 0 / 1 | - | - | - |
| `hsv+solvepnp`, `v2+pnp+trusted+*`, `hsv+chamfer` and the rest | 0 / 5 | 0 / 4 | 0 / 3 | 0 / 13 | 0 / 52 | 0 / 8715 |

So the rule is a distance on the gate a bearing is matched to, whatever made it (on the bearings
seven of these flights fused, 2 m holds back 230 of the 309 bad and 72 good). What it leaves: v2's two-corner bearings are wrong out
to 8 m, the centre of two corners being half a gate (~0.75 m) off when the corners are taken for
the wrong pair. The fusion's bearing sigma (0.6 m across the ray, and the map's 0.5 m) passes
each, and at 30 frames a second with the deweighting off they add up. **Not decided**: a longer
distance for that method, or the deweighting for bearings alone.

### Gate 9b: a finding about the flight stack

**For the owner of the flight stack; nothing here is fixed.** On the venue-look flight with Gollum's
calibrated camera (2026-10-10, the last row of the table above, bag `~/gzcourse/0001_auto` in WSL)
the drone struck gate 9b's top bar at 1.61 m/s, at s 111.2 m. What was measured, against
`/sim/truth`:

- **The estimate went low on the descent from 9t to 9b.** Vertically it was 0.01 m off at 9t
  (opening centre 4.093 m up) and 0.52 m off entering 9b: it believed 1.55 m, the drone was at
  2.07 m, and 9b's opening has its top edge at 2.14 m. Steering for the opening's centre (1.394 m)
  on that estimate left the drone's centre 7 cm under the top edge, less than the airframe's
  half height.
- **The fixes it accepted on 9b in that window**: 108 `hsv+partial`, 28 `v2+pnp+trusted+outer`, 5
  `v2+pnp+inner` (of 141). The classical cascade's partial-gate fits dominate: from the descent
  9b is seen cut off by the bottom of the picture or by 9t's stand, which is what `hsv+partial`
  fits.
- Horizontally the estimate stayed good (0.064 m median, 0.304 m at the 95th percentile, 0.565 m
  largest over the flight), so this is a vertical error on one stretch, not a lost track.

**What is not established**: that the `hsv+partial` fixes are the ones that carried the estimate
down. The attribution above is by count of what was accepted, not a per-fix error against the
truth; that comparison (each fix's implied camera height against `/sim/truth`) was not made. Nor
is it known whether the same happens on the real course: 0185 descended 9t to 9b without a
strike, and this is one sim flight. Candidate readings for whoever takes it up: a partial fit's
range, biased short or long on a cut-off gate, read as height through the steep elevation angle
of the descent; or the 9t/9b association (2.7 m apart on one axis, the same ambiguity that kept
the crossing counter at 8 above).

!!! warning "Not verified"
    - **Nothing here has flown a drone.** There is no board, no FC and no Argus camera.
      `fc_link_node` has run only against the fake FC on a pseudo-terminal; the `gst` image
      source compiles and has not run; `drone.launch.py` is untested.
    - **Timing under load on the Jetson.** The one-tick latency and the callback groups were
      exercised on a laptop.
    - **GATE_HOLD** is not in the graph: the single gate's anchor is Python. The sequencer node
      lands instead of entering it. The detector node refuses a bundle without `--gate-map`.
    - **The run's video on hardware.** `drone.launch.py` records `camera.mkv` since 2026-12-08, with the log's
      10 s before the arm. No Jetson has written one yet.
    - **The quadcopter is fitted to Gollum only where its PQ1 flights measured something**
      (`tools/ros2/plant/gollum.yaml`, the `nominal` set, the default since 2026-10-14 evening;
      `--sim-plant legacy` is the set before it). Measured: the FC gains (the dump), the hover
      throttle, the battery (its fast resistance 0.061 ohm and the current at 1 g, 16.7 A), the
      linear drag at <= 2.5 m/s, the body-z drag (0.40 /s), the ANGLE loop's lag, and the
      motor's thrust exponent: 2.0 against the ESC's command (U[1.9, 2.1]), from Gollum's eight
      piloted flights read through Betaflight's whole throttle path (`tools/sysid/fit_thrust_chain.py`:
      an apparent 1.79, 1.77-1.84, over 0.55-1.47 g, which the plant with the pack's measured sag
      returns at 2.0; the autonomous runs' closed loop cannot set it). The mass, inertia, arm,
      the rotors' yaw torque, the thrust ceiling, the body's quadratic drag and the prop circle
      are literature or physics priors, each with a range in the file's `distribution`; no
      weigh-in or thrust stand exists, and nothing measures thrust beyond 1.5 g. The
      stick-to-thrust map's best single power is 1.52 over 0.7-2.2 g (no sag), not the stack's
      thrust map (2): the controller is handed the plant's hover throttle, not its thrust map.
      At 1.52 the timed law completes rung 1 (33.70 s, +0.171 m). At the motor's former prior
      1.9 the map was 1.41 and the profile's exponent 2 struck gate 3; 2 has not been flown
      against the measured set.
    - **Frame pipelining.** The detector node runs each frame synchronously; the flown
      `DET_V2_PIPELINE` hand-off is not used. Per frame the output is the same.
    - **The near-field bearings in the map fusion** (above): whether 0185's fusion took them
      too. Its `flight.aigplog` answers it: the `mapgate` records name each accepted fix's
      method.
    - **`use_sim_time`.** The session clock honours it; no run used it.
