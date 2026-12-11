# The Full Stack in the Simulator

Sulimo runs the **exact same ROS 2 Humble C++ flight graph** (`estimator_node`, `guidance_node`, `sequencer_node`, `fc_link_node`, `ml_gsc_node` / `vision_node`, `logger_node`) in closed-loop **Gazebo Harmonic + Betaflight 4.4.3 Lockstep SITL** simulation as it flies on physical Jetson Orin NX race quads.

For a beginner-friendly walkthrough, see [Tutorial 1: Running Your First Simulated Race](../tutorials/first-simulated-race.md).

---

## What It Flies

| Subsystem | Implementation | Source |
|---|---|---|
| Controller | SE(3) + tilt-prioritized SO(3) geometric tracker on minimum-snap tables | `native/control/traj/`, `guidance_node.cpp` |
| Flight Controller | Betaflight 4.4.3 Lockstep SITL configured from `onboard/fc_config/` in RATE mode | `tools/betaflight/build_sitl.sh`, `sitl_setup.py` |
| Quadcopter Plant | First-principles rigid-body + motor + aerodynamic drag + IMU model | `tools/ros2/plant/gollum_plant.yaml`, `native/sim/` |
| World & Rendering | Gazebo Harmonic venue world (headless by default; optional GUI) | `ros2_ws/src/aigp_nodes/launch/gazebo.launch.py` |
| Camera Stage | Optional CUDA lens distortion, motion blur, rolling shutter & sensor noise (`stage: true`) | `native/sim_camera/`, `tools/ros2/camera_stage.py` |
| Perception | Classical `v3` on CPU (zero GPU) or TensorRT `ml_gsc` (main net + INT8 GSC) | `vision_node.cpp`, `ml_gsc_node.cpp` |
| State Estimation | 15-state ESKF + view-correlated gate-map fusion + partial GSC updates | `native/eskf/`, `estimator_node.cpp` |

---

## Running Scenarios

Every simulation is a declarative YAML scenario under `sim/scenarios/` executed by `tools/scenario.py` (works on native Ubuntu 22.04 and WSL2; reads machine paths from `local.yaml` with zero environment variables):

### CPU-Only (No NVIDIA GPU / CUDA / TensorRT)

```bash
# One-time setup (builds Betaflight lockstep SITL, CPU native modules, CPU ROS 2 workspace)
python3 tools/scenario.py scenarios/setup_sim_cpu.yaml

# Run the CPU-only classical V3 closed-loop race (0 deg camera, ~57 s/lap)
python3 tools/scenario.py sim/scenarios/course_gazebo_v3_cpu.yaml
```

### GPU TensorRT (`ml_gsc` + Camera Realism Stage)

```bash
# One-time setup (builds Betaflight SITL, CUDA native modules, full GPU ROS 2 workspace)
python3 tools/scenario.py scenarios/setup_sim.yaml

# Day-one 0 deg lap60 race with ml_gsc and camera realism stage
python3 tools/scenario.py sim/scenarios/course_gazebo_tilt00_lap60.yaml

# High-speed 25 deg venue course race (race16 / race15)
python3 tools/scenario.py sim/scenarios/course_gazebo_tilt25_race16.yaml

# Multi-run Monte Carlo batch
python3 tools/scenario.py sim/scenarios/course_gazebo_tilt00_lap60.yaml --repeat 10
```

### Scenario Keys You Can Customize

Copy any file in `sim/scenarios/` and adjust its keys:

- `sim.lockstep`: `true` (deterministic lockstep clock with Betaflight SITL) or `false` (real-time SITL).
- `sim.rtf`: maximum lockstep real-time factor (e.g., `0.5` for stable camera rendering under load).
- `sim.stage`: `true` (CUDA camera realism stage: blur, rolling shutter, sensor noise) or `false` (ideal rendered pinhole—no CUDA needed).
- `sim.plant_file`: quadcopter plant YAML (default `tools/ros2/plant/gollum_plant.yaml`).
- `sim.world_map`: optional walked course map JSON (for example `courses/pq1_walked_frodo_0212/course_map.json`).
- `sim.launch`: extra ROS 2 launch arguments (`detector_mode`, `v3_cuda`, `frame_deadline_ms`, `disturbance`, `gui`, etc.).
- `params`: per-scenario overrides of `flight_client/params.yaml` keys.

---

### The detector modes {#the-detector-modes-2026-11-09}

A single launch argument (`detector_mode:=...`) selects the perception nodes and matching fusion options in `gazebo.launch.py`, `replay.launch.py`, and `drone.launch.py`:

| `detector_mode:=` | Perception Nodes | Injected Bundle Options | GPU Required? |
|---|---|---|---|
| `v3` | `vision_node` (classical C++ V3) | `--gate-detector V3 --gate-map-preset none` | **No** (set `v3_cuda:=false` for CPU-only) |
| `v3_gsc` | `vision_node` + `gsc_node` | `--gate-detector V3 --gate-map-preset gpn` | Yes (TensorRT INT8 GSC) |
| `ml_gsc` | `ml_gsc_node` (combined main net + GSC; `ml_gsc_combined:=false` splits them) | `--run-config runs/detector/ml_main_net.yaml` (`learned`, `gpn`) | Yes (TensorRT FP16 + INT8) |
| `ml` | `ml_vision_node` (main net only, no GSC) | `--run-config runs/detector/ml_main_net.yaml` (`learned`, `gpn`) | Yes (TensorRT FP16) |
| `v1pv2_gsc` | `vision_node` (`V1pV2`) + `gsc_node` | `--gate-detector V1pV2 --gate-map-preset gpn` | Yes (TensorRT INT8 GSC) |

- TensorRT engines are built locally per GPU and TensorRT version with `onboard/net_engine.py build` ([Get the models](get-the-models.md)).
- `detector_mode:=none` lets you configure `detector:=` and `gsc:=` manually.

---

## Automated Scorers

Each scenario's `score:` list runs post-flight analysis scripts from `sim/tools/` and records pass/fail metrics in `summary.json`:

| Scorer | Script | What It Measures |
|---|---|---|
| `gates` | `sim/tools/gates.py` | Forward crossings, inside/outside count, minimum clearance margin (m) |
| `track` | `sim/tools/track.py` | 3D RMS, p95, and max tracking error against the SE(3) table |
| `freeze` | `sim/tools/freeze.py` | SITL stalls >= 10 ms (0 under lockstep) |
| `seq_check` | `sim/tools/seq_check.py` | Phase sequence order, ACRO check, COURSE entry error <= 0.3 m, clean LAND |
| `link` | `sim/tools/link.py` | IMU rate >= 190 Hz, MSP RTT p99 < 10 ms, RC stick latency < 60 ms |
| `fixes` | `sim/tools/fixes.py` | Ray bearing error, range error, capture-age accuracy |
| `esterr` | `sim/tools/esterr.py` | Near-gate horizontal estimation p95 error (within 2 m of gates) |
| `clocks` | `sim/tools/clocks.py` | Log vs. ground-truth clock alignment (within 5 ms) |
| `timing` | `sim/tools/timing.py` | End-to-end perception-to-control latency budget ([Timing](../architecture/timing.md)) |

Additional offline checks: `sim/tools/valid_gaps.py RUN --root DIR` (blind-gap analysis), `tools/betaflight/rate_check.py`, `tools/ros2/world_check.py`, and the `aigp_core` C++ gtests (`test_guidance_se3`, `test_quad_plant`).

---

## Next

- Walk through a complete simulation run step by step in [Tutorial 1: Running Your First Simulated Race](../tutorials/first-simulated-race.md).
- Tune airframe parameters or generate new trajectories in [Tutorial 3: Changing Parameters](../tutorials/changing-parameters.md) and [Tutorial 4: Generating Custom Trajectories](../tutorials/custom-trajectories.md).
- Compare simulated trajectories with real flights in [Tutorial 6: Reading and Analyzing Flight Logs](../tutorials/analyzing-flight-logs.md) and [After each fast flight](after-each-fast-flight.md).
