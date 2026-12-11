---
description: System architecture of Sulimo's ROS 2 Humble C++17 autonomous drone racing stack: 6-node flight graph, 15-state ESKF, SE(3) control, Betaflight MSP, and NED/FRD frames.
---

# Architecture Overview

Sulimo runs as a deterministic **ROS 2 Humble C++17 flight graph** (`ros2_ws/`), backed by shared header/library code in `native/`. Every live flight and Gazebo simulation runs 100% C++ on the real-time loop—there is no Python on the live control or estimation path.

A human safety pilot always retains hardware RC **ARM/DISARM** and **MSP OVERRIDE** switches; Sulimo never arms motors on its own.

---

## The Live ROS 2 Flight Graph

```mermaid
flowchart LR
    fc["fc_link_node<br/>MSP serial / SITL"] -- "IMU, attitude, battery" --> est
    cam["ml_gsc_node / vision_node<br/>Camera + Gate Detector"] -- "sightings" --> est["estimator_node<br/>15-state ESKF + Map Fusion"]
    est -- "state estimate" --> guid["guidance_node<br/>SE(3) + SO(3) Tracker"]
    seq["sequencer_node<br/>PREFLIGHT to LAND"] --> guid
    guid -- "RATE sticks" --> fc
    fc --> FC["Betaflight 4.4.3 FC<br/>RATE mode"]
    pilot(["Human Pilot<br/>ARM & OVERRIDE"]) --> FC
    log["logger_node<br/>flight.aigplog"]
```

| Node | Responsibility | Deep Dive |
|---|---|---|
| **`fc_link_node`** | Talks to Betaflight 4.4.3 over 460.8 kbaud MSP (or TCP in SITL): polls 200+ Hz IMU/battery/status and streams clamped RATE stick commands with stale-command leveling. | [The FC link](fc-link.md) |
| **`ml_gsc_node`** / **`vision_node`** | Captures camera frames (Argus/GStreamer on Jetson, or Gazebo transport in sim) and publishes gate sightings. Default GPU mode is `ml_gsc` (FP16 main net + INT8 GSC); CPU mode is `v3`. | [Choosing a Detector](../detectors.md), [Vision](vision.md) |
| **`estimator_node`** | 15-state Error-State Kalman Filter + view-correlated gate-map fusion. Propagates at 200+ Hz on IMU and rewinds up to `0.22 s` to fuse every camera sighting at its exact capture timestamp. | [Estimation](estimation.md) |
| **`guidance_node`** | Tracks time-parameterized minimum-snap trajectory tables using an SE(3) position controller and tilt-prioritized SO(3) body-rate controller outputting Betaflight RATE sticks. | [Control](control.md), [Mapping & guidance](mapping-guidance.md) |
| **`sequencer_node`** | Runs preflight checks, pad camera-tilt verification, geofence/attitude watchdogs, and the mission state machine (`PREFLIGHT → WAIT_ARM → TAKEOFF → HOVER → COURSE → LAND`). | [Flight sequence](flight-sequence.md) |
| **`logger_node`** | Writes lossless binary telemetry (`flight.aigplog`) alongside the exact resolved configuration (`bundle.json`, `resolved_run.json`) for deterministic replay. | [Logging](logging.md) |

---

## Single-Source Configuration Bundles

No C++ node reads YAML layers or shell environment variables at runtime. Before launching nodes, `tools/ros2/bundle.py` resolves all configuration layers (code defaults → `onboard/autonomy.yaml` → flight profile → planned run file → CLI overrides) into one typed `bundle.json` and records full provenance in `resolved_run.json`.

See [Configuration layers](../configuration/layers.md) and [Nodes reference](../reference/nodes.md).

---

## Coordinate Frames & Units

- **World frame (NED):** `+x` North (along Gate 1's through-axis from the start pad), `+y` East, `+z` Down (altitude `1.5 m` above floor is `z = -1.5 m`). Spawn yaw is `0°` facing North.
- **Body frame (FRD):** `+x` Forward, `+y` Right, `+z` Down. Betaflight's board frame (`+x` forward, `+y` left, `+z` up) is mapped via `--imu-axes x,-y,-z`.
- **IMU scaling:** Betaflight MSP reports accelerometer at `512 counts/g` and gyro at `16.4 counts/(deg/s)`.
- **RC channels:** `MSP_SET_RAW_RC` uses receiver channel order (`AETR` with `map AETR1234`).

---

## Offline Course Mapping (Gate SLAM)

To map a physical race course without surveying equipment, carry the drone through the gates (`./walk-course`) and solve 3D gate positions and orientations with `tools/slam/gate_slam.py`. The solver builds a SHA-256-verified `courses/<name>/` package ready for trajectory generation. See [Course mapping (SLAM)](course-mapping.md) and [Walk the course](../runbooks/walk-the-course.md).

---

## Directory Map

| Directory | Contents |
|---|---|
| `ros2_ws/` | ROS 2 Humble packages (`aigp_msgs`, `aigp_core`, `aigp_nodes`), launch files, and dependency/build scripts |
| `native/` | Shared C++17 flight libraries (`eskf`, `control`, `detector*`, `gate_net`, `gsc`, `fc_link`, `sequencer`, `sim`) + vendored Eigen 3.4.0 & pybind11 2.13.6 |
| `courses/` | SHA-256-verified course maps, spline knots, and reference SE(3) trajectory tables |
| `runs/` | Flight profiles (`course.yaml`, `gazebo_se3.yaml`) and planned run templates (`runs/planned/`) |
| `calibration/` | Per-airframe camera intrinsics and IMU calibration records |
| `onboard/` | Airframe config (`autonomy.yaml`), Betaflight dumps (`fc_config/`), MSP utilities, and Jetson provisioning scripts |
| `sim/` & `scenarios/` | Gazebo + Betaflight SITL scenarios, automated flight scorers (`sim/tools/`), and setup/test scenarios |
| `tools/` | `scenario.py`, `check_fast.py`, `gen_docs.py`, Gate SLAM (`tools/slam/`), trajectory planner (`tools/traj/`), and flight analysis scripts |
| `flight_client/` | Parameter defaults (`params.yaml`), configuration helpers, and legacy Python parity reference modules |

!!! note "Legacy Python Reference Twin"
    `onboard/start_sequence.py` and the pure-Python estimator/controller implementations in `flight_client/` are retained solely as test references to verify C++ parity (`onboard/test_seq_native.py`) and offline replay baselines. All real flights and Gazebo runs execute the C++ ROS 2 graph.
