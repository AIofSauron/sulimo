---
description: Open-source autonomous drone racing stack built with ROS 2 Humble, C++17, 15-state ESKF, SE(3) control, Gate SLAM, TensorRT/CPU vision, and Gazebo + Betaflight SITL.
---

# Sulimo

<div class="sulimo-hero-brand" markdown>
<img src="assets/logo-light.svg" alt="Sulimo logo" class="sulimo-logo-light">
<img src="assets/logo.svg" alt="Sulimo logo" class="sulimo-logo-dark">
<div>
<strong>Sulimo</strong> is an open-source autonomous drone racing stack built on <strong>ROS 2 Humble</strong>, <strong>C++17</strong>, <strong>TensorRT</strong>, and <strong>Betaflight 4.4.3</strong>. It flies a 6S racing quadcopter autonomously from takeoff through a multi-gate race course and back to landing using only a monocular camera, an onboard IMU, and a gate map—with <strong>zero external motion capture</strong>.
</div>
</div>

At the **2026 AI Grand Prix Finals**, Sulimo recorded a **23.92 s official two-lap race** (**11.90 s/lap**, **5th place overall**) flying SE(3) + tilt-prioritized SO(3) rate control and onboard TensorRT perception on a Jetson Orin NX.

<div class="grid cards" markdown>

-   **New to Sulimo? Start in Simulation**

    ---

    Fly a full 2-lap autonomous race on your laptop in Gazebo Harmonic + Betaflight 4.4.3 Lockstep SITL — no physical drone or NVIDIA GPU required.

    - [Setup & Installation](getting-started/setup.md)
    - [Tutorial 1: Running Your First Simulated Race](tutorials/first-simulated-race.md)
    - [All Tutorials (Beginner → Hardware)](tutorials/index.md)

-   **Engineers & Researchers: Jump to Depth**

    ---

    Go straight to the ROS 2 C++ flight graph, 15-state ESKF, SE(3) control limits, generated parameter references, and 2026 Finals empirical logs.

    - [Architecture & Concepts](architecture/index.md) · [ROS 2 Nodes](reference/nodes.md)
    - [Configuration, Tuning & Generated Reference](configuration/index.md)
    - [Glossary & Notation](glossary.md) · [Competition Fleet & Research Notes](history/index.md)

</div>

---

## How Sulimo Works in 30 Seconds

1. **See the gates:** A monocular camera feeds either a GPU TensorRT detector (`ml_gsc`, default for real flights) or a zero-GPU classical C++ detector (`v3`, great for CPU-only simulation).
2. **Know where the drone is:** A 15-state Error-State Kalman Filter (`estimator_node`) fuses 200+ Hz Betaflight IMU data with gate sightings against a known gate map—rewinding time to match exact frame capture timestamps.
3. **Fly the racing line:** An SE(3) geometric controller (`guidance_node`) tracks a precomputed minimum-snap trajectory CSV and sends body-rate + throttle stick commands to Betaflight `RATE` mode over MSP.
4. **Test everything in simulation first:** The exact same C++ flight graph runs against **Gazebo Harmonic + Betaflight 4.4.3 Lockstep SITL** (or a fast headless physics mode with no Gazebo) and scores every run automatically.

!!! info "Zero environment variables"
    No code, script, launch file, or tool in Sulimo reads or sets shell environment variables (`tools/test_no_environment.py`). Every setting lives in a committed YAML file, CLI flag, ROS parameter, or gitignored `local.yaml`.

---

## Sim-to-Real Parity

[![Sim-to-Real FPV comparison with West Balcony whole-course overview](assets/sim_vs_real_balcony_preview.gif)](https://github.com/AIofSauron/sulimo/releases/download/v1.0.0/race15_sim_vs_real_balcony_1x_audio.mp4)

*Top-left: Gazebo Harmonic + Betaflight 4.4.3 Lockstep SITL (25° calibrated) | Top-right: Real onboard FPV (`gimli`, `race15_25`) | Bottom: West Balcony whole-course overview.*
**[Watch the full 1920×1216 30 fps video with audio (.mp4)](https://github.com/AIofSauron/sulimo/releases/download/v1.0.0/race15_sim_vs_real_balcony_1x_audio.mp4)**

---

## Quick Simulation Launch

=== "CPU-Only (No GPU / CUDA)"

    ```bash
    # One-time setup (Ubuntu 22.04 / WSL2, after ros2_ws/install_deps.sh)
    python3 tools/scenario.py scenarios/setup_sim_cpu.yaml

    # Fly a complete 2-lap race with the classical V3 detector
    python3 tools/scenario.py sim/scenarios/course_gazebo_v3_cpu.yaml
    ```

=== "GPU TensorRT (`ml_gsc`)"

    ```bash
    # Install ONNX weights, build TensorRT engines, and build GPU workspace
    bash tools/fetch_models.sh
    python3 onboard/net_engine.py build models/learned/sim90_exposure_wide_epoch_1_head_only.l0.top64.dcccpu.onnx --decode rtmo_dcc_cpu
    python3 onboard/net_engine.py build models/learned/gsc_e2l_640x384.qb_int8.onnx --precision int8 --decode none
    python3 tools/scenario.py scenarios/setup_sim.yaml

    # Fly the day-one competition profile in Gazebo
    python3 tools/scenario.py sim/scenarios/course_gazebo_tilt00_lap60.yaml
    ```

---

## Choose Your Path

### 1. Try Sulimo on Your Laptop (No Drone or GPU Required)

| Step | Guide |
|---|---|
| Install Python, C++, ROS 2 Humble, and Gazebo Harmonic | [Setup](getting-started/setup.md) → [First Run](getting-started/first-run.md) |
| Fly your first 2-lap simulated race (CPU-only `v3` or GPU `ml_gsc`) | [Tutorial 1: Running Your First Simulated Race](tutorials/first-simulated-race.md) |
| Plot 3D flight paths, inspect `summary.json`, and debug logs | [Tutorial 7: Reading and Analyzing Flight Logs](tutorials/analyzing-flight-logs.md) |

### 2. Build Your Own Drones, Tracks, Trajectories & Experiments

| Goal | Guide |
|---|---|
| Design a brand-new race track from scratch, fly custom CSV planners, record datasets, or plug in your own ROS 2 node | [Tutorial 5: Custom Tracks, Worlds & Sim Experiments](tutorials/custom-tracks-and-sim.md) |
| Model a new custom quadcopter (5", 7", 10", custom lens/inertia) in Gazebo—or onboard a physical quad | [Tutorial 2: Adding and Tuning a New Drone](tutorials/add-and-tune-drone.md) |
| Generate custom minimum-snap trajectories and camera-tilt heading plans | [Tutorial 4: Generating Custom Trajectories](tutorials/custom-trajectories.md) |
| Safely edit controller, estimator, detector, and node parameters | [Tutorial 3: Changing Parameters](tutorials/changing-parameters.md) |

### 3. Deploy to Real Hardware (Jetson Orin NX + Betaflight 4.4.3)

| Goal | Guide |
|---|---|
| Calibrate 6-side accelerometer, static gyro drift, ChArUco camera intrinsics, mount tilt & hover throttle | [Tutorial 6: Calibrating a Real Quadcopter](tutorials/calibrating-quadcopter.md) |
| Map a new physical course by walking it with the drone (Gate SLAM) | [Walk the course](runbooks/walk-the-course.md) |
| Run preflight checks and fly safely props-off → props-on | [Deploy and fly](runbooks/deploy-and-fly.md), [Flight test procedure](runbooks/flight-test.md) |
| Set up a PC-to-drone Wi-Fi → Fast SBUS control link (bench & indoor lab testing) | [ESP8285 Wi-Fi to Fast SBUS Bridge](runbooks/esp8285-wifi-sbus-bridge.md) |

---

## Reference Fleet

Sanitized calibration records and reference Betaflight configurations for the competition fleet live under `calibration/` and `onboard/fc_config/`:

| Drone | Role & Reference Notes | Page |
|---|---|---|
| `gollum` | Default Gazebo SITL airframe & benchmark reference | [gollum](drones/gollum.md) |
| `gimli` | 25° RATE competition airframe (`1000 deg/s` rates, `acc_lpf_hz` 25, AIRMODE off) | [gimli](drones/gimli.md) |
| `legolas` | 15° RATE venue reference airframe | [legolas](drones/legolas.md) |
| `gandalf` | 25° RATE Finals airframe (`23.92 s` official two-lap race) | [gandalf](drones/gandalf.md) |
| `frodo` | High-rate RATE reference & venue course-walk airframe | [frodo](drones/frodo.md) |
| `bilbo` | Early IMU & camera calibration reference | [bilbo](drones/bilbo.md) |

---

## Team — AI of Sauron

<p align="center">
  <img src="assets/team_roster_4x5.png" alt="Team AI of Sauron — 5th Place (23.92 s) at the 2026 AI Grand Prix Finals: Brian Epstein, Johnathan (Jack) Corbin, Alex Gross, Sidney Wise, Neel Shah" width="540">
</p>

<p align="center">
  <a href="https://www.linkedin.com/in/br-epstein/">Brian Epstein</a> &nbsp;·&nbsp;
  <a href="https://www.linkedin.com/in/johnathan-corbin-058077147/">Johnathan (Jack) Corbin</a> &nbsp;·&nbsp;
  <a href="https://www.linkedin.com/in/alexander-gross-8237a6185/">Alex Gross</a> &nbsp;·&nbsp;
  <a href="https://www.linkedin.com/in/sidney-wise-0a939099/">Sidney Wise</a> &nbsp;·&nbsp;
  <a href="https://www.linkedin.com/in/neelshah8/">Neel Shah</a>
</p>

---

## How to Cite

If you use Sulimo in your research, coursework, or autonomous drone racing projects, please cite it using the BibTeX below (matching [`CITATION.cff`](https://github.com/AIofSauron/sulimo/blob/main/CITATION.cff)):

```bibtex
@software{sulimo2026,
  author  = {Corbin, Johnathan (Jack) and Epstein, Brian and Gross, Alex and Shah, Neel and Wise, Sidney},
  title   = {{Sulimo: Open-Source Autonomous Drone Racing Stack}},
  version = {1.0.0},
  year    = {2026},
  month   = dec,
  url     = {https://github.com/AIofSauron/sulimo}
}
```

---

## Documentation Notes

- Pages marked **Generated** (`params-reference.md`, `autonomy-reference.md`, `test-inventory.md`) are produced by `tools/gen_docs.py` and checked in CI.
- Paths are relative to the repository root (`onboard/` syncs to `~/target` on a Jetson board).
- See [Contributing](contributing.md) to preview or edit these docs locally (`mkdocs serve`).
