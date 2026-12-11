# Sulimo

**Sulimo** is an open-source autonomous drone racing stack built on ROS 2 Humble, C++17, TensorRT, and Betaflight 4.4.3. It flies a 6S racing quadcopter autonomously from takeoff through a multi-gate race course and back to landing using only a monocular camera, an onboard IMU, and a gate map—with **zero external motion capture**.

At the **2026 AI Grand Prix Finals**, Sulimo recorded a **23.92 s official two-lap race** (**11.90 s/lap**, **5th place overall**) using onboard SE(3) + tilt-prioritized SO(3) rate control and TensorRT perception on a Jetson Orin NX.

!!! info "Zero environment variables"
    No code, script, launch file, or tool in Sulimo reads or sets shell environment variables (`tools/test_no_environment.py`). Every run setting lives in a committed YAML file, CLI flag, ROS parameter, or gitignored `local.yaml`. See [Contributing](contributing.md).

---

## Sim-to-Real Parity

[![Sim-to-Real FPV comparison with West Balcony whole-course overview](assets/sim_vs_real_balcony_preview.gif)](https://github.com/AIofSauron/sulimo/releases/download/media-v1/race15_sim_vs_real_balcony_1x_audio.mp4)

*Top-left: Gazebo Harmonic + Betaflight 4.4.3 Lockstep SITL (25° calibrated) | Top-right: Real onboard FPV (`gimli`, `race15_25`) | Bottom: West Balcony whole-course overview.*
**[Watch the full 1920×1216 30 fps video with audio (.mp4)](https://github.com/AIofSauron/sulimo/releases/download/media-v1/race15_sim_vs_real_balcony_1x_audio.mp4)**

---

## Start Here

| Goal | Recommended Guide |
|---|---|
| Install dependencies (Ubuntu 22.04 native or WSL2) and build | [Setup](getting-started/setup.md) -> [First run](getting-started/first-run.md) |
| Fly your first simulated race in Gazebo (CPU-only `v3` or GPU `ml_gsc`) | [Tutorial 1: Running Your First Simulated Race](tutorials/first-simulated-race.md) |
| Onboard and tune a new airframe | [Tutorial 2: Adding and Tuning a New Drone](tutorials/add-and-tune-drone.md) |
| Change controller, detector, or estimator settings safely | [Tutorial 3: Changing Parameters](tutorials/changing-parameters.md) |
| Generate custom minimum-snap trajectories & heading tables | [Tutorial 4: Generating Custom Trajectories](tutorials/custom-trajectories.md) |
| Calibrate IMU, camera intrinsics, mount tilt & hover throttle on real hardware | [Tutorial 5: Calibrating a Real Quadcopter](tutorials/calibrating-quadcopter.md) |
| Inspect flight logs, plots, detection overlays & sim scorers | [Tutorial 6: Reading and Analyzing Flight Logs](tutorials/analyzing-flight-logs.md) |
| Understand the flight stack architecture | [Architecture overview](architecture/overview.md), [Control](architecture/control.md), [Estimation](architecture/estimation.md), [Vision](architecture/vision.md) |
| Look up every parameter, option, or ROS node | [params.yaml reference](configuration/params-reference.md), [autonomy.yaml reference](configuration/autonomy-reference.md), [Nodes](reference/nodes.md) |
| Run unit tests, Gate SLAM, and CI checks | [Running the tests](testing/running-tests.md), [Test inventory](testing/test-inventory.md) |

---

## Key Subsystems

- **Perception (`ml_gsc` & `v3`):** Combined TensorRT FP16 main gate-corner detector + INT8 QAT out-of-frame Gate Segment Classifier (`ml_gsc_node`), alongside a CPU-friendly classical C++ detector (`v3` via `vision_node`) that needs no GPU or model weights. See [The detectors](detectors.md) and [Get the models](runbooks/get-the-models.md).
- **State Estimation:** 15-state Error-State Kalman Filter (`native/eskf/`) fusing 200+ Hz Betaflight IMU data with view-correlated gate-map updates and close-range GSC partial measurements. See [Estimation](architecture/estimation.md).
- **Control & Trajectory Planning:** Minimum-snap trajectory generation with tilt-aware camera heading (`tools/traj/make_tilt_tables.py`) tracked by an SE(3) + tilt-prioritized SO(3) geometric controller driving Betaflight `RATE` mode over 460.8 kbaud MSP. See [Control](architecture/control.md) and [SE(3) limits](configuration/se3-limits.md).
- **Course Mapping (Gate SLAM):** Hand-carried walk-through mapping (`./walk-course`) that solves 3D gate poses and builds a SHA-256-locked `courses/<name>/` package. See [Walk the course](runbooks/walk-the-course.md).
- **Closed-Loop Simulation:** Gazebo Harmonic + Betaflight 4.4.3 Lockstep SITL with a first-principles quadcopter plant and automated gate, tracking, estimator, and latency scorers. See [The full stack in the simulator](runbooks/sim-full-stack.md).

---

## Reference Airframes

Sanitized calibration records and reference Betaflight configurations for the competition fleet live under `calibration/` and `onboard/fc_config/`:

| Drone | Role & Reference Notes | Page |
|---|---|---|
| `gollum` | Default Gazebo SITL airframe & PQ1 benchmark reference (run `0185`) | [gollum](drones/gollum.md) |
| `gimli` | 25° RATE competition airframe (1000 deg/s rates, `acc_lpf_hz` 25, AIRMODE off) | [gimli](drones/gimli.md) |
| `legolas` | 15° RATE venue reference airframe (two-lap `pq1_walked_frodo_0212` flights) | [legolas](drones/legolas.md) |
| `gandalf` | 25° RATE Finals airframe (two-lap `race16_25` & `hybrid15_25` flights) | [gandalf](drones/gandalf.md) |
| `frodo` | High-rate RATE reference & venue course-walk airframe | [frodo](drones/frodo.md) |
| `bilbo` | Early IMU & camera calibration reference | [bilbo](drones/bilbo.md) |

---

## Team — AI of Sauron

<p align="center">
  <img src="assets/team_roster_4x5.png" alt="Team AI of Sauron — 5th Place (23.92 s) at the 2026 AI Grand Prix Finals: Brian Epstein, Jack Corbin, Alex Gross, Sidney Wise, Neel Shah" width="540">
</p>

---

## Documentation Conventions

- Pages marked **Generated** are produced by `tools/gen_docs.py` from source files (`flight_client/params.yaml`, `onboard/autonomy.yaml`, `test_*.py`) and must not be hand-edited.
- Paths are relative to the repository root (`onboard/` maps to `~/target` on a Jetson board).
- See [Contributing](contributing.md) for how to build, preview, and test documentation changes.
