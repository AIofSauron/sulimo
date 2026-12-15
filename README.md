<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/logo-light.svg">
    <img src="docs/assets/logo-light.svg" alt="Sulimo logo" width="110">
  </picture>
</p>

<h1 align="center">Sulimo</h1>

<p align="center">
  <a href="https://github.com/AIofSauron/sulimo/actions/workflows/ci.yml"><img src="https://github.com/AIofSauron/sulimo/actions/workflows/ci.yml/badge.svg" alt="Sulimo CI"></a>
  <a href="https://aiofsauron.github.io/sulimo/"><img src="https://img.shields.io/badge/docs-aiofsauron.github.io%2Fsulimo-indigo" alt="Docs"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-PolyForm--Noncommercial--1.0.0-blue.svg" alt="License: PolyForm Noncommercial 1.0.0"></a>
  <a href="https://docs.ros.org/en/humble/"><img src="https://img.shields.io/badge/ROS%202-Humble-22314E" alt="ROS 2 Humble"></a>
  <a href="native/"><img src="https://img.shields.io/badge/C%2B%2B-17-00599C" alt="C++17"></a>
  <a href="docs/tutorials/first-simulated-race.md"><img src="https://img.shields.io/badge/Sim-Gazebo%20Harmonic%20%2B%20Betaflight%20SITL-orange" alt="Gazebo Harmonic"></a>
</p>

**Sulimo** is an open-source autonomous drone racing stack built on ROS 2 Humble, C++17, TensorRT, and Betaflight 4.4.3. It flies a 6S racing quadcopter autonomously from takeoff through a multi-gate race course and back to landing using only a monocular camera, an onboard IMU, and a gate map—with **zero external motion capture**.

At the **2026 AI Grand Prix Finals**, Sulimo recorded a **23.92 s official two-lap race** (**11.90 s/lap**, **5th place overall**), flying full-rate SE(3) geometric tracking and onboard TensorRT perception on a Jetson Orin NX.

> **Safety Notice:** Autonomous quadcopters spin high-energy propellers. Every real-drone launch is a **props-off dry run by default** unless `fly:=true` is explicitly typed on the command line, and a human pilot must always retain physical RC ARM/DISARM and MSP OVERRIDE switches. Read [SECURITY.md](SECURITY.md) before powering any aircraft.

---

## Sim-to-Real Parity (Gazebo Lockstep vs. Real Flight)

<p align="center">
  <a href="https://github.com/AIofSauron/sulimo/releases/download/v1.0.0/race15_sim_vs_real_balcony_1x_audio.mp4">
    <img src="docs/assets/sim_vs_real_balcony_preview.gif" alt="Sim-to-Real FPV comparison (Gazebo Venue 25 deg calibrated vs. Gimli real flight) with West Balcony whole-course overview" width="100%">
  </a>
</p>

<p align="center">
  <em>Top-left: Gazebo Harmonic + Betaflight 4.4.3 Lockstep SITL (25° calibrated) &nbsp;|&nbsp; Top-right: Real onboard FPV (<code>gimli</code>, <code>race15_25</code>) &nbsp;|&nbsp; Bottom: West Balcony whole-course overview.</em><br>
  <strong><a href="https://github.com/AIofSauron/sulimo/releases/download/v1.0.0/race15_sim_vs_real_balcony_1x_audio.mp4">Watch the full 1920×1216 30 fps video with audio (.mp4)</a></strong>
</p>

---

## System Architecture

```mermaid
flowchart LR
    CAM["Monocular Camera (IMX477 / Gazebo)"] --> DET["Perception: ml_gsc (TensorRT) or v3 (CPU)"]
    IMU["Betaflight 4.4.3 FC (MSP 460.8k / Lockstep SITL)"] --> EST["15-State ESKF + View-Correlated Gate-Map Fusion"]
    DET --> EST
    MAP["Course Map + Min-Snap Trajectory (SHA-256 Verified)"] --> EST
    MAP --> CTL["SE(3) + Tilt-Prioritized SO(3) Controller (RATE)"]
    EST --> CTL
    CTL --> SEQ["Flight Sequencer (PREFLIGHT -> TAKEOFF -> COURSE -> LAND)"]
    SEQ --> IMU
    CAM -.->|"Offline Walk"| SLAM["Gate SLAM (Course Mapping)"]
    SLAM -.-> MAP
```

### Core Capabilities

- **ROS 2 Humble C++ Flight Graph (`ros2_ws/src/aigp_nodes/`, `native/`):** Deterministic, bundle-configured C++ nodes (`estimator_node`, `guidance_node`, `sequencer_node`, `fc_link_node`, `ml_gsc_node` / `vision_node`, `logger_node`) communicating over localhost-only Fast DDS shared memory + loopback on the drone.
- **Perception (`ml_gsc` & `v3`):** Combined TensorRT FP16 main gate-corner network + INT8 QAT out-of-frame gate-surface-coordinate net (GSC) running at 30+ fps on Jetson Orin NX (25 W), plus a zero-GPU classical C++ detector (`v3`) for CPU-only simulation and testing.
- **State Estimation (`native/eskf/`):** 15-state Error-State Kalman Filter fusing high-rate IMU telemetry with view-correlated gate-map measurements and partial close-range GSC updates.
- **Trajectory Generation & Control (`native/control/`, `tools/traj/`):** Minimum-snap trajectory generator with camera-tilt-aware heading planning (`make_tilt_tables.py`) and SE(3) + tilt-prioritized SO(3) geometric rate control into Betaflight `RATE` mode via MSP override.
- **Gate SLAM (`tools/slam/`, `tools/course/`):** Carry-by-hand course mapping pipeline that builds a verified `courses/<name>/` package (`course.json`, `course_map.json`, `knots.json`, and SHA-256-locked trajectory tables).
- **Full-Stack Lockstep Simulation (`sim/`, `tools/betaflight/`):** Closed-loop Gazebo Harmonic + Betaflight 4.4.3 Lockstep SITL with a first-principles quadcopter plant and automated gate/tracking/timing scorers.
- **Zero Environment Variables:** No code, launch file, or tool reads or sets shell environment variables (`tools/test_no_environment.py`). Every run is completely defined and reproducible from committed YAML files, CLI flags, and `local.yaml`.

---

## 3-Track Quickstart

Choose the track that matches your hardware:

### Track A — CPU Unit Tests & Gate SLAM (~5 min, no GPU or hardware)

Verify core estimation, control, course integrity, and synthetic Gate SLAM on any Linux, WSL2, or macOS/Windows Python 3.10+ environment:

```bash
# 0. Install Python dependencies (or: conda env create -f environment.yml && conda activate aigp)
python3 -m pip install -r requirements.txt

# 1. Install in-repo model files into models/ and run fast integrity checks
bash tools/fetch_models.sh
python3 tools/check_fast.py

# 2. Build the C++ Python extensions (CPU-only, no CUDA required)
bash native/build.sh --cuda 0 all

# 3. Run the unit test suite and synthetic Gate SLAM demo
python3 tools/scenario.py scenarios/unit_tests.yaml
python3 tools/scenario.py scenarios/slam_demo.yaml
```

### Track B — Full-Stack Gazebo Harmonic + Betaflight 4.4.3 Lockstep SITL

Run complete closed-loop autonomous races in simulation on **Ubuntu 22.04** (native or WSL2).

#### Option B1: Zero-GPU / CPU-Only (`v3` classical detector)

No NVIDIA GPU, CUDA toolkit, or TensorRT installation is needed:

```bash
# 1. Install ROS 2 Humble, Gazebo Harmonic, and Mesa software EGL (once per machine)
sudo bash ros2_ws/install_deps.sh
sudo apt-get install -y libgl1-mesa-dri libegl1-mesa

# 2. Build Betaflight lockstep SITL, CPU native modules, and CPU ROS 2 workspace
python3 tools/scenario.py scenarios/setup_sim_cpu.yaml

# 3. Fly a full 2-lap autonomous race on CPU
python3 tools/scenario.py sim/scenarios/course_gazebo_v3_cpu.yaml
```

#### Option B2: GPU TensorRT (`ml_gsc` learned detector + camera realism stage)

On a machine with CUDA 12.x and TensorRT 10.3:

```bash
# 1. Install in-repo ONNX weights and build local TensorRT engines
bash tools/fetch_models.sh
python3 onboard/net_engine.py build models/learned/sim90_exposure_wide_epoch_1_head_only.l0.top64.dcccpu.onnx --decode rtmo_dcc_cpu
python3 onboard/net_engine.py build models/learned/gsc_e2l_640x384.qb_int8.onnx --precision int8 --decode none

# 2. Build Betaflight SITL, CUDA native modules, and GPU ROS 2 workspace
python3 tools/scenario.py scenarios/setup_sim.yaml

# 3. Fly the day-one ml_gsc competition profile in Gazebo
python3 tools/scenario.py sim/scenarios/course_gazebo_tilt00_lap60.yaml
```

See [Tutorial 1: Running Your First Simulated Race](docs/tutorials/first-simulated-race.md) for step-by-step instructions, inspecting `summary.json`, and launching with a live Gazebo GUI.

### Track C — Physical Hardware Deployment (Jetson Orin NX + Betaflight 4.4.3)

```bash
# 1. Inspect the resolved flight bundle offline (changes nothing)
python3 -s tools/ros2/bundle.py --run runs/planned/ml_gsc_course_tilt00_lap60.yaml --print

# 2. Sync code, configs, courses, and models to your named Jetson over Wi-Fi or USB
./sync-drone.sh <drone> push --wifi

# 3. On the Jetson: run preflight, then launch a PROPS-OFF dry run (fly:=true required to arm motors)
python3 tools/preflight_day_one.py --drone <drone> --run runs/planned/ml_gsc_course_tilt00_lap60.yaml
ros2 launch aigp_nodes drone.launch.py run:=runs/planned/ml_gsc_course_tilt00_lap60.yaml drone:=<drone>
```

Full onboarding guides: [Tutorial 2: Adding and Tuning a New Drone](docs/tutorials/add-and-tune-drone.md), [Tutorial 6: Calibrating a Real Quadcopter](docs/tutorials/calibrating-quadcopter.md), [How to Fly a Flight Test](docs/runbooks/flight-test.md), and [ESP8285 Wi-Fi to Fast SBUS Bridge](docs/runbooks/esp8285-wifi-sbus-bridge.md) (PC-to-FC bench/indoor control link).

---

## Models

Exactly two ONNX models are used—one per perception role. Both ONNX weights and sidecars are committed in-repo under `ml_detector_models/`, and optional probe/timing `*.mkv` clips are distributed as public release assets.

| Role (detector modes) | File | Recommended since | What it is | sha256 | Source (in `ml_detector_models/`) | Installed at |
|---|---|---|---|---|---|---|
| ML main net (`ml_gsc`, `ml`) | `sim90_exposure_wide_epoch_1_head_only.l0.top64.dcccpu.onnx` (+ `.onnx.json`, `.onnx.dcc`) | 2026-11-23 | L0-rewritten top-64 RTMO gate-corner detector with CPU DCC decode (`rtmo_dcc_cpu`): ~33% faster than full GPU decode with identical accuracy | `80f0ac0cf918` | `ml_main_net/sim90_exposure_wide_epoch_1_head_only.l0.top64.dcccpu.onnx` | `models/learned/sim90_exposure_wide_epoch_1_head_only.l0.top64.dcccpu.onnx` |
| GSC (`ml_gsc`, `v3_gsc`, `v1pv2_gsc`) | `gsc_e2l_640x384.qb_int8.onnx` (+ `.onnx.json`) | 2026-12-08 (g04) | E2-L INT8 QAT out-of-frame gate-surface-coordinate net with venue head calibration (`g04`). Rebuild the TensorRT engine after updating ONNX weights | `0768637d87a1` | `gsc/gsc_e2l_640x384.qb_int8.onnx` | `models/learned/gsc_e2l_640x384.qb_int8.onnx` |

**Install and verify:**

```bash
# Install both ONNX models + sidecars from in-repo ml_detector_models/ (offline)
bash tools/fetch_models.sh

# Optionally download probe/timing *.mkv clips from public GitHub Releases
bash tools/fetch_models.sh --url https://github.com/AIofSauron/sulimo/releases/download/v1.0.0

# Verify installed files against the manifest
bash tools/fetch_models.sh --verify-only
```

All hashes and byte sizes are pinned in [`tools/models_manifests/models-2026-12-08.txt`](tools/models_manifests/models-2026-12-08.txt). TensorRT `.engine` files are hardware- and TensorRT-version-specific and are built locally on each machine (`v3` requires no models). See [docs/runbooks/get-the-models.md](docs/runbooks/get-the-models.md).

---

## Repository Layout

| Directory | Contents |
|---|---|
| `ros2_ws/` | ROS 2 Humble packages (`aigp_msgs`, `aigp_core`, `aigp_nodes`), launch files, and build/dependency scripts |
| `native/` | Shared C++17 flight libraries (`eskf`, `control`, `detector`, `detector_v2`, `gate_net`, `gsc`, `fc_link`, `sequencer`, `logging`, `camera`, `sim`) + vendored Eigen 3.4.0 & pybind11 2.13.6 |
| `courses/` | SHA-256-verified course maps, spline knots, and reference SE(3) heading tables (`pq1`, `pq1_walked_frodo_0212`, `cage_gate_7m10`) |
| `runs/` | Flight profiles (`course.yaml`, `gazebo_se3.yaml`, `course_0185.yaml`) and canonical `runs/planned/` templates |
| `calibration/` | Per-airframe camera intrinsics, IMU calibration fits, and sanitized calibration logs |
| `onboard/` | Jetson deployment configs (`autonomy.yaml`, `fc_config/`), Betaflight MSP/CLI utilities, and board provisioning scripts |
| `sim/` & `scenarios/` | Gazebo Harmonic worlds, Betaflight SITL scenarios, automated flight scorers (`sim/tools/`), and test/setup scenarios |
| `tools/` | `scenario.py`, `check_fast.py`, `gen_docs.py`, Gate SLAM (`tools/slam/`), trajectory planner (`tools/traj/`), flight analysis (`tools/traj/plot_flight.py`, `tools/flight_run.py`) |
| `ml_detector_models/` | In-repo ONNX weights, sidecars, and probe pose metadata |
| `docs/` | Full MkDocs Material documentation site ([aiofsauron.github.io/sulimo](https://aiofsauron.github.io/sulimo/)) with 7 step-by-step tutorials, custom track/drone guides, architecture docs, and field runbooks |
| `flight_client/` & `regression/` | Quarantined Python parity reference twin (`params.yaml`, ESKF/control/detector references) and golden regression baselines |
| `measured_maps/` & `jetson-mirror/` | Recorded Gate SLAM venue map outputs (`measured_maps/`) and local staging mirrors for Jetson board syncs (`jetson-mirror/`) |
| Root helpers | `sync-drone.sh` (board code/log sync), `cal` (calibration CLI), `walk-course` (course walk CLI), `requirements.txt` / `environment.yml` |

> **Legacy Python Reference Twin:** `onboard/start_sequence.py`, `flight_client/{eskf15,map_fusion,geo_tracker,gate_detector}.py`, and `regression/baseline/` are quarantined in-repo as deterministic test-reference implementations for verifying C++ parity and generating launch bundles. Live flights and Gazebo simulations run exclusively on the ROS 2 C++ graph in `ros2_ws/`.

---

## Documentation & Tutorials

Browse the hosted **Sulimo** documentation site at **[aiofsauron.github.io/sulimo](https://aiofsauron.github.io/sulimo/)**, or preview it locally with MkDocs Material:

```bash
pip install -r requirements-docs.txt
mkdocs serve     # live preview at http://127.0.0.1:8000
mkdocs build     # strict static build into site/
```

**Step-by-step tutorials:**

1. [Running Your First Simulated Race](docs/tutorials/first-simulated-race.md) (CPU-only `v3` & GPU TensorRT `ml_gsc`)
2. [Adding a New Drone (Simulation & Hardware)](docs/tutorials/add-and-tune-drone.md)
3. [Changing Drone, Controller, and Trajectory Parameters](docs/tutorials/changing-parameters.md)
4. [Generating Custom Trajectories](docs/tutorials/custom-trajectories.md)
5. [Building Custom Tracks, Worlds, and Simulation Experiments](docs/tutorials/custom-tracks-and-sim.md)
6. [Calibrating a Real Quadcopter](docs/tutorials/calibrating-quadcopter.md)
7. [Reading and Analyzing Flight Logs](docs/tutorials/analyzing-flight-logs.md)

---

## Team — AI of Sauron

<p align="center">
  <img src="docs/assets/team_roster_4x5.png" alt="Team AI of Sauron — 5th Place (23.92 s) at the 2026 AI Grand Prix Finals: Brian Epstein, Johnathan (Jack) Corbin, Alex Gross, Sidney Wise, Neel Shah" width="540">
</p>

<p align="center">
  <a href="https://www.linkedin.com/in/br-epstein/">Brian Epstein</a> &nbsp;·&nbsp;
  <a href="https://www.linkedin.com/in/johnathan-corbin-058077147/">Johnathan (Jack) Corbin</a> &nbsp;·&nbsp;
  <a href="https://www.linkedin.com/in/alexander-gross-8237a6185/">Alex Gross</a> &nbsp;·&nbsp;
  <a href="https://www.linkedin.com/in/sidney-wise-0a939099/">Sidney Wise</a> &nbsp;·&nbsp;
  <a href="https://www.linkedin.com/in/neelshah8/">Neel Shah</a>
</p>

---

## Acknowledgements

Sulimo's gate detectors build on RTMO and MMPose (OpenMMLab) for the main net, pretrained OpenMMLab RTMO-t and YOLOX-tiny weights, the dense-correspondence pose literature for the GSC, IPPE (Collins & Bartoli) and OpenCV for gate pose, and two KAIST drone-racing papers for the labelling recipe. Details are in [docs/references.md](docs/references.md); licenses for adapted code and weights are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

---

## How to Cite

If you use Sulimo in your research, coursework, or autonomous drone racing projects, please cite it using the BibTeX below (or GitHub's **"Cite this repository"** button via [CITATION.cff](CITATION.cff)):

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

## Contributing, Safety & License

- **Contributing:** See [CONTRIBUTING.md](CONTRIBUTING.md) and [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).
- **Safety & Security:** See [SECURITY.md](SECURITY.md).
- **Citation:** See [CITATION.cff](CITATION.cff).
- **License:** Sulimo is released under the **PolyForm Noncommercial License 1.0.0** ([LICENSE](LICENSE), [NOTICE](NOTICE)). Third-party vendored libraries (`Eigen 3.4.0`, `pybind11 2.13.6`), adapted MMPose code and pretrained model weights are documented in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
- **References:** See [docs/references.md](docs/references.md).
- **Changelog:** See [CHANGELOG.md](CHANGELOG.md).

Required Notice: Copyright (c) 2026 The Sulimo Authors (https://github.com/AIofSauron/sulimo)
