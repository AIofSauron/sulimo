---
description: Fly your first 2-lap autonomous quadcopter race in Gazebo Harmonic + Betaflight 4.4.3 Lockstep SITL on CPU (no GPU required) or NVIDIA TensorRT, and score every gate.
---

# Tutorial 1: Running Your First Simulated Race

!!! abstract "Tutorial Overview"
    - **Goal:** Build Sulimo's Gazebo Harmonic + Betaflight 4.4.3 Lockstep SITL stack, fly a complete 2-lap autonomous race, and inspect automated scorer results.
    - **Tutorial level:** Beginner
    - **Estimated time:** ~15 minutes (after one-time dependencies)

In this tutorial you will build Sulimo's simulation stack, fly a complete 2-lap autonomous race in **Gazebo Harmonic + Betaflight 4.4.3 Lockstep SITL**, inspect the automated pass/fail scores in `summary.json`, and launch a run with the live Gazebo 3D GUI.

Both **CPU-only** (no NVIDIA GPU, CUDA, or TensorRT needed) and **GPU TensorRT** paths are covered.

---

## Prerequisites

- **Ubuntu 22.04** (native Linux or WSL2 on Windows)
- Python 3.10+ environment activated ([Setup](../getting-started/setup.md))
- ROS 2 Humble + Gazebo Harmonic dependencies installed:

```bash
sudo bash ros2_ws/install_deps.sh
```

If you are running on a **CPU-only machine** (no NVIDIA GPU), install Mesa's software EGL drivers so Gazebo's headless camera sensor can render frames:

```bash
sudo apt-get install -y libgl1-mesa-dri libegl1-mesa
```

---

## Step 1: Configure `local.yaml` (Optional)

Sulimo never reads shell environment variables for build paths. Copy `local.example.yaml` to `local.yaml` (gitignored) if you want custom paths, or accept the defaults (`~/aigp_ros2`, `~/betaflight-4.4.3-lockstep`, `~/bf_sitl`):

```bash
cp local.example.yaml local.yaml
```

On WSL2, keep `ros_ws` and `betaflight_lockstep` on the Linux home filesystem (`~/...`) rather than `/mnt/c/...` for fast compilation.

---

## Step 2: One-Time Simulator Setup

Choose the setup scenario matching your hardware:

=== "CPU-Only (No GPU / CUDA)"

    This builds Betaflight 4.4.3 Lockstep SITL, creates Gollum's RATE EEPROM (`gollum_lockstep_rate`), compiles the native C++ Python modules with `--cuda 0`, and builds the ROS 2 Humble workspace with `-DAIGP_CORE_CUDA=OFF -DAIGP_GPU_NODES=OFF`:

    ```bash
    python3 tools/scenario.py scenarios/setup_sim_cpu.yaml
    ```

=== "GPU TensorRT (`ml_gsc`)"

    Requires CUDA 12.x (`nvcc`) and TensorRT 10.3:

    ```bash
    # 1. Install in-repo ONNX weights and build local TensorRT engines
    bash tools/fetch_models.sh
    python3 onboard/net_engine.py build models/learned/sim90_exposure_wide_epoch_1_head_only.l0.top64.dcccpu.onnx --decode rtmo_dcc_cpu
    python3 onboard/net_engine.py build models/learned/gsc_e2l_640x384.qb_int8.onnx --precision int8 --decode none

    # 2. Build Betaflight SITL, CUDA native modules, and GPU ROS 2 workspace
    python3 tools/scenario.py scenarios/setup_sim.yaml
    ```

---

## Step 3: Fly Your First Closed-Loop Race

=== "CPU-Only (No GPU / CUDA)"

    ```bash
    python3 tools/scenario.py sim/scenarios/course_gazebo_v3_cpu.yaml
    ```

    What this flies:

    - **Course:** `courses/pq1/traj_loop21_yaw_tilt00_lap60.csv` (2 laps, 23 gate passes, 0° camera mount, ~57 s/lap).
    - **Perception:** Classical C++ `V3` detector running on CPU (`detector_mode: v3`, `v3_cuda: "false"`), with the CUDA camera realism stage off (`stage: false`) and the per-frame deadline relaxed (`frame_deadline_ms: "0"`).
    - **Control & FC:** SE(3) + tilt-prioritized SO(3) geometric rate tracker commanding Betaflight 4.4.3 Lockstep SITL in `RATE` mode at `rtf: 0.5`.

=== "GPU TensorRT (`ml_gsc`)"

    ```bash
    python3 tools/scenario.py sim/scenarios/course_gazebo_tilt00_lap60.yaml
    ```

    Want to test a fast 25° competition trajectory on the walked venue course?

    ```bash
    python3 tools/scenario.py sim/scenarios/course_gazebo_tilt25_race16.yaml
    ```

---

## Step 4: Inspect the Results & Scorers

When the run finishes, `tools/scenario.py` prints a pass/fail table and writes all artifacts to a timestamped folder under `~/aigp_results/<scenario>/<YYYYmmdd_HHMMSS>/` (overrideable with `--out DIR` or `results:` in `local.yaml`):

```text
~/aigp_results/course_gazebo_v3_cpu/20261211_180000/
├── summary.json                 # Aggregated metrics, pass/fail verdicts across attempts
└── attempt_01/
    ├── launch.log               # Full ROS 2 + Gazebo console output
    ├── truth_0001_auto.csv      # Gazebo ground-truth pose, velocity, attitude
    ├── runs/0001_auto/          # Standard Sulimo flight log (flight.aigplog, csv/, events.txt)
    ├── score_gates.log          # Gate crossing margins (23 forward crossings, inside/outside)
    ├── score_track.log          # 3D RMS / p95 / max tracking error vs. trajectory table
    ├── score_esterr.log         # Near-gate horizontal ESKF estimation error
    ├── score_seq_check.log      # Phase order (TAKEOFF -> HOVER -> COURSE -> LAND)
    ├── score_freeze.log         # Betaflight SITL stall check (0 freezes under lockstep)
    └── score_timing.log         # End-to-end perception-to-control latency budget
```

Inspect `summary.json` directly:

```bash
python3 -m json.tool ~/aigp_results/course_gazebo_v3_cpu/*/summary.json | head -n 60
```

A clean pass satisfies:
- `phases`: `TAKEOFF -> HOVER -> COURSE -> LAND` with `land_reason` containing `stop reached`
- `strikes: 0` and `gates_outside: 0` (all 23 crossings cleanly inside the inner opening)
- `checks.seq_check: 0`

Run a multi-trial Monte Carlo batch to measure repeatability:

```bash
python3 tools/scenario.py sim/scenarios/course_gazebo_v3_cpu.yaml --repeat 5
```

---

## Step 5: Watch a Race Live in the Gazebo GUI

By default, `tools/scenario.py` runs Gazebo headless (`gui:=false`). To watch the quadcopter fly through the venue in 3D, copy a scenario YAML and add `gui: true` under `sim.launch`, or launch `gazebo.launch.py` directly after sourcing your workspace:

```bash
source /opt/ros/humble/setup.bash
source ~/aigp_ros2/install/setup.bash

ros2 launch aigp_nodes gazebo.launch.py \
    gui:=true \
    look:=venue \
    image:=gz \
    stage:=false \
    detector_mode:=v3 \
    v3_cuda:=false \
    frame_deadline_ms:=0 \
    lockstep:=true \
    sitl:=~/betaflight-4.4.3-lockstep/obj/main/betaflight_SITL.elf \
    sitl_dir:=~/bf_sitl/gollum_lockstep_rate \
    plant_file:=$(pwd)/tools/ros2/plant/gollum_plant.yaml \
    args:="--drone gollum --profile course --fake-camera-real --camera-fps 30 --camera-pitch file --min-free-gb 0 --native-cuda allow --cam-dt-ms -11 --course-se3-table courses/pq1/traj_loop21_yaw_tilt00_lap60.csv --camera-tilt-planned-deg 0 --pad-max-reproj-px 2.5"
```

---

## Next Steps

- Build your own custom race track, world, or open-ended simulation experiment in [Tutorial 5: Building Custom Tracks, Worlds, and Simulation Experiments](custom-tracks-and-sim.md).
- Model a custom quadcopter airframe in [Tutorial 2: Adding and Tuning a New Drone](add-and-tune-drone.md).
- Tune controller gains or detector thresholds in [Tutorial 3: Changing Parameters](changing-parameters.md).
- Generate your own faster or slower trajectory tables in [Tutorial 4: Generating Custom Trajectories](custom-trajectories.md).
- Visualize your simulated run's 3D path and gate detections in [Tutorial 7: Reading and Analyzing Flight Logs](analyzing-flight-logs.md).
