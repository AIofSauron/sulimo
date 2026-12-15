---
description: Canonical glossary and coordinate notation for Sulimo: NED/FRD/AETR frames, ESKF, OOSM, NIS, GSC, RTMO, DCC, V3, MSP, RATE vs. ANGLE, Lockstep SITL, and safety guards.
---

# Glossary & Coordinate Notation

Canonical definitions for the coordinate frames, acronyms, detector modes, and flight-stack terminology used throughout Sulimo.

---

## Coordinate Frames & Units

| Term | Definition |
|---|---|
| **NED** | **North-East-Down** world frame: `+x` North (along Gate 1's through-axis from the start pad), `+y` East, `+z` Down (`1.5 m` altitude above the floor is `z = -1.5 m`). Spawn yaw is `0°` facing North. |
| **FRD** | **Forward-Right-Down** aircraft body frame: `+x` Forward, `+y` Right, `+z` Down. Betaflight's board frame (`+x` forward, `+y` left, `+z` up) is mapped into FRD via `--imu-axes x,-y,-z`. |
| **AETR** | Receiver stick channel ordering (`map AETR1234`): **A**ileron (roll), **E**levator (pitch), **T**hrottle, **R**udder (yaw). Bitmask `msp_override_channels_mask = 15` (`0b1111`) grants MSP override on all four channels. |
| **IMU Counts** | Betaflight MSP raw sensor scaling: accelerometer `512 counts/g` (from 2048 counts/g divided by 4) and gyro `16.4 counts/(deg/s)`. |

---

## Core Architecture & Estimation

| Term | Definition |
|---|---|
| **ESKF** | **15-State Error-State Kalman Filter** (`native/eskf/`, `estimator_node`): propagates position, velocity, attitude, gyro bias, and accelerometer bias at 200+ Hz on IMU data and fuses monocular gate sightings against a known course map. |
| **OOSM** | **Out-of-Sequence Measurement**: camera frames finish inference tens of milliseconds after capture. `estimator_node` rewinds up to `0.22 s` (`cam_dt_ms`-corrected capture time), fuses the sighting at capture time, and replays buffered IMU samples forward. |
| **NIS** | **Normalized Innovation Squared** (`yᵀ S⁻¹ y`): chi-squared consistency statistic used for outlier gating (`CHI2_95`, `CHI2_999`) and post-flight estimator health checks. |
| **Gate SLAM** | Hand-carried monocular course mapping pipeline (`./walk-course`, `tools/slam/gate_slam.py`) that reconstructs 3D gate poses into a SHA-256-verified `courses/<name>/` package without external motion capture. |
| **`bundle.json`** | Single resolved JSON/YAML configuration emitted by `tools/ros2/bundle.py` before launching ROS 2 nodes. Eliminates runtime YAML/env-var parsing inside C++ flight nodes. |
| **Zero-Env Invariant** | Hard repository rule enforced in CI (`tools/test_no_environment.py`): no code, script, launch file, or config reads or sets shell environment variables. Machine-local paths live in gitignored `local.yaml`. |

---

## Perception & Detector Modes

| Term | Definition |
|---|---|
| **`ml_gsc`** *(default)* | Production GPU perception mode (`ml_gsc_node`): runs the TensorRT FP16 main gate-corner network and INT8 QAT GSC concurrently on two CUDA streams inside one process at 30+ fps on Jetson Orin NX. |
| **RTMO / DCC** | The main learned gate-corner detector architecture (`sim90_exposure_wide_epoch_1_head_only.l0.top64.dcccpu.onnx`) with CPU Dynamic Coordinate Classification (`rtmo_dcc_cpu`) decode. |
| **GSC** | The out-of-frame gate net (`gsc_e2l_640x384.qb_int8.onnx`), named for the dense **gate-surface coordinates** it predicts per image cell: INT8 quantized neural network producing partial close-range gate sightings when the aircraft is too close to see all four corners. |
| **`v3`** | Zero-GPU classical C++ gate detector (`vision_node`, color/contour/PnP). Used for CPU-only Gazebo simulation and hardware-free testing with zero ONNX weights. |
| **`v1pv2`** | Earlier classical two-stage detector retained for historical replay comparison (`v1pv2_gsc`). |
| **`cam_dt_ms`** | Camera capture-to-timestamp offset in milliseconds (negative means exposure occurred before driver timestamp; `-22.0 ms` on the Jetson Orin NX + IMX477 pipeline). |

---

## Control, Flight Controller & Safety

| Term | Definition |
|---|---|
| **SE(3) / SO(3) Control** | Geometric trajectory tracker (`native/control/`, `guidance_node`) combining SE(3) position tracking with tilt-prioritized SO(3) attitude-to-body-rate control. |
| **RATE vs. ANGLE** | Betaflight flight modes. Production SE(3) flights run exclusively in **RATE** (acro body-rate commands via `MSP_SET_RAW_RC`); **ANGLE** (self-leveling) is retained only for legacy replay (`runs/course_0185.yaml`). |
| **MSP / MSP OVERRIDE** | **MultiWii Serial Protocol** (460.8 kbaud UART on Jetson, TCP in SITL). Betaflight's `MSP OVERRIDE` aux mode allows the Jetson to override stick channels while a human safety pilot retains instant hardware override and **ARM/DISARM** kill switches. |
| **`fly:=true` Guard** | Safety invariant enforced by `drone.launch.py` and `onboard/seqlib/launch_keys.py`: every real-drone launch defaults to a **props-off dry run** (`fly:=false`, throttle locked to idle). Live flight requires explicitly typing `fly:=true` on the command line; `fly` and `dry_run` are forbidden in YAML files. |
| **Flight Phases** | Mission sequencer states (`sequencer_node`): `PREFLIGHT` → `WAIT_ARM` → `TAKEOFF` (RAMP + climb) → `HOVER` → `COURSE` → `LAND`. |

---

## Simulation & Courses

| Term | Definition |
|---|---|
| **Lockstep SITL** | Deterministic **Software-In-The-Loop** simulation coupling Gazebo Harmonic, a first-principles quadcopter plant (`native/sim/`), and a patched Betaflight 4.4.3 SITL binary stepped tick-for-tick over UDP (`tools/betaflight/lockstep.patch`). |
| **PQ1** | The primary 10-gate competition track (`courses/pq1/`), flown as a 2-lap, 23-gate-pass course. `courses/pq1_walked_frodo_0212/` is the Gate-SLAM-reconstructed venue map from the 2026 Finals. |
| **Tilt Table** | Precomputed minimum-snap trajectory CSV (`courses/<name>/traj_*_tiltNN*.csv`) whose heading profile (`psi`, `psi_d`, `psi_dd`) is optimized for a specific physical camera mount pitch (`camera_tilt_planned_deg`) and verified by SHA-256 against its manifest. |
