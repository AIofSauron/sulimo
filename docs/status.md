---
description: Verified autonomous flight capabilities, 2026 AI Grand Prix Finals results (5th place, 23.92 s), ROS 2 C++ flight stack status, and simulator benchmarks for Sulimo.
---

# Project Status & Capabilities

Sulimo is the cleaned public release of Team **AIofSauron**'s autonomous drone racing stack, frozen from the software that placed **5th overall at the 2026 AI Grand Prix Finals** (`23.92 s` official two-lap time, `11.90 s/lap` on `gandalf`).

## Verified Flight Capabilities

| Subsystem | Default Runtime | Notes |
|---|---|---|
| **Flight Graph** | ROS 2 Humble C++17 (`ros2_ws/`) | Single-host intra-process graph (`fc_link`, `estimator`, `guidance`, `sequencer`, `ml_gsc` / `vision`, `logger`). |
| **Perception** | `ml_gsc` (TensorRT 10.3 FP16 main net + INT8 GSC) | Concurrent main-net corner regression + out-of-frame gate-surface-coordinate net at 30 Hz on Jetson Orin NX; CPU classical `v3` available for GPU-less simulation. |
| **State Estimation** | 15-state ESKF + view-correlated `MapFusion` | 200 Hz IMU propagation, partial gate-edge updates, Schmidt consider directions, and 0.22 s out-of-sequence measurement (OOSM) rewind replay. |
| **Control** | SE(3) + tilt-prioritized SO(3) in Betaflight RATE | Tracks time-parameterized min-snap CSV tables over 200 Hz MSP `SET_RAW_RC` with voltage-scaled throttle mapping and hardware failsafe leveling. |
| **Course Mapping** | Hand-carried Gate SLAM (`tools/slam/`) | Surveyed or walked monocular course reconstruction with SHA-256-verified `course_map.json`, `knots.json`, and `tilt_tables.json`. |
| **Simulation** | Gazebo Harmonic + Betaflight 4.4.3 Lockstep SITL | Deterministic lockstep physics (`tools/ros2/plant/`), automated flight scorers (`sim/tools/`), plus both CPU-only (`course_gazebo_v3_cpu.yaml`) and GPU TensorRT scenarios. |

## In RATE Mode {#in-rate-2026-11-11}

The production stack flies exclusively in **Betaflight RATE mode** (acromode body-rate commands over `MSP_SET_RAW_RC` with `MSP OVERRIDE` and a physical RC disarm/override kill switch). The legacy ANGLE-mode controller (`runs/course_0185.yaml`) is preserved only for historical replay comparison.

## Pre-Flight Checklist Summary {#before-the-first-se3-flight}

Before flying any SE(3) course table on physical hardware:

1. Verify model weights and sidecars with `bash tools/fetch_models.sh --verify-only` and build TensorRT engines (`onboard/net_engine.py build`).
2. Run `python3 tools/preflight_day_one.py --drone <drone> --run runs/planned/<run>.yaml` to confirm calibration, FC dump parity, course SHA-256 hashes, and detector latency.
3. Run a **props-off dry run** (`ros2 launch` defaults to dry run; `fly:=true` must be typed explicitly) and confirm `camera_pitch` measurement, geofence box, and RC override handoff.

See [Deploy and Fly](runbooks/deploy-and-fly.md) and [Day-One Preflight](runbooks/day-one-preflight.md) for the complete field procedure.

## The Simulator {#the-simulator}

Closed-loop validation runs on **Gazebo Harmonic + Betaflight 4.4.3 Lockstep SITL** using a SysID-fitted first-principles propulsion, aerodynamic, and 2-branch Thevenin battery model (`native/sim/`).

- **CPU-only quickstart (no NVIDIA GPU / TensorRT required):** `sim/scenarios/course_gazebo_v3_cpu.yaml` (see [Running Your First Simulated Race](tutorials/first-simulated-race.md)).
- **GPU TensorRT parity run:** `sim/scenarios/course_gazebo_tilt00_lap60.yaml` and `sim/scenarios/course_gazebo_tilt25.yaml`.

See [Simulator Architecture](architecture/simulator.md) and [Full-Stack Simulator Runbook](runbooks/sim-full-stack.md).

## Timing & Latency Verification {#2026-12-08-the-audits-tier-3}

End-to-end perception, estimation, and control timing budgets are verified against recorded Jetson timing logs and lockstep simulations. Frame detections are stamped at camera capture time (`cam_dt_ms`) and fused via ESKF OOSM rewind so detector latency does not bias pose estimates. See [Timing & Latency Budget](architecture/timing.md) and [Mode Probe Self-Check](runbooks/mode-probe.md).

## Open Engineering Areas {#open-and-whose-call}

- **Legacy Python Reference Twin:** `onboard/start_sequence.py` and `flight_client/{eskf15,map_fusion,geo_tracker,gate_detector}.py` remain quarantined in-repo as deterministic parity references and bundle helpers; all live flights and Gazebo runs use the C++ ROS 2 graph.
- **External Video Assets:** The 5 large probe/timing `.mkv` clips (~160 MB) are distributed via GitHub Releases (`v1.0.0`) via `tools/fetch_models.sh --url ...` rather than tracked in git.
- **Historical Context:** Architectural rationale and design milestones from development are recorded in [Decision Log](history/decisions.md) and [Provenance](history/provenance.md).
