---
description: Architecture and core technical concepts of Sulimo: ROS 2 C++ flight graph, 15-state ESKF, SE(3) control, monocular vision, Gate SLAM, and lockstep simulation.
---

# Architecture & Concepts

Deep technical documentation for engineers and researchers exploring how Sulimo works under the hood.

## Start Here

- **[Architecture Overview](overview.md):** 6-node ROS 2 Humble C++17 flight graph, single-source `bundle.json` resolution, NED/FRD coordinate frames, and repository map.
- **[ROS 2 Flight Graph](ros2.md):** Intra-host Fast DDS transport, node lifecycle, and launch composition.
- **[Flight Sequence](flight-sequence.md):** Mission state machine (`PREFLIGHT → WAIT_ARM → TAKEOFF → HOVER → COURSE → LAND`) and watchdogs.
- **[Timing & Latency](timing.md):** End-to-end capture-to-stick timing budgets and out-of-sequence measurement (OOSM) rewind.

## Subsystems

| Subsystem | Pages |
|---|---|
| **State Estimation & FC Link** | [Estimation (15-State ESKF)](estimation.md), [State Estimation Mathematics](estimation-math.md), [The FC Link (MSP / Betaflight)](fc-link.md), [Logging & Provenance](logging.md) |
| **Guidance, Control & Mapping** | [Control (SE(3) / SO(3))](control.md), [Control & Trajectory Mathematics](control-math.md), [Mapping & Guidance](mapping-guidance.md), [Course Mapping (Gate SLAM)](course-mapping.md) |
| **Perception** | [Vision Pipeline](vision.md), [Main Net Real-Time Runtime](mlnet-realtime.md), [GSC Real-Time Runtime](gsc-realtime.md) *(mathematical derivation page planned)* |
| **Simulation & Physics** | [Simulator Architecture](simulator.md), [First-Principles Quadcopter Plant](quad-model.md) |

Looking for experimental perception probes, historical C++ port notes, or the 2026 Finals fleet records? See [Competition Fleet & Research Notes](../history/index.md).
