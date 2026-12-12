---
description: Empirical competition archive for Sulimo: 2026 AI Grand Prix Finals reference fleet calibrations, perception/architecture design probes, engineering decision log, and provenance.
---

# Competition Fleet & Research Notes

Sulimo's public release preserves the empirical engineering records from the **2026 AI Grand Prix Finals** (5th place overall, 23.92 s two-lap race, 11.90 s/lap on `gandalf`). These pages capture real hardware calibrations, architecture probes, and decision history without cluttering day-one onboarding.

## 2026 Finals Reference Fleet

Sanitized camera intrinsics, IMU calibration logs, and Betaflight reference notes for the six competition airframes:

| Airframe | Role |
|---|---|
| [gollum](../drones/gollum.md) | Default Gazebo SITL airframe & benchmark reference |
| [gimli](../drones/gimli.md) | 25° RATE competition airframe (`1000 deg/s` rates, `acc_lpf_hz` 25, AIRMODE off) |
| [legolas](../drones/legolas.md) | 15° RATE venue reference airframe |
| [gandalf](../drones/gandalf.md) | 25° RATE Finals airframe (`23.92 s` official two-lap race) |
| [frodo](../drones/frodo.md) | High-rate RATE reference & venue course-walk airframe |
| [bilbo](../drones/bilbo.md) | Early IMU & camera calibration reference |

## Research & Design Notes

- **Perception investigations:** [60 fps at 25 W](../architecture/perception-60fps-25w.md), [Main-Net Architecture Probe](../architecture/main-net-architecture-probe.md), [Light Main-Net Design](../architecture/light-mainnet-design.md), [Visibility/Uncertainty Head](../architecture/visibility-uncertainty-head.md), [V3 Candidate](../V3_CANDIDATE.md), [V3 X-Ray](../V3_XRAY.md), [V3 Exposure](../V3_EXPOSURE.md)
- **Migration & hardware validation notes:** [C++ Port & ROS 2 Architecture Log](../architecture/cpp-port-and-ros2.md), [Day-One Hardware Test Matrix](../runbooks/day-one-test-matrix.md)

## Project History

- **[Decision Log](decisions.md):** Dated record of key architecture, safety, and tuning decisions.
- **[Repository Provenance](provenance.md):** File-by-file lineage of the codebase and baselines.
