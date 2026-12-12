---
description: Get started with Sulimo: install Python, ROS 2 Humble, Gazebo Harmonic, and Betaflight SITL, choose a gate detector, and run your first verification.
---

# Getting Started

Start here to install dependencies, verify the repository on your machine, choose between CPU (`v3`) and GPU TensorRT (`ml_gsc`) perception, and run your first simulation or props-off hardware check.

| Page | What it covers |
|---|---|
| [Setup](setup.md) | Python environment, CPU/CUDA native C++ extensions, ROS 2 Humble, Gazebo Harmonic, Betaflight 4.4.3 SITL, `local.yaml`, and Jetson SSH setup. |
| [First Run](first-run.md) | Progressive three-step verification: offline unit tests & bundle check → closed-loop Gazebo race → props-off Jetson dry run. |
| [Choosing a Gate Detector](../detectors.md) | Trade-offs between `ml_gsc` (GPU TensorRT default), `v3` (zero-GPU CPU classical), `ml`, `v3_gsc`, and `v1pv2_gsc`. |
| [Project Status & Capabilities](../status.md) | Verified flight capabilities, 2026 AI Grand Prix Finals results, preflight summary, and simulator benchmarks. |

Ready for a guided end-to-end walkthrough? Continue to [Tutorials](../tutorials/index.md) or jump straight into [Tutorial 1: Running Your First Simulated Race](../tutorials/first-simulated-race.md).
