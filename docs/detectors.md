---
description: Compare Sulimo's autonomous drone gate detectors: GPU TensorRT ml_gsc and ml modes vs. CPU-only classical C++ v3 detection for Gazebo simulation and Jetson flight.
---

# Choosing a Gate Detector

Sulimo supports five detector modes selected by a single switch (`detector_mode:=<mode>`). Every mode outputs the same `/vision/sightings` message into the 15-state ESKF (`estimator_node`), so you can switch detectors without changing control or estimation code.

---

## Which Detector Should I Use?

| Mode | Nodes Run | Needs GPU / TensorRT? | Best For |
|---|---|---|---|
| **`ml_gsc`** *(default)* | `ml_gsc_node` (FP16 main net + INT8 GSC on two CUDA streams in one process) | Yes (CUDA + TensorRT 10.3) | **Competition & Jetson Orin NX flights** (`30+ fps` at 25 W) and full GPU Gazebo parity. Main net detects full gates at range; GSC adds close-range / partial-frame gate sightings. |
| **`v3`** | `vision_node` (classical C++ color + contour + PnP) | **No** (optional CUDA acceleration) | **CPU-only simulation**, quick testing on laptops without an NVIDIA GPU, or running with zero ONNX weights. |
| **`ml`** | `ml_vision_node` (FP16 main net alone, no GSC) | Yes (CUDA + TensorRT 10.3) | Main-net-only ablations or a GPU fallback when testing without GSC partial sightings. |
| **`v3_gsc`** | `vision_node` + `gsc_node` | Yes (for GSC INT8) | Combining classical V3 detection with learned close-range partial sightings. |
| **`v1pv2_gsc`** | `vision_node` (legacy `V1pV2`) + `gsc_node` | Yes (for GSC INT8) | Historical comparison against the earlier classical detector paired with GSC. |

---

## How Main Detectors and GSC Work Together

1. **Main detector (`ml`, `v3`, or `v1pv2`):** Finds full or nearly full racing gates across the image and estimates 3D relative position (range + bearing) via PnP on the four inner gate corners.
2. **GSC, the out-of-frame gate net (`gsc`, dense gate-surface coordinates):** A lightweight INT8 neural network that activates when the drone is close to a gate and only part of the frame (one or two edges/corners) remains inside the camera's field of view. Its partial sightings keep the ESKF locked through tight gates and sharp turns where full-gate detectors go blind.

GSC can be paired with any main detector (`ml_gsc`, `v3_gsc`, `v1pv2_gsc`), or omitted (`ml`, `v3`).

---

## Switching Modes

- **In a simulation scenario YAML (`sim/scenarios/*.yaml`):** Set `sim.launch.detector_mode: v3` (CPU) or `ml_gsc` (GPU).
- **On the command line:** Pass `detector_mode:=v3` (and `v3_cuda:=false` on CPU) to `gazebo.launch.py` or `drone.launch.py`.

See [Get the models](runbooks/get-the-models.md) for installing weights and building TensorRT engines, [Use GSC](runbooks/use-gsc.md) for GSC policies, and [Vision architecture](architecture/vision.md) for algorithm internals.
