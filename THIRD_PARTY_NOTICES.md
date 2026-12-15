# Third-Party Notices

This repository is licensed under the **PolyForm Noncommercial License 1.0.0** (see [LICENSE](LICENSE)), except for the vendored third-party libraries below, which retain their original upstream licenses.

---

## Vendored Third-Party Software

### 1. Eigen 3.4.0
- **Location:** `native/third_party/eigen3/` (`Eigen/` headers only, unmodified)
- **License:** Mozilla Public License 2.0 (`MPL-2.0`)
- **Upstream license & copyright notice:** [`native/third_party/eigen3/COPYRIGHT`](native/third_party/eigen3/COPYRIGHT)
- **Source:** Copied from Ubuntu 22.04 `libeigen3-dev` 3.4.0 (<https://eigen.tuxfamily.org/>)

### 2. pybind11 2.13.6
- **Location:** `native/third_party/pybind11/` (headers only, unmodified)
- **License:** BSD-3-Clause
- **Upstream license & copyright notice:** [`native/third_party/pybind11/LICENSE`](native/third_party/pybind11/LICENSE)
- **Source:** PyPI `pybind11` 2.13.6 wheel (<https://github.com/pybind/pybind11>)

---

## Adapted Third-Party Code

### 3. MMPose (RTMO head, Dynamic Coordinate Classifier)
- **Location:** `native/gate_net/dcc_cpu.hpp`, `native/gate_net/dcc_cpu.cpp`, `tools/dcc_cpu.py` (a C++ / NumPy port of the deploy-switched `DCC.forward_test` in `mmpose/models/heads/hybrid_heads/rtmo_head.py`); `flight_client/gate_net.py` and `native/gate_net/net_decode.*` reproduce RTMO's decode (score cut, NMS) and MMPose's `BottomupResize` letterbox.
- **License:** Apache License 2.0 (`Apache-2.0`)
- **Copyright:** Copyright (c) OpenMMLab. All rights reserved.
- **Source:** <https://github.com/open-mmlab/mmpose> (v1.3.2)
- **Modifications:** Re-implemented in C++17 / NumPy for FP32 CPU inference on NMS survivors only; weights are read from a `.dcc` file exported from the trained model. No MMPose source files are vendored.

### 4. OpenCV IPPE solver and `CvLevMarq`
- **Location:** `native/detector_v2/corners_pose_fast.hpp`, `native/detector_v2/corners_pose_fast.cpp` (a fixed-size transcription of `cv::IPPE::PoseSolver::solveSquare`, its helpers, and the `CvLevMarq` step)
- **License:** OpenCV is `Apache-2.0`; `modules/calib3d/src/ippe.cpp` is additionally based on code under the BSD-3-Clause license below.
- **Source:** <https://github.com/opencv/opencv> (`modules/calib3d/src/ippe.cpp`, `modules/calib3d/src/compat_ptsetreg.cpp`)

```
Copyright 2017 Toby Collins
Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice, this
   list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its contributors may
   be used to endorse or promote products derived from this software without
   specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO,
THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE
USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## Pretrained Model Weights

The shipped ONNX models under `ml_detector_models/` were fine-tuned by the Sulimo authors from the following publicly released checkpoints:

- **RTMO-t body7** (`rtmo-t_8xb32-600e_body7-416x416-f48f75cb_20231219.pth`), OpenMMLab MMPose model zoo (no separate license stated for the weights). Initial weights of the main net (`ml_detector_models/ml_main_net/`).
- **YOLOX-tiny COCO** (`yolox_tiny_8x8_300e_coco_20211124_171234-b4047906.pth`), OpenMMLab MMDetection model zoo (no separate license stated for the weights). Backbone initialisation of the GSC trunk (`ml_detector_models/gsc/`).

These checkpoints were trained by OpenMMLab on COCO and the body7 human-pose mix (COCO, AI Challenger, CrowdPose, MPII, sub-JHMDB, Halpe, PoseTrack18); each dataset is subject to its own terms (MPII's are non-commercial). Rendered training backgrounds use [Poly Haven](https://polyhaven.com) assets (`CC0-1.0`). Real-footage corner labels were made with [CoTracker3](https://github.com/facebookresearch/co-tracker) (`CC-BY-NC-4.0`), used as a tool and not distributed. Full citations: [`docs/references.md`](docs/references.md).

---

## External (Non-Vendored) Build & Runtime Dependencies

The following external packages are installed separately by the user or build scripts and are **not** vendored in this repository:

- **ROS 2 Humble** (`Apache-2.0`)
- **Gazebo Harmonic** (`Apache-2.0`)
- **Betaflight 4.4.3 SITL** (`GPL-3.0-only`) — cloned and built externally by simulation setup scripts (`tools/betaflight/build_sitl.sh`); interacts with this stack solely over UDP/MSP sockets.
- **OpenCV**, **NumPy**, **SciPy**, **PyYAML**, **pytest** — standard open-source scientific Python/C++ libraries.
- **ONNX Runtime** (`MIT`) — CPU reference backend for the learned detector (`flight_client/gate_net.py`).
- **PyTorch** (`BSD-3-Clause`), **MMPose / MMDetection / MMCV / MMEngine / MMDeploy** (`Apache-2.0`) — used offline to train and export the shipped models; not needed at run time.
- **Blender** (`GPL-2.0-or-later`) — used offline for rendered test fixtures; not linked or distributed.
- **NVIDIA CUDA / TensorRT** — proprietary NVIDIA SDKs used optionally for GPU perception builds (`AIGP_GPU_NODES=ON`).
