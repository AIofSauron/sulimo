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

## External (Non-Vendored) Build & Runtime Dependencies

The following external packages are installed separately by the user or build scripts and are **not** vendored in this repository:

- **ROS 2 Humble** (`Apache-2.0`)
- **Gazebo Harmonic** (`Apache-2.0`)
- **Betaflight 4.4.3 SITL** (`GPL-3.0-only`) — cloned and built externally by simulation setup scripts (`tools/betaflight/build_sitl.sh`); interacts with this stack solely over UDP/MSP sockets.
- **OpenCV**, **NumPy**, **SciPy**, **PyYAML**, **pytest** — standard open-source scientific Python/C++ libraries.
- **NVIDIA CUDA / TensorRT** — proprietary NVIDIA SDKs used optionally for GPU perception builds (`AIGP_GPU_NODES=ON`).
