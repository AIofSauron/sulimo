---
description: Install Sulimo on Ubuntu 22.04 (native or WSL2): Python environment, C++ native extensions, ROS 2 Humble, Gazebo Harmonic, Betaflight 4.4.3 SITL, and Jetson setup.
---

# Setup

How to set up a development machine (**Ubuntu 22.04** native or **WSL2**) for unit testing, Gate SLAM, Gazebo Harmonic + Betaflight 4.4.3 Lockstep SITL simulation, and physical Jetson deployment.

---

## 1. Python Environment (Unit Tests, SLAM, Trajectory & Analysis Tools)

Sulimo requires **Python 3.10+** with standard scientific packages (`numpy`, `scipy`, `pandas`, `matplotlib`, `opencv`, `pyyaml`, `pyserial`, `pytest`, `mkdocs-material`).

On Ubuntu 22.04 / WSL2:

```bash
# Option A: virtual environment (recommended on Ubuntu 22.04)
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip numpy scipy pandas matplotlib pyyaml pyserial pytest opencv-python rich mkdocs mkdocs-material

# Option B: conda environment from environment.yml
conda env create -f environment.yml
conda activate aigp
```

Install the in-repo ONNX weights and verify repository integrity right away:

```bash
bash tools/fetch_models.sh
python3 tools/check_fast.py
```

---

## 2. Building Native C++ Python Extensions (`native/build.sh`)

The core estimator, control laws, classical/V2 detectors, MSP driver, logger, and sequencer live in `native/` (Eigen 3.4.0 and pybind11 2.13.6 are vendored under `native/third_party/`).

Install build prerequisites on Ubuntu 22.04:

```bash
sudo apt-get update
sudo apt-get install -y build-essential cmake pkg-config libopencv-dev \
    libgstreamer1.0-dev libgstreamer-plugins-base1.0-dev python3-dev
```

Build the modules into `flight_client/`:

```bash
# CPU-only build (works on any Linux/WSL2 machine, no NVIDIA GPU needed)
bash native/build.sh --cuda 0 all

# Or automatic CUDA build when nvcc is installed
bash native/build.sh --cuda auto all
```

`native/build.sh` reads zero environment variables; use CLI flags (`--python`, `--cxx`, `--out`, `--cuda 0|1|auto`, `--trt-root`, `--if-changed`) to customize builds.

---

## 3. ROS 2 Humble & Gazebo Harmonic (Simulation)

Install ROS 2 Humble, `colcon`, and Gazebo Harmonic packages on Ubuntu 22.04 (native or WSL2):

```bash
# 1. Install Gazebo Harmonic from packages.osrfoundation.org, then ROS 2 + workspace deps
sudo bash ros2_ws/install_deps.sh

# 2. For headless CPU-only Gazebo rendering (no NVIDIA GPU required):
sudo apt-get install -y libgl1-mesa-dri libegl1-mesa
```

### Choose Your Build Path

#### CPU-Only Simulator Build (No GPU / CUDA / TensorRT)

Builds Betaflight 4.4.3 Lockstep SITL, CPU native modules, and the ROS 2 workspace with `-DAIGP_CORE_CUDA=OFF -DAIGP_GPU_NODES=OFF`:

```bash
python3 tools/scenario.py scenarios/setup_sim_cpu.yaml
```

Or build the ROS 2 workspace directly:

```bash
bash ros2_ws/build.sh --base ~/aigp_ros2 -DAIGP_CORE_CUDA=OFF -DAIGP_GPU_NODES=OFF --parallel-workers 4
```

#### GPU / TensorRT Build (`ml_gsc` + Camera Stage)

Requires CUDA 12.x (`nvcc`) and TensorRT 10.3:

```bash
# Build local TensorRT engines from the in-repo ONNX weights
bash tools/fetch_models.sh
python3 onboard/net_engine.py build models/learned/sim90_exposure_wide_epoch_1_head_only.l0.top64.dcccpu.onnx --decode rtmo_dcc_cpu
python3 onboard/net_engine.py build models/learned/gsc_e2l_640x384.qb_int8.onnx --precision int8 --decode none

# Build Betaflight SITL, CUDA native modules, and full GPU ROS 2 workspace
python3 tools/scenario.py scenarios/setup_sim.yaml
```

If TensorRT is installed in a non-system folder (for example `/opt/trt103`), pass `-DAIGP_TRT_ROOT=/opt/trt103` to `ros2_ws/build.sh` and `--trt-root /opt/trt103` to `onboard/net_engine.py`.

---

## 4. Machine-Local Paths (`local.yaml`)

Sulimo never reads environment variables for machine paths. Copy `local.example.yaml` to `local.yaml` (gitignored) to customize where your ROS 2 build, Betaflight SITL builds, and flight logs live:

```yaml
ros_ws: ~/aigp_ros2
betaflight_lockstep: ~/betaflight-4.4.3-lockstep
betaflight: ~/betaflight-4.4.3
sitl_configs: ~/bf_sitl
flightlogs: ~/flightlogs
```

Every tool (`tools/scenario.py`, `sync-drone.sh`, `tools/flight_run.py`, `tools/replay/`) reads `local.yaml` via `tools/localcfg.py`. On WSL2, keep `ros_ws` and `betaflight*` on the Linux filesystem (`~/...`) rather than `/mnt/c/...` for 5-10x faster builds.

---

## Reaching a board

When deploying to a physical Jetson Orin NX, define SSH aliases in `~/.ssh/config` for each aircraft so `HostKeyAlias` isolates each board's host key on the shared NVIDIA USB-gadget address `192.168.55.1`:

```sshconfig
Host <drone>
  HostName 192.168.55.1
  User <board-user>
  IdentityFile ~/.ssh/id_ed25519
  HostKeyAlias <drone>

Host <drone>-wifi
  HostName <drone>.local
  User <board-user>
  IdentityFile ~/.ssh/id_ed25519
  HostKeyAlias <drone>
```

Copy your public key over USB once (`ssh-copy-id <drone>`), then name the board and configure its Wi-Fi:

```bash
# 1. Write ~/.drone_name on the board currently connected over USB
./sync-drone.sh <drone> name

# 2. Push code and configs to the board
./sync-drone.sh <drone> push

# 3. Set hostname to <drone>.local and configure Wi-Fi (prompts securely for password)
ssh -t <drone> "sudo bash ~/target/board_network.sh --ssid YOUR_WIFI_SSID"
```

Every `sync-drone.sh` command checks `~/.drone_name` on the board before copying anything so files for one airframe can never overwrite another. On Windows laptops experiencing 15 s USB drops, disable the board's RNDIS adapter and set static `192.168.55.100/24` on the NCM adapter ([Gimli's USB note](../drones/gimli.md#the-cable-on-a-windows-laptop)).

On a brand-new JetPack 6.2 Jetson Orin NX, run:

```bash
ssh -t <drone> "sudo bash ~/target/provision.sh"
ssh -t <drone> "sudo bash ~/ros2_ws/install_deps.sh --jetson"
ssh -t <drone> "sudo bash ~/target/msp/setup_jetson_uart.sh --apply"
```

---

## Next

Continue to [First run](first-run.md) or jump straight into [Tutorial 1: Running Your First Simulated Race](../tutorials/first-simulated-race.md).
