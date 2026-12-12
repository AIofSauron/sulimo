# Add a Drone

Checklist for bringing up a brand-new airframe `<drone>` (Jetson Orin NX + Betaflight 4.4.3 FC + IMX477 camera) from bare hardware to autonomous flight. For a full narrative walkthrough including simulation plant setup and speed progression, see [Tutorial 2: Adding and Tuning a New Drone](../tutorials/add-and-tune-drone.md).

!!! tip "Non-8-inch 6S airframes (e.g., 5-inch racers or 4S packs)"
    Committed defaults (`liftoff_throttle: 0.18`, `hover_v_ref: 23.2`, `--cells 6`, SE(3) drag/leads, `--radius 0.27`, and `cam_dt_ms: -22.0`) target the 8" 6S fleet. Before flying another class, review [Adapting Track B to a Different Airframe Class](../tutorials/add-and-tune-drone.md#adapting-track-b-to-another-airframe).

---

## 1. Register `<drone>` in the Repository

1. **Create the mirror marker folder:** Create `jetson-mirror/target/<drone>/README.md` (copy an existing drone's README) and add the ignore/keep pair to `.gitignore`:
   ```gitignore
   jetson-mirror/target/<drone>/*
   !jetson-mirror/target/<drone>/README.md
   ```
   `sync-drone.sh` discovers valid drone names from `jetson-mirror/target/<drone>/`.
2. **Create `calibration/<drone>/`:** Add an initial `calibration/<drone>/README.md` (placeholders until measurements are taken).
3. **Add SSH aliases** (`<drone>` over `192.168.55.1` USB and `<drone>-wifi` over `<drone>.local`) with `HostKeyAlias <drone>` in `~/.ssh/config` ([Setup](../getting-started/setup.md#reaching-a-board)). On Windows, disable the board's RNDIS adapter and assign static `192.168.55.100/24` to its NCM adapter ([Gimli's USB note](../drones/gimli.md#the-cable-on-a-windows-laptop)).

---

## 2. Name and Provision the Jetson

Connect the board over USB and verify your SSH key works, then run:

```bash
# Write ~/.drone_name on the board
./sync-drone.sh <drone> name

# Push initial scripts so board_network.sh and provision.sh exist on the Jetson
./sync-drone.sh <drone> push

# Set hostname to <drone>.local and configure Wi-Fi (prompts for password interactively)
ssh -t <drone> "sudo bash ~/target/board_network.sh --ssid YOUR_WIFI_SSID"
```

On a fresh JetPack 6.2 image, install OpenCV headers, CUDA/JetPack, ROS 2 Humble, and the `/dev/betaflight` UART udev rule:

```bash
ssh -t <drone> "sudo bash ~/target/provision.sh"
ssh -t <drone> "sudo bash ~/ros2_ws/install_deps.sh --jetson"
ssh -t <drone> "sudo bash ~/target/msp/setup_jetson_uart.sh --apply"
```

---

## 3. Configure and Back Up the Flight Controller (Props Off!)

!!! danger "Remove propellers before powering the FC on the bench"
    Always remove all propellers before plugging in a battery for Betaflight CLI writes, MSP override checks, or dry runs.

On the Jetson, apply and verify the canonical racing FC baseline (`msp_override_channels_mask = 15`, `runaway_takeoff_prevention = OFF`, `acc_lpf_hz = 25`, `1000 deg/s` linear Betaflight rates on `rateprofile 0`, `serial_update_rate_hz = 2000`, MSP 460800) without touching per-drone accelerometer offsets:

```bash
python3 ~/target/msp/fc_race_setup.py --apply --date YYYY-MM-DD
```

Copy the resulting single live dump directory into `onboard/fc_config/<drone>/<date>_<label>/` (ensuring **live ELRS bind phrases and `mcu_id` are redacted to `<REDACTED>`** before committing to any public repo!). Check that `throttle_limit_type = OFF`, `motor_output_limit = 100`, `map AETR1234`, and `aux 5` has no always-on ANGLE range for RATE flights. Audit the whole fleet with:

```bash
python3 onboard/msp/fc_race_setup.py --check-fleet
```

---

## 4. Calibrate Sensors and Populate `onboard/autonomy.yaml`

Run the guided calibration suite ([Calibrate a drone](calibrate-a-drone.md) / [Tutorial 6: Calibrating a Real Quadcopter](../tutorials/calibrating-quadcopter.md)):

```bash
./cal <drone> --wifi
```

This produces:

1. **6-side accelerometer fit:** Install offsets on the FC (`acc_calibration`) and put `accel_scale: [1/sx, 1/sy, 1/sz]` (note the **reciprocal**—a gain the ESKF multiplies by!) into `onboard/autonomy.yaml` under `drones.<drone>:`.
2. **20-minute static IMU log:** Compute Allan deviation and bias drift to set `sigma_wb0` in `onboard/autonomy.yaml`.
3. **ChArUco camera intrinsics & mount measurements:** Save `calibration/<drone>/camera_intrinsics.json` including `pad_camera_height_m`, `camera_offset_body_m`, and `camera_tilt_deg`.
4. **Initial `pid_profile`** (0-indexed CLI number: Betaflight Configurator profile 1 = `0`, profile 3 = `2`).

---

## 5. Build ROS 2 Nodes, Build TensorRT Engines, and Run Preflight

```bash
# From laptop: push updated calibrations, FC dump, courses, and models
bash tools/fetch_models.sh
./sync-drone.sh <drone> push --wifi

# On the Jetson: build ROS 2 workspace and both TensorRT engines
bash ~/ros2_ws/build.sh
python3 ~/target/net_engine.py build ~/models/learned/sim90_exposure_wide_epoch_1_head_only.l0.top64.dcccpu.onnx --decode rtmo_dcc_cpu
python3 ~/target/net_engine.py build ~/models/learned/gsc_e2l_640x384.qb_int8.onnx --precision int8 --decode none

# Run preflight + props-off dry run
python3 ~/tools/preflight_day_one.py --drone <drone> --run runs/planned/ml_gsc_cage_hover.yaml
ros2 launch aigp_nodes drone.launch.py run:=runs/planned/ml_gsc_cage_hover.yaml drone:=<drone>
```

---

## 6. Measure `hover_throttle` in the Practice Cage

PREFLIGHT refuses to fly on the shared `defaults.hover_throttle` value. Fly a short netted-cage hover (`runs/planned/ml_gsc_cage_hover.yaml` or `cage_hover_25deg.yaml` matching your camera mount tilt), pull the log, and fit hover throttle normalized to `23.2 V`:

```bash
./sync-drone.sh <drone> quick
python3 onboard/pad_run_report.py <flightlogs>/quick/<drone>/<run>
```

Record the reported `hover_throttle` and `hover_v_ref: 23.2` under `drones.<drone>:` in `onboard/autonomy.yaml` and re-push.

---

## 7. Add Documentation and Regenerate Reference Pages

1. Add `docs/drones/<drone>.md` (including `calibration/<drone>/README.md` via `--8<--`) and list it under `Drones:` in `mkdocs.yml`.
2. Add `<drone>` to `DRONES` in `tools/gen_docs.py` if you want it shown in the `autonomy.yaml` comparison table, then run:
   ```bash
   python3 tools/gen_docs.py
   python3 tools/check_fast.py
   mkdocs build --strict
   ```
