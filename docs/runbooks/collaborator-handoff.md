# Collaborator Handoff & Hover Test Overview

A high-level orientation for collaborators bringing up a physical Jetson Orin airframe and running our practice-cage hover tests before moving to the full venue course.

For exact copy-pasteable commands at every step, go straight to **[Flight Test Command Playbook](flight-test-commands.md)**.

---

## Goal

Validate the competition ROS 2 C++ flight stack (**Betaflight RATE mode + `ml_gsc` TensorRT gate perception + 15-state ESKF & map fusion + `se3` geometric control**) on a physical drone in a **3 m × 3 m practice cage** with one full-size gate placed **7.10 m ahead** of the start pad (`courses/cage_gate_7m10/`), then lock in the drone's measured hover throttle before full-course flights.

---

## Step-by-step checklist

1. **Laptop setup & model weights (Stage 0a)**
   - Clone `AIGP-final`, copy `local.example.yaml` to `local.yaml`, configure `~/.ssh/config` aliases (`<drone>` on `192.168.55.1` over USB and `<drone>-wifi` over Wi-Fi), and run `bash tools/fetch_models.sh --verify-only` to install Neel's latest weights (main net + GSC `g04`).
   - Windows USB tether tip: if `192.168.55.1` does not answer over USB-C, switch the adapter to Microsoft `UsbNcm Host Device` with static IPv4 `192.168.55.100/24` ([Gimli notes](../drones/gimli.md)).
2. **Push code to the Jetson & build (Stages 0b–0d)**
   - Push the working tree with `./sync-drone.sh <drone> push --wifi` (on a brand-new Jetson, run `onboard/provision.sh` and `ros2_ws/install_deps.sh --jetson` first, then `setup_jetson_uart.sh --apply` after the first push).
   - On the Jetson, stop the boot logger (`sudo ~/target/autolog.sh stop`), build native modules (`native/build.sh`), build ROS 2 (`ros2_ws/build.sh`), and build both TensorRT engines (main net + GSC `g04` INT8).
3. **Props-off preflight & bench safety checks (Stage 0e)**
   - Run the 10-point read-only `tools/preflight_day_one.py` check against the cage hover run file (and venue run file).
   - Run the props-off bench checks **S1–S13** in [Day-one test matrix](day-one-test-matrix.md#the-rate-safeguards-of-2026-12-07-on-the-jetson-and-the-fc) — especially **S4** (verify RATE level-hold stick directions on roll and pitch by hand) and **S10–S13** (camera restart, row stride, and GSC pool).
4. **Stage 1 — Practice cage RATE hover (`runs/planned/ml_gsc_cage_hover.yaml`)**
   - Run a **props-off dry run** first (confirm `READY`, pad camera tilt within `4°` of `0°`, start pose near `(0, 0)`, 10 map fixes, and correct stick directions when tilted by hand).
   - Run a **live 20 s hover** (`fly:=true`, inside `tmux`) at 1.40 m inside the `±0.9 m` geofence (`face_init_gate: true` keeps the nose pointed at the gate).
   - **Key deliverable:** Pull the log (`./sync-drone.sh <drone> quick --wifi`) and run `python3 onboard/pad_run_report.py <run_dir>`. Record the `-- hover throttle fit` output (`hover_throttle` and `hover_v_ref`), save both into `drones.<drone>:` in `onboard/autonomy.yaml`, and re-push to the drone. *(If `view_corr` causes jitter in the cage, try the `0185` fusion A/B file `runs/planned/ml_gsc_cage_hover_asflown_fusion.yaml`.)*
5. **Stage 2 — Practice cage stationary SE(3) hover (`runs/planned/ml_gsc_cage_se3_hover.yaml`)**
   - Only after Stage 1 is clean and the measured `hover_throttle` / `hover_v_ref` are pushed.
   - Run a **props-off dry run**, then a **live 20 s stationary SE(3) hover** (`fly:=true`, inside `tmux`). This validates the full competition `Se3Tracker`, quintic handover bridge, `fc_throttle`, and latency predictor inside `±0.9 m`.
6. **Pull & share logs**
   - Pull every run (`quick --wifi` for fast telemetry/CSVs, `pull --wifi` for full logs + `camera.mkv`) and share the `pad_run_report.py` summary plus any warnings or errors in `events.txt`.
   - Once Stages 1 and 2 pass cleanly, the drone is cleared for **Stage 3** (full venue course flights on `runs/planned/ml_gsc_pq1_walked_frodo_0212_tilt00_lap60.yaml` or a fresh SLAM walk).

---

## Key safety & operating rules

- **Two-switch radio:** **AUX1 = ARM**, **AUX5 = MSP OVERRIDE**. Flipping **AUX5 OFF** hands full manual RATE control back to the pilot immediately; **AUX1 OFF** kills motors. Software never drops override or disarms on its own.
- **Dry by default:** `drone.launch.py` caps throttle at idle unless `fly:=true` is explicitly typed on the command line.
- **Never press Ctrl-C in SSH while airborne:** Wait for touchdown, pilot disarm (`AUX1 OFF`), override off (`AUX5 OFF`), and ~5 s for `camera.mkv` to flush before stopping the launch. Run powered flights inside `tmux` so a Wi-Fi drop cannot terminate the graph.
- **Stop the boot logger first:** Always run `sudo ~/target/autolog.sh stop` on the Jetson before any dry run, flight, look, or calibration so nothing else holds the FC UART or camera.
- **No environment variables:** Every setting lives in a run YAML, launch argument (`key:=value`), or `local.yaml` (`tools/test_no_environment.py` enforces zero environment variables across the repo).

---

## Documentation map

| What you need | Document |
|---|---|
| **Copy-paste commands for every stage (start here)** | [Flight Test Command Playbook](flight-test-commands.md) |
| Full flight-test procedure & explanations | [How to fly a flight test](flight-test.md) |
| Props-off safety bench checks (`S1–S13`) | [Day-one test matrix](day-one-test-matrix.md) |
| Laptop setup, SSH aliases & repo layout | [Setup](../getting-started/setup.md) |
| Gimli airframe notes & Windows USB tether fix | [Gimli](../drones/gimli.md) |
| Adding & calibrating a new airframe | [Add a drone](add-a-drone.md) · [Calibrate a drone](calibrate-a-drone.md) |
| Model weights & TensorRT engine builds | [Get the models](get-the-models.md) |
| 10-point preflight reference | [Day-one preflight](day-one-preflight.md) |
| Full wiki index | [Home](../index.md) *(build locally with `mkdocs build`)* |
