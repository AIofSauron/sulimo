# Flight Test Command Playbook

One ordered, copy-pasteable command sheet for setting up a collaborator's laptop, pushing the repo to a Jetson Orin drone, building ROS 2 and TensorRT engines, and running every bench, practice-cage hover, and course flight test.

For background on how the stack works, see [How to fly a flight test](flight-test.md) and [Deploy and fly](deploy-and-fly.md).

!!! danger "Safety rules (read before every powered test)"
    - **Two-switch radio:** **AUX1 = ARM**, **AUX5 = MSP OVERRIDE**. Flipping **AUX5 OFF** hands full manual RATE control back to the pilot immediately; **AUX1 OFF** kills motors. Software never drops override or disarms on its own.
    - **Dry by default:** `drone.launch.py` caps throttle at idle unless you explicitly type **`fly:=true`** on the command line.
    - **Never press Ctrl-C in SSH while airborne:** Wait for touchdown, pilot disarm (`AUX1 OFF`), override off (`AUX5 OFF`), and ~5 s for `camera.mkv` to flush before stopping the launch. Run live flights inside `tmux` so a Wi-Fi drop cannot terminate the graph.
    - **Stop the boot logger first:** Run `sudo ~/target/autolog.sh stop` on the Jetson before any dry run, flight, look, or calibration so nothing else holds the FC UART or camera.
    - **No environment variables anywhere:** Every setting is passed via run YAML, launch argument (`key:=value`), or `local.yaml` (`tools/test_no_environment.py` enforces this).

---

## Planned run files at a glance

Pass `drone:=<drone>` (for example `drone:=gimli`) at launch to fly any planned file on another airframe.

| Test stage | Run file | Law & controller | Where / purpose |
|---|---|---|---|
| **Stage 1A/1B — Cage RATE hover** | `runs/planned/ml_gsc_cage_hover.yaml` | `law: hover` (`HoverController`, `face_init_gate: true`) | 3 m × 3 m practice cage, gate 7.10 m ahead; 20 s hover at 1.40 m (`±0.9 m` fence); measures `hover_throttle` / `hover_v_ref` autonomously |
| **Stage 1C — Cage hover (0185 fusion)** | `runs/planned/ml_gsc_cage_hover_asflown_fusion.yaml` | `law: hover`, `0185` fusion settings | Optional A/B fallback if `view_corr` causes position jitter in the cage |
| **Stage 2A/2B — Cage SE(3) hover** | `runs/planned/ml_gsc_cage_se3_hover.yaml` | `law: course`, `course_law: se3` (`Se3Tracker`, `face_init_gate: true`) | Exercises the competition SE(3) tracker, `fc_throttle`, and quintic bridge on a 20 s stationary table inside `±0.9 m` |
| **Stage 3 — Venue course (primary)** | `runs/planned/ml_gsc_pq1_walked_frodo_0212_tilt00_lap60.yaml` | `se3` in RATE + `ml_gsc` (`g04`) | Venue walked map (`courses/pq1_walked_frodo_0212`, 4 m half-loop), 0° tilt, ~1 min/lap |
| **Stage 3 — Venue fallback (0185 fusion)** | `runs/planned/ml_gsc_pq1_walked_frodo_0212_tilt00_lap60_asflown_fusion.yaml` | `se3` + `ml_gsc`, `0185` fusion | First fallback after any fusion drift on the venue course |
| **Stage 3 — Venue fallback (no GSC)** | the primary file with `detector_mode:=ml` typed | `se3` + main net alone (`ml`) | Backup if GSC misbehaves on the Orin |
| **Stage 4 — Manual piloted logging** | `runs/planned/manual_<drone>.yaml` | Piloted (`manual_flight.py`) | Records full telemetry + `camera.mkv` (10 s pre-roll) during manual flights |

---

## Stage 0 — New collaborator setup, push, build & preflight (props OFF)

Replace `<drone>` with your airframe name (e.g. `gimli`).

### 0a. One-time laptop setup (Git Bash on Windows, or Linux/WSL)

```bash
# 1. Clone the repository and enter it
git clone <repo-url> AIGP-final
cd AIGP-final

# 2. Create machine-local config (gitignored): set your Python path and flightlogs folder
cp local.example.yaml local.yaml

# 3. Install & verify Neel's latest model weights (main net + GSC g04, sha256 0768637d87a1...)
bash tools/fetch_models.sh
bash tools/fetch_models.sh --verify-only
```

Add SSH aliases in `~/.ssh/config` so `./sync-drone.sh` can reach the board over USB (`192.168.55.1`) and Wi-Fi:

```sshconfig
Host <drone>
    HostName 192.168.55.1
    User <jetson-user>

Host <drone>-wifi
    HostName <jetson-wifi-ip>
    User <jetson-user>
```

*(Windows USB tether tip: if Windows installs the Jetson USB-C port as a broken RNDIS adapter and `192.168.55.1` does not answer, switch its driver in Device Manager to Microsoft `UsbNcm Host Device` and assign static IPv4 `192.168.55.100 / 255.255.255.0` — see [Gimli notes](../drones/gimli.md).)*

### 0b. Brand-new Jetson Orin only (JetPack 6.2, internet required)

Skip this block if the Jetson is already provisioned with ROS 2 Humble and NVIDIA OpenCV.

```bash
# On the laptop:
./sync-drone.sh <drone> name                               # writes ~/.drone_name once (verify by eye over USB)
scp onboard/provision.sh onboard/ros_in_every_shell.sh ros2_ws/install_deps.sh <drone>:
ssh -t <drone> 'sudo bash provision.sh'                    # camera stack, NVIDIA OpenCV, 25 W mode, groups
ssh -t <drone> 'sudo apt install nvidia-jetpack'           # CUDA and TensorRT, ~3.7 GB, if provision.sh says nvcc or trtexec MISSING
ssh -t <drone> 'sudo bash install_deps.sh --jetson'        # ROS 2 Humble, colcon, ffmpeg (ALWAYS pass --jetson)
```

A vendor's bare image has no CUDA toolkit and no TensorRT (Legolas, 2026-12-08): `provision.sh` ends with
`nvcc or trtexec MISSING`, and without them neither the native modules nor the engines build. Right after
`nvidia-jetpack`, its `nv-install-docker.service` installs Docker CE on its own and holds apt's lock for a minute or
so; if `install_deps.sh` stops on the lock (exit 100), wait for `systemctl status nv-install-docker` to finish and run
it again. Legolas's clock comes up stale after a power-off until NTP sets it over the Wi-Fi: before any build, wait
for `timedatectl` to say `System clock synchronized: yes` (`make` and colcon go by file times).

Reboot or re-login to the Jetson so `dialout` / `video` groups take effect.

### 0c. Push code & models to the Jetson

**On the laptop (repo root):**
```bash
./sync-drone.sh <drone> push --wifi        # drop --wifi to push over USB cable
```

Wait for `native modules ready on the board` and exit code `0`. *(If the Jetson is brand-new, configure its FC UART once right after the first push: `ssh -t <drone> 'sudo ~/target/msp/setup_jetson_uart.sh --apply'`.)*

### 0d. Build native C++, ROS 2, and TensorRT engines on the Jetson

**On the Jetson (over SSH):**
```bash
cd ~
sudo ~/target/autolog.sh stop              # ensure boot logger is not holding camera or UART
native/build.sh                            # Python-bound C++ modules
ros2_ws/build.sh                           # Release colcon build of aigp_core, aigp_msgs, aigp_nodes
```

Build both TensorRT engines on the board (required once per Jetson, and **again whenever ONNX weights change**):

```bash
cd ~
# Clear any stale GSC engine after a weights upgrade (e.g. to g04):
rm -f models/learned/gsc_e2l_640x384.qb_int8.int8.engine models/learned/gsc_e2l_640x384.qb_int8.int8.engine.json

python3 onboard/net_engine.py build \
  models/learned/sim90_exposure_wide_epoch_1_head_only.l0.top64.dcccpu.onnx \
  --decode rtmo_dcc_cpu

python3 onboard/net_engine.py build \
  models/learned/gsc_e2l_640x384.qb_int8.onnx \
  --out models/learned/gsc_e2l_640x384.qb_int8.int8.engine \
  --precision int8 --decode none
```

### 0e. Day-one preflight & props-off bench checks (`S1–S13`)

**On the Jetson (props OFF, battery connected, radio disarmed):**
```bash
source /opt/ros/humble/setup.bash && source ~/ros2_ws/install/setup.bash

# 10-point read-only preflight against the cage hover file (and/or the venue course file):
python3 tools/preflight_day_one.py --drone <drone> --run runs/planned/ml_gsc_cage_hover.yaml
python3 tools/preflight_day_one.py --drone <drone> --run runs/planned/ml_gsc_pq1_walked_frodo_0212_tilt00_lap60.yaml

# Optional: benchmark all 5 detector modes at 25 W (advisory, switches nothing)
python3 tools/preflight_day_one.py --drone <drone> --run runs/planned/ml_gsc_pq1_walked_frodo_0212_tilt00_lap60.yaml --all-modes
```

Run the props-off bench safety checks **S1–S13** in [Day-one test matrix](day-one-test-matrix.md#the-rate-safeguards-of-2026-12-07-on-the-jetson-and-the-fc) before your first powered flight on a new airframe — especially **S4** (tilt by hand with the control loop stalled and confirm sticks push back toward level on both roll and pitch) and **S10–S13** (camera restart, row stride, and GSC pool).

*(Optional outside-the-cage lighting check before flying a new venue:)*
```bash
source /opt/ros/humble/setup.bash && source ~/ros2_ws/install/setup.bash
ros2 launch aigp_nodes look.launch.py run:=runs/planned/ml_gsc_pq1_walked_frodo_0212_tilt00_lap60.yaml drone:=<drone> look_s:=120
python3 tools/look_eval.py run ~/flightlogs/NNNN_look --drone <drone> --label "Orin 25 W"
```

---

## Stage 1 — Practice cage RATE hover (`HoverController`) & autonomous hover-throttle calibration

**Setup:** 3 m × 3 m net (`±1.5 m` walls, ceiling ≥ 4 m), one full-size gate centred **7.10 m** ahead of the pad (`courses/cage_gate_7m10/`), camera mounted **0°**, drone placed at cage centre facing the gate.

### Stage 1A — Dry run (props OFF)

**On the Jetson:**
```bash
source /opt/ros/humble/setup.bash && source ~/ros2_ws/install/setup.bash
ros2 launch aigp_nodes drone.launch.py run:=runs/planned/ml_gsc_cage_hover.yaml drone:=<drone>
```

**Verify:**
1. The console prints `drone        <drone>, dry run (props off)`. **Arm only after it prints `preflight    PASS, arm now`.** Since
   2026-12-10 it shows only the target lap, the drone, the camera angle and the detector, what is done, each lap's time, and every
   warning and error. Add `verbose:=true` to the launch for the whole console as before (the banner, every phase and verdict), or
   `log_level:=info` for the nodes' INFO lines and the settings table too.
2. Flip `AUX1` (ARM) → `ARMED_IDLE`.
3. Flip `AUX5` (OVERRIDE) → `RAMP` measures `camera_pitch` within `4.0°` of `0°`, acquires start pose near `(0, 0)` and 10 map fixes, then steps `TAKEOFF → HOVER → LAND` at idle throttle.
4. Tilt the drone gently by hand during dry `HOVER` and verify roll/pitch/yaw sticks oppose the tilt and turn back toward the gate.
5. Disarm (`AUX1 OFF`), override off (`AUX5 OFF`), wait 5 s, Ctrl-C.

### Stage 1B — Live RATE hover (props ON)

Start `tmux` on the Jetson so a Wi-Fi drop cannot interrupt the flight:
```bash
tmux new -s fly
source /opt/ros/humble/setup.bash && source ~/ros2_ws/install/setup.bash
ros2 launch aigp_nodes drone.launch.py run:=runs/planned/ml_gsc_cage_hover.yaml drone:=<drone> fly:=true
```

**Execution & pass criteria:**
- Confirm banner says **`FLY -- PROPS ON`** and `READY`.
- Pilot arms (`AUX1 ON`), then flips override (`AUX5 ON`) and holds.
- Drone climbs at `0.3 m/s` to `1.40 m`, holds steady for `20 s` inside `±0.9 m` while actively keeping its nose pointed at the gate, then descends at `0.3 m/s` and settles.
- Pilot disarms (`AUX1 OFF`), flips override off (`AUX5 OFF`), waits 5 s, then stops the launch.
- **Abort immediately** (`AUX5 OFF` to take manual control, or `AUX1 OFF` to kill) if the drone approaches within ~0.5 m of the net or oscillates in roll/pitch/yaw.

### Lock in the autonomously measured `hover_throttle` and `hover_v_ref`

**On the laptop:**
```bash
./sync-drone.sh <drone> quick --wifi
python3 onboard/pad_run_report.py "<flightlogs>/quick/<drone>/<RUN>"
```

Look for the **`-- hover throttle fit:`** block printed by `pad_run_report.py`, for example:
```text
-- hover throttle fit: 860 settled samples (17.2 s): median 0.2284 (std 0.0031) at loaded 23.45 V (at 23.2 V: 0.2309)
   autonomy.yaml:  hover_throttle: 0.228   hover_v_ref: 23.45
```

1. Copy the measured `hover_throttle:` and `hover_v_ref:` into `drones.<drone>:` in `onboard/autonomy.yaml`.
2. Re-push to the board (`./sync-drone.sh <drone> push --wifi`) before Stage 2 or course flights.

### Stage 1C — Optional fusion A/B (`0185` fusion fallback)

If Stage 1B showed position jitter or estimator jumps from `view_corr`:
```bash
source /opt/ros/humble/setup.bash && source ~/ros2_ws/install/setup.bash
ros2 launch aigp_nodes drone.launch.py run:=runs/planned/ml_gsc_cage_hover_asflown_fusion.yaml drone:=<drone> fly:=true
```

---

## Stage 2 — Practice cage stationary SE(3) hover (`Se3Tracker`)

Only run Stage 2 after Stage 1B is clean and `<drone>`'s measured `hover_throttle` / `hover_v_ref` are saved and pushed.

### Stage 2A — Dry run (props OFF)

```bash
source /opt/ros/humble/setup.bash && source ~/ros2_ws/install/setup.bash
ros2 launch aigp_nodes drone.launch.py run:=runs/planned/ml_gsc_cage_se3_hover.yaml drone:=<drone>
```

Verify `TAKEOFF → HOVER (2 s) → COURSE (20 s stationary se3 table) → LAND` completes cleanly with `done 1`.

### Stage 2B — Live SE(3) hover (props ON, inside `tmux`)

```bash
source /opt/ros/humble/setup.bash && source ~/ros2_ws/install/setup.bash
ros2 launch aigp_nodes drone.launch.py run:=runs/planned/ml_gsc_cage_se3_hover.yaml drone:=<drone> fly:=true
```

**Verify in the pulled report (`pad_run_report.py`):** smooth `HOVER → COURSE` handover (no altitude step), `cross-track` stayed well inside `±0.5 m`, `done 1`, and clean descent.

---

## Stage 3 — Course flights & fallbacks

### Primary venue course (`courses/pq1_walked_frodo_0212`, 0° tilt, ~1 min/lap)

**Dry run (props OFF):**
```bash
source /opt/ros/humble/setup.bash && source ~/ros2_ws/install/setup.bash
ros2 launch aigp_nodes drone.launch.py run:=runs/planned/ml_gsc_pq1_walked_frodo_0212_tilt00_lap60.yaml drone:=<drone>
```

**Powered flight (props ON, inside `tmux`):**
```bash
source /opt/ros/humble/setup.bash && source ~/ros2_ws/install/setup.bash
ros2 launch aigp_nodes drone.launch.py run:=runs/planned/ml_gsc_pq1_walked_frodo_0212_tilt00_lap60.yaml drone:=<drone> fly:=true
```

### Mapping a rebuilt course on day one (SLAM walk)

Camera mounted **0°**, props **OFF**, drone on start box nose north. **On the laptop:**
```bash
./walk-course <drone> prep
# record the walk and make its sightings: walk-the-course.md, "Recording a walk" (./walk-course no longer records, 2026-12-08)
./walk-course <drone> map RUN
./walk-course <drone> course
./sync-drone.sh <drone> push --wifi
```
Then fly the generated file `runs/planned/ml_gsc_pq1_walked_NNNN_tilt00_lap60.yaml`.

### One-line fallback commands (swap the `run:=` path)

```bash
# 1. Fusion fallback (exact 0185 fusion model; try first after any drift/crash):
ros2 launch aigp_nodes drone.launch.py run:=runs/planned/ml_gsc_pq1_walked_frodo_0212_tilt00_lap60_asflown_fusion.yaml drone:=<drone> fly:=true

# 2. Main net alone (no GSC):
ros2 launch aigp_nodes drone.launch.py run:=runs/planned/ml_gsc_pq1_walked_frodo_0212_tilt00_lap60.yaml detector_mode:=ml drone:=<drone> fly:=true

# 3. Nominal PQ1 survey course instead of walked Frodo map:
ros2 launch aigp_nodes drone.launch.py run:=runs/planned/ml_gsc_course_tilt00_lap60.yaml drone:=<drone> fly:=true
```

No planned file flies V3 or V1pV2 since 2026-12-10 (the files still named `v1pv2_gsc_*`, `ml_*` and `v3*` fly ML + GSC): either needs a
run file of its own, [Flying another detector](use-gsc.md#flying-another-detector).

---

## Stage 4 — Manual piloted logging & post-flight pulls

### Piloted manual flight recorder (telemetry + `camera.mkv`)

Nothing else may hold the camera or FC UART (`sudo ~/target/autolog.sh stop`). **On the Jetson:**
```bash
python3 ~/target/manual_flight.py --run runs/planned/manual_<drone>.yaml
```
Wait for `RECORDING READY`; each arm/disarm cycle writes one run folder under `~/flightlogs/`. Press Ctrl-C after landing and disarming.

### Pull logs & generate reports (on the laptop)

```bash
# Fast pull (logs + CSVs, skips video — seconds over Wi-Fi):
./sync-drone.sh <drone> quick --wifi

# Full pull (includes camera.mkv + target mirror):
./sync-drone.sh <drone> pull --wifi

# Pad / hover / course report (includes autonomous hover_throttle fit):
python3 onboard/pad_run_report.py "<flightlogs>/<drone>/<RUN>"

# Plant comparison (after fast/course flights):
python3 tools/sysid/plant_compare.py "<flightlogs>/<drone>/<RUN>" --out ~/plant_compare_<RUN>
```

---

## Quick troubleshooting

| Symptom | Fix |
|---|---|
| `PREFLIGHT` fails `hover throttle` | Measure in Stage 1B and set `drones.<drone>.hover_throttle` + `hover_v_ref` in `onboard/autonomy.yaml`, then push. |
| `PREFLIGHT` fails `rate curves` or `receiver map` | In Betaflight CLI: confirm `rates_type = BETAFLIGHT`, `map AETR1234`, `save`. |
| `PREFLIGHT` fails `ACRO (no ANGLE/HORIZON)` | Remove always-on ANGLE aux range (`aux 5`) in Betaflight, `save`, take a fresh `dump all` under `onboard/fc_config/<drone>/`, push. |
| `PREFLIGHT` fails `camera: no camera frames` | Run `sudo ~/target/autolog.sh stop`; if still dark, run `sudo ~/target/camera-bind-check.sh`. |
| `NOT TAKING OFF` on `camera_pitch` | Camera mount tilt differs from `camera_tilt_planned_deg` by > `4.0°` — adjust physical camera mount (never FC trim). |
| Stale-engine WARNING at startup | Delete the `.engine` + `.engine.json` on the Jetson and rebuild (Stage 0d). |
| USB push drops or fails mid-transfer | Re-run with `--wifi` (`./sync-drone.sh <drone> push --wifi`); `push` now aborts non-zero on any dropped transfer. |
