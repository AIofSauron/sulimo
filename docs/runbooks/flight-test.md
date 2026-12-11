# How to fly a flight test

The complete, start-to-finish guide for flying the ROS 2 C++ stack (`se3` in Betaflight RATE + `ml_gsc`) on a physical Jetson Orin drone: **provisioning, pushing code, building ROS 2 & TensorRT engines, logging data, preflight checks, dry runs, practice-cage hover tests, powered flights, and pulling logs.**

!!! tip "Looking for a copy-paste command sheet for every bench, hover, and course test?"
    See **[Flight Test Command Playbook](flight-test-commands.md)** for the strictly ordered list of commands (Stage 0 setup & preflight → Stage 1 practice-cage RATE hover & autonomous hover-throttle fit → Stage 2 cage SE(3) hover → Stage 3 course flights & fallbacks → Stage 4 manual logging & pulls).

Where a step has deep detail, it links to its dedicated runbook so numbers are not duplicated in two places. Where a doc and a tool disagree, the tool's `--help` is the authority.

!!! danger "Safety rules before powering props"
    - **Two-switch radio:** **AUX1 = ARM**, **AUX5 = MSP OVERRIDE**. Flipping **override OFF** hands full manual control back to the pilot; **DISARM** kills motors immediately. Software **never** drops override or disarms on its own — in a stall it levels on the FC's attitude and holds hover throttle (`rate_stall_s: 0.2 s`) while waiting for the pilot.
    - **Dry by default:** `drone.launch.py` runs with throttle capped at idle unless you explicitly type **`fly:=true`** on the command line.
    - **Never hit Ctrl-C in SSH while the drone is airborne:** Ctrl-C terminates the ROS 2 launch directly. Always let the pilot flip override OFF / land and disarm first. (Run inside `tmux` if you want the launch to survive a Wi-Fi/SSH drop.)
    - **Stop the boot logger if installed:** Run `sudo ~/target/autolog.sh stop` before any flight, dry run, look, or calibration so nothing else holds the FC UART or camera.
    - **New airframes:** Every new drone (such as `gimli`) must have its own calibration, FC dump, and `drones.<drone>.hover_throttle` in `onboard/autonomy.yaml` — PREFLIGHT refuses to fly a real FC on the shared default. *(Note: `gimli` currently carries Gollum's `0.215` short-gear hover throttle until Gimli's first steady hover is measured.)*

---

## Quick-reference card (repeat flights)

Once a drone is provisioned, calibrated, and built (Steps 1–3), a normal flight cycle is five commands:

**On the laptop (Git Bash / WSL, from repo root):**
```bash
./sync-drone.sh <drone> push --wifi              # push code + models (drop --wifi for USB cable)
```

**On the Jetson (over SSH, props OFF → then props ON):**
```bash
source /opt/ros/humble/setup.bash && source ~/ros2_ws/install/setup.bash
python3 tools/preflight_day_one.py --drone <drone> --run runs/planned/ml_gsc_pq1_walked_frodo_0212_tilt00_lap60.yaml
ros2 launch aigp_nodes drone.launch.py run:=runs/planned/ml_gsc_pq1_walked_frodo_0212_tilt00_lap60.yaml drone:=<drone>           # dry run (props OFF)
ros2 launch aigp_nodes drone.launch.py run:=runs/planned/ml_gsc_pq1_walked_frodo_0212_tilt00_lap60.yaml drone:=<drone> fly:=true # flight (PROPS ON)
```

**Back on the laptop after landing:**
```bash
./sync-drone.sh <drone> quick --wifi             # fast pull (logs + CSVs, no video)
./sync-drone.sh <drone> pull --wifi              # full pull (includes camera.mkv)
```

*(The commands above fly the venue's as-measured course `courses/pq1_walked_frodo_0212`. For the nominal PQ1 survey course instead, use `runs/planned/ml_gsc_course_tilt00_lap60.yaml`; for a newly walked course from Step 4, use `runs/planned/ml_gsc_pq1_walked_NNNN_tilt00_lap60.yaml`.)*

---

## 1. One-time setup (new laptop or brand-new Jetson)

### 1a. Laptop prerequisites
| Item | What to do | Reference |
|---|---|---|
| Clone & machine config | `git clone` the repo, copy `local.example.yaml` to `local.yaml`, and set your Python and flight-logs paths | [Setup](../getting-started/setup.md) |
| SSH aliases | Add `<drone>` (`192.168.55.1` over USB) and `<drone>-wifi` to `~/.ssh/config`. On Windows, if USB tether loads a broken RNDIS driver, switch to Microsoft `UsbNcm Host Device` with static `192.168.55.100/24` | [Setup](../getting-started/setup.md#reaching-a-board), [Gimli](../drones/gimli.md) |
| Model weights | Run `bash tools/fetch_models.sh` (installs the main net + GSC `g04` weights from in-repo `ml_detector_models/`; pass `--url https://github.com/AIofSauron/sulimo/releases/download/assets-v1` once if you also need the optional probe/timing `*.mkv` clips), then `bash tools/fetch_models.sh --verify-only` | [Get the models](get-the-models.md) |
| Drone identity & calibration | Register the airframe, configure the FC in RATE, and calibrate camera + IMU + hover throttle | [Add a drone](add-a-drone.md), [Calibrate a drone](calibrate-a-drone.md) |

!!! warning "Required FC baseline (Betaflight)"
    For `se3` in RATE mode, the FC must have:
    - **RATE only:** no always-on ANGLE range (`aux 5` empty — remove `aux 5 1 4 900 2100` if present).
    - **`rates_type = BETAFLIGHT`**, **`map AETR1234`**, **`msp_override_channels_mask = 15`**, **`pid_profile = 2`** (or set `drones.<drone>.pid_profile` in `onboard/autonomy.yaml`).
    - **`serial_update_rate_hz = 2000`**, **`acc_lpf_hz = 10`**, **`small_angle = 180`**, **`dshot_bidir = ON`**, MSP UART at `460800`.
    - A fresh `dump all` saved under `onboard/fc_config/<drone>/` (keep **one** live dump there; archive older dumps under `calibration/<drone>/archive/`).

    Full checklist and what enforces each setting: [Calibrate a drone, step 2](calibrate-a-drone.md).

### 1b. Provision a brand-new Jetson Orin (JetPack 6.2, internet required)
Run these **before** your first `sync-drone.sh push` (the push builds native C++ on the board and needs these packages):

**On the laptop:**
```bash
scp onboard/provision.sh onboard/ros_in_every_shell.sh ros2_ws/install_deps.sh <drone>:
ssh -t <drone> 'sudo bash provision.sh'              # camera stack, NVIDIA OpenCV 4.8, 25 W power mode, dialout/video groups
ssh -t <drone> 'sudo bash install_deps.sh --jetson'  # ROS 2 Humble, colcon, ffmpeg (no Gazebo, leaves NVIDIA OpenCV untouched)
```

!!! warning "Always pass `--jetson`"
    Running `install_deps.sh` without `--jetson` installs Ubuntu OpenCV 4.5 / Gazebo and breaks NVIDIA's camera stack. The script refuses to run on a Jetson without `--jetson`.

Log out and back in (or reboot the Jetson) so group memberships (`dialout`, `video`) take effect. After your first push (Step 2), configure the FC UART once:

**On the Jetson:**
```bash
sudo ~/target/msp/setup_jetson_uart.sh --apply       # creates /dev/betaflight symlink, disables serial-getty on ttyTHS1
```

If a new Jetson has trouble seeing the camera or FC:
- Camera diagnostic: `sudo ~/target/camera-bind-check.sh`
- FC link check (props off): `python3 ~/target/msp/msp_bench.py info`

---

## 2. Put code and models on the drone

**On the laptop (from repo root):**
```bash
./sync-drone.sh <drone> push           # over USB cable (ssh alias <drone>)
./sync-drone.sh <drone> push --wifi    # over Wi-Fi (ssh alias <drone>-wifi)
```

What `push` does:
- Verifies the board's `~/.drone_name` matches `<drone>` before copying anything.
- Copies your **current working tree** (committed or not) to `~` on the Jetson: `onboard/` → `~/target` (with `~/onboard` symlinked to `~/target`), `flight_client/`, `calibration/<drone>/`, `runs/`, `courses/`, `native/`, `ros2_ws/` sources (never `build/`/`install/`), required `tools/`, `se3` trajectory tables + manifest, and `models/` weights (**never `.engine` files**).
- Automatically runs `native/build.sh --if-changed` on the board. Wait for **`native modules ready on the board`**.
- Never deletes existing files or flight logs on the board.

*(Tip: if a USB cable drops mid-push on a board — seen on Gimli — use `--wifi`.)*

---

## 3. Build ROS 2 and TensorRT engines on the Jetson

Run this **on the Jetson** after pushing new C++ / ROS 2 code, or after any JetPack / TensorRT update.

### 3a. Build native modules & the ROS 2 workspace
```bash
cd ~
native/build.sh              # Python-bound C++ modules (needed by bundle.py and preflight)
ros2_ws/build.sh             # colcon Release build of aigp_core, aigp_msgs, aigp_nodes
```

- On JetPack 6.2, `ros2_ws/build.sh` finds CUDA and TensorRT automatically (no extra flags needed).
- A clean first build takes several minutes; incremental builds after small edits are much faster.
- Every terminal on the Jetson sources ROS 2 and the workspace by itself (since 2026-12-09): each push runs
  `onboard/ros_in_every_shell.sh`, which keeps one marked block in the board's `~/.bashrc` (interactive shells only: a
  terminal, tmux, `ssh <drone>`; scripts and `ssh <drone> command` are unchanged; `--remove` takes it out). A terminal
  opened before the push, or after a build that created the workspace for the first time, needs it once by hand (or a new terminal):
  ```bash
  source /opt/ros/humble/setup.bash && source ~/ros2_ws/install/setup.bash
  ```
  The `source` lines elsewhere in these runbooks are harmless to repeat.

### 3b. Build the two TensorRT engines on the board
Engines are GPU- and TensorRT-specific; an engine copied from another machine is refused at startup. Build both once on each Jetson — **and delete & rebuild the engine whenever ONNX weights change** (e.g. upgrading GSC to Neel's `g04` weights; an existing engine keeps its old weights and prints a stale-engine WARNING at launch):

```bash
cd ~
# Remove any stale GSC engine before rebuilding after a weights update:
rm -f models/learned/gsc_e2l_640x384.qb_int8.int8.engine models/learned/gsc_e2l_640x384.qb_int8.int8.engine.json

python3 onboard/net_engine.py build \
  models/learned/sim90_exposure_wide_epoch_1_head_only.l0.top64.dcccpu.onnx \
  --decode rtmo_dcc_cpu

python3 onboard/net_engine.py build \
  models/learned/gsc_e2l_640x384.qb_int8.onnx \
  --out models/learned/gsc_e2l_640x384.qb_int8.int8.engine \
  --precision int8 --decode none
```

### 3c. Props-off bench checks (once per airframe before first flight)
Before putting props on a new drone or after major control/camera changes, run checks **S1–S13** in [Day-one test matrix](day-one-test-matrix.md#the-rate-safeguards-of-2026-12-07-on-the-jetson-and-the-fc) — especially **S4** (stop the control loop, tilt the drone by hand, and verify the RATE leveller pushes sticks back toward level on both roll and pitch) and **S10–S13** (camera restart, row stride, and GSC pool).

### 3d. Confined practice-cage hover & autonomous hover-throttle fit (before course flights)
In a 3 m × 3 m net with one gate 7.10 m ahead (`courses/cage_gate_7m10/`), run the progressive hover tests in [Flight Test Command Playbook](flight-test-commands.md#stage-1-practice-cage-rate-hover-hovercontroller-autonomous-hover-throttle-calibration):
1. **Stage 1 (`runs/planned/ml_gsc_cage_hover.yaml`):** Dry run → live 20 s RATE hover (`face_init_gate: true`). Pull the log and run `python3 onboard/pad_run_report.py` — its `-- hover throttle fit` block outputs the exact `hover_throttle` and `hover_v_ref` to save in `onboard/autonomy.yaml` and re-push.
2. **Stage 2 (`runs/planned/ml_gsc_cage_se3_hover.yaml`):** Dry run → live 20 s stationary SE(3) hover (`Se3Tracker` inside `±0.9 m`).

---

## 4. Choose your run file (and map a rebuilt course)

Every flight is defined by **one run file** under `runs/planned/`. You do **not** need to copy all 12 run files for a new drone: pass **`drone:=<drone>`** at launch and the graph automatically uses `<drone>`'s calibration, `autonomy.yaml` entry, and single FC dump (clearing the run file's default `fc_dump:` unless you also type `fc_dump:=`).

| Choice | Default / Day-One Setting | Notes |
|---|---|---|
| **Practice cage hover (RATE / SE(3))** | `runs/planned/ml_gsc_cage_hover.yaml` / `ml_gsc_cage_se3_hover.yaml` | 3 m × 3 m net, gate 7.10 m ahead (`courses/cage_gate_7m10/`), `face_init_gate: true`, `±0.9 m` fence; Stage 1 measures `hover_throttle` autonomously |
| **Run file (measured venue)** | `runs/planned/ml_gsc_pq1_walked_frodo_0212_tilt00_lap60.yaml` | As-measured venue map (`courses/pq1_walked_frodo_0212`, 4 m half-loop), 0° tilt, ~1 min/lap, `ml_gsc` (`g04`) |
| **Run file (PQ1 survey)** | `runs/planned/ml_gsc_course_tilt00_lap60.yaml` | Nominal PQ1 survey (`courses/pq1`, 4 m half-loop), 0° tilt, ~57 s/lap (peak 3.8 m/s), `ml_gsc` |
| **Pace** | `lap60` (step up only after clean flights) | `pq1_walked_frodo_0212` has 4 m tables for unpaced (`0–45°`) and `lap45`/`lap60` (`0–25°`) plus `face_gate` twins; a slower pace is made with `tools/traj/make_tilt_tables.py --paced` (`docs/configuration/tuning.md`) |
| **Camera tilt** | `0°` (`camera_tilt_planned_deg: 0`) | Pad measures real tilt against Gate 1 and refuses takeoff if off by more than `4.0°` (`pad_tilt_tol_deg`) |
| **Heading policy** | `table` (look-ahead) or `face_gate` | Set `course_se3_heading: face_gate` in a run file to point directly at the next gate instead of look-ahead |
| **Detector mode** | `ml_gsc` (main net + GSC in one process) | Other modes (`v3_gsc`, `v3`, `ml`, `v1pv2_gsc`) have their own planned run files |

### Mapping a rebuilt venue course (when gates moved from PQ1)
Camera mounted **0° up**, props **OFF**, drone placed on the start box nose north. From the **laptop**:

```bash
./walk-course <drone> prep        # checks laptop g++/WSL table builder, camera file, and pushes code
# record the walk and make its sightings: walk-the-course.md, "Recording a walk" (./walk-course no longer records, 2026-12-08)
./walk-course <drone> map RUN     # solves SLAM map -> map.json + map.html
./walk-course <drone> course      # generates courses/pq1_walked_NNNN/ + its 0 deg lap60 run file
./sync-drone.sh <drone> push --wifi
```

From here on, fly the generated run file `runs/planned/ml_gsc_pq1_walked_NNNN_tilt00_lap60.yaml`. Detail: [Walk the course](walk-the-course.md).

---

## 5. Logging data and pre-flight checks

There are three ways the drone records data — all write numbered run folders under **`~/flightlogs/NNNN_<type>/`** on the Jetson (numbered sequentially because the Jetson has no RTC). Nothing is written to disk while disarmed; logs open when the FC arms and close cleanly after disarm.

### 5a. What an autonomous flight logs (`drone.launch.py`)
Every run of `drone.launch.py` automatically creates `~/flightlogs/NNNN_auto/` containing:
- **`flight.aigplog`** — binary log of all FC, IMU, estimator, map-fusion, guidance, and sequencer topics, including **`10 s` of pre-roll** before arming.
- **`camera.mkv` + `camera_video.json`** — hardware-encoded H.264 camera video (~1 MB/s), **ON by default**, starting **`10 s` before arming** so the video and flight log begin together. Pass `record_video:=false` if you need to disable it.
- **`events.txt`** — human-readable timeline of PREFLIGHT verdicts, phase transitions, warnings, and errors.
- **`bundle.json` + `meta.json`** — exact resolved configuration, code commit hash, and provenance.

### 5b. Recording piloted manual flights (for hover throttle & plant sysid)
Nothing else may hold the FC or camera (stop any ROS 2 launch and `sudo ~/target/autolog.sh stop`). On the **Jetson**:

```bash
python3 ~/target/manual_flight.py --run runs/planned/manual_<drone>.yaml
```

Wait for **`RECORDING READY`**. Each arm/disarm cycle writes one numbered folder under `~/flightlogs/` with full telemetry + `camera.mkv` (10 s pre-roll). Press Ctrl-C after landing and disarming. Detail: [Piloted plant flight](piloted-plant-flight.md).

*(Optional boot-time recorder: `sudo ~/target/autolog.sh install` starts `sysid_logger.py --armed-only` automatically on boot; always run `sudo ~/target/autolog.sh stop` before launching ROS 2 or calibration.)*

### 5c. Outside-the-cage verification (props OFF, before entering the cage)
Hold or set the drone outside the netting pointed at the course, battery in, transmitter disarmed. On the **Jetson**:

1. **Run the 10-point day-one preflight** (read-only, never arms):
   ```bash
   source /opt/ros/humble/setup.bash && source ~/ros2_ws/install/setup.bash
   python3 tools/preflight_day_one.py --drone <drone> --run runs/planned/ml_gsc_course_tilt00_lap60.yaml
   ```
   All 10 checks must PASS (identity, models, engines, 25 W power mode, camera, `ffmpeg`, read-only FC check, live `mode_probe`, bundled replay, and run-file tilt/table check). Detail: [Day-one preflight](day-one-preflight.md).

2. **Benchmark detector modes on this board at 25 W** *(advisory; switches nothing)*:
   ```bash
   python3 tools/preflight_day_one.py --drone <drone> --run runs/planned/ml_gsc_course_tilt00_lap60.yaml --all-modes
   python3 tools/time_detector.py --drone <drone>
   ```

3. **Record a 2-minute venue "look" and evaluate detectors on real venue lighting:**
   Set the drone still for the first 2 seconds, then point it around the course:
   ```bash
   ros2 launch aigp_nodes look.launch.py run:=runs/planned/ml_gsc_course_tilt00_lap60.yaml drone:=<drone> look_s:=120
   ```
   `look.launch.py` has no guidance/sequencer and runs `fc_link_node` in read-only mode (cannot arm or send RC). Then evaluate every detector mode on the recorded venue frames:
   ```bash
   python3 tools/look_eval.py run ~/flightlogs/NNNN_look --drone <drone> --label "Orin 25 W"
   ```
   *(Automatically reads the camera tilt from the look's `bundle.json`; pass `--camera-tilt-deg DEG` to override.)*

---

## 6. Dry run on the pad (props OFF)

Place the drone on the start box facing Gate 1, **props OFF**, battery in, pilot on transmitter. On the **Jetson**:

```bash
source /opt/ros/humble/setup.bash && source ~/ros2_ws/install/setup.bash
ros2 launch aigp_nodes drone.launch.py run:=runs/planned/ml_gsc_course_tilt00_lap60.yaml drone:=<drone>
```

The console prints **`dry run (props off)`** beside the drone's name (throttle is hard-capped at idle in both guidance and `fc_link_node`, while sticks still move for direction checks). Verify in order:

1. **PREFLIGHT verdict:** `preflight    PASS, arm now` (if `NOT READY: ...`, fix the named check before proceeding).
2. **`WAIT_ARM`** (phase names below are the sequencer's; the console shows them with `verbose:=true`): pilot flips **AUX1 (ARM)** → enters `ARMED_IDLE`, opens the run folder.
3. **Pad vision & tilt:** pilot flips **AUX5 (OVERRIDE)** → `RAMP` measures `camera_pitch` against Gate 1 (must be `OK` within `4°` of planned tilt) and acquires the start pose + 10 map fixes.
4. **Timed dry phases:** `TAKEOFF` → `HOVER` → `COURSE` → `LAND` run on timers with motors at idle, ending at `dry run landing timer`.
5. Pilot **disarms (AUX1 OFF)** and flips **override OFF (AUX5 OFF)**; wait a few seconds for the run log and `camera.mkv` to close, then Ctrl-C.

---

## 7. Powered autonomous flight (props ON)

!!! danger "Final go / no-go checklist before `fly:=true`"
    - Inside net or flight cage; people clear.
    - USB cable unplugged.
    - `autolog.sh` stopped (`sudo ~/target/autolog.sh stop`).
    - Pilot holding transmitter: **AUX1 (ARM) OFF**, **AUX5 (OVERRIDE) OFF**, hands on sticks.
    - Dry run on this exact run file just passed cleanly.

On the **Jetson** (ideally inside `tmux` so a Wi-Fi drop cannot kill the launch):

```bash
source /opt/ros/humble/setup.bash && source ~/ros2_ws/install/setup.bash
ros2 launch aigp_nodes drone.launch.py run:=runs/planned/ml_gsc_course_tilt00_lap60.yaml drone:=<drone> fly:=true
```

Verify the console's `drone` line says **`PROPS ON`**. Then on the pad:

1. **Wait for `preflight    PASS, arm now`** in the console.
2. **Pilot arms (`AUX1 ON`):** enters `ARMED_IDLE`; the run folder (`flight.aigplog` + `camera.mkv`) opens with 10 s of pre-roll.
3. **Pilot engages autonomy (`AUX5 ON` and hold):**
   - `RAMP`: verifies `rc_echo`, measures pad camera tilt, acquires start pose and 10 map fixes (~2–3 s).
   - `TAKEOFF` → `HOVER` (`climb_mps: 0.3`, `hover_s: 2.0`) → smooth quintic bridge into `COURSE` → `LAND`.
4. **After touchdown:** pilot **disarms (`AUX1 OFF`)**, then flips **override OFF (`AUX5 OFF`)**. Wait ~5 s for `camera.mkv` to flush and close cleanly before pressing Ctrl-C.

**In-flight emergency / takeover:**
- **Flip `AUX5 OFF`** → instant manual pilot control (`HANDBACK`).
- **Flip `AUX1 OFF`** → immediate motor kill.
- **Do not press Ctrl-C while flying.**

---

## 8. After the flight (pulling logs & reading the run)

On the **laptop** (from repo root, Git Bash / WSL):

```bash
# Fast fetch (seconds over Wi-Fi; skips camera.mkv, auto-exports csv/ under flightlogs/quick/<drone>/<RUN>/)
./sync-drone.sh <drone> quick --wifi

# Full fetch (includes camera.mkv + mirrors ~/target, auto-exports csv/ under flightlogs/<drone>/<RUN>/)
./sync-drone.sh <drone> pull --wifi
```

*(Drop `--wifi` to pull over the USB cable. Logs save under your `local.yaml` `flightlogs:` folder — never inside the git repo.)*

### Read the run report & compare against the plant
```bash
# Summary of preflight, pad tilt, autonomous steady-hover throttle fit, map fixes, gate crossings, and events
python3 onboard/pad_run_report.py "<flightlogs>/<drone>/<RUN>"

# Plant comparison (especially after fast flights; check the Coverage block first)
python3 tools/sysid/plant_compare.py "<flightlogs>/<drone>/<RUN>" --out ~/plant_compare_<RUN>
```

### See the detections and the path against the plan
```bash
# The flight's own ML + GSC sightings drawn on its camera.mkv (360p), with where the estimate put the map's gates; needs the full pull
python3 tools/video/flight_detections.py <drone>/latest:4 --out-dir ~/Documents/"AI Grand Prix"/analysis/<drone>_<date>

# The planned se3 path against the estimated position: top view with the gates and the geofence, progress, height, cross-track, speed
python3 tools/traj/plot_flight.py <drone>/latest:4 --out-dir ~/Documents/"AI Grand Prix"/analysis/<drone>_<date>
```

A run is a directory, `<drone>/NNNN` or `<drone>/latest:N` (the N newest auto runs) under `flightlogs:`. The estimate is the
drone's own belief, so the plot shows control error, not where the drone was; the video's grey map squares against the real gates
are the check on the estimate. What is drawn and why: each tool's docstring; first made for Legolas 0012-0015 (2026-12-08).

Detail on reading CSVs and topics: [Logging and reading a run](../architecture/logging.md) and [After each fast flight](after-each-fast-flight.md).

---

## 9. Troubleshooting & fallback

**After any unexpected drift or crash, check the map fusion first:** the day-one run file enables view correlation (`gate_map_view_corr: true`). To fall back to the exact fusion model flown at PQ1 (`0185`), switch to `runs/planned/ml_gsc_course_tilt00_lap60_asflown_fusion.yaml` — see [Deploy and fly — "If a flight fails or crashes"](deploy-and-fly.md#if-a-flight-fails-or-crashes-check-this-first).

| Symptom | What to check |
|---|---|
| `PREFLIGHT` says `not ready: [hover throttle]` | Measure and set `drones.<drone>.hover_throttle` (and `hover_v_ref`) in `onboard/autonomy.yaml` (or pass `--hover-throttle` during hover calibration). |
| `PREFLIGHT` fails `rate curves` or `receiver map` | Set `rates_type = BETAFLIGHT` and `map AETR1234` in Betaflight CLI, then `save`. |
| `PREFLIGHT` fails `ACRO (no ANGLE/HORIZON)` | Remove `aux 5 1 4 900 2100` in Betaflight, `save`, take a fresh `dump all`, and push. |
| `PREFLIGHT` fails `camera: not running` | Check `sudo ~/target/autolog.sh stop`, then run `sudo ~/target/camera-bind-check.sh`. |
| `NOT TAKING OFF` on `camera_pitch` | Measured tilt is > `4.0°` from `camera_tilt_planned_deg`. Adjust the camera mount or pick the matching tilt table — never change FC trim. |
| `FcDumpError` (two dumps found) | Keep only one live dump under `onboard/fc_config/<drone>/` (move old dumps to `calibration/<drone>/archive/`), or pass `fc_dump:=NAME`. |
| Engine refused or stale-engine WARNING at startup | Delete the old `.engine` + `.engine.json` and rebuild on the board (Step 3b); engines are tied to the Jetson's exact GPU, TensorRT version, and ONNX weights (`g04` sha256 `0768637d87a1...`). |
| More symptoms | [Troubleshooting](troubleshooting.md) · [Deploy and fly](deploy-and-fly.md) · [Run file reference](run-file.md) |
