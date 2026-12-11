# Tutorial 2: Adding and Tuning a New Drone

This tutorial walks through registering a brand-new racing quadcopter (`<drone>`) in Sulimo, configuring its Betaflight 4.4.3 flight controller, validating its bundle offline, simulating it with a custom plant file, measuring its real hover throttle in a practice cage, and stepping up to full-speed race trajectories.

For a quick reference checklist, see [Add a drone](../runbooks/add-a-drone.md).

---

## Step 1: Register `<drone>` in the Repository

1. **Create the board mirror directory** so `sync-drone.sh` recognizes `<drone>`:

   ```bash
   mkdir -p jetson-mirror/target/<drone>
   cp jetson-mirror/target/gimli/README.md jetson-mirror/target/<drone>/README.md
   ```

   Add these two lines to `.gitignore`:

   ```gitignore
   jetson-mirror/target/<drone>/*
   !jetson-mirror/target/<drone>/README.md
   ```

2. **Create the calibration folder** with an initial placeholder intrinsics file (copy from a similar IMX477 airframe until you run ChArUco calibration):

   ```bash
   mkdir -p calibration/<drone>
   cp calibration/gimli/camera_intrinsics.json calibration/<drone>/camera_intrinsics.json
   ```

   Create `calibration/<drone>/README.md` noting that measurements are pending.

3. **Add `drones.<drone>:` to `onboard/autonomy.yaml`:**

   ```yaml
   drones:
     <drone>:
       accel_scale: [1.0, 1.0, 1.0]    # replace with 1 / six-side fit scale
       sigma_wb0: 0.001                # rad/s, replace after 20-min static IMU log
       hover_throttle: 0.215           # replace after first cage hover
       hover_v_ref: 23.2               # V loaded at hover_throttle measurement
   ```

   !!! important "PREFLIGHT refuses unmeasured hover throttle"
       `sequencer_node` refuses to pass PREFLIGHT if a drone falls back to the shared `defaults.hover_throttle`. Every airframe must declare its own `hover_throttle` and `hover_v_ref` under `drones.<drone>:`.

---

## Step 2: Configure the Flight Controller & Commit a Reference Dump

!!! danger "Props off!"
    Always remove all propellers before powering the aircraft on the bench for Betaflight setup, MSP checks, or dry runs.

On the Jetson (connected to Betaflight over `/dev/betaflight` at 460800 baud), apply Sulimo's canonical RATE racing configuration:

```bash
python3 ~/target/msp/fc_race_setup.py --apply --date YYYY-MM-DD --why initial_setup
```

This configures and verifies:
- `msp_override_channels_mask = 15` (roll, pitch, throttle, yaw)
- `serial_update_rate_hz = 2000`, MSP at `460800`
- `runaway_takeoff_prevention = OFF` (required for high-tilt / Split-S maneuvers)
- `acc_lpf_hz = 25`
- `1000 deg/s` linear Betaflight rates on `rateprofile 0` (`rc_rate = 55`, `srate = 89`, `expo = 0`)
- `aux 5` empty (RATE mode, no always-on ANGLE)

Copy the single resulting backup folder (`diff_all.txt`, `dump_all.txt`) into `onboard/fc_config/<drone>/<YYYY-MM-DD>_1_initial_setup/`.

!!! warning "Redact secrets before committing"
    Before committing any FC dump to git, replace `set elrs_bind_phrase_low`, `set elrs_bind_phrase_high`, and `mcu_id` values with `<REDACTED>`.

Verify all committed FC configs from your laptop:

```bash
python3 onboard/msp/fc_race_setup.py --check-fleet
```

---

## Step 3: Verify the Flight Bundle Offline (`bundle.py --print`)

Before touching hardware, verify that your new airframe resolves every parameter and passes every startup invariant:

```bash
python3 -s tools/ros2/bundle.py \
    --run runs/planned/ml_gsc_cage_hover.yaml \
    --set drone=<drone> \
    --print
```

Check the printed summary for:
- `drone: <drone>`
- `fc_dump:` pointing to your new `onboard/fc_config/<drone>/...` folder
- `camera_intrinsics:` pointing to `calibration/<drone>/camera_intrinsics.json`
- `FLIGHT: DRY RUN` (props-off default)
- `ros: domain_id 0` with localhost-only `fastdds_local`

---

## Step 4: Create a Plant File & Test in Gazebo (Optional)

If your airframe differs significantly in mass, inertia, or thrust-to-weight ratio from the reference 8" quad, copy `tools/ros2/plant/gollum_plant.yaml` to `tools/ros2/plant/<drone>_plant.yaml` and update:

- `mass_kg` and diagonal inertia `inertia_kgm2`
- `hover_throttle` and `hover_v_ref`
- Rotor drag (`drag_dx`, `drag_dy`) once measured from flight logs (`tools/sysid/plant_compare.py`)

Test your custom plant in Gazebo by setting `sim.plant_file: tools/ros2/plant/<drone>_plant.yaml` in a copy of `sim/scenarios/course_gazebo_v3_cpu.yaml` or `course_gazebo_tilt00_lap60.yaml`.

---

## Step 5: Calibrate Sensors on Hardware

Run the guided calibration workflow ([Tutorial 5: Calibrating a Real Quadcopter](calibrating-quadcopter.md)):

```bash
./cal <drone> --wifi
```

Update `onboard/autonomy.yaml` (`accel_scale` = **1 / fit scale**, `sigma_wb0`) and `calibration/<drone>/camera_intrinsics.json` (`pad_camera_height_m`, `camera_offset_body_m`, `camera_tilt_deg`), then push to the board:

```bash
./sync-drone.sh <drone> push --wifi
```

---

## Step 6: Measure Real `hover_throttle` in the Practice Cage

1. **Props-off dry run:**
   ```bash
   python3 ~/tools/preflight_day_one.py --drone <drone> --run runs/planned/ml_gsc_cage_hover.yaml
   ros2 launch aigp_nodes drone.launch.py run:=runs/planned/ml_gsc_cage_hover.yaml drone:=<drone>
   ```
   Verify all preflight checks pass and the sequencer reaches `WAIT_ARM`.

2. **Netted-cage hover flight (props on, pilot holding ARM + OVERRIDE):**
   Pick the cage hover template matching your camera mount tilt (`ml_gsc_cage_hover.yaml` for 0°, `cage_hover_15deg.yaml` for 15°, `cage_hover_25deg.yaml` for 25°):
   ```bash
   ros2 launch aigp_nodes drone.launch.py run:=runs/planned/cage_hover_25deg.yaml drone:=<drone> fly:=true
   ```

3. **Pull the log and fit `hover_throttle`:**
   ```bash
   ./sync-drone.sh <drone> quick
   python3 onboard/pad_run_report.py <flightlogs>/quick/<drone>/<run>
   ```
   Copy the normalized hover throttle at `23.2 V` into `onboard/autonomy.yaml` under `drones.<drone>:`, push again, and verify a clean stationary SE(3) hover (`runs/planned/cage_se3_hover_25deg.yaml`).

---

## Step 7: Progressive Speed Envelope on the Course

Always step up pace gradually while reviewing tracking error and valid-fix gaps after every flight ([Tutorial 6: Reading and Analyzing Flight Logs](analyzing-flight-logs.md)):

1. **Paced checkout (`~57 s/lap`, 0° mount):** `runs/planned/ml_gsc_pq1_walked_frodo_0212_tilt00_lap60.yaml`
2. **Moderate 25° race (`~15–16 s/lap`):** `runs/planned/race16_25.yaml` -> `runs/planned/race15_25.yaml`
3. **Aggressive hybrid/race (`~12–15 s/lap`):** `runs/planned/hybrid15_25.yaml` -> `runs/planned/hybrid12_25.yaml`

After fast flights, compare simulated vs. real dynamics with `tools/sysid/plant_compare.py` ([After each fast flight](../runbooks/after-each-fast-flight.md)) to refine drag and thrust parameters.

---

## Step 8: Document and Verify

Add `docs/drones/<drone>.md`, register it in `mkdocs.yml`, optionally add `<drone>` to `DRONES` in `tools/gen_docs.py`, and run:

```bash
python3 tools/gen_docs.py
python3 tools/check_fast.py
mkdocs build --strict
```
