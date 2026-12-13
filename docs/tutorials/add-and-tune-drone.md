---
description: Add a custom quadcopter (5-inch to 10-inch) to Sulimo in Gazebo Harmonic + Betaflight SITL (no hardware needed) or onboard a real Jetson Orin NX racing drone.
---

# Tutorial 2: Adding and Tuning a New Drone

!!! abstract "Tutorial Overview"
    - **Goal:** Define a custom quadcopter airframe (5" to 10") in Gazebo + Betaflight SITL or onboard a physical Jetson Orin NX + Betaflight 4.4.3 aircraft.
    - **Tutorial level:** Intermediate
    - **Estimated time:** ~15 minutes (Track A: Simulation) · ~60 minutes (Track B: Hardware)

You can add a new quadcopter to Sulimo in two ways:

- **Track A — Simulation Only (No Hardware Needed):** Model any custom quadcopter (5" racer, 7" freestyle, 10" heavy lift, custom camera lens or tilt) and fly it in Gazebo Harmonic + Betaflight 4.4.3 Lockstep SITL in ~10 minutes.
- **Track B — Real Physical Quadcopter:** Register a physical Jetson Orin NX + Betaflight airframe, calibrate its sensors, measure its hover throttle in a practice cage, and step up to full race speed.

For a compact hardware-only field checklist, see [Add a drone](../runbooks/add-a-drone.md).

---

## Track A: Add a Custom Drone in Simulation Only

Suppose you want to simulate a brand-new airframe named `racer5` (for example, a lighter 0.75 kg 5" 6S quadcopter with a 15° camera mount). You only need **four files**—no physical Jetson or flight controller required.

### Step 1: Define the Quadcopter Physics (`tools/ros2/plant/racer5_plant.yaml`)

Copy `tools/ros2/plant/gollum_plant.yaml` to `tools/ros2/plant/racer5_plant.yaml` and edit its physical properties. Any key you omit falls back to the nominal default in `native/sim/plant.hpp`, and any misspelled key causes an immediate startup error.

Here are all supported plant parameters (`native/sim/plant_file.cpp`):

| Group | Keys | Example (5" 6S Racer) | Notes |
|---|---|---|---|
| **Airframe & inertia** | `mass_kg`, `ixx`, `iyy`, `izz`, `arm_m`, `rotor_above_cg_m`, `rotor_height_on_pad_m`, `strike_radius_m` | `mass_kg: 0.78`, `ixx: 0.0028`, `iyy: 0.0032`, `izz: 0.0052`, `arm_m: 0.115`, `strike_radius_m: 0.19` | `strike_radius_m` is the prop-tip radius checked against gate frames |
| **Props & motors** | `prop_diameter_m`, `ct0`, `cp0`, `kv_rpm_per_v`, `winding_r_ohm`, `no_load_a`, `rotor_inertia`, `esc_eff` | `prop_diameter_m: 0.127`, `ct0: 0.115`, `cp0: 0.055`, `kv_rpm_per_v: 1950`, `winding_r_ohm: 0.055`, `rotor_inertia: 6.0e-6` | 5" prop = `0.127 m`; 8" prop = `0.2032 m` |
| **Aerodynamics** | `drag_dx`, `drag_dy`, `drag_dz`, `k_h`, `body_cda_m2`, `ground_kb`, `air_density` | `drag_dx: 0.35`, `drag_dy: 0.35`, `body_cda_m2: 0.018` | Linear rotor drag (`1/s`) + quadratic body drag (`m²`) |
| **Battery pack** | `capacity_ah`, `cell_v_rest`, `pack_r0_ohm`, `pack_r1_ohm`, `pack_tau1_s`, `avionics_a` | `capacity_ah: 1.3`, `cell_v_rest: 4.15`, `pack_r0_ohm: 0.035`, `pack_r1_ohm: 0.030`, `pack_tau1_s: 10.0`, `avionics_a: 1.0` | 2-branch Thevenin sag model (`cell_v_rest` × `--cells`) |
| **IMU & vibration noise** *(optional)* | `imu_gyro_noise_dps`, `imu_acc_noise_mss`, `imu_gyro_bias_walk_dps`, `imu_acc_bias_walk_mss`, `imu_vib_acc_1x_mss`, `imu_vib_acc_3x_mss`, `imu_vib_gyro_1x_dps`, `imu_vib_gyro_3x_dps`, `imu_aaf_hz`, `current_meter_scale` | `imu_gyro_noise_dps: 0.003, 0.003, 0.003` | Per-axis `x, y, z` in body FRD. Omit any `imu_msp_*` line to turn that extra MSP noise term off |

### Step 2: Set Your Camera Lens & Mount (`calibration/racer5/camera_intrinsics.json`)

Create `calibration/racer5/` and copy a starting intrinsics file, then adjust resolution, focal length (`fx, fy`), distortion, camera mount tilt, and CG-to-camera offset:

```bash
mkdir -p calibration/racer5
cp calibration/gollum/camera_intrinsics.json calibration/racer5/camera_intrinsics.json
```

Key fields in `calibration/racer5/camera_intrinsics.json`:

```json
{
  "camera_matrix": [[1267.5, 0.0, 960.0], [0.0, 1267.5, 540.0], [0.0, 0.0, 1.0]],
  "distortion_coefficients": [[0.0, 0.0, 0.0, 0.0, 0.0]],
  "image_width": 1920,
  "image_height": 1080,
  "camera_tilt_deg": 15.0,
  "pad_camera_height_m": 0.06,
  "camera_offset_body_m": [0.09, 0.0, 0.01]
}
```

- Set `"distortion_coefficients": [[0, 0, 0, 0, 0]]` if you want an ideal distortion-free pinhole lens.
- `camera_offset_body_m` is `[x_forward, y_right, z_down]` from CG to the optical center (meters).

### Step 3: Register `racer5` in `onboard/autonomy.yaml` and Add an FC Config

1. **Add `drones.racer5:` to `onboard/autonomy.yaml`:**

   ```yaml
   drones:
     racer5:
       accel_scale: [1.0, 1.0, 1.0]
       sigma_wb0: 0.001
       hover_throttle: 0.18         # estimated hover stick at hover_v_ref (tune after a 20 s hover)
       hover_v_ref: 23.2            # loaded pack voltage (V) for hover_throttle
   ```

   !!! important "Every drone must declare its own `hover_throttle`"
       `sequencer_node` refuses to pass PREFLIGHT if a drone relies on the shared default `hover_throttle`.

2. **Give `racer5` a Betaflight configuration** (used by `bundle.py` and `sitl_setup.py`):
   Copy a reference RATE dump—for example Gimli's—into `onboard/fc_config/racer5/2026-01-01_1_sim/`:

   ```bash
   mkdir -p onboard/fc_config/racer5/2026-01-01_1_sim
   cp onboard/fc_config/gimli/2026-12-10_1_race_am_off/* onboard/fc_config/racer5/2026-01-01_1_sim/
   ```

   You can edit PIDs, filters, or rates directly inside `dump_all.txt`, then compile a Betaflight Lockstep SITL EEPROM for `racer5`:

   ```bash
   python3 -s tools/betaflight/sitl_setup.py \
       --drone racer5 \
       --lockstep \
       --rate \
       --sitl ~/betaflight-4.4.3-lockstep/obj/main/betaflight_SITL.elf \
       --work ~/bf_sitl/racer5_lockstep_rate
   ```

   *(Skip this step if you fly with `fc: model` instead of `fc: betaflight`.)*

### Step 4: Verify Offline and Fly `racer5` in Gazebo

Check that your bundle resolves cleanly without launching anything:

```bash
python3 tools/gen_docs.py
python3 -s tools/ros2/bundle.py \
    --run runs/planned/ml_gsc_course_tilt00_lap60.yaml \
    --set drone=racer5 \
    --print
```

Copy `sim/scenarios/course_gazebo_v3_cpu.yaml` to `sim/scenarios/racer5_cpu.yaml`, change:
- `drone: racer5`
- `sim.plant_file: tools/ros2/plant/racer5_plant.yaml`
- `sim.sitl_config: racer5_lockstep_rate`
- `--camera-tilt-planned-deg`, `params.DET_CAMERA_TILT_DEG`, and `--course-se3-table` to match your chosen `camera_tilt_deg`

Then launch:

```bash
python3 tools/scenario.py sim/scenarios/racer5_cpu.yaml
```

If the drone climbs too fast or sags in `HOVER`, run `python3 onboard/pad_run_report.py <result_dir>/attempt_01/runs/0001_auto` to read the measured hover throttle and update `drones.racer5.hover_throttle` in `onboard/autonomy.yaml`.

---

## Track B: Add a Real Physical Quadcopter (Jetson Orin NX + Betaflight)

If you are onboarding a physical aircraft (`<drone>`) to fly autonomously:

### Step 1: Register the Airframe & Mirror Directory

1. Create the board mirror directory so `./sync-drone.sh` recognizes `<drone>`:

   ```bash
   mkdir -p jetson-mirror/target/<drone>
   cp jetson-mirror/target/gimli/README.md jetson-mirror/target/<drone>/README.md
   ```

   Add these two lines to `.gitignore`:

   ```gitignore
   jetson-mirror/target/<drone>/*
   !jetson-mirror/target/<drone>/README.md
   ```

2. Complete Steps 2–3 from Track A (`calibration/<drone>/camera_intrinsics.json` placeholder, `drones.<drone>:` in `onboard/autonomy.yaml`).

### Step 2: Configure Betaflight 4.4.3 (Props OFF)

!!! danger "Props off!"
    Remove all propellers before bench power-up, Betaflight configuration, MSP tests, or dry runs.

With the Jetson connected to Betaflight on `/dev/betaflight` (460800 baud), apply Sulimo's canonical RATE racing setup:

```bash
python3 ~/target/msp/fc_race_setup.py --apply --date YYYY-MM-DD --why initial_setup
```

This configures `msp_override_channels_mask = 15`, `serial_update_rate_hz = 2000`, `runaway_takeoff_prevention = OFF`, `acc_lpf_hz = 25`, linear `1000 deg/s` rates on `rateprofile 0`, and RATE mode (`aux 5` empty).

Copy the resulting backup folder (`diff_all.txt`, `dump_all.txt`) into `onboard/fc_config/<drone>/<YYYY-MM-DD>_1_initial_setup/`, **redact any `elrs_bind_phrase_low`, `elrs_bind_phrase_high`, and `mcu_id` values to `<REDACTED>`**, and check the fleet:

```bash
python3 onboard/msp/fc_race_setup.py --check-fleet
```

### Step 3: Calibrate Sensors on Hardware

Run the guided calibration suite ([Tutorial 6: Calibrating a Real Quadcopter](calibrating-quadcopter.md)):

```bash
./cal <drone> --wifi
```

Update `onboard/autonomy.yaml` (`accel_scale` = **1 / six-side fit scale**, `sigma_wb0`) and `calibration/<drone>/camera_intrinsics.json` (`pad_camera_height_m`, `camera_offset_body_m`, `camera_tilt_deg`), then sync to the board:

```bash
./sync-drone.sh <drone> push --wifi
```

### Step 4: Props-Off Dry Run & Netted-Cage Hover Fit

1. **Props-off dry run** (verify PREFLIGHT passes and sequencer reaches `WAIT_ARM`):
   ```bash
   python3 ~/tools/preflight_day_one.py --drone <drone> --run runs/planned/ml_gsc_cage_hover.yaml
   ros2 launch aigp_nodes drone.launch.py run:=runs/planned/ml_gsc_cage_hover.yaml drone:=<drone>
   ```
2. **Netted-cage hover flight** (props on, pilot holding ARM + OVERRIDE; pick `ml_gsc_cage_hover.yaml` for 0°, `cage_hover_15deg.yaml` for 15°, or `cage_hover_25deg.yaml` for 25°):
   ```bash
   ros2 launch aigp_nodes drone.launch.py run:=runs/planned/cage_hover_25deg.yaml drone:=<drone> fly:=true
   ```
3. **Fit `hover_throttle` from the log:**
   ```bash
   ./sync-drone.sh <drone> quick
   python3 onboard/pad_run_report.py <flightlogs>/quick/<drone>/<run>
   ```
   Copy the normalized hover throttle at `23.2 V` into `drones.<drone>.hover_throttle` in `onboard/autonomy.yaml`, push again, and verify a clean stationary SE(3) hover (`runs/planned/cage_se3_hover_25deg.yaml`).

### Step 5: Step Up Race Speed Gradually

After each flight, inspect tracking error and sighting gaps ([Tutorial 7: Reading and Analyzing Flight Logs](analyzing-flight-logs.md)):

1. **Paced checkout (`~57 s/lap`, 0° mount):** `runs/planned/ml_gsc_pq1_walked_frodo_0212_tilt00_lap60.yaml`
2. **Moderate 25° race (`~15–16 s/lap`):** `runs/planned/race16_25.yaml` → `runs/planned/race15_25.yaml`
3. **Aggressive race (`~12–15 s/lap`):** `runs/planned/hybrid15_25.yaml` → `runs/planned/hybrid12_25.yaml`

### Adapting Track B to a Different Airframe Class (e.g., 5" Quad) {#adapting-track-b-to-another-airframe}

The committed hardware defaults in `onboard/autonomy.yaml`, `courses/`, and `runs/planned/` were tuned for the competition fleet's **8" 6S** airframes (`gollum`, `gimli`, `gandalf`, `frodo`, `legolas`). When bringing up a noticeably different physical class—such as a lighter 5" racer or a 4S pack—revisit these five items before your first autonomous flight:

1. **Tune Betaflight PIDs manually first:** `onboard/msp/fc_race_setup.py` configures MSP override (`msp_override_channels_mask = 15`), `1000 deg/s` linear rates, `acc_lpf_hz = 25`, `serial_update_rate_hz = 2000`, and `runaway_takeoff_prevention = OFF`, but does **not** touch Betaflight PIDs. Verify clean, oscillation-free manual `RATE`-mode flight in Betaflight before enabling autonomy.
2. **Override takeoff throttle & battery pack defaults (`onboard/autonomy.yaml`):**
   - `defaults.liftoff_throttle: 0.18` is sized for 8" 6S airframes hovering around `0.21–0.23`. On a high-TWR 5" quad (for example `hover_throttle` around `0.14–0.18`), set `liftoff_throttle` under `drones.<drone>:` safely below hover (roughly `0.85–0.90 × hover_throttle`) so `RAMP` does not jump off the pad.
   - `defaults.hover_v_ref: 23.2` and `--cells` (default `6`) assume a 6S LiPo. If flying a different cell count (e.g., 4S), set `cells: 4` and a matching loaded `hover_v_ref` (e.g., `15.4`) under `drones.<drone>:` so `min_cell_v: 3.4` preflight checks and voltage-compensated throttle scaling remain accurate.
3. **Revisit SE(3) drag, feedforward lead & state prediction:**
   - The SE(3) tracker's `--course-se3-drag` (`0.243, 0.243, 0.0 /s`), `--course-se3-ff-lead-s` (`0.05 s`), `--course-se3-predict-s` (`0.03 s`), and `kp`/`kv`/`kr` gains were tuned to the 8" plant (see [What to turn](../configuration/tuning.md) and [SE(3) limits](../configuration/se3-limits.md)).
   - Start with paced checkout tables and conservative gains; before pushing a lighter, snappier airframe to full race speed, record a [Piloted plant flight](../runbooks/piloted-plant-flight.md) (`onboard/manual_flight.py`) to check drag and attitude-response lag.
4. **Regenerate trajectories for your prop clearance & drag:**
   - Committed course tables assume 8" prop clearance (`--radius 0.27`) and `--drag 0.243 0.243 0` in `native/control/traj/gen_traj`.
   - Use `tools/traj/make_tilt_tables.py` with `--plant tools/ros2/plant/<drone>_plant.yaml` (or `--drag DX DY DZ`) and `--gen-args "--radius 0.19 ..."` to regenerate clearance-checked tables for a 5" frame (see [Tutorial 4: Generating Custom Trajectories](custom-trajectories.md)).
5. **Different camera or companion computer:**
   - `defaults.cam_dt_ms: -22.0` was measured on the Jetson Orin NX + IMX477 capture pipeline. If you use a different camera or driver, re-measure capture-to-timestamp offset against gyro rotation / ESKF innovation consistency (NIS) and override `cam_dt_ms` under `drones.<drone>:`.
   - The shipped `ml_gsc` ONNX models expect a similar wide-FOV monocular framing and aspect ratio; when starting with a markedly different sensor or lens, validate closed-loop flight with the classical detector (`detector_mode:=v3`) first before switching to `ml_gsc`.

---

## Final Verification

Whenever you add a drone or update `onboard/autonomy.yaml`:

```bash
python3 tools/gen_docs.py
python3 tools/check_fast.py
mkdocs build --strict
```

## Next Steps

- Adjust controller, estimator, and detector settings safely in [Tutorial 3: Changing Parameters](changing-parameters.md).
- Generate custom trajectories matched to your new airframe's prop radius and drag in [Tutorial 4: Generating Custom Trajectories](custom-trajectories.md).
- For hardware sensor calibration steps, see [Tutorial 6: Calibrating a Real Quadcopter](calibrating-quadcopter.md).
