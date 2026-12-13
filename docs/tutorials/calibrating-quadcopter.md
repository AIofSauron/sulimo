---
description: Step-by-step hardware calibration for autonomous racing quadcopters: Betaflight 4.4.3 RATE setup, 6-side accelerometer, static IMU Allan variance, ChArUco camera, and hover throttle.
---

# Tutorial 6: Calibrating a Real Quadcopter

!!! abstract "Tutorial Overview"
    - **Goal:** Run the complete per-airframe hardware calibration sequence (Betaflight baseline, 6-side accelerometer, static IMU Allan variance, ChArUco camera intrinsics/mount, and cage hover throttle).
    - **Tutorial level:** Hardware Bring-Up
    - **Estimated time:** ~45 minutes (including 20-minute static IMU log)

Accurate monocular autonomous racing depends on five per-airframe calibrations: **FC baseline & rates**, **6-side accelerometer**, **static gyro bias drift (Allan variance)**, **ChArUco camera intrinsics + mount geometry**, and **voltage-normalized hover throttle**. This tutorial walks through each step safely using Sulimo's guided `./cal` tool.

!!! danger "Mandatory Safety Rules"
    - **Props OFF** for Steps 1 through 5 (bench FC setup, accelerometer, static IMU, camera calibration, and dry runs).
    - **Netted practice cage + human pilot holding ARM & OVERRIDE switches** for Step 6 (hover throttle flight).
    - **Never commit** raw ELRS bind phrases, SSH host key fingerprints, or `mcu_id` values to a public repository.

---

## Step 1: Flight Controller Baseline & Backup (Props Off)

Verify `/dev/betaflight` answers MSP on the Jetson, then apply and back up the canonical RATE racing configuration:

```bash
# On the Jetson (battery connected, props OFF)
python3 ~/target/msp/fc_race_setup.py --apply --date YYYY-MM-DD --why recal_baseline
```

Confirm:
- `msp_override_channels_mask = 15`, `serial_update_rate_hz = 2000`, MSP baud `460800`
- `acc_lpf_hz = 25`, `runaway_takeoff_prevention = OFF`, `aux 5` empty (RATE)
- `throttle_limit_type = OFF`, `motor_output_limit = 100`, `map AETR1234`

Copy the live dump directory into `onboard/fc_config/<drone>/` on your laptop (redacting `elrs_bind_phrase_*` and `mcu_id` to `<REDACTED>`).

---

## Step 2: 6-Side Accelerometer Calibration

Run the accelerometer step of `./cal`:

```bash
./cal <drone> --wifi --only accel
```

What happens:
1. Temporarily clears Betaflight's `acc_calibration` offsets.
2. Prompts you to place the quadcopter stationary and square on all **six orthogonal faces** (level, inverted, nose-down, nose-up, left-side-down, right-side-down), collecting 5,000 samples per side (~7.4 s each, gyro < 0.1 deg/s).
3. Fits the 3-axis offset and scale vector (`calibration/<drone>/<date>_accel_six_side.json`).
4. Installs the integer offsets onto Betaflight (`acc_calibration = X,Y,Z,1`) and reads them back after reboot. *(If the FC goes silent after a CLI reboot, power-cycle the battery and verify with `python3 ~/target/msp/imu_check.py`.)*

!!! warning "Inverted `accel_scale` convention!"
    The 6-side fit reports sensor scale `[sx, sy, sz]` (measured / true). The ESKF **multiplies** raw accelerometer readings by `accel_scale`, so `onboard/autonomy.yaml` MUST store the **reciprocal**:

    ```yaml
    accel_scale: [1/sx, 1/sy, 1/sz]
    ```

    Use `tools/calibrate_drone.py`'s computed `accel_gain` value directly—never paste the raw fit scale into `autonomy.yaml`, which would double the error instead of removing it.

Check rest gravity after installation:

```bash
ssh <drone>-wifi "python3 ~/target/msp/imu_check.py"
```

Expect `|a|` within `1.000 ± 0.005 g`, `0` CRC errors, and IMU rate `~200 Hz`.

---

## Step 3: 20-Minute Static IMU Log (Gyro Bias Prior `sigma_wb0`)

Place the quadcopter level on an undisturbed, vibration-free surface (props off, battery or clean bench power) and log 20 minutes of static IMU data:

```bash
./cal <drone> --wifi --only static --static-s 1200
```

`tools/imu_calibrate.py --long` computes the Allan deviation curve and total gyro bias drift across all three axes (`calibration/<drone>/<date>_imu_static_1200s.json`).

Set `drones.<drone>.sigma_wb0` in `onboard/autonomy.yaml` using the fleet rule:
- Take the largest single-axis drift (deg/s) over the 20-minute log, multiply by `3`, convert to `rad/s`, and round up to the nearest `0.0005` step (typical well-behaved ICM42688P values are `0.0005` to `0.001 rad/s`).

---

## Step 4: Camera Intrinsics (ChArUco Board)

Print or mount a rigid flat **7×5 ChArUco board** (`36 mm` squares, `27 mm` markers, `DICT_5X5_100`).

1. Verify the camera captures native **1920×1080 @ 30 fps** (Argus sensor mode 1, not scaled 4K) and is sharply focused at racing distance (`3–10 m`, `tools/focus_view.py`).
2. Record a 60–90 s ChArUco sweep covering the **entire image including all four corners and edges** (poor edge coverage causes `k3` distortion blow-up):
   ```bash
   ./cal <drone> --wifi --only camera
   ```
3. Or refit offline from a pulled `camera.mkv` using `--frame-step 7 --max-frames 400` so frames span the entire recording:
   ```bash
   python3 tools/survey/calibrate_camera.py \
       --video <flightlogs>/<drone>/<run>_charuco/camera.mkv \
       -o calibration/<drone>/camera_intrinsics.json \
       --frame-step 7 --max-frames 400
   ```
4. Sanity-check the fit before accepting it:
   - Reprojection error `<= 0.6 px` RMS
   - For the standard IMX477 lens at 1920×1080: `fx, fy` typically `1260–1315 px`, `cx ≈ 960`, `cy ≈ 540`, `|k3| < 0.5`

---

## Step 5: Camera Mount Geometry (`pad_camera_height_m`, `camera_offset_body_m`, `camera_tilt_deg`)

Edit `calibration/<drone>/camera_intrinsics.json` to include the physical mount measurements (body frame: `+x` forward, `+y` right, `+z` down):

```json
"camera_tilt_deg": 25.0,
"pad_camera_height_m": 0.0905,
"camera_offset_body_m": [0.143, 0.019, 0.0]
```

- **`pad_camera_height_m`:** Lens center height above the floor while resting on the landing gear (measured with a tape measure; directly scales the pad's camera-pitch estimate).
- **`camera_offset_body_m`:** `[x_fwd, y_right, z_down]` from the aircraft CG to the camera optical center in meters.
- **`camera_tilt_deg`:** Nominal upward camera tilt in degrees (`0`, `15`, or `25` matching your planned SE(3) heading tables). At every takeoff, the sequencer measures the true tilt from Gate 1 on the pad (`pad_pitch`) and refuses takeoff if it differs by more than `pad_tilt_tol_deg` (`4.0°`) from the run file's `camera_tilt_planned_deg`.

Re-verify mount tilt after any hard landing or camera ribbon reseat!

---

## Step 6: Hover Throttle Fit in the Practice Cage

Push all updated calibration files to the Jetson:

```bash
./sync-drone.sh <drone> push --wifi
```

Run a props-off preflight and dry run first, then fly a 20-second hover in the practice cage (`runs/planned/ml_gsc_cage_hover.yaml` for 0°, `cage_hover_15deg.yaml` for 15°, or `cage_hover_25deg.yaml` for 25°):

```bash
# On the Jetson (netted cage, pilot holding ARM + OVERRIDE)
ros2 launch aigp_nodes drone.launch.py run:=runs/planned/cage_hover_25deg.yaml drone:=<drone> fly:=true
```

Pull the run without video and extract the voltage-normalized hover throttle:

```bash
./sync-drone.sh <drone> quick
python3 onboard/pad_run_report.py <flightlogs>/quick/<drone>/<run>
```

Update `drones.<drone>.hover_throttle` and `hover_v_ref: 23.2` in `onboard/autonomy.yaml`, regenerate docs, and push:

```bash
python3 tools/gen_docs.py
python3 tools/check_fast.py
./sync-drone.sh <drone> push --wifi
```

See [Calibrate a drone](../runbooks/calibrate-a-drone.md) for the complete 13-item calibration table and tolerances.

## Next Steps

- Run preflight and a props-off dry run, then follow [How to Fly a Flight Test](../runbooks/flight-test.md) and [Deploy and Fly](../runbooks/deploy-and-fly.md).
- Inspect your calibration hover log and tracking metrics in [Tutorial 7: Reading and Analyzing Flight Logs](analyzing-flight-logs.md).
