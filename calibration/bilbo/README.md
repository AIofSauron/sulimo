# Sensor calibrations — Bilbo

**Review note (2026-09-19):** the dated measurements below retain their original provenance. Use ../README.md for the current fleet checklist and ../../onboard/autonomy.yaml for applied estimator/hover settings. Recheck camera mount calibration after handling or a crash; a historical measurement does not establish today's tilt.

The full per-drone checklist and Bilbo's status on it: [../README.md](../README.md).

Results of Bilbo's calibration runs, one JSON per session, produced by
`onboard/accel_calibrate.py` (six-side accelerometer, PX4's routine) and kept here so
the numbers the estimator uses are traceable to a recorded session. The sessions
themselves are in the flight logs (`flightlogs/archive/bilbo_2026-09-16/<stamp>_accel_cal/`, from before run names dropped the timestamp).

## 2026-09-15 accelerometer, six sides (`2026-09-15_accel_six_side.json`)

FC: Betaflight 4.4.3 on SH74, board frame x forward, y left, z up. Measured with
Betaflight's own `acc_calibration` cleared (it was -72,-37,2,1), 750 samples per side,
holds within 2 degrees of square, gyro under 0.03 deg/s on every side.

| axis | offset counts | offset m/s² | scale |
|---|---|---|---|
| x | +1.58 | +0.0302 | 0.99692 |
| y | -1.52 | -0.0292 | 0.99949 |
| z | -2.39 | -0.0458 | 1.00062 |

512 counts = 1 g. `ESKF15_ACCEL_SCALE` candidate: 0.9969,0.9995,1.0006
(the sim-identified 1.06,1.06,1.0 does not describe this sensor).

PX4-style transform T (corrected = T · (raw − offset)), misalignment in degrees: xy -0.26, xz +0.41, yx +1.91, yz +0.66, zx +0.43, zy +1.51.
Every side re-corrected: zup 1.0000, zdown 1.0008, ydown 1.0015, yup 1.0000, xup 1.0000, xdown 1.0018 g.

Corrected value in counts: `T · (raw − offset)`; the per-axis form `(raw − offset) / scale`
is what PX4 keeps.

**Installed on the FC 2026-09-15** (`2026-09-15_accel_fc_install.json`): the offsets were
written as Betaflight's `acc_calibration = 6,-6,-10,1`, replacing its single-position
zero of -72,-37,2,1 (kept in `onboard/fc_config/bilbo/2026-09-15_before_imu_cal/`). The probe
measured 4.00 FC raw units per MSP count, so this accelerometer runs at 2048 LSB/g, not
the 4096 of an MPU6000. From now on `MSP_RAW_IMU` arrives with these offsets already
removed; the scale (under 0.3 %) is not applied by the FC and remains for the client's
MSP IMU path (TODO, "Accelerometer bias and scale").

## 2026-09-16 IMU noise and bias drift, 20 min static (`2026-09-16_imu_static_20min.json`)

Run `0006_20231121_210120_static_level` (board clock, recorded 2026-09-16): props off, FC
disarmed, level on the bench, `sysid_logger.py --no-camera --duration 1200`, 1195 s at
92.9 Hz, 0 timeouts. Written by `tools/imu_calibrate.py --long`; the FC's six-side
accelerometer offsets were already installed.

| gyro | bias °/s | sd °/s | ARW °/s/√Hz | Allan min °/s @ τ | drift over run °/s |
|---|---|---|---|---|---|
| x | +0.066 | 0.053 | 0.0045 | 0.0012 @ 20 s | −0.018 |
| y | +0.016 | 0.046 | 0.0044 | 0.0013 @ 50 s | −0.014 |
| z | −0.124 | 0.053 | 0.0041 | 0.0013 @ 20 s | −0.059 |

| accel | mean m/s² | sd m/s² | VRW m/s²/√Hz | Allan min m/s² @ τ |
|---|---|---|---|---|
| x | −0.211 | 0.0067 | 0.00084 | 0.00012 @ 50 s |
| y | +0.057 | 0.0079 | 0.00057 | 0.00007 @ 100 s |
| z | 9.774 | 0.0130 | 0.00113 | 0.00061 @ 10 s |

Bias over time, 2 min window means (not in the JSON; computed from the run's `fc_imu.csv`):

| window | gyro x °/s | gyro y | gyro z | accel z m/s² |
|---|---|---|---|---|
| 0–2 min | +0.073 | +0.022 | −0.098 | 9.787 |
| 4–6 min | +0.070 | +0.020 | −0.109 | 9.781 |
| 8–10 min | +0.068 | +0.017 | −0.122 | 9.769 |
| 14–16 min | +0.062 | +0.011 | −0.140 | 9.768 |
| 18–20 min | +0.057 | +0.010 | −0.147 | 9.768 |

**One run, one power-up, props off, no temperature logged**; treat these as a first data
point, not the sensor's specification. The gyro bias moved steadily (z about 0.0025 °/s
per minute), which looks like warm-up but is unconfirmed; because of that trend the z
"Allan min" is a floor on the trend rather than a noise figure. At-rest sd is below one
count on every channel, so the noise figures are quantisation floors, not flight values.
The accel z change is one count, at the resolution limit. The x accel mean is most
likely the bench about 1.2° off level (not measured). How far this bears on the ESKF
settings: METHOD §4.2, "The 20 min static log".

## Run-time settings for this drone

Both are per-drone by design. They live in `onboard/autonomy.yaml` under `drones:`, which a run
resolves into `--accel-scale` / `--sigma-wb0` for this drone (`ESKF15_ACCEL_SCALE` /
`ESKF15_SIGMA_WB0` in `flight_client/params.yaml` are only the module defaults):

```yaml
drones:
  bilbo:
    accel_scale: [0.9969, 0.9995, 1.0006]     # six-side, 2026-09-15
    sigma_wb0: 0.003                          # rad/s, from the 20 min static
```

| | Frodo | Bilbo | module default |
|---|---|---|---|
| `ESKF15_ACCEL_SCALE` | 0.99742, 0.9992, 1.00024 | 0.9969, 0.9995, 1.0006 | 1, 1, 1 |
| `ESKF15_SIGMA_WB0` (rad/s) | **0.001** | **0.003** | 0.005 |

### Where the sigma comes from

`seed_from_rest` sets `wb` to the **mean of the at-rest gyro window**, so `SIGMA_WB0` is
the uncertainty on *that estimate* — not on the raw bias. The raw bias is measured and
removed at seed time, so the only question is how far it wanders afterwards. Three
candidate terms, from each drone's Allan curve:

| term | Frodo | Bilbo |
|---|---|---|
| Allan deviation at the seed window (τ ≈ 5 s) | 0.0016–0.0019 °/s | 0.0018–0.0020 |
| Allan deviation at a flight length (τ ≈ 200 s) | 0.0012–0.0026 °/s | 0.0020–0.0074 |
| drift across the whole 20 min run | 0.008–0.017 °/s | 0.014–0.059 |

The drift term dominates, and it is conservative: a PQ1 flight is 2–4 minutes, not 20.
Worst term × 3 gives 0.052 °/s = 9.1e-4 rad/s for Frodo and 0.178 °/s = 3.1e-3 rad/s for
Bilbo, rounded to **0.001** and **0.003**.

Bilbo's is the larger only because its gyro z drifted steadily through its static run;
Bilbo's own notes read that as warm-up. If that is right, its sigma should fall once a
warm-up wait is part of the start sequence, and both drones would land near 0.001.

**Do not size this on the raw bias** (Frodo 0.019 °/s, Bilbo 0.124 °/s). That was the
first statistic reached for here and it is the wrong one — the seed already removes it.

## Camera intrinsics (`camera_intrinsics.json`)

From the collaborator's `calibrate_camera` work (merged `38ebce8`), before there were two
drones, so on Bilbo's camera: the ChArUco board (7×5, 36 mm squares, 27 mm markers,
`DICT_5X5_100`) filmed with the logger's own `camera.mkv` at 1920×1080 through the ISP and
solved by `tools/survey/calibrate_camera.py --video`.

| fx px | fy px | cx px | cy px | reprojection px | field of view |
|---|---|---|---|---|---|
| 1270.73 | 1267.14 | 975.95 | 496.98 | 0.28 | about 74° × 46° |

Distortion (k1, k2, p1, p2, k3): 0.0422, −0.2046, −0.0020, 0.0008, 0.2339.

`flight_client/camera_model.py` loads this file whenever the drone is Bilbo
(`AIGP_DRONE=bilbo`, or `~/.drone_name` on the board). Still open for this camera: which
sensor mode Argus used (a scaled 4K mode would change the field of view).

`0017_manual_cal_take_2` (2026-09-16) recorded the board hand-held at five angles in front
of the level drone. PnP on it is sound (24 corners, 0.13–0.23 px), but the board angles were
not recorded, and the image only gives the board relative to the camera
(apparent pitch = −(board angle + tilt)), so the board gives no tilt. The same video's
background does. On a max-brightness composite of the undistorted frames (which removes
the person), two tent corner seams trace 740 px and 640 px long, with 0.4 px and 0.6 px
line residuals. Taken as plumb, their vanishing point puts the optical axis **2.81° above
gravity**, with camera roll −0.46°. The FC accelerometer had the airframe 0.14° nose down,
so the **mount tilt is about 2.95°**. The fit's statistical error is 0.05°; the limit is
how plumb the fabric seams are, at about 0.85° of tilt per 0.5° of lean in either seam.
This agrees with the 3.66° the PnP audit gives if its elevation bias is all tilt.
`tools/survey/camera_mount_imu.py` can confirm it from a fixed board and the
accelerometer, independent of the room (COMMANDS.md, "Camera mount tilt").

**Measured from the flights instead (2026-09-17, runs 0044/0045): −3.0° ± 0.5°**, and
that is what `camera_intrinsics.json` now carries. Two ranged gates in one frame share
the pose and the attitude, so the difference of their vertical innovations over the
difference of their ranges is the pitch error of the measurement chain alone
(`tools/replay/map_adjust.py`, "camera pitch from same-frame gate pairs"): −3.1° and
−2.8° on the two runs, IQR ±0.5°, flat through each flight; re-fused at −3° it reads
−0.6°/−0.4° and the track's flight height rises from the floor to −0.73 m, at +3° every
metric is worse. The size agrees with the 2.95° above; **the sign does not** (the
code's convention was tested numerically: +3° puts a point on the optical axis 0.52 m
above the body axis at 10 m). Which of the two is mis-signed is open; the flight's is
the one that makes the estimate consistent, and the value is the camera relative to
the body frame the seed levels on the pad, so it holds for this camera on this
airframe only (METHOD §5.2 "Extrinsics").

## Camera lever arm from the CG (`camera_offset_body_m`, 2026-09-17)

Tape-measured on the airframe, 2026-09-17: the image sensor sits at

| axis (body frame) | m |
|---|---|
| x, forward | **+0.120** |
| y, right | **+0.020** |
| z, down | **+0.013** |

from the CG — 12 cm ahead of it, 2 cm to the right, 1.3 cm below. Written to this
drone's `camera_intrinsics.json` as `camera_offset_body_m: [0.12, 0.02, 0.013]`, next to
`camera_tilt_deg`, since both belong to the same physical mount. The two airframes are
built the same, so the one measurement is recorded for both drones (checklist 10); it was
not measured on each. Re-measure after a camera remount, a crash, or a change of battery
position (which moves the CG).

**What it changes.** A PnP fix is the gate relative to the *camera*; the estimator's
position is the body origin. `flight_client/camera_model.py` loads the vector as
`CAM_OFFSET_BODY`, and `gate_detector._camera_pos_to_body` adds it to every camera-frame
position after the tilt rotation, so every published fix places the gate 12 cm further
ahead of the body origin (and 2 cm further right, 1.3 cm lower) than the old
camera-at-the-origin model did; the gate hold's landmark and the map fusion's innovations
follow, and so the hover reference and the course path, which are for the CG, are now
measured from the same point the fixes are.
Directions (gate normals, bearing rays) are only rotated. `VIS_CAM_OFFSET_M=x,y,z` still
overrides the file at run time (`0,0,0` for an A/B against the old assumption). Bearing
rays in `map_fusion.py` start at the camera, not the CG. The replay applies the arm to the
stored sweeps, which were all made at zero (`replay_vision.relever`).

**Decisions that go with it (2026-09-17).** (1) The measurement is to the *sensor*; the
pinhole the PnP reports from is the lens's entrance pupil, a few millimetres ahead of it.
**Neglected by decision**: the sensor position is used as the camera position. (2) **The IMU
is taken to be at the CG**, not measured: the estimator's body origin is the CG, the same
point this arm is measured from, and no centripetal term is compensated (METHOD §4.2).
(3) ±0.5 cm of tape measure is 0.1 % of a 5 m range, well below the PnP's own 0.2 %.
