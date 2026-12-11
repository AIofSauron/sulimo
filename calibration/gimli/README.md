# Gimli — calibrations

First contact with this drone was 2026-12-07, over the USB cable: a board whose host key matched
neither Gollum's nor Frodo's. It was named `gimli` (`./sync-drone.sh gimli name`), put on Wi-Fi
via `onboard/board_network.sh`, and given this repository's code (`./sync-drone.sh gimli push`).

## The board and how to reach it

| | |
|---|---|
| Jetson | JetPack 6.2 (L4T R36.4.3), Ubuntu 22.04.5, kernel 5.15.148-tegra, 25 W mode, 937 GB NVMe; Wi-Fi Intel AX210 (`wlP1p1s0`) |
| user, host key | `<board-user>`; ED25519 `<REDACTED>` (the laptop's `HostKeyAlias gimli`) |
| hostname | `gimli` since 2026-12-07, so `gimli.local` answers |
| Wi-Fi | configured via `onboard/board_network.sh --ssid <your-ssid>`, connected at every boot, power save off; DHCP (`<VENUE_DHCP_IP>`) |
| ssh aliases | `gimli` (the cable, 192.168.55.1), `gimli-wifi` (`gimli.local`) and `gimli-aigp` (`<VENUE_DHCP_IP>`, for when `gimli.local` does not resolve): their `~/.ssh/config` entries are in `docs/drones/gimli.md`, "Reaching Gimli" |
| the stack (2026-12-07) | ROS 2 Humble (`ros-humble-ros-base` 0.10.0, `/opt/ros/humble`; `ros2_ws/install_deps.sh`), the workspace built (`~/ros2_ws/install`, 18:16); the CUDA toolkit 12.6 (`nvcc` 12.6.68 in `/usr/local/cuda/bin`, not on the PATH: `native/build.sh --cuda auto` finds it), TensorRT 10.3.0.30, pytest 6.2.5. The push of `a5f314e4` built the native modules there, `_gate_v2_native` with its CUDA dense stage. Engines built on the board: the main net `sim90_exposure_wide_epoch_1_head_only.l0.top64.dcccpu.engine` (18:09) and GSC `gsc_e2l_640x384.qb_int8.int8.engine` (18:20). That initial GSC engine was built from `models-2026-12-06` (`c1117ab4e256...`), which Alexander kept on 2026-12-08 (`cdcd38f`); **superseded by Jack (2026-12-08)**: default to Neel's newest weights (`g04`, `models-2026-12-08`, `onnx_sha256` `0768637d87a1...`). After the next push, activate the `g04` engine that was set aside on the board (or delete the `12-06` engine + `.json` and rebuild with `net_engine.py`). `dcl` is in `dialout` (below) |

**The USB cable link dropped** every 15-20 s on this laptop (2026-12-07). The cause was the laptop's setup,
not the cable, the port or the board (2026-12-08). The board's stock USB network gives out one address,
`192.168.55.100`, on a 15 s DHCP lease, and Windows does not renew it. Windows also makes two adapters for the
board, one RNDIS and one NCM, and they took that one address from each other every 30 s. The board's kernel
logged `configfs-gadget gadget: Wrong NTH SIGN` (USB network framing errors) on 2026-12-07, but logged none on
2026-12-08 while the drops went on. The laptop was fixed on 2026-12-08: the RNDIS adapter disabled and the NCM
adapter given a static `192.168.55.100`. The commands are in `docs/drones/gimli.md`, under "The cable on a
Windows laptop". After the fix a 90 s session held, and a 256 MB upload arrived with a matching sha256. Any
other laptop needs the same setup for this board.

## The FC (2026-12-07, over the Wi-Fi)

The board's user `dcl` was not in `dialout`, so nothing could open `/dev/ttyTHS1` (`root:dialout`,
`rw-rw----`); `sudo usermod -aG dialout dcl` fixed it for the next login.

Gimli's FC runs the same firmware as Gollum's: `BF_BLOCK2 (SH74) 4.4.3 Aug 31 2026 (8034950b5)`,
board `NONEH743`, MSP API 1.45. It came on that build's defaults, and the as-delivered backup is
`calibration/gimli/archive/2026-12-07_as_delivered/`. Against Gollum's
`2026-09-22_1_acclpf10` it differed in: MSP at 115200 on serial 1 and 3, `serial_update_rate_hz` 100,
`msp_override_channels_mask` 11 (no throttle), failsafe DROP / 1000 / 10, `acc_trim_roll` 3, and the
RX_LOST beeper and beacon on. All of these were set to Gollum's values in one CLI session, then saved.

It is set up **RATE** (no always-on ANGLE: `aux 5` empty), for the se3 day-one profile, and stays so
(Alexander, 2026-12-07: "the aux 5 is fine on gimli"); the `course_0185` fallback (ANGLE) needs
`aux 5 1 4 900 2100 0 0` added. Its dump is
`onboard/fc_config/gimli/2026-12-10_1_race_am_off/` (the race setup of `msp/fc_race_setup.py --apply`, runaway takeoff prevention OFF, which the inverted runs need, with the zero of 2026-12-10 and AIRMODE off, below; `2026-12-09_7_acc_recal` and `2026-12-09_8_race_setup` are in `archive/fc_config/gimli/`), the only one, so a run picks it by itself.

**AIRMODE off and profile 2's yaw since 2026-12-10** (Alexander: "apply the FC settings, ensure that AIRMODE is set OFF"), the
settings the 25 deg runs of that day were simulated with (`diagnostics/2026-12-10_morning_ready_overnight/README.md`): `feature
-AIRMODE`; in profile 2 `pid_at_min_throttle` ON -> OFF, `p_yaw` 80 -> 50, `f_yaw` 280 -> 100, `pidsum_limit_yaw` 400 -> 250,
`iterm_relax` RP -> RPY. Read back after the reboot; no mode switch turns AIRMODE on. Backup `0098_fc_backup`; the dump above.

**`acc_calibration = -2,-3,-19,1` since the recalibration of 2026-12-10**: the six-side fit of run `0087_accel_cal` (below),
read back after the reboot (`2026-12-10_accel_fc_install.json`). At rest afterwards, over MSP, 3000 samples with the gyro still:
|a| 1.0034 g raw, 0.9992 g through the new `accel_scale`. Backup
`0097_fc_backup` was taken after it; against `2026-12-09_8_race_setup` it differs in `acc_calibration` and in VTX and ELRS
settings that changed on the FC, not by this change.

**`acc_calibration = 2,-4,-17,1` from the recalibration of 2026-12-09 until 2026-12-10** (Alexander: "Apply today's"): the six-side fit of
run `0070_accel_cal` (below), installed after the `./cal` session as `./cal`'s own install does it (`fc_cli.write_settings`,
read back after the reboot; `2026-12-09_accel_fc_install.json`); backup `0074_fc_backup`. At rest afterwards,
over MSP, 3000 samples with the gyro still: |a| 1.0044 g raw, 0.9997 g through the new `accel_scale` (`./cal` asks for
1 g within 0.005). Against the 25 Hz dump (`calibration/gimli/archive/2026-12-09_6_acclpf25/`) it differs in
`acc_calibration` and in VTX and ELRS settings that changed on the FC between that dump and this one, not by this change:
`vtx_band`/`vtx_channel`/`vtx_freq` back to 3/5/5525 (from 5/1/5658), updated receiver pairing,
`elrs_start/end_frequency_high` 9200/10200 (from 9170/9280) and `elrs_num_channels_high` 40.

**`acc_lpf_hz` 25 since 2026-12-09** (Alexander: "Set gimli's acc_lpf to 25Hz on beta flight, pull and confirm the
config"): read 10, set 25, `save`, read back 25 after the reboot; backup `0061_fc_backup` (this dump). Against the 10 Hz
dump it differs in that one line. The FC came back on MSP after both reboots.

**`acc_lpf_hz` back to 10 from 14:39 UTC on 2026-12-09** (Alexander: "change the acc_lpf back to 10Hz"): read 50, set 10,
`save`, read back 10 after the reboot; backup `0060_fc_backup`. It differs from the 50 Hz dump in
`acc_lpf_hz` and in receiver pairing settings, which changed on the FC between 13:58 and 14:39 UTC, not by this change.
After the dump the FC's exit-reboot left it silent on the serial port (no MSP, no CLI prompt) for over 3 minutes while the
board stayed up; a battery power cycle brought it back, answering MSP and reading `acc_lpf_hz` 10 (cause not known).

**`acc_lpf_hz` 50 from 13:58 to 14:39 UTC on 2026-12-09, for one test** (Alexander: "set it to 50Hz for this next test"; it was the
default 10 that 0185 flew and every drone carries). Set with the CLI after a disarmed check, `save`, and read back
as 50 after the reboot; backups `0054_fc_backup` (before, identical to `2026-12-09_3_rates1000`) and `0056_fc_backup`
(after). Runs `0057_auto` and `0058_auto` flew it. The blackbox, erased
at ~14:03 UTC, then held two logs (one per arm), `0059_blackbox/flash.bbl`: by their timing those two runs', not paired. The accelerometer that MSP_RAW_IMU reports, and Betaflight's own attitude, now pass more
vibration and lag less (about 18-19 ms at 10 Hz, simulated). `ESKF15_ACC_LAG_S` is 0 in `runs/course.yaml`, so
`seqlib/link.acc_lag_problem` does not refuse it; a run with a lag above 0 would be refused on this dump.
**The same dump also shows VTX and ELRS settings that changed on the FC between 13:17 and 13:58 UTC, not by
this change** (run `0055_auto` and two board reboots fell in that window): `vtx_band`/`vtx_channel`/`vtx_freq`
3/5/5525 -> 5/1/5658, updated receiver pairing, and the ELRS frequency ranges (`elrs_start/end_frequency_*`,
`elrs_num_channels_low` 20 -> 13). Who made them, and whether they stay, is not recorded here.

**Rates 1000 deg/s on every axis since 2026-12-09** (Alexander: "set gimli's betaflight rates to 1000 degrees/sec on
roll pitch and yaw"): `rates_type` BETAFLIGHT, rate profile 0, `rc_rate` 55, `srate` 89, `expo` 0 on roll, pitch and
yaw (were roll/pitch 55/75 = 440 deg/s and yaw 57/70 = 380 deg/s). `rc_rate` stayed 55 so the curve's centre is
unchanged (99 deg/s at half stick, as before): guidance's level hold maps rates with a fixed 55/75 curve
(`FlightLawCfg`, never set from the FC), so it matches the FC near the centre and gives more than it asks for near
full stick (a 120 deg/s ask: about 142 deg/s). se3 and the hover law read the FC's own curves (MSP_RC_TUNING). Set with
`fc_cli.write_settings` and read back; backups `0052_fc_backup` (before) and `0053_fc_backup` (after), which differ in those four lines only. Read live over MSP
afterwards: 1000 deg/s on all three axes at full stick.

The earlier dumps (`2026-12-07_2_mask15_acc_six_side`, `2026-12-07_1_mask15_rate_gollum_settings`) differed from Gollum's dump only in the lines kept as Gimli's own:

- `aux 5`: RATE, above.
- `acc_calibration = 5,-7,-8,1`: Gimli's own six-side zero (below). Until 2026-12-07 evening it held
  the build's default `-72,-37,2,1`, never a measurement of this FC; every run before the install
  (0001-0011, the walk 0010 included) was logged through that default.
- ELRS receiver pairing: Gimli's own (redacted in tracked FC dumps). The FC reported `RXLOSS`
  (no radio link) throughout.

`vtx_freq` was 5525 on both Gimli and Gollum (two drones on one video channel if both are up at once) until
2026-12-09, when Gimli's changed to 5658 (above).

## Calibration

### The recalibration of 2026-12-10 (`./cal gimli`, `2026-12-10_recal_session.md`)

After run 0084's tip-over and the reseat of the camera's ribbon. What was live before is kept in `archive/2026-12-10_before_recal/`.

- **Accelerometer, six sides**, run `0087_accel_cal` -> `2026-12-10_accel_six_side.json`: offsets (-0.0074, -0.0137, -0.0931) m/s^2,
  scale (1.00100, 1.00399, 1.00422). **Applied**: the zero is on the FC (above), and `drones.gimli.accel_scale:
  [0.99900, 0.99603, 0.99580]` in `onboard/autonomy.yaml` is 1 / the fit's scale. A second session, `0089_accel_cal`, agrees.
- **IMU static, 10 minutes**, run `0092_static_level` -> `2026-12-10_imu_static_600s.json`: |a| 1.0039 g. Too short for bias drift, so
  `sigma_wb0` stays 0.001.
- **Camera intrinsics** -> `camera_intrinsics.json` (`2026-12-10_camera_intrinsics_candidate.json` made live, mount fields carried
  over): **0.520 px** rms; fx 1282.5 (+0.36 %), fy 1277.7, cx 973.7, cy 565.2; k1..k3 0.064, -0.221, 0.225.
- **Camera tilt 26.2 deg**, about +-0.5, from run `0096_gate_tilt`: a gate 11.8 m off, its centre taken 1.394 m up, the drone taken as
  flat on the floor. `0094_gate_tilt` read 28.7 and `0095_gate_tilt` 26.5, before the camera's position changed. The 25 deg run files
  set `DET_CAMERA_TILT_DEG` 25, which beats this value, and the pad measures the tilt at every start.
- **Tape**: `pad_camera_height_m` and `camera_offset_body_m` are unchanged (Alexander, 2026-12-10).

### The recalibration of 2026-12-09 (`./cal gimli`, `2026-12-09_recal_session.md`)

Over the Wi-Fi, after the 25 deg camera remount and the venue flights 0065-0068. What was live before is kept in
`archive/2026-12-09_before_recal/` (the camera file, this README, the `autonomy.yaml` entry and the FC backup `0069_fc_backup`).

- **Accelerometer, six sides**, run `0070_accel_cal` -> `2026-12-09_accel_six_side.json`: offsets
  (0.0092, -0.0188, -0.0833) m/s^2, scale (0.99703, 1.00396, 1.00468), all six sides. Against 2026-12-07 the z offset moved
  most (FC zero -8 -> -17 raw units). The session declined both installs; Alexander then chose to apply them (above, and
  `drones.gimli.accel_scale: [1.00298, 0.99606, 0.99534]` in `onboard/autonomy.yaml`, 1 / the fit's scale).
- **IMU static, 10 minutes** (Alexander cut it from the runbook's 20), run `0072_static_level` -> `2026-12-09_imu_static_600s.json`:
  595 s at 611 Hz, |a| 1.0006 g (through the old zero). The settings file was a copy of `cal.yaml` with `static_duration_s: 600`,
  outside the repository; `cal.yaml` keeps 180.

  | gyro, deg/s | x | y | z |
  |---|---|---|---|
  | Allan deviation at 10 s (its minimum) | 0.00111 | 0.00149 | 0.00121 |
  | Allan deviation at 100 s (the longest a 600 s log gives) | 0.00285 | 0.00314 | 0.00189 |
  | bias drift over the run | -0.0199 | +0.0200 | -0.0036 |

  **Applied** as `drones.gimli.sigma_wb0: 0.001` (Alexander chose the new log's value over the 0.0005 of 2026-12-07): the worst
  term, y's drift of 0.0200 deg/s, x 3 = 1.05e-3 rad/s, at the 0.0005 step. This log drifted about three times as much as the
  20-minute one of 2026-12-07 (0.0059 deg/s worst), and its Allan curve rises past 10 s instead of falling to 200 s. That is a
  warming IMU or a disturbed table, more than a different gyro; a 20-minute log on a cold-started board would settle it.
- **Camera intrinsics**, run `0073_charuco` -> `camera_intrinsics.json` (the candidate made live, mount fields carried over;
  `2026-12-09_camera_intrinsics_candidate.json` is the same fit): **0.507 px** rms; fx 1277.9 (-0.48 %), fy 1272.4, cx 955.2,
  cy 544.9; k1..k3 0.086, -0.310, 0.407.
- **Tape**, not re-entered: Alexander re-checked them on the 25 deg mount and they are unchanged: `pad_camera_height_m`
  0.0904875 (3 9/16 in), `camera_offset_body_m` (0.142875, 0.01905, 0) m (5 5/8 in forward, 3/4 in right, 0 down).
  `camera_tilt_deg` stays 25, the mount as built (the pad measures it at every start).
- Not done: the `mask` step. The dump after the install is `0074_fc_backup` (above).

### Camera intrinsics (2026-12-07; replaced 2026-12-09, above)

From run `0009_charuco` (90 s of the 7x5 / 36 mm `DICT_5X5_100` board, 1920x1080 at 30 fps, the
2 ms flight exposure), through `tools/survey/calibrate_camera.py` of `AIGP-Physical-Qualifier`
(OpenCV 5.0, the `ai_gp` env) with `--frame-step 7 --max-frames 400`, so the frames used span the
whole recording: 332 frames, **0.47 px** rms; fx 1284.1, fy 1280.1, cx 946.9, cy 542.3;
k1..k3 0.060, -0.214, 0.215 (Gollum's live file: fx 1267.5, k3 0.230). The board's corners reach
85 of 96 cells of a 12x8 grid over the image (x 103-1839, y 57-1006 px); the bottom row is thin.
The candidate kept beside it, `2026-12-07_0009_camera_intrinsics_candidate.json`, is the same file.

An earlier recording, `0008_charuco`, is **not** used: the board stayed in the upper middle of the
image (31 of 96 cells, nothing in the bottom 45 %), and the fit's k3 came out 0.733, three times any
other camera's. Its fit is kept as `2026-12-07_camera_intrinsics_candidate.json`.

Four later recordings that day are not used either: `0014_charuco` (fx 1313.7, 0.83 px),
`0027_charuco` (fx 1306.2, k3 0.631, 0.78 px), `0029_charuco` (fx **1587.4**, +23.6 %, k3 0.460,
0.70 px) and `0030_charuco` (fx 1195.9, -6.9 %, k3 0.850, 0.49 px). `./cal` made 0029 live, and the
file was put back to 0009's intrinsics by hand the same evening, keeping the tape values below. The
camera had not changed (the same 1920x1080 at 30 fps, the same exposure and gain in 0009, 0027 and
0029, and 0029's video arrived whole), so the spread is the fit trading fx against the distortion terms,
not the lens: every other camera file in the fleet reads fx 1267-1314, and a range from PnP scales
with fx. Each fit is kept as `2026-12-07_<run>_camera_intrinsics_candidate.json`.

**The camera remounted 2026-12-09: `camera_tilt_deg` 25, `pad_camera_height_m` 0.0904875** (Alexander:
"~25 degree camera tilt", up, and the lens 3 9/16 in above the floor with the drone on its pad). The tilt is the
mount as built, not measured: the pad measures it at every start and refuses a takeoff more than
`pad_tilt_tol_deg` (4.0) from the run file's `camera_tilt_planned_deg`. A run file sets the tilt the flight uses
(`camera_tilt_planned_deg` and `DET_CAMERA_TILT_DEG`, kept equal, and the se3 table for that tilt); this file's
value is what a tool without a run file reads. Gimli's `tilt00` run files are refused on this mount.
`camera_offset_body_m` was not taped again for the new mount.

Before 2026-12-09: `camera_tilt_deg` 0, the mount by eye (Alexander, 2026-12-07). That is the mount, not the
number the flight sees: Bilbo's also read 0 and flew at -3° (calibration/README.md 9), so the walk's
or the first flight's solve measures it.
`camera_offset_body_m` **(0.142875, 0.01905, 0) m**: the camera 5 5/8 in forward of the CG, 3/4 in
right, 0 in down (body frame x fwd, y right, z down; Alexander, taped 2026-12-07; calibration/README.md
10). Until then this file carried the fleet's (0.12, 0.02, 0.013), taped on the other airframes. `pad_camera_height_m`
before the remount: 0.085725 (3 3/8 in, the lens above the floor with the drone on its landing gear; Alexander, taped
again 2026-12-07, replacing the same day's earlier 3.25 in = 0.08255; calibration/README.md 10b: Gollum and
Frodo 0.085 on the same gear): PREFLIGHT's pad check and `walked_course.py` read it.

### Accelerometer, six sides (2026-12-07): `2026-12-07_accel_six_side.json`

Run `0013_accel_cal`: `accel_calibrate.py --samples 5000` (PX4's six-side routine; the script and
`./cal`'s settings are in `AIGP-Physical-Qualifier`, `onboard/accel_calibrate.py` and
`calibration/cal.yaml`, copied to `~/target` for the session), the FC's zero cleared for the
measurement. 5000 samples a side (~7.4 s), gyro under 0.1 deg/s on every side.

| | x | y | z |
|---|---|---|---|
| offset, m/s^2 | +0.0263 | -0.0335 | -0.0383 |
| offset, MSP counts | +1.370 | -1.748 | -1.998 |
| scale | 0.99944 | 1.00169 | 1.00195 |

Every side reads 1.000-1.002 g after correction. The off-diagonal "misalignment" (largest -1.6 deg,
zy) includes how square the drone sat on each side: the nose-down and right-side-down sides were
~3 deg off their axes (Gollum's and Frodo's fits read 4-8 deg the same way).

**Installed on the FC** as `acc_calibration = 5,-7,-8,1` (the offsets x 4.0 raw units per count,
`cal.yaml`'s ratio for the ICM42688P), read back in the dump above:
`2026-12-07_accel_fc_install.json`. The save's reboot left the FC silent until a battery power
cycle, as on Gollum and Frodo. An earlier attempt, `0012_accel_cal`, stopped before fitting and
left the FC's zero cleared (`0,0,0,1`) until the install.

**Applied** as `drones.gimli.accel_scale: [1.00056, 0.99831, 0.99805]` in `onboard/autonomy.yaml`
(2026-12-07): **1 / the fit's `scale`**, a gain the estimator multiplies each sample by, as every drone's
`accel_scale` is since Batch 1 (`archive/batch1/BATCH1_DECISIONS.md` 1.5; `tools/calibrate_drone.py` `accel_gain`).
`AIGP-PQ2`, where this calibration was made, carries the fit itself, `[0.99944, 1.00169, 1.00195]`:
that is the convention this repository dropped, and copied here it would double the error.

### IMU noise and gyro-bias drift, 20 minutes static (2026-12-07): `2026-12-07_imu_static_1200s.json`

Run `0026_static_level`: `./cal gimli --only static --static-s 1200` (`sysid_logger.py --no-camera`,
the drone level and untouched, then `tools/imu_calibrate.py --long`), 1195 s at 609 Hz, |a| 1.0004 g.

| gyro, deg/s | x | y | z |
|---|---|---|---|
| Allan deviation at 5 s | 0.00117 | 0.00138 | 0.00134 |
| Allan deviation at 200 s | 0.00047 | 0.00085 | 0.00065 |
| bias drift over the run (size) | 0.0030 | 0.0059 | 0.0037 |

**Applied** as `drones.gimli.sigma_wb0: 0.0005` (rad/s) in `onboard/autonomy.yaml`, replacing the
0.005 default: the worst term, y's drift of 0.0059 deg/s, x 3 (`cal.yaml`'s `sigma_wb0_factor`) =
3.1e-4 rad/s, rounded to `cal.yaml`'s 0.0005 step.

## The first hover with the ML detector (planned, 2026-12-07; not flown)

This section, and `onboard/board_network.sh` above, describe `AIGP-PQ2`, where Gimli was brought up:
`runs/planned/ml_hover_gimli.yaml`, `courses/one_gate_7m10` and `board_network.sh` are there, not in this
repository (this calibration was copied here on 2026-12-07 so `./sync-drone.sh gimli push` works from it).

`runs/planned/ml_hover_gimli.yaml`: take off from the start spot, hold 1.5 m over it for 30 s, land
(`law: hover` in RATE, on `course_0185` with `detector_mode: ml`). The ESKF the hover law holds is
corrected by the main net's sightings of one gate, `courses/one_gate_7m10`: the opening plane
279.5 in (7.0993 m) straight ahead of the drone's centre on the start spot, its centre 1.394 m up
(Alexander, taped). The drone sits on the start spot, nose on the gate. It resolves
(`tools/ros2/bundle.py --run ... --print`) and is on the board (push of `a5f314e4`), with ROS 2, the
CUDA toolkit and both engines (above). Before props on it still needs its dry run: never run on any
board yet. Its hover throttle was Gollum's when this was planned; it is Gimli's own since 2026-12-08 (below).

**Gimli's own hover throttle (Alexander, 2026-12-08):** `drones.gimli.hover_throttle` is **0.207** at `hover_v_ref` 23.2 V
(`onboard/autonomy.yaml`): `onboard/pad_run_report.py`'s hover throttle fit on its first two cage hovers (RATE, the hover
law, 18 s settled each), `0043_auto` 0.2239 at 21.46 V loaded and `0046_auto` 0.2323 at 20.62 V, both 0.207 at 23.2 V.
`hover_v_exp` is 1.0, from `defaults:`. Until then Gimli flew Gollum's 0.215 at 23.2 V on the short landing gear (Jack,
2026-12-08: the same hardware). The order is
Calibrate a drone (`docs/runbooks/calibrate-a-drone.md`), and what else a new drone needs is
Add a drone (`docs/runbooks/add-a-drone.md`).
