# Legolas — calibrations

First contact with this drone was 2026-12-08, over the USB cable: a board whose host key matched
none of Gimli's, Gollum's or Frodo's. It was named `legolas` (`./sync-drone.sh legolas name`).
**Calibrated, flown in the cage and on the venue course** (`docs/runbooks/calibrate-a-drone.md`, all 2026-12-08, below): the FC set up as
Gimli's and dumped, the accelerometer measured and installed, a 5-minute static IMU log (`sigma_wb0` 0.0005 from it), the camera's sensor mode read, its intrinsics fitted (run 0007), its mount taped and its tilt measured on a gate,
and its hover throttle measured on its first cage hover (0.220 at 23.2 V, run 0010). First flights: a RATE cage hover
(0010) and an se3 stationary hover (0011), both clean; then four se3 flights on the venue course `pq1_walked_frodo_0212`
(0012-0015, lap35 to lap25), each to the stop and landed. Not done: a 20-minute static log to confirm `sigma_wb0`, and rows 11-13
of `calibration/README.md` (exposure, camera timing, command latency), which no drone has.

## The board and how to reach it

| | |
|---|---|
| Jetson | Orin NX 16 GB on a Seeed A603 carrier (`/proc/device-tree/model`: "NVIDIA Jetson Orin NX Engineering Reference Developer Kit Super"); module serial `<REDACTED>` (also its USB serial on the host); JetPack 6.2 (L4T R36.4.3), Ubuntu 22.04.5, kernel 5.15.148-tegra; 467 GB NVMe; Wi-Fi Intel AX210 (`wlP1p1s0`) |
| user, host key | `<board-user>`; ED25519 `<REDACTED>` (2026-12-08; the laptop's `HostKeyAlias legolas`) |
| hostname | it came as `dcl-orin`; `onboard/board_network.sh` sets it to `legolas`, so `legolas.local` answers |
| ssh aliases | `legolas` (the cable, 192.168.55.1) and `legolas-wifi` (`legolas.local`): their `~/.ssh/config` entries are in `docs/drones/legolas.md`, "Reaching Legolas" |
| camera | IMX477 (`rbpcv3_imx477_a@1a`, i2c bus 2, `/dev/video0`, RG10 Bayer 1920x1080 at 60 fps and 3840x2160 at 30 fps; the vendor's sign-off, below) |
| FC link | `/dev/ttyTHS1` (also `/dev/betaflight`, from `onboard/msp/setup_jetson_uart.sh`, 2026-12-08), MSP at 115200; no answer at 460800. Board user was already in `dialout`, `video`, `i2c`, `gpio` and `plugdev` on 2026-12-08 |
| Wi-Fi | configured via `onboard/board_network.sh --ssid <your-ssid>` (2026-12-08; DHCP `<VENUE_DHCP_IP>`) |
| sudo | without a password (`/etc/sudoers.d/90-nopasswd`, 2026-12-08), as the set-up scripts need |

**The USB cable on Windows** exhibits the same 15 s DHCP lease and RNDIS/NCM adapter contention as other Jetsons. Fix per `docs/drones/gimli.md`, "The cable on a Windows laptop": disable the RNDIS adapter and assign static `192.168.55.100` to the NCM adapter.

## As delivered (2026-12-08)

The board's clock read 2023-11-21 and was not synchronised (it had never been online). The vendor's files were
`~/target` (their bring-up scripts: `provision.sh`, `signoff.sh`, `bringup-check.sh`, `msp/` and others) and
`~/signoff` (two sign-off reports). Both were saved on the board before the first push overwrote `~/target`:
`~/vendor_as_delivered_2026-12-08.tar.gz` (62 entries, sha256 `0afb64572144eeb20fc2ce47ce7269dcd8c194603e469d63b641396a5b8bac07`).

**The vendor's sign-off** (`~/signoff/`, the board's clock 2023-11-21, "Seeed A603 / Jetson Orin NX - camera + flight
controller"): two runs, both PASS. The first (unit serial `<REDACTED>`), 32 checks passed: 25 W mode; the IMX477 bound;
cv2 4.8.0 with GStreamer; MSP up on `/dev/ttyTHS1`, BTFL 4.4.3, API 1.45, board `SH74`, FC UID
`<REDACTED>`, firmware build "Aug 27 2026 17:52:55 rev 4053c06"; 200 IMU samples at 49.8 Hz, 0 CRC
errors, |a| 1.002 g, gyro noise 3.20 dps. The second, 44 s later, drone `DRN-001`, 23 checks passed: the same board,
the FC reporting build "Aug 31 2026 12:58:00 git 8034950" (Gimli's), 248 µs cycle, 3 I2C errors, arming blocked by
RX_FAILSAFE (no receiver bound), battery 23.95 V. The two runs disagree on the FC's build; the FC itself answers
the second (below, "The FC, read on 2026-12-08").

**Its software**: no CUDA toolkit, no TensorRT, no ROS 2, no cmake or colcon. NVIDIA's OpenCV 4.8.0 runtime and
`cv2` (GStreamer YES), `nvidia-l4t-gstreamer` 36.4.7, `v4l-utils`, `python3-serial`, `python3-rich` and `pip`
were put in by the vendor (apt history, 2026-08-26/27). The base image also carried **Ubuntu's OpenCV 4.5.4
development packages** (`libopencv-dev`, pulled in by `libgstreamer-plugins-bad1.0-dev`), so `pkg-config opencv4`
said 4.5.4 while `cv2` was 4.8.0: `native/build.sh` and the ROS 2 build would have compiled against 4.5.4.
`onboard/provision.sh` replaces them with NVIDIA's `nvidia-opencv-dev` (Alexander, 2026-12-08).

**`/etc` and `/usr` belonged to `dcl`**, with 28 paths below them (the vendor's `startup.service`, seven kernel
modules for the USB network, the Wi-Fi and a Quectel modem); `/leetop` (the vendor's modem scripts) and `/README.txt`
too. `hostnamectl` then refused to rename the board ("Not allowed to update /etc/hostname"). The 30 paths under
`/etc` and `/usr` went back to `root:root` and `/usr`, `/usr/lib` to mode 755 on 2026-12-08; `/leetop` and
`/README.txt` were left as they were. The list as found is on the board, `~/dcl_owned_as_delivered_2026-12-08.txt`.

## Set up from this repository (2026-12-08)

In the order of `docs/runbooks/add-a-drone.md`, as root over the cable:

1. `onboard/board_network.sh --ssid <your-ssid>`: the hostname `legolas` and Wi-Fi profile. It left five `127.0.1.1` lines
   in `/etc/hosts`, now one (`127.0.0.1 localhost`, `127.0.1.1 legolas`).
2. `onboard/provision.sh`, exit 0: NVIDIA's OpenCV 4.8.0 development files in place of Ubuntu's 4.5.4 (`libopencv-dev`
   4.8.0-1-g6371ee1), 25 W, `dcl`'s groups. NVIDIA's `/usr/lib/pkgconfig/opencv4.pc` says `prefix=/usr/local`, where
   nothing is installed, and `native/build.sh` failed on `opencv2/core.hpp`; `provision.sh` now writes a corrected
   copy to `/usr/local/lib/pkgconfig` (`115f168`).
3. `apt install nvidia-jetpack` (6.2.1+b38), exit 0: CUDA 12.6 (`nvcc` 12.6.68), TensorRT 10.3.0.30, cuDNN 9.3.0
   and NVIDIA's container tools, 3.7 GB. Right after it, its `nv-install-docker.service` installed Docker CE on its own,
   holding apt's lock: the ROS 2 install that followed failed on the lock and was run again once it was free. Docker
   CE 29.10.1 is installed, enabled and running; nothing here uses it.
4. `ros2_ws/install_deps.sh --jetson` (ROS 2 Humble `ros-base` and the packages the workspace needs, `ffmpeg`,
   `foxglove-bridge`), exit 0; `onboard/msp/setup_jetson_uart.sh --apply` (`/dev/betaflight`).
5. `./sync-drone.sh legolas push` from `115f168`, exit 0: all nine native modules built on the board
   (`_eskf15`, `_gate`, `_gate_v2` with CUDA, `_fc_link`, `_control`, `_log`, `_camera`, `_sequencer`, `_gate_net`).
   Every file the push sends was then compared with `git ls-tree` by its git blob hash on the board: 1221 identical,
   0 different, 0 missing; `code_revision.json` says `115f168`, clean. `tools/fetch_models.sh --verify-only` on the board:
   every model matches `models-2026-12-08` (GSC `g04`).
6. `ros2_ws/build.sh`, exit 0 in 7 min 31 s (`aigp_msgs`, `aigp_core`, `aigp_nodes`), no compiler errors.

**The clock.** At every power-on it starts at the time it was switched off (systemd-timesyncd's saved time; earlier
in the boot, 2023-11-21) and is set by NTP once the Wi-Fi has internet: on 2026-12-09, within two minutes. `make` and
colcon go by file times, so wait for `timedatectl` to say `System clock synchronized: yes` before building.

### The FC, read on 2026-12-08

Over MSP on `/dev/ttyTHS1` at 115200 (no answer at 460800): Betaflight 4.4.3, MSP API 1.45, board `SH74`, build
"Aug 31 2026 12:58:00 git 8034950", the build of the vendor's second sign-off run (and Gimli's). 24.88 V; arming
blocked by RX_FAILSAFE (no receiver bound).

## The FC, set up as Gimli's (2026-12-08)

`BF_BLOCK2 (SH74) 4.4.3 Aug 31 2026 (8034950b5)`, board `NONEH743`, MSP API 1.45, `mcu_id`
`<REDACTED>`; ICM42688P gyro and accelerometer, DPS310
barometer, 16 MB SPI flash for the blackbox. Its status reads "SD card: Startup failed" and 3 I2C errors, as
Gimli's does: the blackbox is on the flash, not a card.

**As delivered**: `fc_backup.py --baud 115200` (run `0001_fc_backup`). It is the build's defaults except `vtx_freq` 5525, its
own ELRS receiver pairing and `elrs_use_encryption = 1`, the same state Gimli came in. Against Gimli's live dump
(`onboard/fc_config/gimli/2026-12-07_2_mask15_acc_six_side/`) it differed in the ten settings Gimli was changed
in. These were set in one CLI session and saved (Alexander, 2026-12-08: "the same setup as Gimli"); the FC came
back on MSP at 460800 after 3.9 s, with no power cycle:

| setting | as delivered | now (Gimli's) |
|---|---|---|
| `serial 1`, `serial 3` (MSP) | 115200 | **460800** |
| `beeper RX_LOST`, `beacon RX_LOST` | on | off |
| `acc_trim_roll` | 3 | 0 |
| `msp_override_channels_mask` | 11 (no throttle) | **15** |
| `failsafe_procedure` / `failsafe_throttle` / `failsafe_off_delay` | DROP / 1000 / 10 | AUTO-LAND / 1200 / 50 |
| `serial_update_rate_hz` | 100 | **2000** |

Its first dump, `2026-12-08_1_mask15_gimli_settings` (`fc_override_mask.py 15`: PASS, mask 15, ARM AUX1
1600-2100, OVERRIDE AUX5 1700-2100), still held the build's default accelerometer zero; it is in
`calibration/legolas/archive/` (on the board, `~/fc_config_archive/legolas/`). The live dump, the only one, is
**`onboard/fc_config/legolas/2026-12-08_2_mask15_acc_six_side/`**, taken after the six-side install below (PASS
again; it differs from the first only in `acc_calibration`). It differs from Gimli's live dump in four lines
only, each this FC's own:

- `mcu_id`: the chip (redacted in tracked dumps).
- `acc_calibration = 2,-4,-13,1`: Legolas's own six-side zero (below). Until 2026-12-08 evening it held the
  build's default `-72,-37,2,1`, never a measurement of this FC, as Gimli's did.
- ELRS receiver pairing: its own radio pairing, kept (redacted in tracked dumps), as Gimli's was.
- `elrs_use_encryption`: **1** here, 0 on Gimli. Left as delivered: it is the radio link's, for the pilot's
  transmitter to match.

Already as the standard wants, as delivered (calibrate-a-drone step 2): `map AETR1234`, `aux 5` empty (RATE, no
ANGLE), PID profile 2, `rates_type BETAFLIGHT` with expo 0 in every rate profile, `throttle_limit_type OFF`,
`motor_output_limit 100`, `dshot_bidir ON`, `acc_lpf_hz 10`, `small_angle 180`. `vtx_freq` is 5525, as on
Gimli and Gollum: two drones on one video channel if both are up at once. Arming is blocked by `RXLOSS` until a
receiver is bound.

## Calibration

### Accelerometer, six sides (2026-12-08): `2026-12-08_accel_six_side.json`

Run `0002_accel_cal`: `./cal legolas --wifi --only accel` (`accel_calibrate.py --samples 5000`, `calibration/cal.yaml`),
the FC's zero cleared for the measurement and put back after it. 5000 samples a side (~7.4 s), gyro under 0.1 deg/s
on every side.

| | x | y | z |
|---|---|---|---|
| offset, m/s^2 | +0.0104 | -0.0189 | -0.0615 |
| offset, MSP counts | +0.544 | -0.985 | -3.211 |
| scale | 1.00082 | 0.99996 | 1.00013 |

Every side reads 1.000-1.002 g after correction. z's offset is the largest of any drone so far (the others under
0.06 m/s^2), inside `cal.yaml`'s 0.10, and `./cal` warned of nothing. The off-diagonal "misalignment" (largest
-3.1 deg, zy) is how square the drone sat on each side: on the four nose and side positions it sat 2-4 deg off
square (z read 17-33 counts of 512 there), as Gimli, Gollum and Frodo did.

**Installed on the FC** as `acc_calibration = 2,-4,-13,1` (the offsets x 4.0 raw units per count, `cal.yaml`'s ratio
for the ICM42688P), read back: `2026-12-08_accel_fc_install.json`; no power cycle was needed. Checked after it with
`msp/imu_check.py` (1000 samples, over the Wi-Fi): |a| = 1.000 g at rest (the check: within 0.005 g), gyro 0.11 deg/s,
0 CRC errors, the IMU at 197 Hz (the vendor's sign-off read 49.8 Hz at `serial_update_rate_hz` 100).

**Applied** as `drones.legolas.accel_scale: [0.99918, 1.00004, 0.99987]` in `onboard/autonomy.yaml` (2026-12-08):
**1 / the fit's `scale`**, the gain the estimator multiplies each sample by (`tools/calibrate_drone.py` `accel_gain`).
Day-one check S9 holds: x reads 0.08 % high and its gain is under 1.

### IMU noise and gyro bias, 5 minutes static (2026-12-08): `2026-12-08_imu_static_300s.json`

Run `0003_static_level`: `sysid_logger.py --no-camera --tick-hz 2000`, the drone level and untouched, stopped at 300 s
(Alexander: "just make it sit for 5 minutes. It does not need to be 20"); `tools/imu_calibrate.py --long` on 294 s at
621 Hz. |a| = **1.0001 g** at rest, the check on the six-side zero now on the FC; the drone sat about 0.8 deg off level.

| gyro, deg/s | x | y | z | Gimli (1195 s) |
|---|---|---|---|---|
| Allan deviation at 5 s | 0.0012 | 0.0015 | 0.0011 | 0.0012 / 0.0014 / 0.0013 |
| bias instability (the curve's minimum) | 0.00089 @ 20 s | 0.00106 @ 50 s | 0.0007 @ 20 s | |
| bias drift over the run | -0.0092 | -0.0060 | +0.0024 | 0.0030 / 0.0059 / 0.0037 |

The gyro's noise is Gimli's. **Applied** as `drones.legolas.sigma_wb0: 0.0005` (rad/s) in `onboard/autonomy.yaml`, replacing
the 0.005 module default, at Alexander's word (2026-12-08, after the first cage flights): Gimli's rule, the worst term (x's
drift of 0.0092 deg/s over the run) x 3 = 0.0276 deg/s = 4.8e-4 rad/s, at the 0.0005 step; Gimli's value too. It is set
from a short log: `calibration/cal.yaml` says 180 s "is NOT enough for the slow bias drift" (Gollum, at 346 s, was left
on the default), and y's Allan curve is still falling at the last tau (50 s). A 20-minute static log would confirm it.
Runs 0010 and 0011 flew on the default; the next flight is the first on 0.0005.

### Camera sensor mode (2026-12-08)

Mode 1, the native 1920x1080: `Camera mode = 1` in the Argus banner of a test capture over the cable, and ChArUco runs 0006
and 0007 wrote 1920x1080 at 30.0 fps. Nothing is pinned in `camera.argus_props`.

### Camera intrinsics (2026-12-08): `camera_intrinsics.json`

From run `0007_charuco`: 90 s of the 7x5 / 36 mm `DICT_5X5_100` board over the cable, 2703 frames at 30.01 fps, none
lost. `./cal --only camera` ran with a copy of `calibration/cal.yaml` set to Gimli's fit (90 s, `--frame-step 7
--max-frames 400`; the file's defaults are 60 s and a frame step of 3) and `tools/survey/calibrate_camera.py` on the
laptop (OpenCV 5.0, the `ai_gp` env). 381 frames, **0.55 px** rms; fx 1276.3, fy 1270.6, cx 951.2, cy 529.0; k1..k3
0.071, -0.205, 0.196 (Gimli: fx 1284.1, k3 0.215). The board's corners reach 78 of 96 cells of a 12x8 grid
(x 178-1843, y 66-953 px); the left-most column and the bottom row are empty. Through the two models the same pixel
lands 14.0 px apart at the centre and 16.7 px at the corner: the gap is the principal point (cy 529 against Gimli's
542), not the distortion, which bends the edges as Gimli's does. `./cal` made it live; the candidate is kept as
`2026-12-08_0007_camera_intrinsics_candidate.json`, the same numbers.

Not used, each fit kept as `2026-12-08_<run>_camera_intrinsics_candidate.json`:

- `0004_charuco` (fx 1278.3, k3 **0.864**, 0.60 px): the board stayed in the middle of the image (x 364-1446, 41 of
  96 cells), and the fit sent the right edge 42 px and the corner 86 px away from Gimli's model.
- `0005_charuco`: no video. A temporary camera viewer (`/tmp/legolas_flight_view.py`, not in this repository) still
  held the camera (Argus `AlreadyAllocated`), so the capture never started.
- `0006_charuco` (fx 1260.7, k3 0.268, 0.64 px; re-fitted on the laptop with the same command, since `./cal`'s
  candidate file was overwritten by 0007's): narrower than 0007 (x 306-1668, 69 of 96 cells). It lands within 2-10 px
  of 0007 across the image. Its fx is 1.2 % under 0007's, past the 1 % that `docs/runbooks/calibrate-a-drone.md`
  gives a second look; 0007, the wider recording with the lower error and an fx 0.6 % from Gimli's, is the one used.

No yaw plan names Legolas, so the yaw-plan note `./cal` prints does not apply yet.

### Camera mount (2026-12-08), in `camera_intrinsics.json`

Taped by Alexander, 2026-12-08 (body frame: x forward, y right, z down):

| | Legolas | Gimli (2026-12-07) |
|---|---|---|
| `camera_offset_body_m` | **(0.13335, 0.01905, 0) m**: 5 1/4 in forward of the CG, 3/4 in right | (0.142875, 0.01905, 0): 5 5/8 in, 3/4 in, 0 |
| `pad_camera_height_m` | **0.092075 m**: "around" 3 5/8 in, the lens above the floor on the landing gear | 0.085725 (3 3/8 in) |
| `camera_tilt_deg` | **15.8**, measured on a gate (below); "around 15 degrees" by eye | 0, by eye |

z (down) was not given and is 0, as on Gimli, an assumption until someone measures it. The pad height scales every pitch
the pad measures at a start, and PREFLIGHT's pad check and `walked_course.py` read it. The lens sits 6 mm higher than
Gimli's, so check the height again if the pad check reads off.

**The tilt, from a gate (run `0008_gate_tilt`, 2026-12-08).** The drone stood on the floor of the cage, facing a course gate
7.1 m away on its stand. `sysid_logger.py --duration 10` recorded 302 frames and the FC's attitude: roll +0.2 deg, the FC's
pitch 0.7, which is nose down 0.7 deg in the body frame (`gate_detector_node.cpp` negates it). On the mean of the 302 frames,
straight lines fitted to the ring's outer and inner edges gave the eight corners. PnP with this file's intrinsics on the
opening (1.498 m), the ring (2.698 m) or both put the opening's centre 7.15-7.17 m away (0.50-0.95 px). Then the pad's own
rule (`flight_client/map_fusion.py` `pad_pitch`, METHOD 5.4) found the tilt at which the opening's centre, 1.394 m up
(`onboard/seqlib/consts.py`), sits at the elevation it must have from a lens 0.092 m up: **+15.78, +15.80 and +15.79 deg**.
The gate's face, assuming the gate is plumb, gives +14.4 to +14.9 deg. That figure comes from the gate's orientation in the
PnP, which is weaker than the position at 7 m, so the pad's number is the one used. A 1 cm error in either height moves
it by 0.08 deg. It is the 15 deg table's mount, 0.8 deg from it, within the pad's 4 deg. The pad measures the tilt again
at every start, and only within 15 deg of the run file's `camera_tilt_planned_deg`, so Legolas flies
15 deg run files. Johnathan Corbin added them on 2026-12-08 (`b7feb31`, `59b86d4`): `runs/planned/cage_hover_15deg.yaml`,
`cage_se3_hover_15deg.yaml` and `venue_15deg_lap35.yaml`, `_lap30`, `_lap25`; Alexander is making Legolas's course
separately (2026-12-08).

The first flights confirm it. The pad measured the tilt on the cage gate 7.3 m away: **+15.91 deg** in 0010 (IQR 0.04
over 15 frames) and **+15.97 deg** in 0011 (IQR 0.12), 0.1-0.2 deg from run 0008's +15.8. The file keeps 15.8: the pad
measures the tilt at every start, and the file's value is only the fallback.

## First flights (2026-12-08, the cage, 15 deg camera)

The cage: a 3 m x 3 m net with one gate 7.10 m ahead of the pad (`courses/cage_gate_7m10/`). Code `e68519b` (the merge
of `59b86d4`) with `ffe2210`'s hover throttle in the board's `onboard/autonomy.yaml` (0.207, below), which the run stamp
does not show: it reads `e68519b`, clean. ROS 2 nodes rebuilt on the board the same evening, FC in RATE (mask 15), 6S. Every check in
PREFLIGHT passed at the arm in all three runs, including S2's rate curves (BETAFLIGHT, 440/440/380 deg/s), receiver
map (AETR1234), PID profile (3) and hover throttle.

| run | file | what happened |
|---|---|---|
| `0009_auto` | `cage_hover_15deg.yaml` | armed for 20 s, the override never flipped: not flown |
| `0010_auto` | `cage_hover_15deg.yaml` | RATE hover (HoverController): TAKEOFF 8.7 s, HOVER 20 s at z_up 1.12-1.45 m (z_ref 1.40), LAND, settled; z_up max 1.56 m |
| `0011_auto` | `cage_se3_hover_15deg.yaml` | se3 stationary hover: COURSE 21.5 s, `done 1`, cross-track median 0.03 m, max 0.11 m, attitude demand max roll 5.4, pitch 8.7 deg |

In both flights, no `control loop stalled` event (S6 holds in flight) and the map fused 1265 of 1348 and 1315 of 1351
fixes, sigma_h 0.28 m at the end; 49 and 52 frames ran past the 33.3 ms detector deadline (about 4 %). Both TAKEOFFs
ended short of the hover height (`hover height not reached`, 0.28 and 0.20 m), on the starting hover throttle below.

### Hover throttle (2026-12-08): `onboard/autonomy.yaml` `drones.legolas`

`onboard/pad_run_report.py` on `0010_auto`: 1568 settled samples (17.4 s), median **0.2170** (std 0.0015) at 23.53 V
loaded, **0.2201 at 23.2 V**. `0011_auto` flew 0.218 at 23.33-23.44 V, 0.219-0.220 at 23.2 V. Both flew on Gimli's
0.207, the starting value; Legolas needs 0.013 more. Now
`hover_throttle: 0.220`, `hover_v_ref: 23.2` (Gimli's convention: the fit at 23.2 V). Redo when props, motors,
battery or mass change.

## Venue course flights (2026-12-08, 15 deg camera)

Four se3 flights in RATE the same evening on the venue course `pq1_walked_frodo_0212` (292.5 m: two laps of 11 openings
and a run-out past gate 2), on Johnathan Corbin's 15 deg tables (`b7feb31`) through `runs/planned/venue_15deg_lap35.yaml`,
`_lap30` and `_lap25`. Code `f6abbd0`, tagged `flown-2026-12-08-legolas-course-15deg-x4`: each bundle's tree is that
commit's, and the run files, tables, `course.json` and `course_map.json` the board hashed are its bytes. These are the
first flights on the measured `hover_throttle` 0.220 and on `sigma_wb0` 0.0005. Detector mode ml_gsc: the main net
`sim90_exposure_wide_epoch_1_head_only` and GSC on g04 (`onnx_sha256` `0768637d87a1...`, `models-2026-12-08.txt`).
All 23 checks passed at the arm in every run (0012's and 0014's two FAILs before READY are the camera and the CUDA stage
still starting). The pad measured the camera on gate 1 at 7.5 m: +15.85, +15.82, +15.83 and +15.76 deg (IQR 0.02-0.04),
and put the start within 0.08 m north, 0.20-0.44 m east and 1-2 deg of heading.

| run | file (table) | COURSE | cross-track median / max | v_cmd max | attitude demand max roll / pitch | fixes accepted | sigma_h at the end |
|---|---|---|---|---|---|---|---|
| `0012_auto` | `venue_15deg_lap35.yaml` (77.27 s, 27.6 deg peak tilt) | 78.2 s | 0.08 / 0.43 m | 5.82 m/s | 26.3 / 40.3 deg | 4715 of 4939 | 0.29 m |
| `0013_auto` | `venue_15deg_lap30.yaml` (64.67 s, 38.2 deg) | 67.1 s | 0.08 / 0.35 m | 6.96 m/s | 37.0 / 44.6 deg | 3996 of 4170 | 0.28 m |
| `0014_auto` | `venue_15deg_lap25.yaml` (55.12 s, 52.2 deg) | 56.2 s | 0.08 / 0.30 m | 8.16 m/s | 47.5 / 54.0 deg | 3425 of 3580 | 0.35 m |
| `0015_auto` | `venue_15deg_lap25.yaml` | 56.1 s | 0.08 / 0.27 m | 8.16 m/s | 46.0 / 55.8 deg | 3489 of 3643 | 0.27 m |

Every run ended the same way: COURSE to `stop reached at s 292.5 m` (`done 1`), LAND, touchdown, the pilot disarmed. No
`control loop stalled` event. TAKEOFF took 4.7-4.8 s to z_up 1.30-1.36 m (z_ref 1.39), with no `hover height not
reached` now on 0.220, and HOVER flew 0.213-0.224 against the model's 0.215-0.226 (23.74 V down to 22.57 V). The
estimate crossed all 23 gate planes of `course_map.json` (both laps and gate 1 of the run-out) within 0.14 m sideways
and 0.19 m vertically of the opening's centre. That is the estimate's own position, not a measured one. The longest wait
for a map fix at a gate plane was at 9t on both laps, 0.39-0.65 s; the longest silence anywhere was 0.8-1.1 s. Each run
logged one `a row reached the fusion 121-128 ms after its capture` warning. 9, 9, 7 and 12 frames ran past the 33.3 ms
detector deadline, but the deadline cut v2's work short on about a third of the frames (1283, 1163, 861 and 872; 25 and
12 in the cage), which still published on time. The faster files raise the limits they fly under: lap30 `max_throttle`
to 0.65, and lap25 the se3 tilt cap to 62 deg, the tilt kill to 72 and `max_throttle` to 0.70 (50 deg, 60 deg and 0.55
otherwise). Arm voltages were 24.79, 24.32, 23.99 and 23.54 V in one board session;
0015 landed at 21.89 V loaded. Each run wrote `camera.mkv`. The numbers are `onboard/pad_run_report.py`'s and the runs'
`events.txt`.
