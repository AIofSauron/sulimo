# Gandalf — calibrations

Named `gandalf` on 2026-12-10 over the USB cable (`./sync-drone.sh gandalf name`; Brian: "set it up as gandalf"). The
board carried no `~/.drone_name` and a bare JetPack 6.2 image.
**Nothing is measured on this board yet.** Its camera file and its `drones.gandalf` entry in `onboard/autonomy.yaml`
are Legolas's, copied on 2026-12-10 ("Copied from Legolas", below); the camera tilt was set to 25 deg and measured from stills that day.
Provisioned, pushed to and built on 2026-12-10, both TensorRT engines included ("Set up from this repository", below).
Its FC was read and set that day, and it flew that day: runs `0004_auto` and `0005_auto`, two laps each ("The FC",
below). What is left is under "Still to do".

## The board and how to reach it

| | |
|---|---|
| Jetson | Orin NX on a carrier that reports `/proc/device-tree/model` "NVIDIA Jetson Orin NX Engineering Reference Developer Kit Super"; 15 GB of memory; module serial `<REDACTED>` (also its USB serial on the host); JetPack 6.2 (L4T R36.4.3, `nvidia-l4t-core` 36.4.3-20250107174145), Ubuntu 22.04.5, kernel 5.15.148-tegra; NVMe Sabrent Rocket nano, serial `<REDACTED>`, 467 GB root with 7.1 GB used; Wi-Fi Intel AX210 (`wlP1p1s0`) |
| user, host key | `<board-user>`; ED25519 `<REDACTED>` (read on the board, 2026-12-10; the laptop's `HostKeyAlias gandalf`) |
| hostname | `gandalf` since `onboard/board_network.sh` ran (2026-12-10), so `gandalf.local` answers |
| ssh aliases | `gandalf` (the cable, 192.168.55.1) and `gandalf-wifi` (`gandalf.local`): their `~/.ssh/config` entries are in `docs/drones/gandalf.md`, "Reaching Gandalf" |
| camera | `/dev/video0`, "vi-output, imx477 2-001a" (IMX477 on i2c bus 2); 1920x1080 at 30 in the day-one preflight (2026-12-10) |
| FC link | `/dev/ttyTHS1` (also `/dev/betaflight`, from `onboard/msp/setup_jetson_uart.sh`, 2026-12-10), MSP at 460800. Board user was added to `dialout` by `onboard/provision.sh` |
| Wi-Fi | configured via `onboard/board_network.sh --ssid <your-ssid>` (2026-12-10; DHCP `<VENUE_DHCP_IP>`) |
| sudo | asks for a password |

**Hardware note:** This Jetson module reports the same module serial as Legolas's 2026-12-08 record with a different disk image and host key.

**USB cable on Windows:** Windows keys RNDIS/NCM adapters to the board's USB serial; disable the RNDIS adapter and assign static `192.168.55.100` to the NCM adapter (`docs/drones/gimli.md`, "The cable on a Windows laptop").

## As found (2026-12-10)

The board's clock read 2023-11-21 and was not synchronised. Fresh JetPack 6.2 image with no `~/target`, no `~/signoff`, and no checkout of this repository.

**Its software**: g++, gcc, make, git, rsync, python3 with numpy 1.21.5, `cv2` 4.8.0, PyYAML 5.4.1, pyserial 3.5,
scipy 1.8.0 and `gi` 3.42.1. No CUDA toolkit (`nvcc`), no TensorRT (`trtexec`), no ROS 2, no cmake, no colcon, no
ffmpeg. One apt run is in its history, 2026-11-27 20:52: `nvidia-l4t-gstreamer v4l-utils i2c-tools gpiod python3-gi
gir1.2-gstreamer-1.0 nvidia-opencv libopencv-python python3-pip python3-serial python3-rich`. It also carries
**Ubuntu's OpenCV 4.5.4 development package** (`libopencv-dev` 4.5.4) beside NVIDIA's `nvidia-opencv` 6.2.1, as
Legolas's image did: `onboard/provision.sh` replaces it.

## Copied from Legolas (2026-12-10)

Brian, 2026-12-10: "the drone frame is the same as legolas"; the camera and IMU calibration to be brought over under
Gandalf's name, and "the tilt will need to be reset". None of these values was measured on this board.

| | Value here | Where it comes from |
|---|---|---|
| `camera_intrinsics.json`: camera matrix, distortion, image size, board | fx 1276.3, fy 1270.6, cx 951.2, cy 529.0 at 1920x1080; 0.55 px | `calibration/legolas/camera_intrinsics.json` as of 2026-12-10 (Legolas's run 0007 fit, 2026-12-08), unchanged |
| `camera_offset_body_m`, `pad_camera_height_m` | (0.13335, 0.01905, 0) m, 0.092075 m | the same file: Legolas's mount, taped 2026-12-08 |
| `camera_tilt_deg` | **25.0** since 2026-12-10 (Brian set the mount to the 25 deg tables' tilt; measured that day, below). Reset to 0.0 when the file was copied | "The camera tilt", below |
| `drones.gandalf.accel_scale` | [0.99918, 1.00004, 0.99987] | `drones.legolas` (Legolas's six-side fit, run 0002 there, 2026-12-08) |
| `drones.gandalf.sigma_wb0` | 0.0005 rad/s | `drones.legolas` (Legolas's 300 s static log, run 0003 there, 2026-12-08) |
| `drones.gandalf.hover_throttle`, `hover_v_ref` | 0.220 at 23.2 V | `drones.legolas` (Legolas's first cage hover, 0010_auto there, 2026-12-08); Brian, 2026-12-10: "copy legolas hover throttle" |

Legolas's accelerometer fit has two parts: the gain above and the offsets, which are on Legolas's FC
(`acc_calibration = 2,-4,-13,1`). Brian, 2026-12-10: "gandalf has the same fc". Read from this board the same day, the
FC has Legolas's FC's MCU id and that `acc_calibration` ("The FC", below).
Legolas's measurement records (`2026-12-08_accel_six_side.json`, `2026-12-08_accel_fc_install.json`,
`2026-12-08_imu_static_300s.json`) stay in `calibration/legolas/`: they are logs of that drone.

## Set up from this repository (2026-12-10)

Over the cable, with the board on Wi-Fi (`<VENUE_DHCP_IP>`), in the order of
`docs/runbooks/flight-test-commands.md`, Stage 0. Times are UTC, from the board's clock once NTP had set it.

1. `onboard/board_network.sh --ssid <your-ssid>`: hostname `gandalf` and Wi-Fi profile. The clock synchronised.
2. `onboard/provision.sh`, exit 0 (13:07-13:08): NVIDIA's OpenCV 4.8.0 development files in place of Ubuntu's 4.5.4, the
   25 W mode, `dcl` in `dialout`, `video`, `i2c`, `gpio` and `plugdev`.
3. `apt-get install nvidia-jetpack` (6.2.1+b38: CUDA 12.6, TensorRT 10.3.0.30, cuDNN 9.3.0.75), 3,747 MB. The first run
   stopped at 13:42 with exit 100: the connection to `repo.download.nvidia.com` timed out on the last 4 of 115 packages.
   Run again it fetched the missing 206 MB and finished, exit 0, at 13:51.
4. `ros2_ws/install_deps.sh --jetson`, exit 0 (13:53-13:57): ROS 2 Humble, colcon, ffmpeg.
5. `./sync-drone.sh gandalf push`, three times that day, each exit 0. `native/build.sh --if-changed` on the board built
   eight modules without CUDA or TensorRT on the first push; after step 3, `_gate_v2_native` with its CUDA stage (275 s)
   and `_gate_net_native` (35 s). Nine modules in `~/flight_client`.
6. `sudo ~/target/msp/setup_jetson_uart.sh --apply`: the udev rule, `/dev/betaflight` -> `ttyTHS1`;
   `msp/test_msp_loopback.py` ALL PASS.
7. `ros2_ws/build.sh`, exit 0 in 7 min 53 s (`aigp_msgs` 1 min 2 s, `aigp_core` 2 min 29 s, `aigp_nodes` 5 min 24 s), no
   compiler errors.
8. Both TensorRT engines with `onboard/net_engine.py build`, one after the other with nothing else running: the main net
   (`sim90_exposure_wide_epoch_1_head_only.l0.top64.dcccpu`, `--decode rtmo_dcc_cpu`) in 9 min 57 s, check OK; GSC
   (`gsc_e2l_640x384.qb_int8`, `--precision int8 --decode none`) in 9 min 58 s.
9. `tools/preflight_day_one.py --drone gandalf --run runs/planned/ml_gsc_cage_hover.yaml`, the FC not powered:
   9 PASS, 7 WARN, 3 FAIL. PASS: board name, calibration file, both engines (TensorRT 10.3.0, deserialize on the Orin),
   CUDA and the 25 W mode, the camera (1920x1080 at 30, the 960x540 tap at 30.3 fps, pictures 7 ms old), ffmpeg, the
   tilt table, the course. FAIL: no FC dump; no MSP reply (the FC had no power); the manifest's five probe videos
   (`models/probe/*.mkv`, `models/probe/day_one_0200/camera.mkv`) are absent, as they are on the laptop that pushed, so
   the replay checks were skipped with a WARN.

`sudo` still asks for the board's password: no `/etc/sudoers.d/90-dcl-nopasswd` was added.

## The FC (2026-12-10)

Read with a battery in and the props off (25.05 V): BTFL 4.4.3, board `SH74`, build "Aug 31 2026 12:58:00" (8034950b5),
MSP at 460800 on `/dev/ttyTHS1`, MCU id `<REDACTED>`. That is the same FC unit as Legolas's as-delivered
sign-off (`calibration/legolas/README.md`), and the as-found backup matched Legolas's
`2026-12-09_1_race_setup` line for line except radio receiver pairing: mask 15, `acc_calibration = 2,-4,-13,1`,
`acc_lpf_hz` 25, `runaway_takeoff_prevention` OFF, 55/0/89 BETAFLIGHT rates on rateprofile 0, PID profile 2.

**Changed that day** (Brian: "apply step 2"; the block of `diagnostics/2026-12-10_morning_ready_overnight/README.md`,
"Required Betaflight CLI Block"), over the CLI from the Jetson (`msp/fc_cli.py`), saved:

| | as found | now |
|---|---|---|
| `feature AIRMODE` | on | **off** |
| profile 2 `pid_at_min_throttle` | ON | **OFF** |
| profile 2 `p_yaw` | 80 | **50** |
| profile 2 `f_yaw` | 280 | **100** |
| profile 2 `pidsum_limit_yaw` | 400 | **250** |
| profile 2 `iterm_relax` | RP | **RPY** |

The live dump after it, `onboard/fc_config/gandalf/2026-12-10_2_race_am_off/` (`msp/fc_race_setup.py --apply --date
2026-12-10 --why race_am_off`: every canonical race setting already matched, PASS), differs from the dump as found in
those six lines and no other. It is the drone's only dump, on the board too.

**Flown 2026-12-10**, after that dump (the runs' files on the board are dated 15:07 to 15:22 UTC; read there the same
day, `~/flightlogs`, not pulled). `0004_auto` (`runs/planned/race16_25.yaml`): two laps, 15.06 s and 15.07 s, then LAND and
touchdown. `0005_auto` (`runs/planned/hybrid15_25.yaml`): two laps, 15.13 s and 15.19 s, then LAND. Before them:
`0001_auto` and `0002_auto` were dry runs, and `0003_auto` was armed and disarmed on the pad without engaging. On the pad
the sequencer measured the camera at 24.5 deg against the file's 25.0 (`0004_auto` and `0005_auto`, `meta.json`
`camera_pitch`).

`tools/preflight_day_one.py --drone gandalf --run runs/planned/race16_25.yaml` after it: 13 PASS, 7 WARN, 2 FAIL. The
FC dump resolves as "the drone's only dump" and passes the RATE, mask, runaway and race-setup checks; the tilt table and
the course pass. FAIL: the five probe videos are absent (so the replay is skipped), and the FC's arming blocker
`RX_FAILSAFE` (no receiver link at the time).

## The camera tilt (2026-12-10)

Measured on the bench from stills, not on a gate at a known distance. 20 frames at 1920x1080 (`nvarguscamerasrc`,
automatic exposure) were averaged; the long near-vertical edges in view were found (Canny, `HoughLinesP`), their end
points undistorted with this file's intrinsics, and the direction they converge to taken as the vertical. The camera's
pitch above the horizontal is that direction's angle from the image plane; the FC's attitude at the same moment
(`MSP_ATTITUDE`) gives the airframe's.

| | camera pitch | FC pitch, roll | edges used |
|---|---|---|---|
| first, the mount as found | +20.9 deg | 0.2, 0.6 deg | a gate's left edge, a second gate's right edge, the base of a building column |
| second, after Brian stepped the mount | **+25.8 deg** (24.8 and 26.4 from the long edge with each of the two short ones) | 0.1, 0.2 deg | one gate's left edge (550 px) and a smaller gate's two edges (187 and 170 px) |

It assumes the gates and the column are plumb, and it rests on three edges each time. `camera_tilt_deg` is set to 25.0,
the planned tilt of the 25 deg tables, which is inside the second measurement's spread. The pad measures the tilt on
gate 1 at every start and refuses the takeoff more than `--pad-tilt-tol-deg` from the run file's tilt.

## Still to do

1. The camera tilt measured on a gate at a known distance, as Legolas's was (`calibration/legolas/README.md`), or read
   from the pad at the first start.
2. The radio: the preflight's FC check fails on `RX_FAILSAFE` until the receiver has a link.
3. The probe videos (`tools/fetch_models.sh --url <release-url>` or `--from DIR`, `docs/runbooks/get-the-models.md`), for the
   preflight's replay.
4. The props-off dry launch and checks S1-S9 of `docs/runbooks/day-one-test-matrix.md`.
5. This drone's own measurements in place of the values copied from Legolas, as they are made.
