# legolas: recalibration session, 2026-12-08

Written by `./cal legolas`; one block per invocation.

## 19:53 — steps: accel (ssh legolas-wifi)

- accel: run `0002_accel_cal` -> `calibration/legolas/2026-12-08_accel_six_side.json`; offsets [0.0104, -0.0189, -0.0615] m/s^2, scale [1.00082, 0.99996, 1.00013]
- accel install: `[-72, -37, 2, 1]` -> `[2, -4, -13, 1]`, read back; `calibration/legolas/2026-12-08_accel_fc_install.json`. The static run's |a| is its check
- accel scale: `None` -> `[0.99918, 1.00004, 0.99987]` in `onboard/autonomy.yaml`

## 20:08 — by hand (ssh legolas-wifi)

- static: run `0003_static_level` (sysid_logger --no-camera --tick-hz 2000, stopped at 300 s by the owner's choice), 294 s at 621 Hz, |a| 1.0001 g -> `calibration/legolas/2026-12-08_imu_static_300s.json`. Too short for bias drift: `sigma_wb0` unset (the 0.005 default)

## 20:14 — steps: camera (ssh legolas)

- camera: run `0005_charuco`, calibration failed

Still by hand:

- `python <repo-root>\tools\survey\calibrate_camera.py --video "<flightlogs>\legolas\0005_charuco\camera.mkv" -o <repo-root>\calibration\legolas\2026-12-08_camera_intrinsics_candidate.json --frame-step 7 --max-frames 400`

## 20:20 — steps: camera (ssh legolas)

- camera: run `0006_charuco` -> `2026-12-08_camera_intrinsics_candidate.json`, NOT made live

## 20:25 — steps: camera (ssh legolas)

- camera: run `0007_charuco` -> `calibration/legolas/camera_intrinsics.json`, reprojection 0.551 px; mount fields carried over

Still by hand:

- the yaw plans were computed from this camera's field (`flight_client/yaw_plan.py`): regenerate them if cx, cy or fx moved noticeably, before a `--course-yaw plan` run

## 20:29 — by hand (laptop)

- camera: 0007 checked (78 of 96 cells, x 178-1843; within 14-17 px of Gimli's model, the principal point); kept live. Candidates named by run: `2026-12-08_0007_camera_intrinsics_candidate.json` (was the un-numbered file), `2026-12-08_0006_camera_intrinsics_candidate.json` (re-fitted, `./cal`'s was overwritten), `2026-12-08_0004_camera_intrinsics_candidate.json` (rejected: 41 of 96 cells, k3 0.864). No yaw plan names Legolas

## 20:30 — by hand (laptop)

- tape (Alexander's measurements, entered by hand): pad_camera_height_m None -> 0.092075 (3 5/8 in, "around"); camera_offset_body_m None -> [0.13335, 0.01905, 0.0] (5 1/4 in forward, 3/4 in right; z not given, 0 as on Gimli); camera_tilt_deg kept 0.0 (not given) in `calibration/legolas/camera_intrinsics.json`

## 20:39 — by hand (ssh legolas-wifi, laptop)

- tilt: run `0008_gate_tilt` (sysid_logger --duration 10, a course gate 7.1 m ahead, the FC at roll +0.2, pitch 0.7); the pad's rule on the gate's PnP (opening, ring, both: 7.15-7.17 m) -> +15.8 deg (the gate's face, if plumb: +14.4 to +14.9). camera_tilt_deg 0.0 -> 15.8 in `calibration/legolas/camera_intrinsics.json`
