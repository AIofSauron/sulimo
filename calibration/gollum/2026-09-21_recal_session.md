# gollum: recalibration session, 2026-09-21

Written by `./cal gollum`; one block per invocation.

## 13:56 — steps: backup (ssh gollum-wifi)

- backup: run `0170_fc_backup` -> `onboard/fc_config/gollum/2026-09-21_0_before_recal/`; the FC's `acc_calibration` was `-11,-1,-8,1`
- accel: run `0171_accel_cal` -> `calibration/gollum/2026-09-21_accel_six_side.json`; offsets [-0.0083, -0.0042, -0.068] m/s^2, scale [0.99749, 0.99585, 1.00099]; against `2026-09-17_accel_six_side.json`

## 14:35 — steps: backup, accel, static, camera, tape, mask (ssh gollum-wifi)

- backup: run `0173_fc_backup` -> `onboard/fc_config/gollum/2026-09-21_0_before_recal/`; the FC's `acc_calibration` was `-11,-1,-8,1`
- accel: run `0174_accel_cal` -> `calibration/gollum/2026-09-21_accel_six_side.json`; offsets [-0.039, -0.0018, -0.0539] m/s^2, scale [0.99535, 0.99652, 1.00167]; against `2026-09-17_accel_six_side.json`
- accel install: `[-11, -1, -8, 1]` -> `[-8, 0, -11, 1]`, read back; `calibration/gollum/2026-09-21_accel_fc_install.json`. The static run's |a| is its check
- accel scale: `[0.9979, 0.997, 0.9975]` -> `[0.99535, 0.99652, 1.00167]` in `onboard/autonomy.yaml`
- static: run `0175_static_level`, 180 s, 662 Hz, |a| 1.0002 g -> `calibration/gollum/2026-09-21_imu_static_180s.json`. Too short for bias drift: `sigma_wb0` untouched
- camera: run `0176_charuco` recorded and fetched; not calibrated (no OpenCV 4.7+)
- tape: pad_camera_height_m 0.1032 -> 0.085 in `calibration/gollum/camera_intrinsics.json`
- mask: `2026-09-21_1_mask15_after_recal` on the board and in `onboard/fc_config/gollum/`; `acc_calibration = -8,0,-11,1`, mask 15

Still by hand:

- with OpenCV 4.7+: `python "<repo-root>\tools\survey\calibrate_camera.py" --video "<flightlogs>\gollum\0176_charuco\camera.mkv" -o "<repo-root>\calibration\gollum\2026-09-21_camera_intrinsics_candidate.json" --frame-step 3 --max-frames 400`; compare `2026-09-21_camera_intrinsics_candidate.json` with the live file, and if it goes live copy camera_tilt_deg, pad_camera_height_m, camera_offset_body_m across from the old one

## 14:57 — steps: camera (ssh gollum-wifi)

- camera: run `0177_charuco` recorded and fetched; not calibrated (no OpenCV 4.7+)

Still by hand:

- with OpenCV 4.7+: `python "<repo-root>\tools\survey\calibrate_camera.py" --video "<flightlogs>\gollum\0177_charuco\camera.mkv" -o "<repo-root>\calibration\gollum\2026-09-21_camera_intrinsics_candidate.json" --frame-step 3 --max-frames 400`; compare `2026-09-21_camera_intrinsics_candidate.json` with the live file, and if it goes live copy camera_tilt_deg, pad_camera_height_m, camera_offset_body_m across from the old one

## 15:13 — steps: camera (ssh gollum-wifi)

- camera: run `0178_charuco` recorded and fetched; not calibrated (no OpenCV 4.7+)

Still by hand:

- with OpenCV 4.7+: `python "<repo-root>\tools\survey\calibrate_camera.py" --video "<flightlogs>\gollum\0178_charuco\camera.mkv" -o "<repo-root>\calibration\gollum\2026-09-21_camera_intrinsics_candidate.json" --frame-step 3 --max-frames 400`; compare `2026-09-21_camera_intrinsics_candidate.json` with the live file, and if it goes live copy camera_tilt_deg, pad_camera_height_m, camera_offset_body_m across from the old one
