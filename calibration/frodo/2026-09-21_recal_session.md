# frodo: recalibration session, 2026-09-21

Written by `./cal frodo`; one block per invocation.

## 13:39 — steps: archive (ssh frodo-wifi)

- archive: `calibration/frodo/archive/2026-09-21_before_recal/` (camera_intrinsics.json, README_as_it_was.md, autonomy_entry.yaml)

## 13:53 — steps: backup, accel (ssh frodo-wifi)

- backup: run `0181_fc_backup` -> `onboard/fc_config/frodo/2026-09-21_0_before_recal/`; the FC's `acc_calibration` was `-10,15,-10,1`
- accel: run `0182_accel_cal` -> `calibration/frodo/2026-09-21_accel_six_side.json`; offsets [-0.0695, -0.0338, -0.0812] m/s^2, scale [0.99229, 0.99869, 1.00262]; against `2026-09-16_accel_six_side.json`
- accel install: `[-10, 15, -10, 1]` -> `[-15, -7, -17, 1]`, read back; `calibration/frodo/2026-09-21_accel_fc_install.json`. The static run's |a| is its check
- accel scale: `[0.99742, 0.9992, 1.00024]` -> `[0.99229, 0.99869, 1.00262]` in `onboard/autonomy.yaml`

## 13:58 — steps: backup (ssh frodo-wifi)

- backup: run `0184_fc_backup` -> `onboard/fc_config/frodo/2026-09-21_0_before_recal/`; the FC's `acc_calibration` was `-15,-7,-17,1`

## 14:21 — steps: backup, accel, static, camera, tape, mask (ssh frodo-wifi)

- backup: run `0187_fc_backup` -> `onboard/fc_config/frodo/2026-09-21_0_before_recal/`; the FC's `acc_calibration` was `0,0,0,1`
- accel: run `0188_accel_cal` -> `calibration/frodo/2026-09-21_accel_six_side.json`; offsets [-0.0249, -0.0561, -0.0785] m/s^2, scale [0.99396, 0.99662, 1.00218]; against `2026-09-16_accel_six_side.json`
- accel install: `[0, 0, 0, 1]` -> `[-5, -12, -16, 1]`, read back; `calibration/frodo/2026-09-21_accel_fc_install.json`. The static run's |a| is its check
- accel scale: `[0.99229, 0.99869, 1.00262]` -> `[0.99396, 0.99662, 1.00218]` in `onboard/autonomy.yaml`
- static: run `0189_static_level`, 180 s, 661 Hz, |a| 1.0022 g -> `calibration/frodo/2026-09-21_imu_static_180s.json`. Too short for bias drift: `sigma_wb0` untouched
- camera: run `0190_charuco` recorded and fetched; not calibrated (no OpenCV 4.7+)
- tape: both kept
- mask: `2026-09-21_1_mask15_after_recal` on the board and in `onboard/fc_config/frodo/`; `acc_calibration = -5,-12,-16,1`, mask 15

Still by hand:

- with OpenCV 4.7+: `python "<repo-root>\tools\survey\calibrate_camera.py" --video "<flightlogs>\frodo\0190_charuco\camera.mkv" -o "<repo-root>\calibration\frodo\2026-09-21_camera_intrinsics_candidate.json" --frame-step 3 --max-frames 400`; compare `2026-09-21_camera_intrinsics_candidate.json` with the live file, and if it goes live copy camera_tilt_deg, pad_camera_height_m, camera_offset_body_m across from the old one
