# aragorn: recalibration session, 2026-12-10

Written by `./cal aragorn`; one block per invocation.

## 10:34 — steps: archive, backup (ssh aragorn-wifi)

- archive: `calibration/aragorn/archive/2026-12-10_before_recal/` (README_as_it_was.md, autonomy_entry.yaml)
- backup: skipped

## 10:39 — steps: archive (ssh aragorn-wifi)

- archive: `calibration/aragorn/archive/2026-12-10_before_recal/` (README_as_it_was.md, autonomy_entry.yaml)

## 10:42 — steps: archive (ssh aragorn-wifi)

- archive: `calibration/aragorn/archive/2026-12-10_before_recal/` (README_as_it_was.md, autonomy_entry.yaml)

## 10:44 — steps: archive (ssh aragorn-wifi)

- archive: `calibration/aragorn/archive/2026-12-10_before_recal/` (README_as_it_was.md, autonomy_entry.yaml)

## 10:44 — steps: archive (ssh aragorn-wifi)

- archive: `calibration/aragorn/archive/2026-12-10_before_recal/` (README_as_it_was.md, autonomy_entry.yaml)
- backup: skipped

## 11:29 — steps: tape (ssh aragorn-wifi)

- tape: pad_camera_height_m None -> 0.092075; camera_offset_body_m None -> [0.152, 0.019, 0.0]; camera_tilt_deg 0.0 -> 25.0 in `calibration/aragorn/camera_intrinsics.json`

## 11:31 — steps: tape (ssh aragorn-wifi)

- tape: pad_camera_height_m 0.092075 -> 0.097 in `calibration/aragorn/camera_intrinsics.json`

## 11:32 — steps: tape (ssh aragorn-wifi)

- tape: pad_camera_height_m 0.097 -> 0.092; camera_offset_body_m [0.152, 0.019, 0.0] -> [0.133, 0.019, 0.0] in `calibration/aragorn/camera_intrinsics.json`

## 11:51 — steps: backup, accel, static, mask (ssh aragorn)

- backup: skipped
- accel: skipped
- static: skipped
- mask: no dump taken

Still by hand:

- on aragorn, `python3 ~/target/msp/fc_override_mask.py 15 --date 2026-12-10 --why after_recal`: no post-recalibration dump was taken

## 12:49 — steps: static (ssh aragorn-wifi)

- static: run `0015_static_level`, 180 s, 624 Hz, |a| 0.9889 g -> `calibration/aragorn/2026-12-10_imu_static_180s.json`. Too short for bias drift: `sigma_wb0` untouched

## 12:51 — steps: mask (ssh aragorn-wifi)

- mask: `2026-12-10_1_mask15_after_recal` on the board and in `onboard/fc_config/aragorn/`; `acc_calibration = -72,-37,2,1`, mask 15

## 12:53 — steps: camera (ssh aragorn-wifi)

- camera: live capture -> `calibration/aragorn/camera_intrinsics.json`, fx +1.61 %, reprojection 0.790 px; mount fields carried over

Still by hand:

- the yaw plans were computed from this camera's field (`flight_client/yaw_plan.py`): regenerate them if cx, cy or fx moved noticeably, before a `--course-yaw plan` run
