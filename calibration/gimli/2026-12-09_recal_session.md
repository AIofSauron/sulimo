# gimli: recalibration session, 2026-12-09

Written by `./cal gimli`; one block per invocation.

## 13:53 — steps: archive, backup, accel, static, camera (ssh gimli-wifi)

- archive: `calibration/gimli/archive/2026-12-09_before_recal/` (camera_intrinsics.json, README_as_it_was.md, autonomy_entry.yaml)
- backup: run `0069_fc_backup` -> `calibration/gimli/archive/2026-12-09_before_recal/`; the FC's `acc_calibration` was `5,-7,-8,1`
- accel: run `0070_accel_cal` -> `calibration/gimli/2026-12-09_accel_six_side.json`; offsets [0.0092, -0.0188, -0.0833] m/s^2, scale [0.99703, 1.00396, 1.00468]; against `2026-12-07_accel_six_side.json`
- accel install: declined; the FC keeps `[5, -7, -8, 1]`, the session proposed `[2, -4, -17, 1]`
- accel scale: declined; autonomy.yaml keeps `[1.00056, 0.99831, 0.99805]`, the session says `[1.00298, 0.99606, 0.99534]`
- static: run `0072_static_level`, 600 s, 611 Hz, |a| 1.0006 g -> `calibration/gimli/2026-12-09_imu_static_600s.json`. Too short for bias drift: `sigma_wb0` untouched
- camera: run `0073_charuco` -> `calibration/gimli/camera_intrinsics.json`, fx -0.48 %, reprojection 0.507 px; mount fields carried over

Still by hand:

- the yaw plans were computed from this camera's field (`flight_client/yaw_plan.py`): regenerate them if cx, cy or fx moved noticeably, before a `--course-yaw plan` run

## After the session, by hand (Claude, at Alexander's word: "Apply today's")

- accel install: `[5, -7, -8, 1]` -> `[2, -4, -17, 1]` with `fc_cli.write_settings` (as `install_acc_zero` does it), read back after the reboot -> `calibration/gimli/2026-12-09_accel_fc_install.json`; at rest |a| 1.0044 g raw, 0.9997 g through the new scale
- accel scale: `[1.00056, 0.99831, 0.99805]` -> `[1.00298, 0.99606, 0.99534]` in `onboard/autonomy.yaml` (1 / the fit's scale)
- sigma_wb0: 0.0005 -> 0.001 in `onboard/autonomy.yaml`, from run `0072_static_level` (600 s) by Gimli's rule; Alexander chose it
- tape: re-checked by Alexander on the 25 deg mount, unchanged (not re-entered)
- FC dump after the install: `0074_fc_backup` -> `onboard/fc_config/gimli/2026-12-09_7_acc_recal/`; `2026-12-09_6_acclpf25` archived to `calibration/gimli/archive/`
