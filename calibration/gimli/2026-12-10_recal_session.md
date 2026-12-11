# gimli: recalibration session, 2026-12-10

Written by `./cal gimli`; one block per invocation.

## 08:05 — steps: archive, backup, accel (ssh gimli-wifi)

- archive: `calibration/gimli/archive/2026-12-10_before_recal/` (camera_intrinsics.json, README_as_it_was.md, autonomy_entry.yaml)
- backup: run `0086_fc_backup` -> `calibration/gimli/archive/2026-12-10_before_recal/`; the FC's `acc_calibration` was `2,-4,-17,1`
- accel: run `0087_accel_cal` -> `calibration/gimli/2026-12-10_accel_six_side.json`; offsets [-0.0074, -0.0137, -0.0931] m/s^2, scale [1.001, 1.00399, 1.00422]; against `2026-12-09_accel_six_side.json`
- accel install: declined; the FC keeps `[2, -4, -17, 1]`, the session proposed `[-2, -3, -19, 1]`
- accel scale: declined; autonomy.yaml keeps `[1.00298, 0.99606, 0.99534]`, the session says `[0.999, 0.99603, 0.9958]`

## 08:09 — steps: archive, backup, accel (ssh gimli-wifi)

- archive: `calibration/gimli/archive/2026-12-10_before_recal/` (camera_intrinsics.json, README_as_it_was.md, autonomy_entry.yaml)
- backup: run `0088_fc_backup` -> `calibration/gimli/archive/2026-12-10_before_recal/`; the FC's `acc_calibration` was `2,-4,-17,1`
- accel: run `0089_accel_cal` -> `calibration/gimli/2026-12-10_accel_six_side.json`; offsets [-0.0065, -0.015, -0.1048] m/s^2, scale [1.00075, 1.00439, 1.0049]; against `2026-12-09_accel_six_side.json`; WARNINGS: an offset is over 0.1 m/s^2 (every drone so far: under 0.06)
- accel install: declined; the FC keeps `None`, the session proposed `[-1, -3, -22, 1]`
- accel scale: declined; autonomy.yaml keeps `[1.00298, 0.99606, 0.99534]`, the session says `[0.99925, 0.99563, 0.99512]`

## 08:10 — steps: archive (ssh gimli-wifi)

- archive: `calibration/gimli/archive/2026-12-10_before_recal/` (camera_intrinsics.json, README_as_it_was.md, autonomy_entry.yaml)
- backup: skipped

## 08:10 — steps: archive (ssh gimli-wifi)

- archive: `calibration/gimli/archive/2026-12-10_before_recal/` (camera_intrinsics.json, README_as_it_was.md, autonomy_entry.yaml)

## 08:13 — steps: archive, backup (ssh gimli-wifi)

- archive: `calibration/gimli/archive/2026-12-10_before_recal/` (camera_intrinsics.json, README_as_it_was.md, autonomy_entry.yaml)
- backup: run `0091_fc_backup` -> `calibration/gimli/archive/2026-12-10_before_recal/`; the FC's `acc_calibration` was `2,-4,-17,1`

## After the accel sessions, by hand (Claude, at Alexander's word)

- the runs after `0089_accel_cal` failed because the FC went silent after a CLI reboot; a battery power cycle brought it back
- accel install: run `0087_accel_cal`'s zero, `[0, 0, 0, 1]` (left cleared by the failed attempt) -> `[-2, -3, -19, 1]`, read back after the reboot -> `calibration/gimli/2026-12-10_accel_fc_install.json`; at rest |a| 1.0034 g raw, 0.9992 g through the new scale
- accel scale: `[1.00298, 0.99606, 0.99534]` -> `[0.999, 0.99603, 0.9958]` in `onboard/autonomy.yaml` (1 / 0087's scale)
- `2026-12-10_accel_six_side.json` is 0087's fit (0089, the second session, agrees: zero `[-1, -3, -22, 1]`)

## 08:31 — steps: static (ssh gimli-wifi)

- static: run `0092_static_level`, 600 s, 611 Hz, |a| 1.0039 g -> `calibration/gimli/2026-12-10_imu_static_600s.json`. Too short for bias drift: `sigma_wb0` untouched

## Camera, by hand (Claude, at Alexander's word)

- camera: `2026-12-10_camera_intrinsics_candidate.json` (live capture over USB, after the ribbon reseat) made live as `calibration/gimli/camera_intrinsics.json`: fx +0.36 %, cx 955.2 -> 973.7, cy 544.9 -> 565.2, reprojection 0.520 px; mount fields carried over

## Camera tilt, by hand (Claude, at Alexander's word)

- tilt: `camera_tilt_deg` 25.0 -> 26.2, from run `0096_gate_tilt` (a gate 11.8 m off, its centre taken 1.394 m up, the drone taken as flat on the floor; about +-0.5 deg). `0094_gate_tilt` read 28.7 and `0095_gate_tilt` 26.5, before the camera's position changed. Height and lever arm unchanged (Alexander)
