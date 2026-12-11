# gimli: calibration session, 2026-12-07

Written by `./cal gimli`; one block per invocation.

## 19:41 — steps: static (ssh gimli-wifi)

- static: run `0026_static_level`, 1200 s, 609 Hz, |a| 1.0004 g -> `calibration/gimli/2026-12-07_imu_static_1200s.json`
- sigma_wb0: `None` -> `0.0005` in `onboard/autonomy.yaml`

Still by hand:

- drones.gimli in onboard/autonomy.yaml still says `# sigma_wb0 unset (ESKF15_SIGMA_WB0's 0.005 in flight_client/params.yaml, as on Gollum): no 20-minute static log yet.`: bring it up to date

## 20:00 — steps: camera (ssh gimli-wifi)

- camera: run `0027_charuco` -> `2026-12-07_0027_camera_intrinsics_candidate.json`, NOT made live (fx +1.72 %)

## 20:18 — steps: camera (ssh gimli-wifi)

- camera: run `0029_charuco` -> `calibration/gimli/camera_intrinsics.json`, fx +23.62 %, reprojection 0.702 px; mount fields carried over

## 20:22 — by hand

- camera: `calibration/gimli/camera_intrinsics.json` put back to run `0009_charuco`'s intrinsics (fx 1284.1, 0.47 px); 0029's fit (fx +23.6 %, k3 0.460) stays in `2026-12-07_0029_camera_intrinsics_candidate.json`. Mount fields kept: tilt 0.0, `pad_camera_height_m` 0.085725 (3 3/8 in), `camera_offset_body_m` (0.142875, 0.01905, 0) (5 5/8 in forward, 3/4 in right, 0 down), taped 2026-12-07. Why: `calibration/gimli/README.md`.

## 20:25 — steps: camera (ssh gimli-wifi)

- camera: run `0030_charuco` -> `2026-12-07_0030_camera_intrinsics_candidate.json`, NOT made live (fx -6.87 %)
