# frodo: recalibration session, 2026-12-08

Written by `./cal frodo`; one block per invocation.

## 15:43 — steps: camera (ssh frodo-wifi)

- camera: run `0235_charuco` -> `calibration/frodo/camera_intrinsics.json`, fx -4.69 %, reprojection 1.716 px; mount fields carried over

Still by hand:

- the yaw plans were computed from this camera's field (`flight_client/yaw_plan.py`): regenerate them if cx, cy or fx moved noticeably, before a `--course-yaw plan` run

## 15:51 — steps: camera (ssh frodo-wifi)

- camera: run `0236_charuco` -> `calibration/frodo/camera_intrinsics.json`, fx +82.82 %, reprojection 0.832 px; mount fields carried over

Still by hand:

- the yaw plans were computed from this camera's field (`flight_client/yaw_plan.py`): regenerate them if cx, cy or fx moved noticeably, before a `--course-yaw plan` run

## 15:57 — steps: camera (ssh frodo-wifi)

- camera: run `0237_charuco` -> `calibration/frodo/camera_intrinsics.json`, fx -42.18 %, reprojection 0.847 px; mount fields carried over

Still by hand:

- the yaw plans were computed from this camera's field (`flight_client/yaw_plan.py`): regenerate them if cx, cy or fx moved noticeably, before a `--course-yaw plan` run
