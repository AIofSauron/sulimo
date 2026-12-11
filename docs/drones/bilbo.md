# Bilbo

The first airframe. It flew until its crash (its runs 0023-0045 are on its SSD, pulled to the laptop). Its Jetson
was destroyed in the crash of 2026-09-16 (flight 0045); its SSD now boots Gollum. The FC
survives. Its calibration and its `autonomy.yaml` entry are kept because
they are measurements (owner, 2026-09-24).

| | Bilbo | Source |
|---|---|---|
| `accel_scale` | `[0.9969, 0.9995, 1.0006]` (2026-09-15) | [autonomy.yaml reference](../configuration/autonomy-reference.md) |
| `sigma_wb0` | 0.003 rad/s (20 min static, 2026-09-16) | same |
| hover throttle | none of its own: the fleet `defaults:` value | same |
| camera | `calibration/bilbo/camera_intrinsics.json` | the README below |

## Calibration record

!!! note "Included from `calibration/bilbo/README.md`"
    Everything below is that file, included at build time (its opening lines, which link to the
    fleet checklist, are left out: the checklist is [Calibrate a drone](../runbooks/calibrate-a-drone.md)).
    It keeps its own dates; where it disagrees with `onboard/autonomy.yaml`, the yaml is what
    flies.

--8<-- "calibration/bilbo/README.md:3:3"

--8<-- "calibration/bilbo/README.md:7:"
