# Gollum

The drone that made it furthest, and the one this repository's configuration is for. A Jetson Orin companion (booting Bilbo's SSD since 2026-09-17)
on a Betaflight FC with a 6S pack. First contact 2026-09-17; its runs are numbered on from
Bilbo's counter, so Gollum's first run is 0046. **Run 0185 (2026-09-22) is the flight this
repository was cut from** ([Provenance](../history/provenance.md)).

| | Gollum | Source |
|---|---|---|
| ssh aliases | `gollum` (cable), `gollum-wifi`, `gollum-hotspot` | [Setup](../getting-started/setup.md) |
| FC UID | `<REDACTED>` | the README below |
| FC dump PREFLIGHT reads | `onboard/fc_config/gollum/2026-09-22_1_acclpf10/`: override mask 15, `acc_lpf_hz` 10, `serial_update_rate_hz` 2000, MSP at 460800 | [The FC link](../architecture/fc-link.md) |
| `accel_scale` | `[0.99535, 0.99652, 1.00167]` (2026-09-21, `./cal`) | [autonomy.yaml reference](../configuration/autonomy-reference.md) |
| `sigma_wb0` | unset: the 0.005 rad/s module default (the 346 s static is too short for the flight-length Allan term) | same |
| hover throttle | 0.215 at `hover_v_ref` 23.2 V (the shorter landing gear, 0155-0160; 0.236 was the noodles', run 0090) | same |
| camera | its own intrinsics, `calibration/gollum/camera_intrinsics.json`: the only calibration file read at run time, pushed to `~/calibration/gollum` | [Vision](../architecture/vision.md) |
| mount tilt 0185 flew | -2.2 deg (pad-measured +3.47 deg that day) | [Provenance](../history/provenance.md) |

## Calibration record

!!! note "Included from `calibration/gollum/README.md`"
    Everything below is that file, included at build time (its opening lines, which link to the
    fleet checklist, are left out: the checklist is [Calibrate a drone](../runbooks/calibrate-a-drone.md)).
    It keeps its own dates; where it disagrees with `onboard/autonomy.yaml`, the yaml is what
    flies.

--8<-- "calibration/gollum/README.md:3:3"

--8<-- "calibration/gollum/README.md:8:"
