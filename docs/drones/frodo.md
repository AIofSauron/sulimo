# Frodo

Since 2026-12-08 Frodo runs only the ROS 2 C++ stack, installed at the board's `~` by `./sync-drone.sh frodo push`, the same
layout and the same commands as every other drone (Brian, 2026-12-08: a spare for Gimli that needs no steps of its own). The
old Python stack was removed from the board that day, and the side-by-side install in `~/aigp-final` with it. Before that:
flew the course autonomously through run 0192 (2026-09-21: the 1.5 m/s cruise, the 4 s hover and the 10 deg FC-level sigma
that Gollum 0185 then flew).

| | Frodo | Source |
|---|---|---|
| ssh aliases | `frodo` (cable), `frodo-wifi`, `frodo-aigp` (Wi-Fi by DHCP address, `<VENUE_DHCP_IP>`) | the laptop's `~/.ssh/config` |
| FC | Betaflight 4.4.3 (SH74); **RATE**, no always-on ANGLE since 2026-12-08 (`aux 5` empty, as on Gimli): the `course_0185` fallback no longer starts on it | [Calibrate a drone](../runbooks/calibrate-a-drone.md) |
| FC dump PREFLIGHT reads | `onboard/fc_config/frodo/2026-12-09_3_rates_1375_blackbox_500hz/`: override mask 15, `acc_calibration = -5,-12,-16,1`. **Not as Gimli's:** rate profile 0 is `rc_rate` 110, `roll_expo` 10, `srate` 84 / 84 / 84 since 2026-12-09 (Brian, for the final sysid flight: 1375 deg/s at full stick on every axis, above the 1300 deg/s the tracker may command; 80 / 80 / 80, 1100 deg/s, earlier that day; and `blackbox_sample_rate` 1/8, 500 Hz, in place of 1/2; 65 / 55 / 45, that is 629 / 489 / 400 deg/s, until then) (Gimli: 55, 0, 75 / 75 / 70); the failsafe is `AUTO-LAND` since 2026-12-08 (Brian) with `failsafe_throttle` 1150, a throttle of 0.15, below the 0.215 hover, and off delay 50 (Gimli: 1200 and 50; `DROP`, 1000 and 10 until then) | [The FC link](../architecture/fc-link.md) |
| `accel_scale` | `[1.00259, 1.00080, 0.99976]`: 1 / the 2026-09-16 fit `[0.99742, 0.9992, 1.00024]`, the one flown (0160-0180), kept by the owner 2026-09-21 over the unflown 09-21 `./cal` fit | [autonomy.yaml reference](../configuration/autonomy-reference.md) |
| `sigma_wb0` | 0.001 rad/s (20 min static, 2026-09-16) | same |
| hover throttle | **0.219 at `hover_v_ref` 23.2**, Frodo's own: the fit on its first three cage hovers, 2026-12-08 (`0241_auto` 0.2182, `0242_auto` 0.2170, `0243_auto` 0.2207, each normalised to 23.2 V; they flew on 0.215). Gimli's own is 0.207. Until 2026-12-08 0.21 and a constant hover (runs 0023/0028, 2026-09-18) | same |
| camera | its own intrinsics, `calibration/frodo/camera_intrinsics.json` (run `0237_charuco`, 2026-12-08, 0.85 px; before it the 2026-09-17 file, 0.24 px); `camera_tilt_deg` 30 and `pad_camera_height_m` 0.1016 (4 in) since Brian re-mounted the camera on 2026-12-09, not recalibrated; 6 and 0.0952 on 2026-12-08 and for flights 0241 to 0250, 0 until then | the README below |
| Wi-Fi | `wifi-keepup.service` runs `~/target/wifi-keepup/wifi-keepup.sh` (`onboard/wifi-keepup/`, in this repository since 2026-12-08) | the unit file's header |

## Calibration record

!!! note "Included from `calibration/frodo/README.md`"
    Everything below is that file, included at build time (its opening lines, which link to the
    fleet checklist, are left out: the checklist is [Calibrate a drone](../runbooks/calibrate-a-drone.md)).
    It keeps its own dates; where it disagrees with `onboard/autonomy.yaml`, the yaml is what
    flies.

--8<-- "calibration/frodo/README.md:3:3"

--8<-- "calibration/frodo/README.md:8:"
