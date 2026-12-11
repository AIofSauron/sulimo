# Gandalf

Named 2026-12-10, over the USB cable. A Jetson Orin NX with a bare JetPack 6.2 image and no drone name: named
`gandalf` that day and set up from this repository ([Add a drone](../runbooks/add-a-drone.md)): provisioned, built, both
TensorRT engines made. **Flown 2026-12-10**: `0004_auto` (`runs/planned/race16_25.yaml`, laps 15.06 s and 15.07 s) and
`0005_auto` (`runs/planned/hybrid15_25.yaml`, laps 15.13 s and 15.19 s); the logs are on the board, not pulled.
**Nothing measured on it**: its camera file
and its `accel_scale`, `sigma_wb0` and `hover_throttle` are Legolas's, copied 2026-12-10; the camera is 25 deg up. Its FC is Legolas's (the same MCU id), with AIRMODE off and the profile 2 yaw settings of 2026-12-10 applied that day.

| | Gandalf | Source |
|---|---|---|
| ssh aliases | `gandalf` (cable), `gandalf-wifi` | [Reaching Gandalf](#reaching-gandalf), below |
| board | Jetson Orin NX, JetPack 6.2 (L4T R36.4.3), user `dcl`, `~/.drone_name` `gandalf` | the README below |
| camera | IMX477 on `/dev/video0`; `calibration/gandalf/camera_intrinsics.json` is Legolas's (fx 1276.3, 0.55 px, lever arm (0.13335, 0.01905, 0) m, pad height 0.092075 m), copied 2026-12-10; tilt 25 deg (the mount set and measured from stills at +25.8 deg, 2026-12-10) | same |
| FC | BTFL 4.4.3, board `SH74`, MCU id `<REDACTED>` (Legolas's FC), MSP at 460800 on `/dev/ttyTHS1`, mask 15, PID profile 2; AIRMODE off and profile 2 `pid_at_min_throttle` OFF, `p_yaw` 50, `f_yaw` 100, `pidsum_limit_yaw` 250, `iterm_relax` RPY since 2026-12-10; dump `onboard/fc_config/gandalf/2026-12-10_2_race_am_off/` | same |
| `drones.gandalf` | `accel_scale`, `sigma_wb0`, `hover_throttle` 0.220 and `hover_v_ref` 23.2 V are `drones.legolas`'s, copied 2026-12-10; none measured on this drone | [Calibrate a drone](../runbooks/calibrate-a-drone.md) |

## Reaching Gandalf

Two ssh aliases in the laptop's `~/.ssh/config` (on Windows, `C:\Users\<you>\.ssh\config`). Both name the one
board, so they share its host key through `HostKeyAlias gandalf`; every Jetson answers on `192.168.55.1` over its
cable, so without the alias one `known_hosts` line would stand for every drone.

```
Host gandalf
  HostName 192.168.55.1
  User dcl
  IdentityFile ~/.ssh/id_ed25519
  HostKeyAlias gandalf
Host gandalf-wifi
  HostName gandalf.local
  User dcl
  IdentityFile ~/.ssh/id_ed25519
  HostKeyAlias gandalf
```

**Check before trusting a link.** On first contact ssh shows the board's ED25519 host key fingerprint (verify against the board locally over the cable or console).
`ssh gandalf cat .drone_name` prints `gandalf`; every `sync-drone.sh` command checks that file first and copies
nothing if it names another drone.

The board's Wi-Fi and hostname come from `onboard/board_network.sh`, once, as root
([Setup](../getting-started/setup.md#reaching-a-board)). The board came named `dcl`; since the script ran (2026-12-10)
it is `gandalf`, so `gandalf.local` answers.

A Windows laptop drops this board's cable link every 15 s until it is set up for it, as with any Jetson:
[Gimli's page](gimli.md#the-cable-on-a-windows-laptop) has the cause and the commands (disable the board's RNDIS adapter and assign static `192.168.55.100` to its NCM adapter).

## Calibration record

!!! note "Included from `calibration/gandalf/README.md`"
    Everything below is that file, included at build time. It keeps its own dates; where it disagrees with
    `onboard/autonomy.yaml`, the yaml is what flies.

--8<-- "calibration/gandalf/README.md:3:"
