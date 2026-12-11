# Legolas

First contact 2026-12-08, over the USB cable. A new Jetson Orin NX with a vendor's bare JetPack 6.2 image: named
`legolas` that day and set up from this repository ([Add a drone](../runbooks/add-a-drone.md)). **Calibrated; first
flown 2026-12-08** in the cage (a RATE hover and an se3 stationary hover, camera 15 deg up): the
[calibration record](#calibration-record), below.

| | Legolas | Source |
|---|---|---|
| ssh aliases | `legolas` (cable), `legolas-wifi` | [Reaching Legolas](#reaching-legolas), below |
| board | Jetson Orin NX 16 GB, Seeed A603 carrier, JetPack 6.2 (L4T R36.4.3), user `dcl`, `~/.drone_name` `legolas` | the README below |
| camera | IMX477 on `/dev/video0`, sensor mode 1 (1920x1080 at 30 fps); intrinsics from run 0007 (2026-12-08): fx 1276.3, 0.55 px; lever arm (0.13335, 0.01905, 0) m and pad height 0.092075 m, taped 2026-12-08; tilt +15.8 deg, measured on a gate (run 0008), the 15 deg tables' mount (`runs/planned/cage_hover_15deg.yaml`, `cage_se3_hover_15deg.yaml`, `venue_15deg_lap*.yaml`) | same |
| FC | BTFL 4.4.3, MSP API 1.45, board `SH74`, build "Aug 31 2026 12:58:00 git 8034950" (Gimli's); set up as Gimli's on 2026-12-08, MSP at 460800 on `/dev/ttyTHS1`, mask 15, its own six-side accelerometer zero; dump `onboard/fc_config/legolas/2026-12-08_2_mask15_acc_six_side/` | same |
| `drones.legolas` | `accel_scale` (2026-12-08); `sigma_wb0` 0.0005 rad/s from the 5-minute static log (2026-12-08; a 20-minute log would confirm it); `hover_throttle` 0.220 at `hover_v_ref` 23.2 V, measured on its first cage hover (run 0010, 2026-12-08) | [Calibrate a drone](../runbooks/calibrate-a-drone.md) |

## Reaching Legolas

Two ssh aliases in the laptop's `~/.ssh/config` (on Windows, `C:\Users\<you>\.ssh\config`). Both name the one
board, so they share its host key through `HostKeyAlias legolas`; every Jetson answers on `192.168.55.1` over its
cable, so without the alias one `known_hosts` line would stand for every drone.

```
Host legolas
  HostName 192.168.55.1
  User dcl
  IdentityFile ~/.ssh/id_ed25519
  HostKeyAlias legolas
Host legolas-wifi
  HostName legolas.local
  User dcl
  IdentityFile ~/.ssh/id_ed25519
  HostKeyAlias legolas
```

**Check before trusting a link.** On first contact ssh shows the board's ED25519 host key fingerprint (verify against the board over the USB cable with `ssh-keyscan` before trusting).
`ssh legolas cat .drone_name` prints `legolas`; every `sync-drone.sh` command checks that file first and copies
nothing if it names another drone.

The board's Wi-Fi and hostname come from `onboard/board_network.sh`, once, as root
([Setup](../getting-started/setup.md#reaching-a-board)). The board came named `dcl-orin`; after the script it is `legolas`, so `legolas.local` answers.

A Windows laptop drops this board's cable link every 15 s until it is set up for it, as with any Jetson:
[Gimli's page](gimli.md#the-cable-on-a-windows-laptop) has the cause and the commands (disable the board's RNDIS adapter and assign static `192.168.55.100` to its NCM adapter).

## Calibration record

!!! note "Included from `calibration/legolas/README.md`"
    Everything below is that file, included at build time. It keeps its own dates; where it disagrees with
    `onboard/autonomy.yaml`, the yaml is what flies.

--8<-- "calibration/legolas/README.md:3:"
