# Gimli

First contact 2026-12-07, over the USB cable. Gimli was brought up and calibrated that day in `AIGP-PQ2`. Its
calibration, FC dump and `drones.gimli` entry were copied here the same evening (commit `0be9b0e`), so
`./sync-drone.sh gimli push` works from this repository. It made the ROS 2 graph's first flights on 2026-12-08: two RATE cage
hovers (0043, 0046), then five se3 flights on the venue course (0047-0051; tag `flown-2026-12-08-gimli-course-x5`). The
calibration record below was written before them.

| | Gimli | Source |
|---|---|---|
| ssh aliases | `gimli` (cable), `gimli-wifi`, `gimli-aigp` | [Reaching Gimli](#reaching-gimli), below |
| board | Jetson on JetPack 6.2 (L4T R36.4.3), user `dcl`, hostname `gimli`, `~/.drone_name` `gimli` | the README below |
| FC | `BF_BLOCK2 (SH74) 4.4.3`, board `NONEH743`, Gollum's firmware; **RATE**, no always-on ANGLE (`aux 5` empty): the `course_0185` fallback needs `aux 5 1 4 900 2100 0 0` added | same |
| FC dump PREFLIGHT reads | `onboard/fc_config/gimli/2026-12-10_1_race_am_off/` (the race setup, runaway takeoff prevention OFF, the recalibration of 2026-12-10, and since that day **AIRMODE off** with the profile 2 yaw changes that day's 25 deg runs were simulated with; `2026-12-09_7_acc_recal` and `2026-12-09_8_race_setup` are in `archive/fc_config/gimli/`): override mask 15, **`acc_calibration = -2,-3,-19,1`** (since 2026-12-10; `2,-4,-17,1` before), **`acc_lpf_hz` 25** (since 2026-12-09; 10 before, and 50 for one test, runs 0057-0058), rates `rc_rate` 55 / `srate` 89 / `expo` 0 on every axis = **1000 deg/s** at full stick (since 2026-12-09; 440 roll/pitch and 380 yaw before) | [The FC link](../architecture/fc-link.md) |
| `accel_scale` | `[0.99900, 0.99603, 0.99580]`: 1 / the six-side fit `[1.00100, 1.00399, 1.00422]` (run `0087_accel_cal`, 2026-12-10; `[1.00298, 0.99606, 0.99534]` from run `0070_accel_cal`, 2026-12-09, before) | [autonomy.yaml reference](../configuration/autonomy-reference.md) |
| `sigma_wb0` | 0.001 rad/s (600 s static, run `0072_static_level`, 2026-12-09; 0.0005 from the 1200 s run `0026_static_level`, 2026-12-07, before) | same |
| hover throttle | `drones.gimli.hover_throttle` **0.207** at 23.2 V, Gimli's own since 2026-12-08 (`onboard/pad_run_report.py`'s fit on its cage hovers 0043 and 0046; `onboard/autonomy.yaml`). Until then it flew Gollum's 0.215 | same |
| camera | its own intrinsics, `calibration/gimli/camera_intrinsics.json` (0.52 px, 2026-12-10, after the camera's ribbon was reseated; run `0073_charuco`, 0.51 px, 2026-12-09, before); **`camera_tilt_deg` 26.2, measured from a gate 2026-12-10** (run `0096_gate_tilt`, about +-0.5 deg; 25, the mount as built, before); `pad_camera_height_m` 0.0904875 (3 9/16 in) and the lever arm (0.142875, 0.01905, 0) m, unchanged; a run file must plan 25 (`camera_tilt_planned_deg`, `DET_CAMERA_TILT_DEG`) | [Vision](../architecture/vision.md) |

## Reaching Gimli

Three ssh aliases in the laptop's `~/.ssh/config` (on Windows, `C:\Users\<you>\.ssh\config`). All three name the
one board, so they share its host key through `HostKeyAlias gimli`. Every Jetson answers on `192.168.55.1` over its
cable, so without the alias one `known_hosts` line would stand for every drone.

```
Host gimli
  HostName 192.168.55.1
  User dcl
  IdentityFile ~/.ssh/id_ed25519
  HostKeyAlias gimli
Host gimli-wifi
  HostName gimli.local
  User dcl
  IdentityFile ~/.ssh/id_ed25519
  HostKeyAlias gimli
Host gimli-aigp
  # DHCP address on your Wi-Fi network (check with `hostname -I` on the board)
  HostName <VENUE_DHCP_IP>
  User dcl
  IdentityFile ~/.ssh/id_ed25519
  HostKeyAlias gimli
```

| Alias | Link | When |
|---|---|---|
| `gimli` | the USB cable, `192.168.55.1` | anything, pushes included, on a laptop set up for this board. Without that setup a Windows laptop drops the link every 15 s: [The cable on a Windows laptop](#the-cable-on-a-windows-laptop), below |
| `gimli-wifi` | Wi-Fi, `gimli.local`. The board joins its configured Wi-Fi network at every boot; the laptop must be on it too | pushes and pulls: `./sync-drone.sh gimli push --wifi` |
| `gimli-aigp` | Wi-Fi, by address | when `gimli.local` does not resolve: `./sync-drone.sh gimli push --host gimli-aigp` |

The key in `IdentityFile` is the laptop's own. Its public half must be in `~/.ssh/authorized_keys` of `dcl` on the
board: add it once, from a laptop that already gets in or at the board's console.

**Check before trusting a link.** On first contact, ssh shows the board's ED25519 host key fingerprint (verify against the board locally over the USB cable before accepting). `ssh gimli-wifi 'cat ~/.drone_name'` prints `gimli`; every `sync-drone.sh` command checks that file
first and copies nothing if it names another drone.

The address behind `gimli-aigp` is DHCP. If it stops answering after a power cycle, read the new one over the
cable or `gimli-wifi` (`hostname -I`) and change that alias's `HostName`.

### The cable on a Windows laptop

On a Windows laptop that is not set up for this board, ssh over the cable works for about 15 s and then drops,
over and over. The cause is the laptop's setup, not the board, the cable or the port: any Jetson does this. Frodo
did it on 2026-09-17 (PQ1's `docs/DEPLOY.md`, "The tether comes and goes every 15 s"), and Gimli on 2026-12-07
and 2026-12-08. There are two causes, both seen in the board's `dhcpd` log on 2026-12-08:

- **The lease is not renewed.** The board's USB network is NVIDIA's stock `/opt/nvidia/l4t-usb-device-mode/`. It
  gives out one address, `192.168.55.100`, on a 15 s DHCP lease (`net_dhcp_lease_time=15`). Windows takes the
  lease and never renews it, so the address goes when the lease runs out.
- **Two adapters take the address from each other.** The board offers two USB network functions, RNDIS (`usb0`)
  and NCM (`usb1`), bridged on `l4tbr0`. Windows makes an adapter for each, and the two took the one address from
  each other every 30 s. An ssh session on the address dies each time it moves.

The fix is done once per board, on each laptop. Windows keys the two adapters to the board's USB serial, so a new
board gets new adapters with DHCP on. Find the board's pair with `Get-NetAdapter`: "Remote NDIS Compatible Device"
and "UsbNcm Host Device", both Up while the cable is in. On this laptop Gimli's are "Ethernet 8" (RNDIS) and
"Ethernet 9" (NCM). In an **Administrator** PowerShell:

```powershell
Disable-NetAdapter -Name "Ethernet 8" -Confirm:$false
Set-NetIPInterface -InterfaceAlias "Ethernet 9" -AddressFamily IPv4 -Dhcp Disabled
Get-NetIPAddress -InterfaceAlias "Ethernet 9" -AddressFamily IPv4 -ErrorAction SilentlyContinue | Remove-NetIPAddress -Confirm:$false
New-NetIPAddress -InterfaceAlias "Ethernet 9" -IPAddress 192.168.55.100 -PrefixLength 24
```

The third line clears whatever address the adapter holds at that moment, so the fourth does not fail with
"address exists". The settings survive replugging and reboots. To check, run
`Get-NetIPAddress -InterfaceAlias "Ethernet 9" -AddressFamily IPv4` from any PowerShell: a fixed adapter shows
`PrefixOrigin` `Manual` and an unlimited `ValidLifetime`. A `ValidLifetime` counting down from 14 s means the
adapter is still on DHCP.

Done on this laptop 2026-12-08. Afterwards a 90 s ssh session held, and a 256 MB `scp` took 7.6 s with its
sha256 matching on the board. The board logged no `Wrong NTH SIGN`, no USB re-registration and no DHCP traffic.

## Calibration record

!!! note "Included from `calibration/gimli/README.md`"
    Everything below is that file, included at build time. It keeps its own dates; where it disagrees with
    `onboard/autonomy.yaml`, the yaml is what flies.

--8<-- "calibration/gimli/README.md:3:"
