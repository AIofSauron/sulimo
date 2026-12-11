# Gollum — calibrations

**Review note (2026-09-19):** the dated measurements below retain their original provenance. Use ../README.md for the current fleet checklist and ../../onboard/autonomy.yaml for applied estimator/hover settings. Recheck camera mount calibration after handling or a crash; a historical measurement does not establish today's tilt.

First contact with this drone was 2026-09-17. See [`../README.md`](../README.md) for the
full checklist and the order to do it in.

## Bilbo's SSD, not Bilbo's calibrations

Gollum's Jetson boots **Bilbo's NVMe SSD**, moved over after Bilbo's crash on 2026-09-16
destroyed Bilbo's Jetson (`deprecated/docs/BILBO_2026-09-16.md`). The SSD came up still named `bilbo`.
On 2026-09-17:

- `./sync-drone.sh bilbo pull` took every run off it first, the crash flight 0045
  included, into the laptop's `flightlogs/bilbo/`.
- Bilbo's leftovers were moved, not deleted, into `~/bilbo/` on the board: `flightlogs/`
  (runs 0023–0045), `calibration_bilbo/`, the two `fc_backup_2026-09-16_5_*` folders and
  `sysid_logger_console.log`. All of it is on the laptop too.
- `~/.drone_name` was changed from `bilbo` to `gollum` by hand. The run counter carries on,
  so Gollum's first run is 0046.

Still Bilbo's on the SSD, left as they are:

- the host key: the `gollum` ssh alias has its own `HostKeyAlias`, with the same fingerprint
  as `bilbo`'s;
- (the hostname was `dcl-orin`; changed to `gollum` on 2026-09-17, so `gollum.local` is its
  own name on the network);
- the Wi-Fi profiles: configured via `onboard/board_network.sh`
  (docs/runbooks/deploy-and-fly.md (section 1, Push)); reach them with `gollum-wifi` and `gollum-hotspot`;
- the `sysid-logger` service, installed and disabled;
- `~/signoff/`, the acceptance reports for Bilbo's Jetson module.

**None of Bilbo's numbers apply to Gollum.** Every calibration is measured again here,
whether the FC, camera and mount are new parts or salvaged ones. Every run's `meta.yaml`
records the FC's UID (`flight_controller.uid`). **Gollum's FC is its own unit:** distinct UID
from Bilbo's and Frodo's (`mcu_id` redacted in tracked FC dumps).

## FC configuration

| backup | what |
|---|---|
| `onboard/fc_config/gollum/2026-09-17_first_contact/` | as the FC arrived (run `0046_fc_backup`) |
| `onboard/fc_config/gollum/2026-09-17_settings_and_accel_install/` | after the settings below and the accelerometer install (run `0048_fc_backup`) |
| `onboard/fc_config/gollum/2026-09-18_1_mask15_all_sticks/` | `msp_override_channels_mask` 4 -> **15** (then `gate_hover.sh gollum --check --mask --usb`, later `./run gollum gate_hold --check --mask --usb`; both launchers are gone); the file PREFLIGHT's mask check reads |

**The mask below (4) is what the FC held until 2026-09-18**, not only what the dump said: the
pad run needs 15 (roll, pitch, throttle, yaw), and the check on the newest dump (still
`2026-09-17_settings_and_accel_install`, mask 4) stopped the launcher before the run.
`--mask` read the FC at 4, set and saved 15 (two reboots) and dumped it; the PASS line reads
`mask 15 (0b1111)`, ARM AUX1 1600-2100, OVERRIDE AUX5 1700-2100. A test that wants throttle
only sets it back with `onboard/msp/fc_override_mask.py 4`.

The FC arrived in the same factory state as Frodo's. Its `dump all` is line for line
identical to `frodo/2026-09-16_first_contact`, apart from the MCU ID.

- **Firmware:** Betaflight 4.4.3, `BF_BLOCK2` (SH74), MSP API 1.45.
- **Diff from firmware defaults:** only `vtx_freq` and `fw_version_bf`.
- **Already set on arrival:** `map AETR1234`, roll, pitch and yaw expo all 0, ARM on AUX1
  at 1600–2100 and MSP OVERRIDE on AUX5 at 1700–2100.

### Changed to match Bilbo, 2026-09-17

Bilbo's last configuration (`bilbo/2026-09-16_5_failsafe_autoland`) minus the two things that
never transfer: its accelerometer zero (Gollum measured its own, below) and its ELRS radio
pairing (the radio link, not the FC–Jetson interface). Each line was checked in the FC's own
`diff` before the save, and read back afterwards over the CLI. The two dumps differ in
exactly the lines below and nothing else, and the later one is line-for-line identical to
Bilbo's `2026-09-16_5_failsafe_autoland` apart from the MCU id, the accelerometer zero and
the radio pairing.

| setting | from | to |
|---|---|---|
| `msp_override_channels_mask` | 11 | **4** (throttle only; the pilot flies roll, pitch, yaw) |
| ANGLE mode | not configured | **`aux 5 1 4 900 2100`**, always on |
| `failsafe_procedure` | DROP | **AUTO-LAND**, `failsafe_off_delay` 50, `failsafe_throttle` 1200 |
| `beeper` / `beacon` | RX_LOST | **-RX_LOST** |

**The FC goes silent after a CLI reboot** perhaps half the time: it does not answer MSP
within the 15 s the tools wait, and a power cycle brings it back. It happened after the
first-contact backup and after the accelerometer install, and not after the settings save or
the second backup. `save` reaches the EEPROM before the reboot, so a write that ends this way
has still landed — verify it rather than repeating it.

**The FC went silent after the backup's CLI reboot.** It didn't answer MSP within 15 s, or
40 s later. This is the same post-reboot silence Frodo's install ran into
(`calibration/frodo/README.md`); the backup files were already complete. Power-cycle the
FC before the next MSP tool.

## Accelerometer — six-side done 2026-09-17, offsets installed on the FC

Run `0047_accel_cal` (18,026 records, none dropped), fit in `2026-09-17_accel_six_side.json`,
props off, with
Betaflight's own zero cleared for the measurement and restored afterwards.

| | Gollum | Frodo | Bilbo |
|---|---|---|---|
| offsets (MSP counts) | +0.11, −1.51, −2.66 | +0.55, −1.41, −3.13 | +1.58, −1.52, −2.39 |
| offsets (m/s²) | +0.002, −0.029, −0.051 | +0.011, −0.027, −0.060 | +0.030, −0.029, −0.046 |
| scale | 0.9979, 0.9970, 0.9975 | 0.9974, 0.9992, 1.0002 | 0.9969, 0.9995, 1.0006 |
| gyro mean over all sides (°/s) | −0.001, +0.023, −0.017 | −0.007, +0.006, −0.022 | +0.000, +0.020, −0.014 |

Three drones now agree on offsets under 0.06 m/s² and scales within 0.3 % of 1.

**Installed on the FC as `acc_calibration = 0,-6,-11,1`** — the offsets above × 4.007, the
raw-units-per-MSP-count ratio probed on the spot (the sensor reports 2048 LSB/g, MSP 512
counts/g). The write's reboot left the FC silent, so it was verified after a power cycle by
reading the setting back over the CLI, and again in the backup above. There is no
`_accel_fc_install.json` for it: the install script stopped at that silence, before writing
its record, so the dump and the CLI read-back are the evidence.

**Three sides did not rest square,** and it shows: the vertical sides read 24–40 counts on z
where they should read 0, so they sat 2.7–4.5° off. The consequences, in order of how much
they matter:

- **The offsets are barely touched.** Each is the mean of two opposite sides, so the tilt
  cancels to about half a count (0.01 m/s², about 0.06° of level error). These are the
  numbers that went onto the FC.
- **The scale is probably low by up to 0.2 %.** Nothing applies it today
  (`ESKF15_ACCEL_SCALE` is 1,1,1 by default), so it costs nothing yet.
- **The misalignment terms are large** — zy −4.79°, zx −2.96°, everything else under 0.8° —
  and the fit's own check leaves right-side-down at 1.0091 g. Frodo's session showed the
  same pattern. The estimator re-estimates the mount rotation from gravity at every start,
  so it does not read these.

Redo it against a square block if per-drone accelerometer scale is ever applied.

## Recalibrated 2026-09-21 (`./cal gollum`, `2026-09-21_recal_session.md`)

Supersedes the 2026-09-17 numbers above. Six sides, 5000 samples (~7.4 s) a side at ~665 Hz,
gyro mean under 0.05 °/s on every side: run `0174_accel_cal`, `2026-09-21_accel_six_side.json`.

| | 2026-09-21 | 2026-09-17 |
|---|---|---|
| offsets (MSP counts) | −2.03, −0.10, −2.82 | +0.11, −1.51, −2.66 |
| offsets (m/s²) | −0.039, −0.002, −0.054 | +0.002, −0.029, −0.051 |
| scale | 0.99535, 0.99652, 1.00167 | 0.9979, 0.9970, 0.9975 |
| FC `acc_calibration` | −8, 0, −11 (read back; `2026-09-21_accel_fc_install.json`) | −11, −1, −8 |

Static check, run `0175_static_level` (175 s, 662 Hz; `2026-09-21_imu_static_180s.json`):
mean (−2.95, +1.28, +512.11) counts, |a| 1.0002 g with the FC's zero in and no scale. Too
short for bias drift: `sigma_wb0` untouched.

The scale is the fit's measured half-span over 512 counts, i.e. the sensor's gain, and
`eskf15.py:648` MULTIPLIES by it. Frodo's static run the same day says that is the wrong way round (`calibration/frodo/README.md`); this one does not separate the two (0.9986 g divided, 1.0019 g multiplied). The convention is unchanged since 2026-09-15 on every
drone; whether to flip it is open.

**`pad_camera_height_m` 0.1032 -> 0.085 m**: Gollum is on the same landing gear as Frodo.
**The camera was replaced and focused by hand 2026-09-21** (`tools/focus_view.py`): the old
one's whole frame was soft, and `0176`/`0177_charuco` found no corner in any frame. ChArUco
run `0178_charuco` on the new camera, 327 frames, rms 0.33 px, **live** in
`camera_intrinsics.json` with the mount fields carried over (the old camera's file is in
`archive/2026-09-21_before_recal/`):

| | fx | fy | cx | cy | rms |
|---|---|---|---|---|---|
| new camera, 2026-09-21 | 1267.5 | 1263.9 | 975.2 | 514.2 | 0.33 |
| old camera, 2026-09-17 | 1280.1 | 1279.6 | 968.9 | 512.6 | 0.49 |

Coverage is thin on the right edge (no corners in the right quarter's lower two thirds, 4 in
its top third) and in the bottom-left corner, so the distortion is poorly tied down there; a
re-record that sweeps the edges would improve it. `camera_tilt_deg` −2.2 is the OLD mount's
and is not re-measured; the pad pitch measures it at every start.
FC dump after the install: `onboard/fc_config/gollum/2026-09-21_1_mask15_after_recal/`.


## IMU noise and bias drift — 346 s static, 2026-09-17

`2026-09-17_imu_static_346s.json`, from run `0049_static_level`: 346 s at 92.9 Hz, 32,588 IMU
samples, zero timeouts, zero dropped records, never armed. **Shorter than the others' runs**
(1195 s): it was stopped early, so it sees the noise well and the slow drift poorly.

| | Gollum | Frodo | Bilbo |
|---|---|---|---|
| gyro bias x/y/z (°/s) | +0.011, +0.026, −0.048 | −0.011, −0.019, +0.003 | +0.066, +0.016, −0.124 |
| gyro ARW (°/s/√Hz) | 0.0245, 0.0245, 0.0759 | 0.0035, 0.0040, 0.0040 | 0.0045, 0.0044, 0.0041 |
| gyro bias instability (°/s) | 0.0028, 0.0071, 0.0152 | 0.0008, 0.0016, 0.0011 | 0.0012, 0.0013, 0.0013 |
| accel VRW (m/s²/√Hz) | 0.0028, 0.0024, 0.0029 | 0.0017, 0.0018, 0.0022 | 0.0008, 0.0006, 0.0011 |
| accel bias instability (m/s²) | 0.0022, 0.0024, 0.0019 | 0.0003, 0.0002, 0.0021 | 0.0001, 0.0001, 0.0006 |
| \|a\| at rest (m/s²) | 9.8095 | 9.8137 | 9.7760 |

**The biases sit between the other two drones'**, every axis under 0.05 °/s, and gravity at
rest does too.

**The noise is far higher, and the run cannot say why.** Gyro ARW is 6× Frodo's on x and y
and 19× on z, with a gyro sd of 0.11–0.18 °/s against their hundredths, while the
accelerometer is only 1.3–3× worse. Mechanical disturbance reads exactly like that, and a
genuinely noisy gyro usually would not leave the accelerometer nearly clean. The Allan curve
is still falling at the longest τ this run reaches (50 s), so the floor is lower than the
numbers above. Treat them as an upper bound until a quiet 20 min run either confirms or
replaces them.

## Camera — sensor mode and intrinsics, 2026-09-17

**Sensor mode** (checklist 7): Argus offers 3840×2160 at 30 fps and 1920×1080 at 60 fps, and
the logger's pipeline selects **mode 1, native 1920×1080** — the same as Frodo, not a scaled
4K mode. Read from the start-up banner of run `0050_charuco`.

**Intrinsics** (8): `camera_intrinsics.json`, fitted on this drone's own camera from run
`0050_charuco` (60 s of the 7×5 / 36 mm `DICT_5X5_100` ChArUco board), 337 usable frames at
`--frame-step 3 --max-frames 400`, reprojection error 0.49 px.

| | Gollum | Frodo | Bilbo |
|---|---|---|---|
| fx, fy | 1280.1, 1279.6 | 1276.9, 1273.8 | 1270.7, 1267.1 |
| principal point | 968.9, 512.6 | 967.8, 508.0 | 975.9, 497.0 |
| reprojection error (px) | 0.49 | 0.24 | 0.28 |

Gollum's focal length lands within 0.25 % of Frodo's and 0.7 % of Bilbo's, and those two
differ by 0.5 %, so all three cameras agree to about the lens-to-lens spread. Frodo's file is
still a copy of Bilbo's; Gollum's is its own measurement.

**The first fit was wrong and is worth remembering.** The script defaults to 60 usable frames
and stops when it has them, which happened a third of the way through the video: that fit gave
fx 1298.8, 2 % above the others, with the principal point 10 px away from where the full fit
puts it. A 2 % focal error is a 2 % range error from PnP, ten times the fit's own range noise.
Pass `--frame-step 3 --max-frames 400` so the whole recording is used.

**Reprojection error is higher than the other two** (0.49 px against 0.24–0.28) because those
were fitted from 60 easy frames; this one averages over 337 poses spanning the whole
recording, blur included.

**Mount tilt** (9) is **−2.2°, measured from flights 0077 and 0078** (2026-09-18): the
same-frame gate-pair measure reads −2.22° and −2.20° with Betaflight's attitude anchoring
the filter, the PnP audit's normal check −2.13°, and the pad geometry −2.8° (gate 1's
centre 1.70 m above the camera at 8.1 m, against 1.30 m for a 1.35 m opening and a camera
5 cm up). Written to `camera_tilt_deg`; at −2.2° the pair measure reads −0.3° on both
flights. **The mount moved afterwards:** on the hand-carried walks 0079 and 0080, recorded
after 0078's landing, the view from the pad shows the camera about 20° down with the IMU
level, the carrier held the drone 12–20° nose-up (Betaflight's pitch), and the fusion's
tilt sweep zeroes the pair measure at **−16°**. So the number above is the mount as it
flew on 0077/0078; check it physically and re-measure before Gollum's next flight. **The lever arm** (10) is **(0.12, 0.02, 0.013) m**, entered 2026-09-17 as the same
as Frodo's on the operator's decision: the airframes share a mount, and one tape measure
serves all three (`calibration/frodo/README.md` has the measurement and what it changes). It
was not measured on this airframe; re-measure after a remount, a crash, or a change of
battery position.

## Run-time settings for this drone

```yaml
accel_scale: [0.9979, 0.9970, 0.9975]   # six-side, 2026-09-17; not applied by default
sigma_wb0: 0.0015                       # rad/s, from the 346 s static run
```

What flies is `onboard/autonomy.yaml`'s `drones: gollum:` entry, which a run resolves into `--accel-scale` /
`--sigma-wb0`: there `accel_scale` is the 2026-09-21 `./cal` fit and `sigma_wb0` is left unset (the 0.005
module default), for the reason below.

`SIGMA_WB0` is the drift term × 3, the rule Frodo's and Bilbo's came from: the worst axis
drifted 0.027 °/s across this run, so 0.081 °/s = 1.4e-3 rad/s, rounded to **0.0015**. On the
other two that term was measured over 20 minutes, which is the span that dominates it, so
this number rests on less evidence than theirs and should be redone with a full-length run.

## Status

Checklist 1–5 are done. Still open:

- **A full 20 min static log** (6): the 346 s run above is short, and its noise figures look
  disturbed.
- **The lever arm** (10) is taken from the shared mount rather than measured on this
  airframe. The mount tilt (9) is measured (−2.2°) but the mount has since moved (about
  −16° on the walks): fix it, then measure again.

## Hover throttle against the battery — run 0090, 2026-09-18

**0.236 at 23.19 V loaded** (19 A; the pack at rest read 24.74 V, so it sags ~1.5 V at hover).
Read from run 0090's steady HOVER and GATE_HOLD ticks (|vz| < 0.1 m/s, 419 ticks), flown at the
yaml's 0.20 with the altitude integrator carrying the difference. The fleet 0.25 rocketed 0087
and 0088. The 0.215 read at 0087's peak was a coast, not a hover.

`autonomy.yaml` `drones.gollum`: `hover_throttle 0.236`, `hover_v_ref 23.2`, `hover_v_exp 1.0`.
In flight the sequence scales it to the loaded battery voltage, u = 0.236 × (23.2 / V)
(`hover_controller.hover_throttle_at`): 0.232 on a fresh pack's ~23.6 V, 0.249 at 22 V. That
is one point; the exponent 1 (duty ~ 1/V) is physics, not measured. Every flight's `cmd`
topic logs `u_hover` and `v_bat`, so the next steady hover gives the second point.

(Until 2026-09-18 `hover_throttle` was fleet-wide, 0.25; Frodo got its own 0.21 from runs
0023/0028, and Gollum this one.)
