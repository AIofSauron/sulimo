# Frodo — calibrations

**Review note (2026-09-19):** the dated measurements below retain their original provenance. Use ../README.md for the current fleet checklist and ../../onboard/autonomy.yaml for applied estimator/hover settings. Recheck camera mount calibration after handling or a crash; a historical measurement does not establish today's tilt.

First contact with this board was 2026-09-16. See [`../README.md`](../README.md) for the
full checklist and the order to do it in.

## Camera tilt: 30 deg up since 2026-12-09

`camera_tilt_deg` in `camera_intrinsics.json` is **30.0** and `pad_camera_height_m` is **0.1016** (4 in), both from Brian on 2026-12-09
after he re-mounted the camera ("i changed the tilt to 30 degrees", "pad camera height is now 4 in", "camera offset is the same").
The camera matrix and distortion are still the 2026-12-08 calibration (run `0237_charuco`); the camera was not recalibrated.
Before that: 6.0 deg and 0.0952 m from 2026-12-08 (flights 0241 to 0250), 0.0 deg and 0.085 m from 2026-09-16.

A run flies on this mount only when its `camera_tilt_planned_deg` is within `pad_tilt_tol_deg` (4) of what the pad measures
(`docs/runbooks/calibrate-a-drone.md`, row 9): the 5 deg and the 25 deg run files are refused.

## Camera intrinsics — measured on this camera, 2026-09-17

**`camera_intrinsics.json` is no longer Bilbo's copy.** It was refitted on Frodo's own camera
on 2026-09-17 (commit `2688eb7`, "frodo cam cal"): fx 1276.9, fy 1273.8, principal point
(967.8, 508.0), 0.24 px reprojection error, 0.5 % from Bilbo's focal length. Which recording
it came from is not written down here. The section below is the earlier state, kept because
the reasoning about the shared-copy decision and the tilt still applies.

### Previously: copied from Bilbo, not measured

`camera_intrinsics.json` is a **copy of Bilbo's**, on the decision (2026-09-16) that the
two airframes are identical and the same intrinsics serve both. It is not a measurement of
Frodo's camera. So:

- fx ≈ 1271, fy ≈ 1267, principal point (976, 497), five distortion coefficients,
  0.28 px reprojection error, 1920 × 1080.
- `camera_tilt_deg` is **0.0°** since 2026-09-16 (evening), **set from the physical mount**
  as stated by the operator. It replaces the 8.0° vanishing-point measurement taken earlier
  the same day (below), which is left in place as the record of a real and unexplained
  disagreement: two methods 8° apart is far more than either one's stated uncertainty.
  **Whichever is wrong, the cost is the same** — 8° of elevation error puts a gate's centre
  0.40 m off in height at 2.9 m range, and the error grows with range.

  **What would settle it:** the vanishing-point method again, on level ground with the
  airframe attitude logged, or `pnp_audit.py`'s height-vs-range fit on a walk past gates
  (the method that gave Bilbo its −1.3°). Note that fit measures camera tilt PLUS any
  Betaflight pitch bias and cannot separate them, so a mechanical 0° and a fitted 8° are
  not automatically in conflict — a pitch bias would show up in exactly this way.
- Lens-to-lens variation between two of the same module is real but small next to the
  ±1–2 m map error, so this is a reasonable interim. Re-measure per drone if vision range
  starts disagreeing between the two.

## Accelerometer — six-side done 2026-09-16, offsets installed on the FC

`2026-09-16_accel_six_side.json` (the fit) and `2026-09-16_accel_fc_install.json` (what
went onto the FC and how it was checked). Session `20231121_210624_accel_cal` in the
flight logs; the board clock is unset, so its directory name reads 2023.

| | Frodo | Bilbo, for scale |
|---|---|---|
| offsets (MSP counts) | +0.55, −1.41, −3.13 | +1.58, −1.52, −2.39 |
| offsets (m/s²) | +0.011, −0.027, −0.060 | +0.030, −0.029, −0.046 |
| scale | 0.9974, 0.9992, 1.0002 | 0.9969, 0.9995, 1.0006 |
| gyro bias at rest (°/s) | −0.007, +0.006, −0.022 | +0.000, +0.020, −0.014 |

Two independent sensors agreeing this closely is the confirmation that both fits are good.
All six corrected sides read within 1.005 g. The scale is this drone's
`ESKF15_ACCEL_SCALE` candidate (checklist 5), still to be applied at run time.

**Installed on the FC as `acc_calibration = 2,-6,-13,1`** — the offsets above × 4, since
the ICM42688P reports 2048 LSB/g and MSP 512 counts/g. Verified after a power cycle: the
level reading moved from [13.1, −6.3, 508.3] to [12.4, −5.1, 512.0] counts, a shift of
[−0.7, +1.2, +3.7] against the predicted [−0.5, +1.5, +3.25], and |a| = 512.2 counts =
1.000 g. The residual x and y are the bench sitting about 1.4° off level, not sensor error.

**Worth a second session:** the misalignment terms are larger than Bilbo's — zy 4.2°,
zx 2.45°, yx 2.27°, against Bilbo's worst of 1.5°. That is either a genuinely more skewed
FC mount or one of the six sides not resting truly flat. It does not affect the offsets or
the scale, both of which come from opposite-side means.

**What the board arrived with**, for the record: `acc_calibration = -72,-37,2,1`,
byte-identical to the stale value Bilbo carried before its own six-side session — a
leftover from the shared FC config, not a measurement, and about 2° of false tilt. ANGLE
levels against the accelerometer, so that was worth removing before any hover.

### The install needed finishing by hand, twice over

Recorded because it will happen again. `--apply-to-fc` probes how many FC raw units make
one MSP count by writing a known z zero and watching the reading move; the drone was moved
between its two measurements (before z = −1.4, on its side; after z = 253.3 = 512 − 256,
level with the probe applied), so the delta came out negative and it refused, leaving the
FC at `0,0,0,1`. Retrying through `fc_cli.write_settings` then hit the same *15 s
post-reboot MSP timeout* that stopped Bilbo's install. In both cases `save` reached EEPROM
before the reboot, so the value was already there — confirmed by reading it back. **Leave
the drone level and still for the probe, and expect to verify by hand after a power
cycle.**

## Recalibrated 2026-09-21 (`./cal frodo`, `2026-09-21_recal_session.md`)

Supersedes the 2026-09-16 numbers above. Six sides, 5000 samples (~7.4 s) a side at ~665 Hz,
gyro mean under 0.06 °/s on every side but yup (0.11): run `0188_accel_cal`,
`2026-09-21_accel_six_side.json`. A first session the same day (`0182`) used the script's
750 samples, which is 1.1 s at this rate, with the drone still settling (1.2 °/s in xdown);
it was discarded and `calibration/cal.yaml` now sets `accel_samples: 5000`.

| | 2026-09-21 | 2026-09-16 |
|---|---|---|
| offsets (MSP counts) | −1.30, −2.93, −4.10 | +0.55, −1.41, −3.13 |
| offsets (m/s²) | −0.025, −0.056, −0.079 | +0.011, −0.027, −0.060 |
| scale | 0.99396, 0.99662, 1.00218 | 0.99742, 0.9992, 1.00024 |
| FC `acc_calibration` | −5, −12, −16 (read back; `2026-09-21_accel_fc_install.json`) | −10, 15, −10 before today |

Static check, run `0189_static_level` (175 s, 661 Hz, no timeouts;
`2026-09-21_imu_static_180s.json`): mean (−1.59, +10.65, +513.0) counts, |a| 1.0022 g with
the FC's zero in and no scale. Too short for bias drift: `sigma_wb0` untouched.

The scale is the fit's measured half-span over 512 counts, i.e. the sensor's gain, and
`eskf15.py:648` MULTIPLIES by it. This run says that is the wrong way round: level z is 0.9998 g divided by 1.00218 and 1.0042 g multiplied. The convention is unchanged since 2026-09-15 on every
drone; whether to flip it is open.

Camera: ChArUco run `0190_charuco`, 388 frames, rms 0.28 px ->
`2026-09-21_camera_intrinsics_candidate.json` (fx 1266.2, fy 1270.9, cx 978.4, cy 502.1
against the live 1276.9, 1273.8, 967.8, 508.0 at rms 0.24). **Not made live**: inside 1 %,
no better a fit. Pad camera height and lever arm re-checked, unchanged (0.085 m).
FC dump after the install: `onboard/fc_config/frodo/2026-09-21_1_mask15_after_recal/`. The FC
as it was before the session (`acc_calibration` −10,15,−10) is in
`archive/2026-09-21_before_recal/fc_dump_all.txt`; `2026-09-21_0_before_recal/` holds a later
backup taken mid-session with the zero cleared.

## IMU noise and bias drift — 20 min static, 2026-09-16

`2026-09-16_imu_static_20min.json`, from run `0002_20231121_210201_static_level`: 1195 s
at 93.0 Hz, 111,649 IMU samples, zero timeouts and zero dropped records. Checklist item 6.

| | Frodo | Bilbo |
|---|---|---|
| gyro bias x/y/z (°/s) | −0.011, −0.019, +0.003 | +0.066, +0.016, −0.124 |
| gyro ARW (°/s/√Hz) | 0.0035, 0.0040, 0.0040 | 0.0045, 0.0044, 0.0041 |
| gyro bias instability (°/s) | 0.0008, 0.0016, 0.0011 | 0.0012, 0.0013, 0.0013 |
| accel VRW (m/s²/√Hz) | 0.0017, 0.0018, 0.0022 | 0.0008, 0.0006, 0.0011 |
| accel bias instability (m/s²) | 0.0003, 0.0002, 0.0021 | 0.0001, 0.0001, 0.0006 |
| \|a\| at rest (m/s²) | 9.8137 | 9.7760 |

**Frodo's gyro is the better of the two** — its worst bias is 0.019 °/s against Bilbo's
0.124 °/s, and its ARW is slightly lower on every axis. This is an independent check on the
six-side session's gyro bias (−0.007, +0.006, −0.022 °/s); both agree that every axis sits
under 0.02 °/s.

**Frodo's accelerometer is about twice as noisy as Bilbo's** — VRW 2–3× and bias
instability 3–4×. Both are tiny in absolute terms, but it is a real difference and worth a
repeat run to see whether it is the sensor, the mount, or whatever the drone was resting on.

**\|a\| at rest differs by 0.39 % between the two drones.** This is why
`eskf15.seed_from_rest` takes its gravity magnitude from the at-rest sample rather than a
constant — a fixed 9.81 would put 0.4 % of a g into one of them permanently.

### What this says about `ESKF15_SIGMA_WB0` (TODO step 4)

The retune item asks for the initial gyro-bias sigma to be set from the static log. It is
`0.005 rad/s = 0.287 °/s` today, and the answer turns out to be drone-dependent:

- against **Frodo's** worst bias (0.019 °/s) it is **15×** too wide;
- against **Bilbo's** worst (0.124 °/s) it is only **2.3×**.

So it is not uniformly too large, and a single value that covers both drones cannot be
much below about 0.002 rad/s without under-covering Bilbo. Bilbo's z bias of −0.124 °/s is
itself odd for a gyro Betaflight re-zeroes at every boot, and is worth understanding before
the sigma is tightened on the strength of it.

## Run-time settings for this drone

Both are per-drone by design. They live in `onboard/autonomy.yaml` under `drones:`, which a run
resolves into `--accel-scale` / `--sigma-wb0` for this drone (`ESKF15_ACCEL_SCALE` /
`ESKF15_SIGMA_WB0` in `flight_client/params.yaml` are only the module defaults):

```yaml
drones:
  frodo:
    accel_scale: [0.99742, 0.9992, 1.00024]   # six-side, 2026-09-16
    sigma_wb0: 0.001                          # rad/s, from the 20 min static
```

| | Frodo | Bilbo | module default |
|---|---|---|---|
| `ESKF15_ACCEL_SCALE` | 0.99742, 0.9992, 1.00024 | 0.9969, 0.9995, 1.0006 | 1, 1, 1 |
| `ESKF15_SIGMA_WB0` (rad/s) | **0.001** | **0.003** | 0.005 |

### Measured on the bench, 2026-09-17 (runs 0006–0009_bench, `bench-drone.sh frodo`)

| | value | where |
|---|---|---|
| gate detector, 1080p full frame | **378 ms/frame** median (p90 488), 2.6 fits/s | `gate.csv` `det_ms`, 0006 |
| gate detector, `--gate-tap-width 960` | **99 ms/frame** median (p90 194) | 0009; offline on 0006's frames the range is 5.183 m vs 5.181 m at full size, sd 2 mm |
| MSP budget | 100 ticks/s = RC frames + replies; IMU = 100 − rc_hz − polls. `--rc-hz 25 --poll-hz attitude=10,altitude=2,rc=5,battery=1` → **52 Hz IMU** | `fc_imu.csv`; the defaults (rc 50, polls 47) give 3 Hz |
| FC yaw on the pad | 165–169° (gyro heading since boot, drifting 0.08°/s); the ESKF's frame is 0° at the nose. Yaw now always the ESKF's (`attitude()`) | `hover.csv` of 0006: yaw stick 0.31 on a still drone before the fix |
| battery | 6S (22.9 V, 3.82 V/cell) | `fc_battery.csv` |

### Measured in flight, 2026-09-18 (runs 0023 and 0028_auto, the first autonomous liftoffs)

| | value | where |
|---|---|---|
| **hover throttle** (`calibration/README.md` row 14) | **0.22 ± 0.01** on a full 6S (24.4 V), `autonomy.yaml` `drones.frodo.hover_throttle: 0.21` (a shade low on purpose: erring low cannot lift). Fitted as throttle against the vertical acceleration the gate elevation and the FC baro agreed on, through a quadratic throttle→thrust map: 0.227 (climb at 0.26), 0.208 (decel at 0.16), 0.225 (fall at 0.19), 0.25 (arrest at 0.29, inflated by descent inflow), 0.21 (0028's climb at 0.28). The fleet 0.25 was 0.03 high = +30 % thrust: 0023 rocketed to 2.3 m at 0.27 | `cmd.csv` `throttle`, `gate.csv` `el_deg`/`range_m`, `fc_altitude.csv`; `GATE_HOLD_FLIGHT.md` §7b |
| **hover throttle, static** | **0.2113 ± 0.0013 at 23.6 V** (run 0035, the 30 s hold: `pid`, integrator 0.001, vz sd 3 cm/s) → ~0.205 on a full pack, ~0.23 at 21.7 V. The dynamic fit above reads ~0.015 high | `cmd.csv` `throttle`, `fc_battery.csv`; `GATE_HOLD_FLIGHT.md` §7c |
| camera pitch (row 9), evidence | the ESKF's pitch drifted +4.2° from the FC's over run 0035 while every fix fused: the pad's fits (el −18°, 2.75 m) and the hold's (el +11°, 1.98 m) disagree on the landmark's height by ~0.14 m, which `att_couple` 1.0 put into the pitch state — the signature of an unmeasured camera pitch. **Measure it** (two tape-measured heights in front of the gate); the 8° vanishing-point reading may not have been wrong | `est.csv` vs `fc_attitude.csv`, `gate.csv`; §7c |
| thrust map exponent | **≈ 2** (the four segments fit one hover throttle with $T \propto u^2$, 0.18–0.27 with a linear map): `thrust_map_exp: 2` in `autonomy.yaml`, which the derived altitude gains use | same |
| rest detector at idle | fails: `at_rest` 47 % of 1.5 s at arming (0021), no ZUPT for 8 s armed on the pad, vz −0.25 m/s at liftoff → the pad ZUPT driven by the phase (METHOD §7.5) | `events.txt` of 0021, `cmd.csv` `vz_up` of 0023 |
| ESKF against the gate in a fast climb | under-reads by ~40 %; every fix hard-rejected from 0.4 s after liftoff (NIS 23–55) and never recovered; the touchdown rule fired at 1.3 m | `gate.csv` `nis_lm`/`acc_lm`, 0023 |

### Where the sigma comes from

`seed_from_rest` sets `wb` to the **mean of the at-rest gyro window**, so `SIGMA_WB0` is
the uncertainty on *that estimate* — not on the raw bias. The raw bias is measured and
removed at seed time, so the only question is how far it wanders afterwards. Three
candidate terms, from each drone's Allan curve:

| term | Frodo | Bilbo |
|---|---|---|
| Allan deviation at the seed window (τ ≈ 5 s) | 0.0016–0.0019 °/s | 0.0018–0.0020 |
| Allan deviation at a flight length (τ ≈ 200 s) | 0.0012–0.0026 °/s | 0.0020–0.0074 |
| drift across the whole 20 min run | 0.008–0.017 °/s | 0.014–0.059 |

The drift term dominates, and it is conservative: a PQ1 flight is 2–4 minutes, not 20.
Worst term × 3 gives 0.052 °/s = 9.1e-4 rad/s for Frodo and 0.178 °/s = 3.1e-3 rad/s for
Bilbo, rounded to **0.001** and **0.003**.

Bilbo's is the larger only because its gyro z drifted steadily through its static run;
Bilbo's own notes read that as warm-up. If that is right, its sigma should fall once a
warm-up wait is part of the start sequence, and both drones would land near 0.001.

**Do not size this on the raw bias** (Frodo 0.019 °/s, Bilbo 0.124 °/s). That was the
first statistic reached for here and it is the wrong one — the seed already removes it.

## Camera mount tilt — measured ≈8° up, and it is why gates fell out of frame

Measured 2026-09-16 from a 15 s bench recording (`0001_20231121_213852_camcheck`), not
from a calibration target:

| | |
|---|---|
| Optical axis above horizontal | **11.4°** — vanishing point of the receding ceiling and floor lines at y = 753 px against cy = 497, fy = 1267. Four frames gave 11.4, 11.4, 11.4, 11.9. |
| Airframe attitude at the time | pitch −3.3°, roll +0.2° (`fc_attitude`). Betaflight's pitch is positive nose-down, so the airframe was nose-**up** 3.3°. |
| **Camera relative to the airframe** | **≈ 8° up** |

The vertical half-field is atan(540/1267) = 23.1°, so 8° of up-tilt spends a third of the
lower half-field on ceiling. Gates stand on the floor with their openings at 1.35 m, so on
a hand-carried walk at about 1.5 m they sit slightly below the carrier's eye line and drop
out of the bottom of the frame as they get close. That is the reported failure of the
2026-09-15 walk — the camera was aimed too high, not mis-exposed.

`camera_intrinsics.json` carried this **8.0°** for part of 2026-09-16 (it was the 20°
placeholder copied from Bilbo until then; 20° was never measured on either airframe), then
0.0° from the physical mount (top of this file). The sign matches
the detector's convention, positive = camera up (`gate_detector._camera_to_body`).

Caveats: assumes the bench and the ceiling beams are level, and the FC's attitude carries
the uncalibrated-accelerometer error below (~2°), so read this as 8° ± 2°, not 8.1°.

## Camera lever arm from the CG (`camera_offset_body_m`, 2026-09-17)

Tape-measured on the airframe, 2026-09-17: the image sensor sits at

| axis (body frame) | m |
|---|---|
| x, forward | **+0.120** |
| y, right | **+0.020** |
| z, down | **+0.013** |

from the CG — 12 cm ahead of it, 2 cm to the right, 1.3 cm below. Written to this
drone's `camera_intrinsics.json` as `camera_offset_body_m: [0.12, 0.02, 0.013]`, next to
`camera_tilt_deg`, since both belong to the same physical mount. The two airframes are
built the same, so the one measurement is recorded for both drones (checklist 10); it was
not measured on each. Re-measure after a camera remount, a crash, or a change of battery
position (which moves the CG).

**What it changes.** A PnP fix is the gate relative to the *camera*; the estimator's
position is the body origin. `flight_client/camera_model.py` loads the vector as
`CAM_OFFSET_BODY`, and `gate_detector._camera_pos_to_body` adds it to every camera-frame
position after the tilt rotation, so every published fix places the gate 12 cm further
ahead of the body origin (and 2 cm further right, 1.3 cm lower) than the old
camera-at-the-origin model did; the gate hold's landmark and the map fusion's innovations
follow, and so the hover reference and the course path, which are for the CG, are now
measured from the same point the fixes are.
Directions (gate normals, bearing rays) are only rotated. `VIS_CAM_OFFSET_M=x,y,z` still
overrides the file at run time (`0,0,0` for an A/B against the old assumption). Bearing
rays in `map_fusion.py` start at the camera, not the CG. The replay applies the arm to the
stored sweeps, which were all made at zero (`replay_vision.relever`).

**Decisions that go with it (2026-09-17).** (1) The measurement is to the *sensor*; the
pinhole the PnP reports from is the lens's entrance pupil, a few millimetres ahead of it.
**Neglected by decision**: the sensor position is used as the camera position. (2) **The IMU
is taken to be at the CG**, not measured: the estimator's body origin is the CG, the same
point this arm is measured from, and no centripetal term is compensated (METHOD §4.2).
(3) ±0.5 cm of tape measure is 0.1 % of a 5 m range, well below the PnP's own 0.2 %.

## Verified 2026-09-19 (afternoon): the IMU calibration as it stands, live

Asked whether the IMU and the other sensor calibrations are right on this drone, after the
FC was given Gollum's MSP speed and `acc_lpf_hz` 100 the same afternoon
(`FRODO_MSP_SPEED.md`). Checked over Wi-Fi with the drone on the bench, props off, disarmed,
transmitter off:

| what | where it should be | what it is | verdict |
|---|---|---|---|
| FC zero (`acc_calibration`) | `2,-6,-13,1` (install record above) | `2,-6,-13,1` in every dump since 2026-09-16_accel_install, through today's `2026-09-19_3_acclpf100` | ✓ |
| \|a\| at rest, FC zero in, no scale | 1.000 g | **1.001 g** (`imu_check.py`, 400 samples; run 0038: 512.35 counts, 9.816 m/s²) | ✓ — and 9.8137 in the 20 min static, so unchanged in three days |
| FC attitude against the accelerometer | equal | FC roll +1.40°, pitch +0.11°; the raw accelerometer implies 1.44° and 0.13°, signs as Betaflight's (+y-left → right wing down → +roll) | ✓ to 0.04° — the same 1.4° bench the six-side install note records |
| gyro at rest | ≈ 0 | \|w\| 0.14–0.22 °/s (`imu_check.py`); run 0038 bias (+0.001, −0.011, +0.001) °/s | ✓ under 0.02 °/s, as the static log said |
| `ESKF15_ACCEL_SCALE` on the board | 0.99742, 0.9992, 1.00024 (six-side fit) | `~/target/autonomy.yaml` `drones.frodo.accel_scale`, md5-identical to the repo's | ✓ |
| `ESKF15_SIGMA_WB0` on the board | 0.001 rad/s | `drones.frodo.sigma_wb0: 0.001` | ✓ |
| `hover_throttle` on the board | 0.21 | `drones.frodo.hover_throttle: 0.21` | ✓ |
| FC settings the autonomy relies on | mask 15, `map AETR1234`, expo 0, MSP OVERRIDE on AUX5 1700–2100, ANGLE always on | all as required in today's dump (`aux 4 50 4 1700 2100`, `aux 5 1 4 900 2100`, `roll/pitch/yaw_expo = 0`) | ✓ |
| camera intrinsics on the board | the repo's `calibration/frodo/camera_intrinsics.json` | md5-identical: fx 1276.9, 0.24 px, tilt 0.0°, lever arm (0.12, 0.02, 0.013) | ✓ |
| camera mount, by eye | not drooped (Gollum's went −16° between flights) | one frame off `live-view.py`: sharp 1920×1080 at 30 fps; the hall's far floor line at y ≈ 545 of 1080, i.e. the optical axis within ~1° of horizontal on a drone the accelerometer reads 1.4° off level | ✓ not drooped; **not a tilt measurement** |
| IMU sample rate | — | 665 Hz at `--tick-hz 2000` (run 0038), 1.37 ms round trip median | the link after `FRODO_MSP_SPEED.md` |

**Also found, pre-existing:** `acc_trim_roll = 3` has been on this FC since first contact,
in every dump, part of the shared configuration the board arrived with (like the stale
`acc_calibration` was); nobody chose it. Betaflight's level trims are in 0.1° and act only
inside the ANGLE level loop (`pid.c` `pidLevel`: `(attitude.raw − angleTrim.raw) / 10`), so
this is a **0.3° roll offset in ANGLE's level point** — it never touches `MSP_ATTITUDE` or
`MSP_RAW_IMU`, so the estimator does not see it (the cross-check above proves that). At
hover it is 0.05 m/s² of lateral acceleration the position loop absorbs. Left as is;
`set acc_trim_roll = 0` + `save` removes it if anyone prefers a clean slate, and Gollum's
FC carries the same 3. `thr_mid 54` / `thr_expo 68` are also the shared values: the FC
applies that curve to the override throttle too, so `hover_throttle` is measured through
it and moves if it ever changes.

**Changed today and not yet re-measured:** `acc_lpf_hz` 10 → 100. At rest the
accelerometer went from a constant (5/1/1 distinct values in 18 s at 665 Hz, run 0037) to
its own noise, σ 0.028/0.025/0.012 m/s² (run 0038; ~1.5 counts); the 20 min static's VRW
and bias-instability figures above were taken at 10 Hz and the props-on σ in METHOD §4.2
likewise (TODO §8, the re-measure). The rest detector keeps 5σ (`REST_A` 0.15).

**Still unmeasured, unchanged by this check:** the camera tilt (9) — 0.0° from the mount,
the flight past two gates still owed; exposure values (11); camera timing (12); command
latency (13).

## FC configuration

| backup | what |
|---|---|
| `onboard/fc_config/frodo/2026-09-16_first_contact/` | as the board arrived |
| `onboard/fc_config/frodo/2026-09-16_angle_always/` | after adding ANGLE |
| `onboard/fc_config/frodo/2026-09-16_msp_override_mask/` | after the mask 11 -> 15 |
| `onboard/fc_config/frodo/2026-09-17_3_mask15_all_sticks/`, `2026-09-18_1_mask15_all_sticks/` | mask 15 re-dumped for the pad runs |
| `onboard/fc_config/frodo/2026-09-19_0_before_speed/` … `_3_acclpf100/` | the MSP speed-up and `acc_lpf_hz` 100, one dump per step (`FRODO_MSP_SPEED.md`) |

Frodo arrived with **no ANGLE mode configured at all** — it was acro-only. Added
`aux 5 1 4 900 2100` (ANGLE on AUX5, full range, so always on), which is exactly Bilbo's
setting; the two dumps differ in that one line and nothing else. Verified live: the FC
reports `ANGLE` in its active modes.

`msp_override_channels_mask` set to 15 (checklist 2) on 2026-09-16, so the Jetson can drive
all four sticks when MSP OVERRIDE is on. `map AETR1234` and roll/pitch/yaw expo 0 were
already correct. Each backup above differs from the one before it in exactly one line.
Inert until someone both flips the override switch (AUX5, 1700-2100) and streams MSP RC;
AUX5 reads 1500 with the transmitter off. **The bench verification in TODO step 3 -- stick
echo, handback, staleness -- has not been run on this board.**

## Still to do

Sensor mode (7) is answered: Argus reports two modes, 3840×2160 at 30 fps and 1920×1080 at
60 fps, and the logger's pipeline selects **mode 1, native 1920×1080** — not a scaled 4K
mode.

Still open as of 2026-09-19: the camera tilt (9) — 0.0° from the mount, unmeasured, the
flight past two gates owed (`map_adjust.py`); exposure values (11); camera timing (12);
command latency (13); and the re-measure of the IMU noise (6) and the props-on σ at
`acc_lpf_hz` 100. Done and verified above: the six-side accelerometer and its FC install
(3, 4), the scale and `sigma_wb0` on the board (5, 5b), the 20 min static (6, at 10 Hz),
this camera's own intrinsics (8), hover throttle (14, 0.21). The lever arm (10) is the
shared mount's number, not a measurement on this airframe. (This paragraph said the
six-side and the static were still open until 2026-09-19; it was written before them.)
