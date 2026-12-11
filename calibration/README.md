# Sensor calibrations, per drone

> **2026-12-07, at the final: every number on this page and in every folder below is VOID.**
> Gollum, Frodo and Bilbo are gone; there are four new airframes of the same hardware and mass
> (Neel, 2026-12-07). Nothing measured on the old drones carries over -- not the accelerometer
> scale, `sigma_wb0`, the hover throttle, the camera intrinsics, the mount tilt or the FC dump.
> The landing gear is swappable and not settled, so `pad_camera_height_m` is open too. Read the
> folders below as the **method and the worked example**, never as this drone's settings; every
> new airframe runs the whole list again. What is not void, because the hardware and mass are the
> same: `tools/ros2/plant/gollum_plant.yaml` and the se3 tables derived from it (still owed a
> refit from a fast flight here). See [Where the repository stands](../docs/status.md).

**Settings as they stood on the retired fleet, reviewed 2026-09-19:** `onboard/autonomy.yaml` applies the per-drone accelerometer scales. Frodo's hover entry is 0.21; Gollum's is 0.236 at 23.2 V loaded with voltage compensation. Gollum's short static run does not set `sigma_wb0` in that YAML (module fallback 0.005 rad/s). Both active FCs now use 460800 baud and serial task 2000 Hz (see FRODO_MSP_SPEED.md). `acc_lpf_hz` is 10 since 2026-09-22, what 0185 flew (Gollum's dump `onboard/fc_config/gollum/2026-09-22_1_acclpf10/`); 100 before. (Corrected 2026-12-06; `docs/architecture/estimation.md`, `docs/architecture/fc-link.md`.) Camera tilt values describe a measured mount state, not a guarantee after a crash. Pad-pitch offline verification is committed; onboard work remains under verification.

One folder per drone, because every IMU, flight controller, camera and mount is its own
piece of hardware: numbers measured on one drone never apply to the other. The two
drones are identical in design, so the list of what to calibrate is the same for both;
this page is that list and where each drone stands on it.

| folder | drone | what is in it |
|---|---|---|
| [`bilbo/`](bilbo/README.md) | Bilbo | six-side accelerometer and its FC install (2026-09-15); 20 min static IMU noise and bias drift (2026-09-16); camera intrinsics; camera lever arm from the CG (2026-09-17) |
| [`frodo/`](frodo/README.md) | Frodo | six-side accelerometer and its FC install, 20 min static IMU noise and bias drift, override mask 15, ANGLE enabled, mount tilt 0° from the physical mount (all 2026-09-16); its own camera intrinsics (2026-09-17); camera lever arm from the CG (2026-09-17, the shared mount) |
| [`gollum/`](gollum/README.md) | Gollum | six-side accelerometer and its FC install, 346 s static IMU noise and bias, its own camera intrinsics, the shared lever arm, FC backups either side of it, override mask 4, ANGLE enabled, failsafe AUTO-LAND (all 2026-09-17); new 2026-09-17, booting Bilbo's SSD, whose calibrations do not apply |

Each folder holds one JSON per session, written by the tool named below, and a README
reading the numbers. The recordings themselves are in the laptop's flight logs,
`~/Documents/AI Grand Prix/flightlogs/<drone>/`. The FC configuration backups that go
with them are in `onboard/fc_config/<drone>/`. Commands for every step: `COMMANDS.md`.

## What every drone needs

**`./cal <drone>` walks rows 1–6, 8, 10 and 10b from the laptop**, archiving what is live
into `<drone>/archive/<date>_before_recal/` first (COMMANDS.md "Recalibrate a drone";
settings in `cal.yaml`). Written 2026-09-21; its FC steps have not been run on a drone yet.

Do them in this order on a new drone: the FC backup first (so anything can be undone),
the IMU before anything that trusts attitude, the camera before any vision run, and the
hover last because it needs the drone flying by hand.

| # | calibration | tool | result goes to | redo when | Bilbo | Frodo | Gollum |
|---|---|---|---|---|---|---|---|
| 1 | FC configuration backup, before changing anything | `~/target/msp/fc_backup.py` (board) | `onboard/fc_config/<drone>/<date>_<why>/` | before every FC change | done 2026-09-15 | done 2026-09-16 | done 2026-09-17 |
| 2 | FC settings the autonomy relies on: `msp_override_channels_mask` (**4** for the throttle-only laws, the gate test included; 15 for all-stick hover/course control), `map AETR1234`, `rc_expo = 0`, MSP OVERRIDE mode on an aux switch, no ANGLE range for `course` (RATE; `course_0185` needs one: `docs/runbooks/calibrate-a-drone.md`, step 2, has every setting and its check); re-dump after | Configurator CLI or `msp/fc_cli.py`; procedure in TODO.md, "Set the MSP override mask to 15" | `onboard/fc_config/<drone>/<date>_msp_override_mask/` | FC reflashed or reset | done 2026-09-16 (mask 4, ANGLE, failsafe AUTO-LAND; its Jetson is gone, the FC is not) | done 2026-09-16 (mask 15); every setting re-read in the 2026-09-19 dump and flown (run 0035) | mask **15** in the 2026-09-18 saved dump; ANGLE enabled; course attempts 0091?0099 recorded in TODO ?7 |
| 3 | Accelerometer, six sides: offsets, scale, misalignment | `~/target/accel_calibrate.py` (board) | `<date>_accel_six_side.json` | FC replaced or remounted | done 2026-09-15 | done 2026-09-16 | done 2026-09-17 |
| 4 | Install the accelerometer offsets as the FC's own zero | `~/target/accel_calibrate.py --apply-to-fc` | `<date>_accel_fc_install.json`, and a new FC backup | after 3 | done 2026-09-15 | done 2026-09-16 (needed finishing by hand); re-verified 2026-09-19: \|a\| 1.001 g, FC attitude = accel tilt to 0.04° | done 2026-09-17 |
| 5 | Accelerometer scale for the estimator (`ESKF15_ACCEL_SCALE`) | the candidate printed by 3 | this drone's README; `autonomy.yaml` `drones.<name>.accel_scale` per drone (`flight_client/params.yaml`'s default is 1,1,1) | after 3 | configured in autonomy.yaml | configured in autonomy.yaml | configured in autonomy.yaml |
| 5b | Initial gyro-bias sigma (`ESKF15_SIGMA_WB0`) | the Allan curve from 6 | this drone's README; `autonomy.yaml` `drones.<name>.sigma_wb0` per drone (`flight_client/params.yaml`'s default is 0.005 rad/s) | after 6 | **0.003 rad/s** | **0.001 rad/s** | **0.0015 rad/s** (from a 346 s run, weaker evidence) |
| 6 | IMU noise and bias drift, long static log | `~/target/sysid_logger.py --no-camera --duration 1200 --name static_level`, then `tools/imu_calibrate.py --long` (laptop) | `<date>_imu_static_20min.json` | FC replaced; one run so far, repeat to see session-to-session spread | one run, 2026-09-16 | one run, 2026-09-16, at `acc_lpf_hz` 10; the FC is at 100 since 2026-09-19 (at rest σ_a 0.028/0.025/0.012 m/s², run 0038), the 20 min owed again | one run, 2026-09-17, 346 s (short; noise looks disturbed, redo at 20 min) |
| 7 | Camera sensor mode actually used (4K scaled or native 1080p) | Argus start-up banner, `v4l2-ctl --list-formats-ext` (board) | this drone's README | camera or JetPack changed | **to do** | mode 1, native 1920x1080 (2026-09-16) | mode 1, native 1920x1080 (2026-09-17) |
| 8 | Camera intrinsics: focal lengths, principal point, distortion | record the ChArUco board with the logger, then `tools/survey/calibrate_camera.py --drone <drone> --video camera.mkv` (laptop) | `camera_intrinsics.json` (loaded by `flight_client/camera_model.py` for that drone) | camera, lens, focus or sensor mode changed | done (sensor mode unverified) | done 2026-09-17, its own camera (commit `2688eb7`; which run is not recorded) | done 2026-09-17, its own camera (run 0050, 337 frames, 0.49 px) |
| 9 | Camera mount tilt (positive = camera up) | `tools/survey/camera_tilt_survey.py` on the ChArUco board at known angles, or `tools/replay/pnp_audit.py` on a logged walk past gates (fits it from the poses) | `camera_tilt_deg` in `camera_intrinsics.json` (`--camera-tilt`) | camera remounted or crashed | **−3.0° ± 0.5°** (2026-09-17, flights 0044/0045: the height difference of two gates in one frame against their range difference, `tools/replay/map_adjust.py`; the mount read 0 and the vanishing point +2.95°, so the sign is the flight's and the conflict is open) | **0.0°**, set from the physical mount 2026-09-16 (evening); **measure it from the first flight past two gates** (`map_adjust.py`; Bilbo's mount read 0 and flew at −3°). An 8.0° vanishing-point measurement earlier that day disagrees and is unexplained; see `frodo/README.md`. Mount looked at 2026-09-19 (one frame: the far floor line at the image's vertical centre, so ~0°, not drooped) | **−2.2°** (2026-09-18, flights 0077/0078: same-frame pairs −2.22/−2.20° with the FC attitude fused, the audit's normal check −2.13°, the pad geometry −2.8°). **The mount then drooped to about −16°** before the walks 0079/0080 (METHOD §4.3 "sixth replay"): re-measure after every handling, and look at the view before arming |
| 10 | Camera lever arm from the CG: the image sensor's position in the body frame (x fwd, y right, z down, m) | tape measure | `camera_offset_body_m` in `camera_intrinsics.json`, next to the tilt (loaded by `camera_model.py`; the `VIS_CAM_OFFSET_M` key of `flight_client/params.yaml`, or a run yaml's `params:`, beats the file for an A/B), and this drone's README | camera or battery position changed | **(0.12, 0.02, 0.013) m**, 2026-09-17 | **(0.12, 0.02, 0.013) m**, 2026-09-17 — the one measurement, taken as the same on every airframe | **(0.12, 0.02, 0.013) m**, entered 2026-09-17, the same as Frodo's; not measured here |
| 10b | Pad camera height: the lens centre above the floor with the drone resting on the pad (on its pool noodles), for the pad pitch (METHOD §5.4) | tape measure | `pad_camera_height_m` in `camera_intrinsics.json` (loaded as `camera_model.PAD_CAMERA_HEIGHT_M`) | the noodles, legs or camera changed | — (no Jetson) | **0.085 m** (85 mm) on its new landing gear, 2026-09-20; was 0.1048 m (4 1/8 in) on the noodles, 2026-09-19 | **0.085 m** on the same landing gear as Frodo, 2026-09-21; was 0.1032 m (4 1/16 in) on the noodles, 2026-09-19 |
| 11 | Camera exposure and analog gain, pinned for flight (the profile itself — pinned exposure, floating gain, anti-banding, TNR and edge enhancement off — is in place since 2026-09-17, METHOD §5.2) | `~/target/show-camera.py --flight`, then `--flight --exposure-time N N` shorter until the gate edges go; no `--ae-lock` (it freezes the gain) | this drone's README; `camera.argus_props` in `onboard/sysid_logger.yaml` is shared (2 ms, gain 1–16 as the starting point), a per-drone difference goes in `autonomy.yaml`'s `camera:` override | lighting of the venue changes | **to do** (values) | **to do** (values) | **to do** (values) |
| 12 | Camera timing: whether the frame stamp is start or end of exposure, capture-to-arrival latency, camera–IMU offset | `~/target/frame-timestamps.py`, logged runs | this drone's README | camera, exposure (11) or pipeline changed | **to do** | **to do** | **to do** |
| 13 | Command-to-response latency (MSP RC to FC echo, to motors, to gyro) | `msp_rc.py` steps with the logger on `all-streams.yaml`, props off | one measurement for the fleet | FC, ESCs or RC rate changed | **to do**, fleet-wide | ← | ← |
| 14 | Hover throttle and thrust map | logged hovers/climbs | `onboard/autonomy.yaml` | props, motors, battery or mass changed | historical fleet guess 0.25; Jetson retired | **0.21** configured; 0.211 measured at 23.6 V, run 0035 | **0.236 at 23.2 V loaded**, run 0090; voltage compensated |

**Thrust and command latency were taken to be fleet-wide** (decision 2026-09-17): the
airframes are built alike, so items 13 and 14 were to be measured once for all of them.
`onboard/autonomy.yaml` `defaults:` still carries `hover_throttle: 0.25` and
`liftoff_throttle: 0.18` — Bilbo's numbers from the 2026-09-16 ramp runs, the pilot's read
of a free hover. **Frodo's measured 0.22 says the guess was 0.03 high (+30 % thrust) on an
airframe built alike**, so the per-drone entry now wins for Frodo and the others should be
read from their own first liftoff the same way (`GATE_HOLD_FLIGHT.md` §7b).

**Two settings are per-drone**, set in `onboard/autonomy.yaml` under `drones.<name>:` and passed to the estimator by
`start_sequence.py` (`--accel-scale`, `--sigma-wb0`); no environment variable is read anywhere (`CONTRIBUTING.md`). They have
to be set for whichever drone is flying — see that drone's README for the values and the
reasoning:

| | Frodo | Bilbo | Gollum | module default |
|---|---|---|---|---|
| `ESKF15_ACCEL_SCALE` (2026-09-21 for Frodo and Gollum, `./cal`) | 0.99396, 0.99662, 1.00218 | 0.9969, 0.9995, 1.0006 | 0.99535, 0.99652, 1.00167 | 1, 1, 1 |
| `ESKF15_SIGMA_WB0` (rad/s), applied by autonomy.yaml | 0.001 | 0.003 | unset: 0.005 fallback | 0.005 |

Not per-drone files, but per-drone facts to keep in mind:

- **Body-to-IMU mount rotation** (`R_mount`) is re-estimated at every start from at-rest
  gravity, so it needs no file, but the drone must start on a level surface or the slope
  is absorbed as mount rotation (METHOD §4.2, "Mount calibration").
- **Gyro bias** is seeded from a still span at each start; 6 only says how big and how
  fast-moving it is on that drone.
- **The IMU is at the CG by decision (2026-09-17)**, not by measurement: the estimator's
  position is the IMU's, the camera lever arm (10) is measured from the CG, and the two
  are the same point; no centripetal term is compensated (METHOD §4.2, §5.2
  "Extrinsics"). Likewise the camera's sensor-to-lens offset (a few mm) is neglected.

Not per-drone at all, but measured and belonging with the rest:

- **Gate dimensions** (tape measure, 2026-09-16): the opening is **59 in = 1.49860 m**
  and the outer border **106.25 in = 2.69875 m**, ratio 1.8008. `gate_detector.py:166-169`
  was set from these the same day; the sim's 2.72/1.50 read the outer +0.79 % large
  and the opening +0.09 %.
  These are course furniture, the same for both drones (TODO §6, "Gate size").

When a row is done, record the numbers in that drone's README with the date and the run
they came from, update its column here, and commit the JSON with it.
