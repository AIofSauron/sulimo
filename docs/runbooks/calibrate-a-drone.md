# Calibrate a drone

What every airframe needs measured before it flies autonomously, in the order to do it, where each
result goes and what reads it at run time. The source of this page is `calibration/README.md`
(the fleet checklist, rows 1-14) and the per-drone READMEs; each drone's record is on its page:
[Gollum](../drones/gollum.md), [Gimli](../drones/gimli.md), [Frodo](../drones/frodo.md), [Bilbo](../drones/bilbo.md).

Every IMU, FC, camera and mount is its own piece of hardware: **numbers measured on one drone
never apply to another**, even on an identical airframe (Gollum booted Bilbo's SSD and
re-measured everything, 2026-09-17).

!!! note "The toolchain is in this repository again (2026-12-07)"
    `./cal DRONE` (`tools/calibrate_drone.py`, settings in `calibration/cal.yaml`) and the tools it drives are back,
    brought in **at the revision they were used at the physical qualifier**: `AIGP-Physical-Qualifier`
    `918bc2466351080286de69ec68e838ca13125299`, the tree Gollum 0185 flew
    ([Provenance](../history/provenance.md)). `onboard/accel_calibrate.py` (six-side accelerometer),
    `tools/imu_calibrate.py` (Allan analysis), `tools/survey/calibrate_camera.py` (ChArUco intrinsics),
    `tools/survey/camera_tilt_survey.py`, `tools/survey/camera_mount_imu.py`, and for rows 11-13
    `onboard/show-camera.py`, `onboard/frame-timestamps.py`, `onboard/override_check.py` and
    `onboard/all-streams.yaml`.

    Every file is byte-identical to that commit except **three environment reads this repository does not allow**
    (`CONTRIBUTING.md`): `./cal` resolves its Python from `--python` and `local.yaml` instead of `PYTHON` / `LOCALAPPDATA`;
    `calibrate_drone.py` takes the flight logs from `--flightlogs` or `local.yaml`'s `flightlogs:` instead of
    `AIGP_FLIGHTLOGS` (it no longer falls back to a guessed path: with neither it says so and stops); and
    `camera_mount_imu.py` requires `--drone` instead of defaulting to `AIGP_DRONE`. Two doc links that pointed at
    pages left behind now point here.

    **Still absent: `tools/replay/map_adjust.py`**, row 9's alternative (fitting the mount tilt from a logged walk
    past gates). It needs the offline replay chain `replay_vision` + `replay_imu` + `camera_stamps`, none of which is
    in this tree. Row 9's primary tool, `camera_tilt_survey.py`, is here and needs nothing extra, and the pad measures
    the tilt at every start.

    `calibrate_camera.py` and `camera_tilt_survey.py` need **OpenCV 4.7 or later** (`cv2.aruco.CharucoBoard`); WSL's
    4.5.4 is too old, so run them with the Windows `aigp` Python. `test_camera_tilt_survey.py` says so and skips
    there; `test_camera_mount_imu.py` runs either side.

## What reads the results at run time

| Result | Lives in | Read by |
|---|---|---|
| accelerometer offsets | the FC itself (`acc_calibration`) | Betaflight |
| accelerometer scale | `onboard/autonomy.yaml` `drones.<name>.accel_scale` | `start_sequence.py --accel-scale` into the ESKF |
| gyro-bias prior | `onboard/autonomy.yaml` `drones.<name>.sigma_wb0` | `start_sequence.py --sigma-wb0` (0.005 rad/s when unset) |
| hover throttle and its battery reference | `onboard/autonomy.yaml` `hover_throttle`, `hover_v_ref`, `hover_v_exp` | the altitude loop ([Control](../architecture/control.md)) |
| camera intrinsics, mount tilt, lever arm, pad camera height | `calibration/<drone>/camera_intrinsics.json` (`camera_matrix`, `distortion_coefficients`, `image_width`/`height`, `camera_tilt_deg`, `camera_offset_body_m`, `pad_camera_height_m`) | `flight_client/camera_model.py`, pushed to `~/calibration/<drone>/` by `sync-drone.sh push` |
| FC configuration | `onboard/fc_config/<drone>/<date>_<n>_<why>/dump_all.txt` | PREFLIGHT's override-mask check (the dump the run names, `fc_dump:`, else the drone's only one; two and none named is refused) |

Only the camera file is read from `calibration/` at run time. The JSONs from the IMU sessions
(`<date>_accel_six_side.json`, `<date>_imu_static_*.json`, `<date>_accel_fc_install.json`) are
the measurement record behind the numbers in `autonomy.yaml`.

## The order

FC backup first (so anything can be undone), the IMU before anything that trusts attitude, the
camera before any vision run, the hover last because it needs the drone flying by hand.

### 1. Back up the FC (before every FC change)

On the board, props off, nothing else on the MSP port:

```
~/target/msp/fc_backup.py                  # -> ~/flightlogs/NNNN_fc_backup/
```

It writes `version.txt`, `status.txt`, `get_acc_calibration.txt`, `diff_all.txt` (paste into the
Betaflight CLI to restore; it ends with `save`) and `dump_all.txt`. The FC reboots when the CLI
is left (~3 s). Copy the folder into `onboard/fc_config/<drone>/<date>_<n>_<why>/` and commit it.

### 2. The FC settings the autonomy relies on

**The standard is RATE only: no ANGLE range at all** (`aux 5` empty, as on Gimli: `calibration/gimli/README.md`).
The transmitter has two switches, ARM (AUX1) and MSP OVERRIDE (AUX5), so there is none left to turn ANGLE on and off with.
`course_0185` (ANGLE) therefore needs `aux 5 1 4 900 2100 0 0` added in the Betaflight CLI **and a new dump**, and `course` needs it
removed and dumped again: no switch changes between the two.

Set each line below on a new FC and see that its check passes. Gimli's, on Gollum's firmware build, came with the mask at 11, MSP at 115200
and `serial_update_rate_hz` at 100; stock Betaflight differs in more (`rates_type` is `ACTUAL`). **The last four have no check that stops a
flight**, so read them in the dump:

| Setting (CLI) | Value | What checks it |
|---|---|---|
| `msp_override_channels_mask` | **15**: all four sticks (the bits are the receiver channels AETR, so 4 is throttle only and 8 is yaw) | PREFLIGHT "override mask and switches" and the day-one preflight, both on the saved dump |
| `aux` | ARM on AUX1 (`aux 0 0 0 1600 2100 0 0`), MSP OVERRIDE on AUX5 (`aux 4 50 4 1700 2100 0 0`) | the same |
| `aux 5` | empty (`aux 5 0 0 900 900 0 0`): no ANGLE, no HORIZON | PREFLIGHT "ACRO (no ANGLE/HORIZON)" on the FC; the day-one preflight's "identity: FC in RATE" on the dump |
| `profile` | 2 (the Configurator's 3) | PREFLIGHT "PID profile" on the FC; a drone tuned on another sets `drones.<name>.pid_profile` |
| `rates_type` | `BETAFLIGHT`; `roll_expo`, `pitch_expo` and `yaw_expo` 0 | PREFLIGHT "rate curves" on the FC, the type only: it reads the curve, expo included, and does not ask for 0 |
| `map` | `AETR1234` | PREFLIGHT "receiver map" on the FC |
| `serial` | MSP at 460800 on the UART wired to the Jetson (`serial 1 1 460800 57600 0 115200`) | no check of its own: at another baud the FC does not answer, and PREFLIGHT's "MSP link" and the day-one preflight's "fc / serial" FAIL |
| `dshot_bidir` | `ON` | `manual_flight.py` only (its `esc` stream FAILs) |
| `serial_update_rate_hz` | 2000 | **none.** PREFLIGHT's "IMU at rest" prints the IMU's rate and accepts 40 Hz: it should say about 200 |
| `acc_lpf_hz` | 25 | `fc_race_setup.py` and `preflight_day_one.py` (`identity: FC race setup`); validated vibration/latency sweet spot from Gimli hover FFT |
| `runaway_takeoff_prevention` | `OFF` | the day-one preflight (`identity: runaway_takeoff`, `fc / serial`) on every drone, and PREFLIGHT on SO(3)/Split-S runs. Smooth autonomous hover never deactivates Betaflight anti-taz, which can self-disarm in mid-air on aggressive launches/Split-S (Gimli `0068_auto`) |
| `small_angle` | 180 | **none.** At a lower value the FC itself refuses to arm when tilted past it, the arming blocker `ANGLE` |

To flash and verify the full canonical racing FC baseline on any board in one command (battery in, props OFF, disarmed; never touches per-drone `acc_calibration` or `rc_smoothing`):

```
python3 ~/target/msp/fc_race_setup.py --apply --date YYYY-MM-DD             # flashes mask=15, runaway_takeoff=OFF, acc_lpf_hz=25, 1000 deg/s rates, then dumps & verifies
python3 onboard/msp/fc_race_setup.py --check-fleet                          # laptop offline audit of every drone under onboard/fc_config/
```

The mask alone, with the dump PREFLIGHT needs (`./cal DRONE` runs the same after a recalibration and copies the dump to the laptop):

```
python3 ~/target/msp/fc_override_mask.py 15 --date YYYY-MM-DD --why NOTE     # sets the mask if needed, then dumps the FC
```

By hand, copy the new `~/target/fc_config/DRONE/<folder>/` into `onboard/fc_config/DRONE/` on the laptop and commit it
([Deploy and fly](deploy-and-fly.md), section 2).

or on the board `~/target/msp/fc_override_mask.py 15 --date $(date -u +%F) --why all_sticks`.
Re-dump after **every** FC configuration change: the mask and the switches are judged on the dump, never on the FC. With an older
dump still in the folder, name the new one (`fc_dump:` in the run file) or move the old one to `calibration/<drone>/archive/`.

!!! danger "Never the CLI from boot"
    Leaving the Betaflight CLI reboots the FC, and on Bilbo a CLI reboot left the FC silent on
    the UART until a power cycle (2026-09-16). That is why `--mask-check cli` is never the
    default and every tool here that uses the CLI says the FC will reboot.

### 3. Accelerometer, six sides

Offsets, scale and misalignment, from the drone held still on each of its six sides. Tool:
`onboard/accel_calibrate.py` on the board (`./cal` runs it with `accel_samples` 5000
from `cal.yaml`, because 750 samples at the ~665 Hz tick let a still-settling drone through,
Frodo 2026-09-21). Result: `calibration/<drone>/<date>_accel_six_side.json`. Redo when the FC is
replaced or remounted.

### 4. Install the offsets on the FC

`accel_calibrate.py --apply-to-fc`: the fitted offsets become Betaflight's `acc_calibration`
(4.0 FC raw units per MSP count, `cal.yaml`), read back, recorded in
`<date>_accel_fc_install.json`; then a new FC backup. Check: at rest, \|a\| within 0.005 g of 1 g.

### 5. Accelerometer scale for the estimator

`autonomy.yaml` `drones.<name>.accel_scale` is a **gain the filter multiplies by**: true / measured,
**1 / the scale of step 3** (which is measured / true). An axis that reads 1.02 g at 1 g gets 0.98.
`./cal` writes it, and `accel_calibrate.py` and `imu_calibrate.py` print it, already inverted. Until
2026-12-07 the fit itself was written, which doubled each error; the three drones' values were
inverted then. Frodo keeps its 2026-09-16 fit over the one of 2026-09-21 (owner, 2026-09-21).

### 6. IMU noise and bias drift: a long static log

The drone level and untouched on a table, from this repository:

```
~/target/sysid_logger.py --no-camera --duration 1200 --name static_level --tick-hz 2000
```

then `tools/imu_calibrate.py --long` on the laptop for the noise densities and
the Allan curve. **20 minutes**: `./cal`'s 180 s is enough for the noise figures and the at-rest
bias, not for the long-tau Allan term `sigma_wb0` is set from, so `./cal` never proposes one.
Result: `<date>_imu_static_20min.json`; `sigma_wb0` (row 5b) into `autonomy.yaml`. Gollum's only
static log is 346 s, so its `sigma_wb0` is unset (the 0.005 rad/s default).

### 7. Camera sensor mode

Native 1920x1080 (mode 1) on Frodo and Gollum, from the Argus start-up banner and `v4l2-ctl
--list-formats-ext`. Recorded in the drone's README. Nothing in the code pins the mode: Argus picks it. On every new board read
`Camera mode` in the banner (any camera run prints it) and look it up in the list printed above it. If it is not the 1920x1080 one,
pin it for that drone with `sensor-mode=N` in `camera.argus_props`.

### 8. Camera intrinsics

`./cal` runs this step live, on the laptop, streaming the drone's camera over SSH
(`calibrate_camera.py --remote-host HOST`): no recording, no transfer. Move the ChArUco board
through many angles and distances, reaching every corner of the frame, slow enough not to blur.
Frames are captured automatically whenever the board is detected well enough; the best up to
`cal.yaml`'s `charuco_max_frames` (400, by Laplacian focus score) are kept — move the board
continuously, since holding one pose just lets sharper views of that same pose replace each
other (a narrow, low-diversity set of views put Gollum's focal length 2 % off once, on the
script's old fixed-count default). The on-screen status turns green once there are enough views;
press **Esc** to stop and calibrate, or **Z** to cancel. It writes a **candidate**
(`<date>_camera_intrinsics_candidate.json`); if it goes live, copy `camera_tilt_deg`,
`pad_camera_height_m` and `camera_offset_body_m` across from the old file into it, and archive the
old one under `<drone>/archive/<date>_before_recal/`. A focal length change over 1 % is worth a
second look (`cal.yaml` `expect:`). Gollum: 0.49 px over 337 frames (run 0050, 2026-09-17). The
file is at 1920x1080; the detector scales it to the 960 px tap (`DET_CALIB_FRAME_W`), fx ~634 px
there.

Run the same tool by hand the same way, needing only OpenCV 4.7+ (`cv2.aruco.CharucoBoard`) and
a GUI-capable build (`cv2.getBuildInformation()`'s `GUI:` line must not say `NONE`) on whichever
machine shows the window:

```
python tools/survey/calibrate_camera.py --drone frodo --remote-host frodo-wifi
```

The remote host needs `gst-launch-1.0`, Argus, and the camera setup from `onboard/provision.sh`.
The command may prompt for the SSH password. On a Jetson with a local display, `--drone-camera`
shows the same live window directly through Argus instead of over SSH. `--camera-source` can
select a local webcam/device or a GStreamer pipeline (`gst:PIPELINE`) for another local stream.
`--video camera.mkv` or `--images-dir DIR` calibrate from an already-recorded video or a folder of
saved images instead of a live feed, unchanged, with `--frame-step`/`--max-frames` sampling the
video — `./cal` itself no longer uses either.

### 9. Camera mount tilt (positive = camera up)

`camera_tilt_deg` in `camera_intrinsics.json`, the fallback when the pad cannot measure it. Since
the pad pitch (`--camera-pitch pad`, the default with the camera) the pitch is measured on the
pad from gate 1 at every start, armed at idle before the ramp, and the takeoff is refused when it is more than
`--pad-pitch-max-deg` (10) from the mount's own tilt, `--pad-pitch-mount-deg` (default: the run file's
`camera_tilt_planned_deg`, else 0). Gollum's file says -2.2 deg (2026-09-18, flights 0077/0078); the pad
measured +3.47 deg on 2026-09-22. **Mounts droop:** Gollum's went to about -16 deg before the
walks 0079/0080. Re-measure after every handling or crash, and look at the view before arming.

**se3's heading is planned for one camera tilt** (`tools/traj/yaw_se3.py --objective find`: it keeps the gaps with no gate the
detector can find short for a camera at that tilt; `tools/traj/vis_gaps.py` predicts them, [tuning](../configuration/tuning.md#the-heading-tables-gaps)). There is a table per tilt, 0 to 45 deg in 5s (`courses/pq1/traj_loop21_yaw_tiltNN.csv`, same
positions and speeds, only psi / psi_d / psi_dd differ; `traj_loop21_yaw_tilts.json` lists them with the share of the course each
covers and its predicted gaps). The run file names the tilt it is planned for, and that picks the table:

```
camera_tilt_planned_deg: 25        # runs/course.yaml (owner, 2026-11-21); with course_se3_table too, the two must agree
```

Startup refuses a tilt with no table, a run file that names a tilt and a table planned for another, and (2026-12-08) a
`DET_CAMERA_TILT_DEG` (what the detectors are told) more than `--pad-tilt-tol-deg` from the planned tilt. The pad measures the
tilt at every start (`--camera-pitch pad`) and **refuses the takeoff when it differs from the planned tilt by more than
`--pad-tilt-tol-deg` (4 in `runs/course.yaml`; 2.5, half the step between tables, where nothing sets it)**, in addition to the 10 deg flop bar above (measured about the planned tilt, so a camera mounted at the planned tilt passes both); the refusal prints the
measured and planned tilts and the table that fits the measured one (set that tilt in the run file and re-run), or that no table is
planned within that limit of it. **The pad measures only within 15 deg of the tilt the detectors are told** (`DET_CAMERA_TILT_DEG`, the
run file's): a camera further off than that reads at the edge of the search, a number that is not its tilt (0185, camera +1.3 deg,
told +25: read +10.1; told 0, 10 or 15: +1.18 every time). Then the refusal names no table and says so: set the run file's tilt to
the mount as built and measure again. Nothing estimates
the tilt in flight and nothing writes the FC or the mount: step the mount, set the number in the run file, fly.

**The tables are provisional**: the simulator's dynamics are extrapolated at high speed and are refitted from real fast flights on
site. Regenerating is one command, downstream of the plant file (refit with `tools/sysid/*`, put the numbers in
`tools/ros2/plant/gollum_plant.yaml`, then):

```
python3 tools/traj/make_tilt_tables.py            # plant drag -> keyframes -> gen_traj -> yaw_se3 per tilt -> manifest (~3 min)
```

(`--gen-args "--tilt-deg 55"` for another trajectory tilt limit, `--tilts 0:45:5`, `--drag` to override the plant file's. The tables
committed on 2026-11-21 and 2026-11-22 were made with `--drag 0.243 0.243 0`, the drag the simulator flew on 11-11; the plant
file's current 0.255 gives a slightly different one. Since 2026-11-22 the course has a straight 3.5 m run-in to 9t and the half
loop's knot 3 m past it; `--kf-args "" --via-edit --yaw-args "--objective view"` makes the 2026-11-21 tables byte for byte.) Commit the tables and the manifest together: the preflight (check 10) and the run's
`resolved_run.json` record the table's hash.

### 10. Camera lever arm

The image sensor's position from the CG in the body frame (x forward, y right, z down), by tape:
`camera_offset_body_m` (0.12, 0.02, 0.013) m, measured once on 2026-09-17 and taken as the same
on every airframe. The `VIS_CAM_OFFSET_M` key of `flight_client/params.yaml`, or a run yaml's `params:`,
beats the file for an A/B. The IMU is at the CG by decision
(2026-09-17), not by measurement.

### 10b. Pad camera height

The lens centre above the floor with the drone on the pad: `pad_camera_height_m`, 0.085 m on the
current landing gear (Frodo 2026-09-20, Gollum 2026-09-21; ~0.103 m on the old pool noodles).
Without it PREFLIGHT's `pad camera height` check fails whenever the pitch is measured on the pad.
Redo when the legs, the noodles or the camera change.

### 11-13. Exposure, camera timing, command latency

Still **to do** per drone in `calibration/README.md`. The flight exposure profile (pinned short
exposure, floating gain, anti-banding, TNR and edge enhancement off) is shared in
`onboard/sysid_logger.yaml` `camera.argus_props`, overridable per drone in `autonomy.yaml`
`camera:`. The camera-to-IMU time offset is measured fleet-wide: `cam_dt_ms` -22
([Decision log](../history/decisions.md), 2026-09-19).

### 14. Hover throttle

From logged hovers: the throttle against the vertical acceleration, through the quadratic
thrust map, at a known loaded voltage. `hover_throttle` and `hover_v_ref` into the drone's
`autonomy.yaml` entry; the altitude gains follow from it ([Control](../architecture/control.md)).
Set it a shade low: a P term lifts the last centimetres, while a high value is a drone that
cannot come down (Frodo 0023 rocketed to 2.3 m at 0.27, 2026-09-18). Redo when props, motors,
battery, landing gear or mass change.

## After a row is done

Record the numbers in the drone's README with the date and the run they came from, update its
column in `calibration/README.md`, commit the JSON with it, and push (`sync-drone.sh push` sends
`calibration/<drone>/` and `onboard/autonomy.yaml`). Then `python3 -s tools/ros2/bundle.py --run FILE --print` for the run file
that will fly: the dump and the resolved `accel_scale` / `sigma_wb0` / `hover_throttle` are in what it prints.
