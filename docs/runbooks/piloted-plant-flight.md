# Piloted plant flight: a pro pilot flies fast, the plant is checked

The simulator's plant is extrapolated above about 4 m/s ([After each fast flight](after-each-fast-flight.md)). The quickest way to
cover the speeds and tilts it needs is a pilot on the sticks, recorded by ONE command, `onboard/manual_flight.py` (the flown PQ1 logger `sysid_logger.py` underneath), which is read-only to the FC (MSP
polls only, never `MSP_SET_RAW_RC`). Such a run has no estimator, so its velocity is made afterwards, offline, by the flight's own C++
graph replaying the run's camera and FC records (`tools/sysid/piloted_velocity.py`). Nothing here writes an FC setting, the plant file
or a simulator default.

## 1. Before the flight

- The battery **full**, the pack on the drone it will fly. The flash blackbox **erased** (section 5; the recorder's checks say
  how full it is).
- The drone **on the start pad, in the start box, facing the course the way the run profile says** (`runs/course.yaml`'s spawn yaw),
  **gate 1 in clear view**. The replay takes its course pose from there, as a flight does: the start box is the map's origin and the
  first clean sightings of gate 1 give the start pose and the camera's pitch.
- The camera mounted at the tilt of the run file: the manual flight has its own committed run file, **`runs/planned/manual.yaml`
  (camera 0 deg up, the likely day-one mount)**, which the bare command uses. For another mount, a run file for it is committed first
  (copy `manual.yaml` to `runs/planned/manual_tiltNN.yaml`: `camera_tilt_planned_deg`, its heading table
  `courses/pq1/traj_loop21_yaw_tiltNN.csv` and `DET_CAMERA_TILT_DEG`), pushed with `./sync-drone.sh gollum push`, and named with
  `--run runs/planned/manual_tiltNN.yaml`. There is no tilt flag: the run file is the one source, and the replay reads the tilt
  from the recorded `meta.yaml`.

## 2. The recorder: one command

On the board (`./sync-drone.sh gollum push` puts `onboard/` in `~/target`), the drone on the pad, the pilot holding the radio:

```
python3 ~/target/manual_flight.py                                            # Gollum
python3 ~/target/manual_flight.py --run runs/planned/manual_gimli.yaml       # Gimli
```

Nothing to set (Neel 2026-11-25: "one command ... for manual flying that records everything that it needs"). It runs its checks,
each printed `PASS` / `WARN` / `FAIL` with what to do, and a `FAIL` stops it before anything is recorded:

- nothing else holds the MSP port or the camera: no ROS 2 graph (`ros2 launch`, any `aigp_nodes` executable), no `start_sequence.py`,
  no other recorder, no camera viewer, the services `sysid-logger` and `aigp-autonomy` not active, the port open in no other process;
- the flight's camera settings resolve from `runs/planned/ml_gsc_course.yaml` (below);
- the disk holds at least 30 min of recording;
- the FC answers (its identity is printed) and is **disarmed**; the blackbox flash's fill (a `WARN` when it was not erased);
- every stream replies (imu, attitude, rc, motor, status, esc, battery, altitude; a stream the FC rejects is a `FAIL`: esc needs
  bidirectional DShot, which is on on Gollum);
- camera frames arrive at the configured rate.

Then it prints `RECORDING READY -- arm when ready; Ctrl-C to stop`, and from then on every flight is its own folder,
`~/flightlogs/NNNN_manual/`, from the arm to 1.5 s after the disarm, with the **10 s before the arm** in front (the still seconds
on the pad the velocity seed needs; the video from the keyframe before, so 10-11 s). It keeps going across packs until Ctrl-C;
after each disarm it prints that flight's duration, frames, achieved rate per stream, dropped records and folder, and the blackbox
flash's fill. `--check` runs the checks only (props off, any time). `--name NAME` changes the folder suffix.

What it records, always (`onboard/sysid_logger.yaml`, whose built-in defaults are the same; the rates and why are written there):
every MSP stream the airframe has, sharing the FC's ~100 replies per second: rc (the sticks) 20, attitude 10, motor 5, status 5,
esc (bidirectional-DShot RPM) 5, battery 5, altitude (baro) 2 Hz, and the IMU every tick left (~44 Hz). No GPS (none on Gollum).
The kHz gyro, motor and RPM record is Betaflight's blackbox (section 5). A second MSP UART wired to the Jetson would double the
MSP budget: a hardware option only. Each folder also holds `camera.mkv`, `meta.yaml` (the FC's identity and its configuration as
MSP reads it: PIDs, rates, filters, modes, ports, battery, blackbox and loop settings; the settings used; and `recording`: this
command's settings, the run file (path, sha256, content, layers), the camera and where it came from, the drone's name, the tilt, the checks, the board's power mode, clocks and
temperatures, the code's commit), `code/` (the recorder's own sources that ran, with sha256s), `fc_dump_saved/` (the committed
Betaflight dump the run file names: the saved record, not read from the FC now), `camera_intrinsics.json`, `summary.md`,
`blackbox_pairing.md` and `resolved_run.json` (the run file resolved as a flight launch's is). It is read-only to the FC (MSP requests only, never `MSP_SET_RAW_RC`, never a setting, an erase or an
arm; `onboard/test_manual_flight.py` holds every command it sends to that).

The camera is the flight's, not a recorder profile of its own: `manual_flight.yaml`'s `run_file` (`runs/planned/manual.yaml`, which is
`ml_gsc_course.yaml` with the camera at 0 deg; `--run FILE` for another) is resolved by the flight's own parser and `sysid_logger.flight_camera`, the same function `tools/ros2/bundle.py` takes the ROS 2
graph's `vision.camera` from. Today that is 1920x1080 at 30 fps, 8000 kbit/s H.264, exposure pinned at 2 ms with the gain
floating 1-16 (`sysid_logger.yaml` `camera:`; nothing in `autonomy.yaml` or the run file overrides it), so the replay sees the
frames a flight would.

## 3. What the pilot flies

What `plant_compare.py` counts as ENOUGH (its `MISSING:` list says what a flight lacked):

1. **10 s still on the pad, armed, motors at idle**, before the takeoff (the replay's seed and the pad pitch). Gates in the camera's
   view for as much of the flight as possible: the velocity is only trusted within 0.5 s of a gate fix.
2. **Speed to 10 m/s and above**, in straight runs long enough to settle (several seconds above 6 m/s for the drag).
3. **Tilt 30 deg and more**, held, not only flicked through.
4. **Hard accelerations, hard brakes and hard turns at speed**, each several times.
5. **The whole battery**: keep flying (with landings for breath if needed, one run per pack) down to the team's landing voltage, so the
   voltage range covers full to empty.
6. The flight mode the FC is set to for the autonomous flight (`plant_compare` reads the mode from the log; `--mode` overrides it).

## 4. After the flight

```
./sync-drone.sh gollum pull                                                       # the run to the laptop, video included
python3 -s tools/sysid/piloted_velocity.py RUN                                    # replay, track, then plant_compare
```

`RUN` is the pulled `NNNN_manual` folder. It needs ROS 2 Humble and this checkout's built `ros2_ws` (the board, or WSL / a laptop
with them); `--detector-mode ml_gsc` (the default, the flight's) needs the models and engines ([Get the models](get-the-models.md)),
`--detector-mode v3` needs none. The camera tilt is read from the run's `meta.yaml` (the run file's, 0 deg for `manual.yaml`);
`--camera-tilt-deg T` only to override it (a tilt must have a heading table: 0-45 in 5s). The replay runs in real time. Output in `RUN/vision_replay/` (`--out DIR` elsewhere):

- `replay_vision_track.csv`: t_mono_s on the recording's clock, position, velocity, attitude, the filter's own `sig_p` / `sig_v`,
  `fix_age_s` since the last accepted ranged gate fix (empty before the first). Nothing is filled in or smoothed: away from the gates
  the velocity is the IMU's integral and `fix_age_s` says so.
- `piloted_velocity.txt` / `.json`: fixes per second, the longest gap between fixes, trusted seconds, speed p50 / p95 / max, sigma
  p50 / p95, and the replay's events: the seed, the pad pitch, the start pose (one the flight would have refused is said, and the
  replay goes on with it), the liftoff (with no gate 1 sighting before it the fusion starts LOST and the relocaliser places it).
- `plant_compare/`: the plant check of [After each fast flight](after-each-fast-flight.md), with the track as the velocity (trusted =
  `fix_age_s <= 0.5` and `sig_p <= 0.5`). Again by hand: `python3 tools/sysid/plant_compare.py RUN --track RUN/vision_replay/replay_vision_track.csv`.

The drag is `plant_compare`'s `d`. `tools/sysid/fit_drag` cannot take a piloted run (it needs the stack's `est.csv` and `cmd.csv`
phases); the other fits read the FC records as before.

## 5. The Betaflight blackbox (team action, on the FC)

The tools never write an FC setting; this is the team's, in Betaflight Configurator. Gollum (BF 4.4.3, `onboard/fc_config/gollum/`)
logs to its 16 MB SPI flash (`blackbox_device SPIFLASH`, W25Q128; the SD card failed), at `blackbox_sample_rate 1/2` of the 4 kHz PID
loop (2 kHz), every field but GPS, with bidirectional DShot on (the RPM fields). Rough capacity, to be checked on the first log (its
size over its length): **about 2-3 min at 2 kHz, 4-6 min at 1 kHz (1/4), 8-12 min at 500 Hz (1/8)**. A full flash stops logging, so
**erase the flash before every pack** (Configurator's Blackbox tab, or `flash_erase` in the CLI), and if a pack lasts longer than the
flash, the team may lower the rate. Download with Configurator and read in Blackbox Explorer. Each run's `blackbox_pairing.md` says how
gives the run's arm and disarm moments; read the same two in Blackbox Explorer and
`python3 onboard/pair_blackbox.py RUN --blackbox-arm-us A --blackbox-disarm-us D [--bbl FLIGHT.bbl]` writes the clock map
(`RUN/blackbox_alignment.json`).

**No fit tool reads a blackbox log**: `plant_compare`, `fit_drag`, `fit_hover` and `fit_attitude` read the MSP records. The blackbox is
the PID-rate record of gyro, setpoint and motors for looking at by hand.

## Checked on (2026-11-25)

The recorder: `onboard/test_manual_flight.py` runs the command against the fake Betaflight (`onboard/fake_betaflight.py`, one
reply per 10 ms tick like the FC) with a 1920x1080 test pattern through the real GStreamer path: every check PASS, two flights as two
folders with their pre-roll, every stream, the video, `meta.yaml`'s `recording`, `code/`, `fc_dump_saved/`; every MSP command sent is
a GET; each check fails plainly with nothing recorded (port held, FC silent, FC armed, esc rejected, the sequence running). The
defaults' achieved rates there, 20 s: imu 43.9, rc 20.0, attitude 10.1, motor 5.0, status 5.0, esc 5.0, battery 5.0, altitude 2.0 Hz.
Not yet run on Gollum's own FC and camera. `onboard/export_aigplog.py`'s `fc_rc`, `fc_battery`, `fc_status`, `fc_motor`, `fc_esc`
CSVs load in `plant_compare` (sticks from `fc_rc`, pack voltage, flight mode from the mode flags; `fc_motor` and `fc_esc` are read by no
fit tool).

The replay, on Gollum's 2026-09 piloted runs 0081-0086 (camera 0 deg up, `--camera-tilt-deg 0 --detector-mode v3`), against the old
repository's vision tracks of the same runs:

| run | fixes/s | longest gap | trusted | speed p50 / p95 / max | sig_p p50 / p95 | plant `d` | vs old track: pos RMS, speed diff p50 / p95 |
|---|---|---|---|---|---|---|---|
| 0081 | 23.1 | 6.6 s | 36 s | 1.2 / 2.3 / 2.6 m/s | 0.35 / 0.45 m | 0.276 +- 0.049 | 0.25 m, 0.09 / 0.50 m/s |
| 0082 | 25.2 | 5.2 s | 35 s | 1.6 / 2.5 / 3.0 | 0.33 / 0.47 | 0.254 +- 0.029 | 0.30, 0.12 / 0.68 |
| 0083 | 23.1 | 4.9 s | 29 s | 2.0 / 3.6 / 3.8 | 0.32 / 0.47 | 0.268 +- 0.029 | 0.25, 0.10 / 0.52 |
| 0084 | 28.2 | 0.8 s | 43 s | 1.4 / 2.9 / 2.9 | 0.37 / 0.47 | 0.253 +- 0.019 | 0.26, 0.13 / 0.45 |
| 0085 | 25.8 | 3.7 s | 58 s | 2.1 / 3.5 / 4.0 | 0.30 / 0.43 | 0.232 +- 0.017 | 0.32, 0.16 / 0.71 |
| 0086 | 23.9 | 2.0 s | 59 s | 1.6 / 3.0 / 3.3 | 0.34 / 0.45 | 0.248 +- 0.013 | 0.44, 0.17 / 0.88 |

The plant file's drag is 0.255. The old tracks' peaks (up to 12 m/s) are spikes of a position difference; p95 speeds agree within
0.2 m/s. 0086's pad pitch measured -3.1 deg against the 0 deg stand-in plan (limit 2.5) and its start pose
D +0.33 m (limit 0.30): the flight would have refused both, the replay fused at the file's tilt (its 0.55 m height offset). These runs are slow (no data above 4 m/s, tilt under 20 deg, no battery stream), which is
why the flight above is asked for.
