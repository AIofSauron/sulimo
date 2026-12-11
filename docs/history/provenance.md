# Provenance: what this repository is, file by file

Written 2026-09-23/24 when the repository was made. Everything here was checked against the old
repository (`AIGP-Physical-Qualifier`) and the laptop's console log of the run.

## The run

**Gollum run 0185, 2026-09-22, laptop console `run_console_20260922_122851.log`** (in the old
laptop's `flightlogs/gollum/`). Launched by `./run gollum course --config gollum_full --fly` from
the worktree of branch `project-hail-meri-gollum`. The run folder was not pulled
when this page was first written; the console printed: the nose handed
past all ten gates of lap 1 and gates 1 to 7 of lap 2 (17 gates by the board's own estimate,
195.6 m of path in 137.5 s), the pilot's disarm in COURSE 17.7 s after the last handoff.

!!! note "The recording (2026-09-25)"
    The run folder has since been fetched and is on the laptop, outside the repository:
    `flightlogs/gollum/0185_auto/` with `camera.mkv` (165 MB, the 4965 frames the
    [regression](../testing/regression.md) replayed), `flight.aigplog`, `events.txt` and `csv/`
    (`course.csv`, `est.csv`, `mapgate.csv`, ...). It has **no `meta.json`**, so the
    `config_provenance` the paragraphs below wish for is still not available.

What the board printed it was flying:

| | 0185 |
|---|---|
| Profile and attempt | `runs/course.yaml` + `runs/attempts/2026-09-22_am/gollum_full.yaml` |
| Hover law | position kp **4.0** kd **2.5** ki 0.15; altitude from omega 1.5 rad/s, zeta 0.8, hover throttle 0.215 at 23.20 V loaded |
| Course law | kx **4** / 1.6, kv **2.5** / 2.5, ki 0.15 / 0.25 (xy / z); tilt 10 deg; slew **25 deg/s**; governor a_lat 0.8 m/s2; lead 0.5 m |
| Path | 267.2 m race, 39 knots, 23 gate passes, stop at s 274.2 m; cruise 1.50 m/s; tightest radius 0.82 m |
| Yaw | handoff: the gate ahead until 0.5 s without a fix within 1 m of its plane, then the next at 45 deg/s |
| Lost track | `fly_on`; land after 10 s without a fix |
| Detector | `V1pV2` in C++, `DET_VERIFIED_ONLY` on, localize filter range 2-18 m, frame pipelining on, calibration gollum fx 634 px at 960x540, mount tilt -2.2 deg (pad-measured +3.47 deg that day) |
| Estimator | the C++ ESKF (`--native both`) |
| FC | override mask 15, dump `2026-09-22_1_acclpf10` (`acc_lpf_hz` 10, `serial_update_rate_hz` 2000, MSP at 460800) |
| Polls | imu 200 Hz, attitude 50, altitude 2, status 5, rc 5, battery 1; RC stream 100 Hz |
| Native modules on the board | `_eskf15_native 0361dd4096ae` (built 2026-09-20T18:57), `_gate_native 4fdafeaa8277` (2026-09-20T18:58), `_gate_v2_native f2a90543d524` (2026-09-22T17:16 UTC) |
| Code | `tree UNKNOWN` (the board's tree is not a git checkout) |

The bold values are not in any committed file. Every earlier console of that day (10:22 to 11:09,
run 0184 included) printed 1.2 / 2.0 and slew 15, so they were typed after `--` between 11:09 and
12:28. The launcher does not record its command line; the run's `meta.json` on the board would
(`config_provenance`), and the fetched run folder has no `meta.json`.

## The tree

Branch `project-hail-meri-gollum` at **`918bc2466351080286de69ec68e838ca13125299`** (2026-09-22
11:21, "The default flight time is 600 s"), which is main `968e0b6ed13c5c9b2722adcaf65beceb361679f1`
(2026-09-21 20:29, the 0192 stack made the default) plus four commits: the FC at `acc_lpf_hz` 10
with its dump (`562edd3`), the survey map and knots saved under the default file names
(`230d2a0`), the attempt files (`141555b`), and the 600 s default (`918bc24`).

Evidence that this is what was on the board: the branch's worktree carried an uncommitted
change to `jetson-mirror/target/gollum/` equal to 918bc24's own edits to `autonomy.yaml` and
`seqlib/args.py`. `sync-drone.sh push` copies `onboard/` into that mirror as its last step, so the
last push to Gollum was from the 918bc24 working tree, and it pushed `flight_client/`, `native/`,
`runs/` and `calibration/gollum/` from the same tree in the same command. The `_gate_v2_native`
build stamp on the console (2026-09-22 10:16 local) is that push's build. The eskf and classical
detector modules kept their 2026-09-20 builds because `build.sh --if-changed` found their sources
unchanged. Not verifiable from the laptop: whether anything on the board was edited by hand
between that push and 12:28 (no pull was made after the flight).

Every file below was copied from that commit's working tree byte for byte (the manifest files
were clean in `git status`, and none carried CRLF endings), except the four edits listed under
"Changed".

## What is in the initial commit and why

Selection rule: a file is in if it executes, is read, or is built during `./run gollum course
... --fly`, on the laptop or on the board, or is the launcher's own post-flight read. "Executes"
was established two ways. Statically: the import closure of the board's entry points
(`start_sequence.py`, `pad_run_report.py`, `msp/fc_override_mask.py`, `msp/fc_backup.py`) over
the repo's own modules (resolving `import`, `from ... import` and string imports), plus the data
files those modules open, plus the sources `native/build.sh` compiles. Dynamically: a fake course
flight of the flown profile and attempt under Python's `trace` module (`--fake --gate-source fake
--camera off --native off`), which ran functions in 33 repo files, every one of them in the
closure. The vision path (`vision_proc.py`, `gate_detector.py`, the `gate_*_v2.py` modules,
`gate_native.py`, `gate_v2_native.py`, `camera_model.py`, `gate_prior.py`, `qprint.py`) and the
FC CLI helpers do not run in a fake flight; they are in on the static closure and on the 0185
console, which printed their banner lines.

| Group | Files | Why |
|---|---|---|
| Launcher | `run`, `sync-drone.sh`, `environment.yml`, `.gitattributes` | `./run` is the tool that launched 0185; `sync-drone.sh push` put the code there and `./run` calls it for `--push`, `pull` and `quick`. `environment.yml` is the laptop env `./run --fake` and the report need. `.gitattributes` keeps every file LF for the board |
| Sequence | `onboard/start_sequence.py`, `onboard/seqlib/*.py` (9), `onboard/hover_controller.py`, `onboard/gate_hold.py`, `onboard/run_dirs.py`, `onboard/autonomy.yaml` | the process `./run` starts; `gate_hold.py` is imported for the pad camera-pitch measurement and the single-gate measurement class |
| FC link | `onboard/msp/msp.py`, `msp_rc.py`, `fc_cli.py`, `fc_override_mask.py`, `fc_backup.py` | the MSP driver and RC stream (`seqlib/consts.py` imports them), the CLI helper `seqlib/link.py` and the mask tool use, `./run --mask` |
| Logging and camera | `onboard/sysid_logger.py`, `onboard/sysid_logger.yaml`, `onboard/topic_log.py` | `start_sequence.py` imports the logger and the camera pipeline (`nvarguscamerasrc`) from `sysid_logger.py` and reads `sysid_logger.yaml` at `start_sequence.py:793` |
| Vision worker | `onboard/vision_proc.py` | the detector's own process |
| Reading a run | `onboard/pad_run_report.py`, `onboard/export_aigplog.py` | `./run` ends by running the report on the fetched run; the report exports the binary log first |
| FC dump | `onboard/fc_config/gollum/2026-09-22_1_acclpf10/` (5 files) | PREFLIGHT reads the newest dump by folder name for the override mask (the console's `override mask and aux table from the saved dump` line); 0185 read this one |
| Estimator | `flight_client/eskf15.py`, `eskf15_native.py`, `native/eskf/*` | the ESKF; the C++ was what flew, the Python is the reference it is checked against and what the fake flight runs |
| Detector | `flight_client/gate_detector.py`, `gate_native.py`, `gate_prior.py`, `gate_corners_v2.py`, `gate_segment_v2.py`, `gate_verdict_v2.py`, `gate_localize_filter_v2.py`, `gate_v2_native.py`, `camera_model.py`, `qprint.py`, `native/detector/*`, `native/detector_v2/*` (with `cuda/mask_cuda.cu`, `.hpp`, `mask_cuda_stub.cpp`) | `V1pV2` = the classical cascade plus v2 per blob; `gate_native.py` subclasses the Python detector and overrides its classical body with the C++, so the Python module is imported and partly executed; `gate_prior.py` is imported by `gate_detector.py` (the chamfer prior; measured to buy nothing, still on the import path) |
| Fusion and course | `flight_client/map_fusion.py`, `geo_tracker.py`, `course_path.py`, `course_progress.py`, `pq1_spline.py`, `yaw_plan.py`, `aigp/**` (11 files) | the map fusion, the course law, the spline, the yaw laws (`aigp/traj/yaw.py`); `yaw_plan.py` is imported by `seqlib/args.py` for the `plan` yaw law's file check and by the registry, although `handoff` flew |
| Map and path | `flight_client/course_map_pq1.json`, `pq1_knots.json` | the teams' survey map and the spline cut on it, saved under the default names on 2026-09-22 (commit `230d2a0`); `map_fusion.MAP_PATH` and `course_path.KNOTS["nominal"]` |
| Run configs | `runs/course.yaml`, `runs/attempts/2026-09-22_am/gollum_full.yaml`, `runs/README.md` | the two files `./run` named; the README is the layering's only description and `./run`'s help points at it |
| Calibration | `calibration/gollum/camera_intrinsics.json` (the initial commit); the whole `calibration/` tree since 2026-09-24 on `params-yaml` (Bilbo's, Frodo's and Gollum's recordings, candidates, archives and READMEs, `cal.yaml`) | the camera file is the one read at run time (`camera_model.py`); the rest is measured calibration the owner wants kept. The accelerometer offsets live on the FC, the scale comes from `autonomy.yaml`, whose `bilbo` and `frodo` entries are back for the same reason |
| Build | `native/build.sh`, `native/third_party/eigen3`, `native/third_party/pybind11` | the board build and its vendored headers |
| Mirror | `jetson-mirror/target/gollum/README.md` | `./run` and `sync-drone.sh` take the directory's existence as "gollum is a known drone", and `pull` writes the board's tree there (ignored by git) |
| New | `README.md`, this page (`docs/PROVENANCE.md` until the wiki moved it here, 2026-09-25), `docs/ENV_VARS.md` (on `main`; [Parameters](../configuration/params.md) on the `params-yaml` branch), `.gitignore` | written for this repository |

## Changed from the flown tree

Four edits, none to anything that runs on the board during a flight:

1. **`sync-drone.sh`: the `quick` command restored.** `./run` ends a Wi-Fi run with
   `sync-drone.sh DRONE quick RUN` (its default fetch), but commit `791dad7` (2026-09-19,
   "drone scyn") dropped `quick_log` from the sync script while `./run` kept calling it. On the
   flown tree every Wi-Fi run ended with "quick fetch did not bring ...", which is why 0185's run
   folder is not on the laptop. `quick_log` is put back as it was in `17979e9`, the commit that
   added it (one `QUICK_RUN_DIR=` line dropped: nothing read it).
2. **`sync-drone.sh`: the replay-analysis sweep, the `analyse` and `status` commands, the
   `--no-analyse` / `--all` options, the `AIGP_REPO` override and the Google Drive hand-off
   removed.** They called `tools/replay/`, `.claude/skills/` and `sync-drive.sh`, none of which is
   here. `pull`, `quick`, `export`, `push`, `both`, `diff`, `take` and `name` are unchanged.
3. **`sync-drone.sh push`: no longer sends `tools/native/`** (the equivalence and bench checks,
   not carried).
4. **`native/build.sh`: the `cuda_selftest` target removed** with its source
   (`selftest_mask_cuda.cpp`), a bench executable that is not built on a push.

Checks run on this tree: `bash -n` on both scripts and `build.sh`; every `.py` byte-compiles; the
import closure from the four entry points is identical to the old tree's; `./run --help`;
`./run gollum course --config gollum_full --session 2026-09-22_am --fake` (the config resolved on
the laptop: profile + attempt, law course, native both, detector V1pV2, mask 15, the four `env:`
values); the old test suite's `course_gates12` fake flight (`--native off`, the fake map source):
PREFLIGHT, RAMP, TAKEOFF, HOVER, COURSE, the handoff gate 1 to gate 2 at s 7.9 m, LAND on the
scenario's 15 s course timeout, SETTLE, DONE, the run saved.

## 2026-09-24: the flown configuration made the default (second commit)

Owner's instruction: "make the exact config that flew the default". Before, a bare
`./run gollum course` resolved to the profile alone: the attempt file's guards and hover throttle
and the five command-line gains were missing. Now every layer says what 0185 flew, so the profile,
the attempt and the flags are no longer needed to reproduce it:

| Layer | What changed |
|---|---|
| `onboard/seqlib/args.py` (the board's own defaults) | `--law course`, `--gate-source camera`, `--gate-map` on, `--poll-hz imu=200,attitude=50,altitude=2,rc=5,battery=1`, `--max-session-s 1500`, `--native-cuda require`, `--pos-kp 4.0`, `--pos-kd 2.5`, `--course-kx-xy 4.0`, `--course-kv-xy 2.5`, `--course-att-slew-dps 25`, `--course-a-lat-max 0.8`, `--course-corridor-m 4`, `--course-lost-land-s 10`, `--min-cell-v 3.4`, `--cells 6`, `--v-cap-factor 3`, `--v-cap-s 0.5`, `--fence-margin-m 3`; each carries a comment naming the old value |
| `onboard/seqlib/consts.py` | `MASK_WANTED` 4 (throttle only) to 15 (all four sticks), the `--override-mask` default |
| `onboard/autonomy.yaml` | `law: course`, `override_mask: 15`, `min_cell_v: 3.4`, `hover_throttle: 0.215` in `defaults:` and in `drones.gollum` (was 0.236, the noodles' value); the `bilbo` and `frodo` entries removed (a Gollum repository) |
| `runs/course.yaml` | the five gains and `course_corridor_m 4`, `max_session_s 1500` changed in place; the attempt file's other keys (`hover_throttle`, `v_cap_factor`, `v_cap_s`, `fence_margin_m`, `min_cell_v`, `cells`, `course_lost`, `course_lost_land_s`, `course_a_lat_max`, `native_cuda`) folded in above the `env:` block |
| `runs/attempts/2026-09-22_am/gollum_full.yaml` | deleted: everything in it is now in the profile and the defaults |

Checked: `start_sequence.py --drone gollum --print-config` with and without `--profile course`
resolves to argument-for-argument the same dict as the flown command (`--profile course
--run-config .../gollum_full.yaml -- --course-kx-xy 4 --course-kv-xy 2.5 --pos-kp 4 --pos-kd 2.5
--course-att-slew-dps 25` on the first commit's tree): zero differing keys. The bare run's `env`
is empty where the profile's carries the four values, and each of the four equals the code's own
default (`docs/ENV_VARS.md`). A fake course flight typing only the laptop's substitutes
(`--native off --native-cuda allow --camera off --gate-source fake --cells 4 --hover-throttle 0.38
--hover-v-ref 16.0`) prints `course law: kx 4/1.6 kv 2.5/2.5 ... slew 25 deg/s`, hands the nose
gate 1 to 2 to 3 and lands on its 15 s scenario timeout.

Consequences to know: `--native-cuda require` is refused at parse time with `--native off`, so a
laptop fake must type `--native-cuda allow`; `--cells 6` fails the fake FC's 16.4 V pack, so it
must type `--cells 4`; `--law course` and `--gate-source camera` mean a bare `start_sequence.py`
on the pad is a course run.

## 2026-09-24: branch `params-yaml`, the environment replaced by one parameter file

Every environment read on the flight path is gone; `flight_client/params.yaml` (160 keys) and
`flight_client/params.py` replace them, a run yaml's `params:` block layers over the file, the
environment is refused, and `meta.json` records every key with its source. Ported from the old
repository's `no-env-params` branch and checked with `tools/params_audit.py`: identical module
constants on `main` and on the branch for the profile run and the bare defaults.
[Parameters](../configuration/params.md) has the mechanism, the check and what is not checked (the board).

## 2026-12-08: the Jetson bringup scripts, back from the PQ1 repository

Seven files of the list below, copied from `AI Grand Prix Physical Qualifiers` (HEAD `f66aaf9e`) because a new Jetson needs them and
this repository already named three of them. Every environment read is gone (the user is the owner of the script's folder, which is right
under sudo too):

| File | Its last commit there | Changed here |
|---|---|---|
| `onboard/provision.sh` | `a0916bc9`, 2026-09-15 | for JetPack 6.2: NVIDIA's `nvidia-opencv-dev` (4.8.0) and never Ubuntu's or pip's OpenCV; no MAVLink packages; the C++ build's tools, numpy and scipy added |
| `onboard/msp/setup_jetson_uart.sh` | `62993628`, 2026-09-15 | `--user=`; the port is `--port=` only |
| `onboard/autolog.sh` | `f76d9db8`, 2026-09-16 | the owner's home, also under sudo |
| `onboard/sysid-logger.service` | `1eeea183`, 2026-09-15 | `autolog.sh`'s template: no `Environment=` lines (`python3 -u`; systemd sets the user's home itself) |
| `onboard/camera-bind-check.sh` | `62993628`, 2026-09-15 | one line that named a script not here |
| `onboard/msp/msp_bench.py` | `cacbeb86`, 2026-09-18 | its usage examples (`--port` goes before the subcommand) |
| `onboard/msp/imu_check.py` | `cacbeb86`, 2026-09-18 | nothing |

None has run on a Jetson since the copy.

## Left behind, by group

1797 tracked files of the 918bc24 tree are not here. By kind:

- **Tests** (57): `onboard/test_*.py` (12), `onboard/msp/test_*.py` (6),
  `flight_client/test_*.py` (19), `flight_client/conftest.py`, `tools/replay/test_*.py`,
  `tools/test_plot_vibration.py`, `onboard/msp/fake_fc.py`, `onboard/toy_quad.py`,
  `onboard/toy_camera.py`. The fake FC and pilot that `--fake` uses are in `seqlib/fakes.py`,
  which `seqlib/args.py` imports at module level, so that one stays.
- **Laptop tools** (346 under `tools/`): replays, plots, sysid, the course simulator, the yaw plan
  generator's pages, the survey tools, the learned-detector pipeline, `tools/native/`.
- **Board tools not in a run**: `accel_calibrate.py`, `baro_hover.py` + `.yaml`,
  `gate_center_hover.py`, `camera_profile_test.py`, `frame-timestamps.py`, `live-view*.py`,
  `raw-view.py`, `show-camera.py`, `override_check.py`, `pair_blackbox.py`, `mkreport.py`,
  `msp/msp_bench.py`, `msp/imu_check.py`, `msp/companion_listener_msp.py`; the shell scripts
  `autofly.sh`, `autolog.sh`, `hover.sh`, `start-logging.sh`, `props_test.sh`, `signoff.sh`,
  `bringup-check.sh`, `camera-bind-check.sh`, `provision.sh`, `update-dtb.sh`,
  `usb-device-mode.sh`, `msp/setup_jetson_uart.sh`; the services `aigp-autonomy.service`,
  `sysid-logger.service`; the logger configs `all-streams.yaml`, `walkthrough.yaml`;
  `bench-drone.sh` and `sync-drive.sh` at the root.
- **Other run profiles and attempts**: `runs/hover.yaml`, `gate_hold.yaml`, `level.yaml`,
  `circle.yaml`, `sysid.yaml`, `attempts/2026-09-20_am/*`, `attempts/2026-09-22_am/gollum_sigma2.yaml`
  (the unflown alternative). `./run gollum hover` will say the profile's yaml is not here.
- **Data files not read on a `handoff` course run**: `flight_client/pq1_knots_straight.json`
  (`--course-knots straight`), `pq1_yaw_plan.json`, `pq1_yaw_plan_occl.json`,
  `pq1_yaw_plan_straight.json` (`--course-yaw plan*`). Those modes still parse; PREFLIGHT refuses
  them for the missing file.
- **`flight_client/reloc.py`**: nothing imports it (`map_fusion.py` has its own `Reloc`).
  `flight_client/requirements.txt` (the simulator client's).
- **Other drones**: `onboard/fc_config/gollum/` except the dump 0185 read; every
  `jetson-mirror/target/*` tree (1047 files: Bilbo's, Frodo's and Gollum's pulled boards). The
  `calibration/` tree was left behind by the initial commit and restored whole on `params-yaml`
  on 2026-09-24 (owner: measured calibration is worth keeping), with `autonomy.yaml`'s `bilbo`
  and `frodo` entries.
- **Docs** (42 under `docs/`, plus `README.md`, `CLAUDE.md`, `TESTFLIGHT_CHECKLIST.md`,
  `flight_plans/`, `onboard/README.md`, `onboard/msp/README.md`, `flight_client/README.md`,
  `native/README.md`, `native/detector_v2/SPEED.md`, `calibration/README.md`, the three PDFs,
  `References/`): the old repo remains the record.
- **`deprecated/`** (55), **`audit/`** (17), **`artifacts/`** (8), **`test_checklist_ref/`**,
  **`diagnostics/`**, **`.claude/`** (18), `native/detector_v2/build_msvc.bat`, `cal`,
  `.runs_counter`.

## Things in this tree worth knowing before the refactor

- `seqlib/fakes.py` is imported at module level by `seqlib/args.py` (the scripted pilot's
  scenario names feed the parser), so the fake FC is on the flight path's import list.
- `gate_prior.py` (the chamfer prior, `DET_PRIOR`) is imported by `gate_detector.py`; measured
  on 2026-09-18 to change nothing on eight flights.
- `yaw_plan.py` is imported although `handoff` flew; the `plan` laws are registered in
  `aigp/traj/yaw.py`.
- The Python `eskf15.py` and the classical `gate_detector.py` body did not execute on 0185 (the
  C++ did), but both modules import and the native classes derive from them.
- `docs/ENV_VARS.md` on `main`: 148 environment variables are read on the board's flight path.
  Branch `params-yaml` removes every one of them for `flight_client/params.yaml` ([Parameters](../configuration/params.md)).
- The board's tree is `tree UNKNOWN` to `seqlib/runlog.py` because `~/target` is not a git
  checkout; `code:` in the console cannot name a commit.
