# Deploy and fly

!!! tip "Following a flight test end to end? Start at [How to fly a flight test](flight-test.md)"
    That page is the ordered procedure: what goes on the drone, what is checked, every command, and what
    to do afterwards. **This page is the reference for the push, the build on the board and the day-one
    sequence in detail**, and the flight-test page links into it where the depth is needed.

From a laptop checkout to a flown, fetched and read run. A flight is a ROS 2 launch typed on the board
(`drone.launch.py`). The Python launcher `./run` was removed on 2026-12-08, and `onboard/start_sequence.py`,
which it started, is kept only as a test reference. The laptop's commands here are Git Bash from the repository root.
`DRONE` in a command is the airframe's name, `gimli` or `legolas`, which is also the laptop's ssh alias for its board (over Wi-Fi
`DRONE-wifi`).

!!! warning "The default is se3 in RATE with ml_gsc; day one's first autonomous run is tilt 0 at about a minute a lap"
    `runs/course.yaml` is se3 on the min-snap table in Betaflight RATE (owner, 2026-11-11). The drone launch's detector is its
    `detector_mode`, **`ml_gsc`** (the ML main net and GSC concurrently on every frame; Neel 2026-11-23, `DEFAULT_MODE` in
    `ros2_ws/src/aigp_nodes/launch/aigp_launch_common.py`), and every planned run file's (Alexander, 2026-12-10); the default run file is `runs/planned/ml_gsc_course.yaml` (camera planned 25 deg up, 31.0 s a lap, peak 7.0 m/s). **Day one's first autonomous run is
    `runs/planned/ml_gsc_course_tilt00_lap60.yaml`** (Neel 2026-12-05) — or on the venue's as-measured map (Frodo walk 0212, rebuilt on the 4 m half-loop), **`runs/planned/ml_gsc_pq1_walked_frodo_0212_tilt00_lap60.yaml`**: the same run with the camera 0 deg up and the course at ~57 s a
    lap (peak 3.8 m/s; day one, step 9, on the walked map of step 8). It flew on Gimli on 2026-12-08, and Legolas flew the same course with the camera 15 deg up ([Where the repository stands](../status.md)), all with the map fusion's view correlation on. After a failed or crashed flight read
    [If a flight fails or crashes, check this first](#if-a-flight-fails-or-crashes-check-this-first) before anything else. The parser's simulator-only guard on se3 is gone (owner, 2026-11-20): se3 is tested at the
    competition. se3 runs only in the ROS 2 graph, and the FC must be in RATE first (day
    one, step 1; Gimli's and Legolas's are RATE only). What 0185 flew, the course law in ANGLE with V1pV2, is `runs/course_0185.yaml`; the Python launcher that flew it is gone
    (2026-12-08). See
    [Where the repository stands](../status.md).

The drone launch is `ros2 launch aigp_nodes drone.launch.py run:=runs/planned/ml_gsc_course.yaml fly:=true` (without `fly:=true` it is a
dry run, props off: the throttle never leaves idle; se3 in RATE on `runs/course.yaml`,
the launch's default detector `ml_gsc` (the main net and GSC, so both engines must be built);
[Run file](run-file.md)); `args:="--drone DRONE --profile course"` is the same run with every launch argument at its default. The order, with day one's first run file:

```
./sync-drone.sh DRONE push --wifi                                                          # 1. laptop: the code to the board
native/build.sh && ros2_ws/build.sh                                                         # 1b. board: build (and the engines, below)
python3 tools/preflight_day_one.py --drone DRONE --run runs/planned/ml_gsc_course_tilt00_lap60.yaml    # 2. board: is it ready for this run?
ros2 launch aigp_nodes drone.launch.py run:=runs/planned/ml_gsc_course_tilt00_lap60.yaml              # 3. board, props OFF: the dry run
ros2 launch aigp_nodes drone.launch.py run:=runs/planned/ml_gsc_course_tilt00_lap60.yaml fly:=true    # 3. board, PROPS ON: the flight
./sync-drone.sh DRONE quick RUN --wifi                                                     # 4. laptop: the run comes back
```

!!! danger "Before any `fly:=true`"
    Net or cage. The USB cable out if you pushed over it. The pilot on the transmitter with
    **AUX1 (arm)** and **AUX5 (override)**: override off hands the sticks back, **disarm is the
    kill**. Props-on is never expressible in a yaml: `fly:=true` is typed every time.

## Day one on the drone

Every test in these steps that has never run on hardware, whether it needs the flight cage, and what passes:
[Day-one test matrix](day-one-test-matrix.md).

1. **If the flight is `course` (se3 in RATE), the FC must be changed first, by the team, on the drone.** Gollum's FC holds an always-on
   ANGLE range, the line `aux 5 1 4 900 2100` in `onboard/fc_config/gollum/2026-09-22_1_acclpf10/dump_all.txt`. In Betaflight
   (Modes tab, or the CLI) remove it, save, and take a new `dump all` into `onboard/fc_config/gollum/`. Without it PREFLIGHT's
   "ACRO (no ANGLE/HORIZON)" and `tools/preflight_day_one.py --profile course` (check 1 on the saved dump, check 6 on the live FC) FAIL. No
   tool in this repository writes FC settings. The fallback, `course_0185` (what 0185 flew: ANGLE, the pq1 law), needs no FC change.
2. On the laptop, `tools/fetch_models.sh` ([Get the models](get-the-models.md)): two models, the ML main net and GSC. It comes
   before the push: the push sends the laptop's `models/`, and with none there no model reaches the board.
3. **The board's packages, before its first push** (the push builds the C++ there, and that needs them; nothing records that Gollum has
   ROS 2 yet). If `ssh DRONE 'ls /opt/ros/humble/setup.bash; which colcon ffmpeg ffprobe'` misses one, with the board on the internet:

   ```
   scp onboard/provision.sh onboard/ros_in_every_shell.sh ros2_ws/install_deps.sh DRONE:
   ssh -t DRONE 'sudo bash provision.sh'                   # a NEW Jetson only: camera, NVIDIA's OpenCV, 25 W, groups
   ssh -t DRONE 'sudo bash install_deps.sh --jetson'       # ROS 2 Humble, colcon, ffmpeg; no Gazebo, OpenCV left alone
   ```

   Then `./sync-drone.sh DRONE push` (section 1), on a new Jetson `sudo ~/target/msp/setup_jetson_uart.sh --apply` once (the FC's
   UART), and the on-board build and the engines (section 1b). Without ROS 2 the preflight's replay rows FAIL on the Jetson.
   A camera that gives no frame: `sudo ~/target/camera-bind-check.sh` names the first broken link. An FC that does not answer:
   `python3 ~/target/msp/msp_bench.py info`.
4. `python3 tools/preflight_day_one.py --drone DRONE --run runs/planned/ml_gsc_course_tilt00_lap60.yaml` (the run file that flies first,
   step 9: its profile `course`, and check 10 judges its 0 deg plan and paced table; without `--run` the profile `course` is the default,
   `--profile course_0185` for the fallback): every check PASS
   except "identity: FC in RATE" until step 1 is done ([Day-one preflight](day-one-preflight.md)). Its replay of `course` runs with bench stand-ins
   (RATE, the recording's camera tilt), listed on each replay row: that FAIL is the team's one real action, not the replay.
5. **Pick the detector mode from real numbers, on this Orin at 25 W**, with nothing else running:

   ```
   python3 tools/preflight_day_one.py --drone DRONE --run runs/planned/ml_gsc_course_tilt00_lap60.yaml --all-modes
   ```

   After the checks of step 4 it times `v3_gsc`, `ml_gsc` (the installed main net), `v3`, `ml` (the main net alone) and `v1pv2_gsc`, each with its primary and GSC running
   concurrently at 30 fps, and prints one table: mode, primary latency p50 / p99, kept up at 30 fps, GSC latency, verdict (`keeps up` /
   `may NOT keep up: why` / `could not run: why`); `report.json` has it as `mode_table` ([how to read it](day-one-preflight.md#every-mode-timed-all-modes)).
   The table is advisory and switches nothing: the mode that flies is the run file's `detector_mode` (`runs/planned/ml_gsc_course.yaml`,
   the default: ML + GSC, as every planned file) or `detector_mode:=` on the launch
   ([Flying another detector](use-gsc.md#flying-another-detector)). Keep the `report.json` with the
   day's records.
6. **Look at the course from outside the cage** and judge every mode on the venue's own frames: [below](#the-look). Steps 1-6 need
   neither the pad nor the course ([Outside the cage, before any flight](#outside-the-cage-before-any-flight)).
7. **The pilot's manual flights (data for the plant refit):** on the board `python3 ~/target/manual_flight.py`, nothing to set (its run file is `runs/planned/manual.yaml`: **camera 0 deg up, the likely day-one
   mount**; another tilt is a committed run file named with `--run`): it
   checks, prints `RECORDING READY`, and records every stream, the flight's camera and one folder per flight (with the 10 s before
   each arm) until Ctrl-C ([Piloted plant flight](piloted-plant-flight.md)). Nothing else may run beside it (no ROS 2 graph).
8. **Walk the rebuilt course and make ITS run file** (Neel 2026-12-06: day one "will be largely the same [as PQ1]... they're going to
   be rebuilding the course, so there's going to be some small discrepancies, which is why we're going to be using Slam to find the
   new course, and then we'll use that as the map"). Camera **0 deg up** (walks are always at 0 deg), props off, drone in the start box
   nose north, from the laptop ([Walk the course](walk-the-course.md)):

   ```
   ./walk-course DRONE prep                # the checks and the push. Then record the walk and make its sightings: walk-the-course.md, Recording a walk
   ./walk-course DRONE map RUN             # the solve: <run>/map.json and map.html
   ./walk-course DRONE course              # DAY ONE: map.json -> the course the drone flies, its table and its run file
   ./sync-drone.sh DRONE push              # ships courses/ (the course, its map, knots, table) and the run file
   ```

   `course` (`tools/course/walked_course.py`) names each landmark as the PQ1 opening it is, by geometry (the 9t/9b stack included),
   prints each gate's shift from PQ1's survey with its walked sigma, and writes `courses/pq1_walked_NNNN/` and
   `runs/planned/ml_gsc_pq1_walked_NNNN_tilt00_lap60.yaml`: step 9's run file with `course: pq1_walked_NNNN` and the paced 0 deg table
   planned on THE WALKED MAP. No hand edit anywhere. It REFUSES a walk that does not name every opening clearly (one missed, an extra
   landmark, an ambiguous pair, a gate turned over 20 deg or moved over 1 m, a broken stack), saying which and what to do: walk again
   while you are there. It ends with the preflight's check 10 on the new file. **From here on fly that file**: step 9's commands with
   its name. A run's map, guidance gates and spline and se3 table all come from its `course:` and anything else is refused, by sha256,
   by the parser, `bundle.py`, the preflight (check 10, `course`) and the drone launch ([Run file](run-file.md#one-course-per-run)).
9. **The first autonomous flight (Neel 2026-12-05): `runs/planned/ml_gsc_pq1_walked_frodo_0212_tilt00_lap60.yaml`** (the venue's as-measured map from Frodo's walk 0212, rebuilt on the 4 m half-loop across all tilts and paces; `runs/planned/ml_gsc_course_tilt00_lap60.yaml` for PQ1's survey, or step 8's `runs/planned/ml_gsc_pq1_walked_NNNN_tilt00_lap60.yaml` for a new walk), after the manual flights. Pass `drone:=<drone>` when flying a drone other than the run file's default. The
   camera **mounted 0 deg up** (as for the manual flights), the course at 57.0 s a lap (both laps and the landing in a 121 s table, peak
   3.8 m/s, peak tilt 12 deg; the default run file flies 31.0 s laps at 7.0 m/s for a 25 deg camera). 0185 flew about 93 s a lap at
   1.45 m/s; this is about 1.6 x that. On the board, in the cage, on the pad:

   ```
   python3 tools/preflight_day_one.py --drone DRONE --run runs/planned/ml_gsc_course_tilt00_lap60.yaml    # check 10 judges THIS file's tilt and table
   source /opt/ros/humble/setup.bash && source ~/ros2_ws/install/setup.bash
   ros2 launch aigp_nodes drone.launch.py run:=runs/planned/ml_gsc_course_tilt00_lap60.yaml                # 1. PROPS OFF: the dry run (the default)
   ros2 launch aigp_nodes drone.launch.py run:=runs/planned/ml_gsc_course_tilt00_lap60.yaml fly:=true      # 2. PROPS ON: the flight
   ```

   1. **Props off: the dry run**, the command without `fly:=`. The drone launch is a DRY RUN unless `fly:=true` is typed (Neel
      2026-12-05: props-on is typed every time; `fly` and `dry_run` are refused in every yaml, a recorded run never
      carries `fly`, and an argument the launch does not have, such as `dry_run:=true`, is refused). The banner says `DRY RUN`, the
      sequencer's session line says `DRY RUN`, and the run's `bundle.json` / `resolved_run.json` record `flight` and `seq.dry_run true`.
      The whole graph runs as in flight; the throttle never leaves idle. Add `verbose:=true` (the console is quiet by default since
      2026-12-10) and read PREFLIGHT's verdict, the `camera_pitch` line (the pad
      measures the camera on gate 1: `OK` within 4 deg of 0, else `NOT TAKING OFF` naming the tilt and the table that fits),
      `WAIT_ARM`; the pilot arms and gives the override: RAMP, TAKEOFF, HOVER, COURSE and LAND run on their timers with the motors at
      idle, and it ends with `dry run landing timer`. The pilot disarms then, or at once if anything else happens.
   2. **Props on**, net or cage, the pilot on the transmitter: the same command with **`fly:=true`** typed at the end. The console's
      `drone` line says `PROPS ON`. Override off hands the sticks back, disarm is the kill.


## Outside the cage, before any flight

Day one starts with the drone held or set down **outside the cage netting, pointed in at the course** (Neel 2026-11-23: no flight
time is spent on this prep). Nothing flies, the drone is not on the start pad and its pose against the course map is unknown. Every
step below runs there; none needs the pad or the course. Props off, battery in, the pilot holding the transmitter (disarmed).

| Step | Where | What it proves |
|---|---|---|
| FC change in Betaflight (Day one, step 1), new `dump all` | anywhere, USB | the FC flies RATE under the override; the saved dump says so |
| `./sync-drone.sh DRONE push`, then on the board `native/build.sh`, `ros2_ws/build.sh`, the two `net_engine.py build` lines (section 1b) | anywhere | this checkout, built against the board's own TensorRT and CUDA; the engines from the pushed ONNX files |
| `python3 tools/preflight_day_one.py --drone DRONE --run runs/planned/ml_gsc_course_tilt00_lap60.yaml --all-modes` | anywhere | identity, models, engines, 25 W, a 2 s camera still (the course, through the netting), the FC over read-only MSP and disarmed, the probe, the bundled 0200 excerpt through the real graph, the tilt table, every mode timed on the canned clip ([Day-one preflight](day-one-preflight.md)) |
| `ros2 launch aigp_nodes look.launch.py run:=runs/planned/ml_gsc_course_tilt00_lap60.yaml` | **outside the cage, pointed at the course** | THE LOOK: the flight's camera and default detector live on the venue, recorded (below); the camera 0 deg up, so the run file that tells the detectors 0 deg |
| `python3 tools/look_eval.py run ~/flightlogs/NNNN_look --drone DRONE --label "Orin 25 W"` | anywhere (the board) | every mode on the venue's own frames: keeps up, what it sees, at what range |
| The dry run and the flight (section 3) | **the pad, in the cage** | PREFLIGHT's pad checks, the camera pitch on the pad and the takeoff's tilt refusal: unchanged, they belong to the flight |

Fixed for this (2026-11-23): the preflight's `fc / serial` row failed on Betaflight's ANGLE arming blocker, which is only the drone
tilted past `small_angle`, as it is when held or propped up at the course; it is now a WARN that says so (every other blocker is still a
FAIL, and the FC itself still refuses to arm while it is set). And `sync-drone.sh push` did not send
`tools/replay/preflight_standins.yaml`, so on the board the preflight's replay rows failed with "the check itself failed"; it is sent now,
with `tools/look_eval.py`.

### The look

On the board, after the preflight, the drone outside the cage, pointed at the course:

```
source /opt/ros/humble/setup.bash && source ~/ros2_ws/install/setup.bash
ros2 launch aigp_nodes look.launch.py run:=runs/planned/ml_gsc_course_tilt00_lap60.yaml look_s:=120      # set it down still for the first 2 s
```

- **Nothing can command the FC.** The graph has no guidance and no sequencer; the FC link runs `read_only:=true` (MSP requests only, no RC
  stream: `tools/ros2/test_fc_link_node.py` holds it to not one RC frame on a fake FC); `look_node` publishes no stick command. `fc:=none`
  leaves the FC out entirely. If the FC reports ARMED the look ends at once and says so: it cannot disarm, the pilot does.
- **It records** `~/flightlogs/NNNN_look/`: `camera.mkv` (the camera's own encoded stream at its flight settings, `camera_video.json` its
  first frame), `flight.aigplog` (the FC's records, the camera's frames, the estimator), `look_rows.jsonl` (every `/vision/sightings` array
  of the live detector, the run file's mode, default ml_gsc), events, `meta.json`. Every 5 s the console says how many frames saw a gate.
- **No course pose.** The map fusion is never started, so no row is fused. The estimator is seeded from a 2 s rest window (`rest_s`) with a
  fixed stand-in yaw of 0 (`spawn_yaw_rad`), so `/est/state` carries the FC's roll and pitch: all GSC and the detectors' level frame read.
  Moving during those 2 s is said in the console (the attitude may start a few degrees off). With `fc:=none` there is no IMU and the
  estimator publishes no `/est/state` at all (it runs on the IMU; nothing stands in for it): GSC has no attitude and abstains on every
  frame, the detectors have no level frame. `look_eval` says so for such a look, times V3 only and still replays every mode.
- **The mode is the run file's**, ML + GSC in every planned file. Another mode is its own run file
  ([Flying another detector](use-gsc.md#flying-another-detector)). A run file that names its detector (`ml_gsc_course.yaml`: `gate_detector: learned`) refuses a
  `detector_mode:=` that disagrees, and nothing switches the mode for you.
- Point it the way the drone will see the course: from the start side, the first gates in view, then the rest; a minute or two is enough.

Then, on the board with nothing else running:

```
python3 tools/look_eval.py run ~/flightlogs/NNNN_look --drone DRONE --label "Orin 25 W"
```

It judges the look at the camera tilt the look was recorded with (its first line says which; `--camera-tilt-deg` for another).
For each mode (ml_gsc, v3_gsc, v3, ml, v1pv2_gsc) it times `mode_probe` on a 10 s clip of the look (the window where the live detector saw most; the
same measurement as `--all-modes`) and replays the whole look through the mode's real graph (`look.launch.py replay:=`, the bench-replay
path). One table, `~/look_eval/NNNN_look/look_eval.json`: primary latency p50 / p99, kept up at 30 fps, GSC latency, CPU cores, the
primary's survivors per frame (ml_gsc: the main net's instances, the CPU DCC stage's work; V3: its candidates), sightings per frame, the
frames that saw a gate, the graph's own capture-to-rows latency and share of frames processed, and a range histogram (ranged, bearing,
GSC). **Advisory: it changes nothing; the mode that flies is the run file's.** The contact sheet (360p, through
`tools/video/render_published.py`: left V3's rows, right the main net's, each as its published pose reprojected; every published row,
since nothing is fused) is made where pandas runs, so after `./sync-drone.sh DRONE pull`, on the laptop:

```
python3 tools/look_eval.py sheet ~/look_eval/NNNN_look        # the eval folder copied from the board
```

Look at it for: outlines on the netting (its grid can make edges), rows far beyond the gates (past 14 m a gate's normal is not used,
past 20 m its fix is not), a mode that keeps up on the canned clip but not on these frames, and gates in view that no mode outlines.

## 1. Push

```
./sync-drone.sh DRONE push --wifi       # over the Wi-Fi alias DRONE-wifi
./sync-drone.sh DRONE push              # over the USB cable (alias DRONE)
```

A push sends the **working tree, committed or not**: `onboard/` to `~/target`, `flight_client/`
to `~/flight_client`, `calibration/DRONE/` to `~/calibration/DRONE`, `runs/` to `~/runs`,
`native/` to `~/native` (the GSC calibration with it, `native/gsc/calib/gsc_e2l_calib.json`), then builds the C++ on the board (`native/build.sh --if-changed`: only
what changed). Watch for `native modules ready on the board`; a failed build leaves no module and
the run's `native modules` check will then refuse. Nothing is ever deleted on the board.

The board checks it is the drone you named (`~/.drone_name`) before copying anything.

A push also sends what the ROS 2 graph needs, all from this checkout over the same link (nothing is downloaded on the board):
`ros2_ws/` (sources only: no `build/`, `install/`, `log/`) to `~/ros2_ws`, `tools/ros2` and `tools/models_manifests` and the few tools
the graph and the preflight run (`fetch_models.sh`, `preflight_day_one.py`, `localcfg.py`, `replay/make_excerpt.py`, `replay/cases.yaml`)
to `~/tools`, `courses/` (every course: its `course.json`, its se3 heading tables and their manifest, PQ1's being `courses/pq1/traj_loop21_yaw*.csv` and `traj_loop21_yaw_tilts.json`) to `~/courses`, and `models/` (the weights and probe files; **never an engine**) to `~/models`. `~/onboard` is made a
link to `~/target`: the graph's repository root is the board's `~`. If `models/` is not on the laptop yet, run `bash tools/fetch_models.sh` (installs from in-repo `ml_detector_models/`; `--rclone` or `--from DIR` for Drive-only probe/timing clips)
first ([Get the models](get-the-models.md)).

### 1b. Build on the board (once per push of new sources, and after a TensorRT or JetPack change)

Nothing is built by the push: the board's TensorRT and CUDA are the ones the code must be built against, so it builds here, on the board:

```
cd ~
native/build.sh                           # the C++ modules for this board's Python (the push already ran --if-changed; the ROS nodes' bundle step needs them)
ros2_ws/build.sh                          # colcon: aigp_core, aigp_msgs, aigp_nodes -- the first build takes minutes (the CUDA stages and the nets)
python3 onboard/net_engine.py build models/learned/sim90_exposure_wide_epoch_1_head_only.l0.top64.dcccpu.onnx --decode rtmo_dcc_cpu      # ml_gsc's main net (since 2026-11-23); copies its .dcc beside the engine
python3 onboard/net_engine.py build models/learned/gsc_e2l_640x384.qb_int8.onnx     --out models/learned/gsc_e2l_640x384.qb_int8.int8.engine --precision int8 --decode none
```

`ros2_ws/build.sh` finds TensorRT and `nvcc` itself: on a Jetson (JetPack 6.2) the headers are in `/usr/include/aarch64-linux-gnu` and the
libraries in `/usr/lib/aarch64-linux-gnu`, which CMake searches by default, so it needs no argument; a laptop whose TensorRT is a pip layout
gives `-DAIGP_TRT_ROOT=DIR` (`ros2_ws/build.sh --base ~/aigp_ros2 -DAIGP_TRT_ROOT=/opt/trt103`). Without CUDA or TensorRT the configure
**fails** (it never builds a CPU-only graph unasked). The engines are built by `net_engine.py` with the board's `trtexec`
(`/usr/src/tensorrt/bin/trtexec`; `--builder python` where there is none), from the ONNX files the push sent; an engine copied from another
machine is refused (its sidecar names the TensorRT and the GPU). Then `python3 tools/preflight_day_one.py --drone DRONE`
([Day-one preflight](day-one-preflight.md)) checks all of it.

## 2. Check

On the board, after the build:

```
python3 tools/preflight_day_one.py --drone DRONE --run runs/planned/ml_gsc_course_tilt00_lap60.yaml
```

[Day-one preflight](day-one-preflight.md) lists what it checks. The Python launcher's own check (`./run DRONE PROFILE --check`) went
with the launcher on 2026-12-08. Two things it did are done by hand now:

- **The board has this checkout.** It refused a profile, a spline or a map on the board that was not byte-identical to the
  laptop's (runs 0120-0135 flew a whole session of the wrong yaw law on a stale pair). Push before a launch: the push writes this
  checkout's revision to the board (`~/code_revision.json`), and a run's `bundle.json` records
  the content and the sha256 of the run file and of each layer under it, and the sha256 of the calibration, the FC dump and the course's map, knots and table.
- **The override mask.** PREFLIGHT reads the FC dump named for the run (`fc_dump:` in the run file or its profile, or
  `launch: fc_dump:`; with none of them the drone's ONLY `~/target/fc_config/DRONE/*/dump_all.txt`, and two or more is refused
  listing them, never "the newest"), never the FC, and that dump must say the run's `override_mask` (15). If the FC was changed, on
  the board `python3 ~/target/msp/fc_override_mask.py 15 --date YYYY-MM-DD --why NOTE` makes the FC's
  `msp_override_channels_mask` 15 and dumps the FC into a new `~/target/fc_config/DRONE/<date>_<n>_mask15_NOTE/` (the board has no
  clock, so the date is typed). **The FC reboots once or twice: battery in, props OFF, disarmed.** Copy that folder into
  `onboard/fc_config/DRONE/` here (`scp -r DRONE-wifi:~/target/fc_config/DRONE/FOLDER onboard/fc_config/DRONE/`) and commit it.

## 3. The dry run and the flight

Both are the drone launch, typed on the board. [How to fly a flight test](flight-test.md) is the ordered procedure, and
[Day one on the drone](#day-one-on-the-drone), step 9, says what each prints and what to read:

```
ros2 launch aigp_nodes drone.launch.py run:=runs/planned/ml_gsc_course_tilt00_lap60.yaml                # props OFF: the dry run (the default)
ros2 launch aigp_nodes drone.launch.py run:=runs/planned/ml_gsc_course_tilt00_lap60.yaml fly:=true      # PROPS ON: the flight
```

Without `fly:=true` the throttle never leaves idle. On a profile that names `camera_tilt_planned_deg` (se3's heading table is
planned for that camera tilt, [Calibrate a drone](calibrate-a-drone.md) section 9), PREFLIGHT also measures the camera on the pad:
if its tilt is more than 4 deg (`--pad-tilt-tol-deg`) from the planned one the board shows `NOT TAKING OFF` with both tilts and the
table that fits. Change the tilt in the run file (or the mount), never the FC.

At any moment: **override off** = the pilot flies (HANDBACK); **disarm** = motors off. Ctrl-C in the ssh session ends the launch:
never while the drone is in the air ([How to fly a flight test](flight-test.md)). A launch is a child of its ssh session, so type it
inside `tmux` on the board: the Python launcher started its process detached, and nothing does that for a launch.

### Changing something for one run

A run file fully determines a run and is committed, so the exact configuration that flew is in the repository: copy the file, change
the key in the copy (an option at the top level, a parameter of `params.yaml` under `params:`, never the shell), push, and launch the
copy ([One run file](run-file.md), [Tune a parameter](tune-a-param.md)).

## 4. After the run

From the laptop:

| Command | Fetches | Lands in |
|---|---|---|
| `./sync-drone.sh DRONE quick RUN --wifi` | this run **without** `camera.mkv`, a few MB, seconds | `flightlogs/quick/DRONE/RUN` |
| `./sync-drone.sh DRONE pull` | every run, videos and all | `flightlogs/DRONE/RUN` |

Then `python3 onboard/pad_run_report.py DIR` reads the fetched copy. The board keeps the whole run, so after a `quick` the video is
only deferred.

A pull also mirrors the board's `~/target` into `jetson-mirror/target/DRONE/` and lists every
file that differs from `onboard/` (`./sync-drone.sh DRONE diff FILE`, `take FILE` to adopt a
board-side edit). A flight of `drone.launch.py` also records `camera.mkv`, about 1 MB a second, from 10 s before the arm (2026-12-08;
`record_video:=false` leaves it out). `quick` does not fetch it, `pull` does. Flight logs live under `~/Documents/AI Grand Prix/flightlogs/` (or
`flightlogs:` in `local.yaml`), never in the repository. What is in a run and how to read it:
[Logging and reading a run](../architecture/logging.md).

After each fast flight, compare it with the simulator's plant (read-only, and says whether the flight covered enough to refit from):
`python3 tools/sysid/plant_compare.py flightlogs/DRONE/RUN --out ~/plant_compare_RUN`; see [After each fast flight](after-each-fast-flight.md).

If no new run appears, the pilot never armed or PREFLIGHT never passed: read the launch's console.

## If a flight fails or crashes, check this first

**1. The map fusion: the view correlation (first flown 2026-12-08) against the fusion as 0185 flew it.** The day-one run file
`runs/planned/ml_gsc_course_tilt00_lap60.yaml` (and `runs/planned/ml_gsc_course.yaml`) fuse the gate fixes with
`gate_map_view_corr` on top of `runs/course.yaml`'s `gate_map_tau_c` 1 s and the measured floors and map term. That is the single largest
change from what flew 0185. It first flew on 2026-12-08 (Gimli's five and Legolas's four flights on the venue course, each to the
stop); before that it was validated on replays of 0135 / 0200 / 0185 and in the simulator only, and the
simulator is not yet faithful ([decision log](../history/decisions.md) 2026-12-06, `diagnostics/2026-12-06_fusion_ab`). Its fallback,
identical in everything else (the resolved bundles differ only in `est/settings` tau_c / view_corr / view_rho_* and `est/noise` floors and
map term), is `runs/planned/ml_gsc_course_tilt00_lap60_asflown_fusion.yaml`: tau_c 0, floors 0.30 / 0.20 m, an isotropic 0.5 m map
term, view_corr off.

How to tell from the run (`csv/mapgate.csv`, `csv/est.csv`, `events.txt`; [Logging and reading a run](../architecture/logging.md)):

- **Which fusion flew**: `bundle.json` / `resolved_run.json`, `est.settings.view_corr` and `tau_c`. In `mapgate.csv` the `deweight`
  column is 1 on every row under the as-flown fusion; with view_corr it is the down-weighting of each fix (1 + the correlated earlier
  fixes of that gate within 1 s; on the replays a median of about 21, the count rule about 30).
- **The innovation against what the filter assumed**: `nis_f` is each accepted row's NIS under the covariance the filter used
  (down-weighted); `nis` the row's own. On the replays the accepted rows' `nis_f` p99 is about 0.2-0.4. Accepted rows whose `nis_f` runs
  far above that, at the gate where things went wrong, are fixes the filter trusted too much; `deweight` in the tens while the estimate
  drifts away from the fixes is the opposite (fixes discounted).
- **Rejects**: `accepted` 0 rows and their `status` (`ambiguous`, `no_match`, `duplicate`, `near_field`, `stale`); a run of rejects
  of one gate just before the failure.
- **Fused against filter jumps**: `est.csv` `px, py, pz` stepping by more than a few tenths of a metre at a single accepted fix while
  `sig_p` is small, or a `LOST` / relocalisation line in `events.txt`.

The decisive check: replay the flight through the graph with each file and compare (`drone.launch.py run:=FILE bench_replay:=CASE.json`,
[One run file](run-file.md); the scorers this comparison used, `tools/fusion_ab/`, are at the tag `archive/pq2-full-research`).
**To switch**: fly
`run:=runs/planned/ml_gsc_course_tilt00_lap60_asflown_fusion.yaml` in place of the day-one file (the preflight:
`python3 tools/preflight_day_one.py --drone DRONE --run runs/planned/ml_gsc_course_tilt00_lap60_asflown_fusion.yaml`).
On the venue course it is `runs/planned/ml_gsc_pq1_walked_frodo_0212_tilt00_lap60_asflown_fusion.yaml` (2026-12-08).
