# Walk the course to map it

Carry the drone through the course by hand and build the gate map from that one walk. Nothing flies. The map comes from
`tools/slam/gate_slam.py --walk`. What a laptop needs, every command with its options, and what to do when a step fails:
[How to run the course mapping](slam-how-to-run.md).

!!! warning "This repository no longer goes from a carried drone to a map on its own (2026-12-08)"
    The step that recorded a walk and logged each gate's corner pixels was `./run DRONE walk`, the Python flight program. That
    launcher is removed, and the C++ graph does not log corner pixels (`aigp_msgs/msg/Sighting.msg` has none). What is left here:
    the push and the checks (`./walk-course DRONE prep`), the solve of a walk that has its sightings (`./walk-course DRONE map`),
    and the step from the map to the course (`./walk-course DRONE course`). The recording and the sightings are made as walk 0212's
    were, which is the course we fly: [Recording a walk](#recording-a-walk).

!!! warning "The solve has run on one real walk, made outside this repository"
    Walk 0212 (Frodo, 2026-12-07) is `courses/pq1_walked_frodo_0212`: `measured_maps/2026-12-07_frodo_walk0212/README.md`.
    Everything else on this page was run against the laptop's fake FC, a rendered gate through the real detector process, and
    synthetic walks (PQ1 and ten other courses). See [What has been checked](#what-has-been-checked).

## At the course

**Before you leave**, rehearse the solve on the laptop with no drone. It takes under a minute and opens the map a clean walk produces:

```
./walk-course demo
```

**At the course**, props off, battery in, drone on level ground at the start:

1. `./walk-course gollum prep` checks this laptop and the drone's camera file and pushes this checkout. It stops at the first thing that is wrong and says what.
2. **Record the walk** on the board and carry the drone round ([Recording a walk](#recording-a-walk), [The walk](#the-walk)).
3. **Make the sightings** from the recording. This repository does not do that ([Recording a walk](#recording-a-walk)).
4. `./walk-course gollum map RUN` solves the run and opens the map.
5. **Read the map before you pack up** ([Reading the map](#reading-the-map)). A second walk costs a few minutes here and a trip later.

| Command | What it does |
|---|---|
| `./walk-course gollum prep` | the checks and the push |
| `./walk-course gollum map RUN` | solve the run (`map 0212_manual_1`) and open the map: the copy on this laptop that has its sightings, as it is. Without one, or with no RUN (the newest `NNNN_walk`), it fetches the run from the board first |
| `./walk-course gollum course` | DAY ONE: the mapped walk named as PQ1's openings, `courses/NAME/`, its table and run file ([below](#from-the-map-to-the-course-day-one)) |

Add `--usb` for the cable or `--host ALIAS` for another ssh name, and `--reference flight_client/course_map_pq1.json` to score the map against a course you already have.

The map, `map.html`, is written to the run's own folder, next to `map.json` and the solver's output in `solve.txt`. The page is one file with nothing to fetch, so it opens with no internet and can be sent to someone as it is.

## Recording a walk

What the solve needs is one run folder with three tables in its `csv/` (`tools/slam/gate_slam.py` names any that is missing):
`fc_imu` (the FC's IMU on the board's clock), `walk_camera` (the camera file the walk was made through, whole) and `walk_sight`,
one row per gate sighting **with its 8 corner pixels**, which the solve measures again through the camera file.

1. **The recording** is the flight logger's, `onboard/sysid_logger.py`, started by hand on the board and ended with Ctrl-C. It only
   reads the FC (MSP requests, never an RC frame or an arm), and it records while the FC is disarmed:

    ```
    python3 ~/target/sysid_logger.py --name walk
    ```

    **Not `manual_flight.py`.** That command runs the same logger with `--armed-only`, which writes a folder only from an arm to a
    disarm, and a walk is never armed. On the fake FC, 5 s never armed: the logger by hand writes `0001_walk` with its
    `flight.aigplog`, and with `--armed-only` it writes no folder (2026-12-08).
2. **The sightings** come from the recording's video, through the ML main net, offline. That was done in the PQ1 repository
   (`AIGP-Physical-Qualifier`, branch `frodo-ml`) for walk 0212, which was recorded this way (`0212_manual_1`, 544 s, never armed):
   `measured_maps/2026-12-07_frodo_walk0212/README.md` says what was run. Nothing in this repository writes `walk_sight` or `walk_camera` from a
   video. `./sync-drone.sh gollum pull` brings the run with its video.
3. With the three tables in the run's `csv/` on the laptop, `./walk-course gollum map RUN` solves it and fetches nothing. A `pull`
   puts the run under `flightlogs/gollum/RUN`, so that is where the tables go; a copy under `flightlogs/quick/gollum/RUN` that has
   them is taken first. With no copy that has `csv/walk_sight.csv`, `map` fetches the run from the board (`quick`), which never has
   the sightings, and stops saying so. [Solving it](#solving-it) has the
   command by hand, on any folder.

Corner pixels in the C++ graph's own log would make this one step again. It is not built.

## Before you go

1. **Check the calibration is this camera's, as it is mounted now** ([Calibrate a drone](calibrate-a-drone.md)). The lens file sets every distance: a focal length 1 % long reads every range 1 % long.
   The mount's tilt is solved from the walk, so a droop does not need re-measuring first, but a lens or focus change does need a new calibration.
2. Push, props off, battery in: `./walk-course gollum prep` (or `./sync-drone.sh gollum push` alone).

## The walk

1. **Put the drone on level ground, start the recording and leave it alone for 10 s.** That stillness is what seeds the gyro bias and the first gravity vector.
   The map's frame is where the drone sits and the way its nose points, so put it in the start box facing the way a flight starts.
   **If no gate is in view from there, go straight to where one is.** The map's shape does not suffer, but where it sits against
   the start box is only as good as the carry to the first gate. On synthetic walks (2026-11-28), a first gate 13 s into the walk put
   the map 6-16 cm off the start, and one 20 s in put it 26-58 cm off. With a gate 6-8 m from the start box and in view, it was
   1-6 cm. When the nearest gate in view was 13-18 m away, it was 11-14 cm.
2. Carry it at chest height, level, camera forward, with nothing in front of the lens.
3. Go to the gates in order. **At each gate, stop for about 3 s in front of it, on its line, 3-4 m out, facing it.** Each stop is a zero-velocity measurement, the strongest thing a walk adds.
4. **Then see it from behind.** Walk through it, or round its side (2 m or more from the opening's centre, clear of the frame), and stop again about 4 m behind it, on its line, facing back at it. A range bias partly cancels between opposite views. You do not have to walk through any gate: walking round them maps the gates as well ([below](#walking-round-the-gates)). Walking through adds one thing, which way each gate is raced.
5. **At the stop behind each gate, turn on the spot** in about six steps of 60 deg, holding each for a second or so. That sees the gates around you, and a frame with two gates ties them together directly; a flight's racing line almost never gets that. Turn in steps rather than a smooth spin: each hold is another stop.
   Do not skip it. On a figure of eight walked only facing ahead, the two halves were tied by nothing but the IMU across the middle,
   and the map's shape was 28-37 cm out. With the turn it was 1-2.4 cm (2026-11-28).
6. Stay within about 15 m of what you are looking at. Past 14 m a gate's normal is not used, and past 20 m its fix is not.
   A course with gates 40 m apart, walked with 20-30 s at a time and no gate in view, did not map. Only 2-3 of its 6 gates were
   within 3 m.
7. Finish standing still, then end the recording (Ctrl-C). Nothing on the board says how many frames saw a gate while you walk: the
   sightings are made afterwards.

### Walking round the gates

Walking through the gates is optional (2026-11-11). On synthetic walks of the PQ1 course through gollum's lens file
(`tools/slam/synthetic_walk.py --pattern`), going round each gate does as well as going through it. Standing only in the
middle of the course and turning does not, once the detector cannot see a gate side-on:

| Route | Every gate seen | No sighting over 60 deg off a gate's axis | Over 45 deg |
|---|---|---|---|
| Through each gate (`gates`, about 4 min) | 11/11, 2.4 cm | 11/11, 2.3 cm | 11/11, 9.1 cm |
| Round each gate: before it, behind it, turning (`open`, about 7.5 min) | 11/11, 1.5 cm | 11/11, 1.9 cm | 11/11, 1.8 cm |
| Only the middle of the course, turning (`middle`) | 11/11, 1.3 cm | 10/11, 7.4 cm | 9/11, 5.15 m |

Each cell is the gates found and the plan rms against the course map. The numbers were made again on 2026-11-28
(`diagnostics/2026-11-28_slam_tracks/`). Until then the `gates` walk crossed gate 6 backwards on its way to it, and the numbers were
1.9, 1.8 and 8.8 cm. The off-axis limit stands in for a detector that
cannot see an opening edge-on; how far off its axis the walk's detector really finds a gate has not been measured. From
the middle most gates are seen from the side, because a course's gates face along its racing line. So stand on each
gate's line, in front of it and behind it.

Without a crossing the map cannot say which way a gate is raced: every gate is flagged `not walked through`, and that
direction has to come from the race order. Positions and the line each gate faces along are unaffected.

## Reading the map

`./walk-course DRONE map` opens the page by itself. `python tools/slam/show_map.py map.json` draws any solved map, a flight's too.

- **Count the gates first.** The first tile is how many the solve found. Fewer than the course has means a gate was never seen for long enough. More means something else was taken for one, and it usually shows up standing where no gate is.
- **Look down on it** (Above, the default). Each gate is a bar with an arrow for the way it was walked through. The grey line is where you went, and the dots are your stops. A path that crosses a wall or a gate far from where it stands means the solve did not hold together.
- **Turn it** (From south, From east, Orbit) to check heights, and to tell a double gate's two halves apart.
- **A flagged gate needs another pass while you are there.** `few sightings` means it was hardly seen: stop at it for longer. `not walked through` means the map cannot say which way it is raced: expected on every gate of a walk that went round them. A gate too high to walk through is not flagged, and its angle is shown both ways.
- **North on this map is the way the nose pointed at the start**, not compass north, and height is above the start.
- A ring is two standard deviations of the gate's position. Rings grow with distance from the start, because the map's origin is pinned there, so a big ring far away is normal.

## Solving it

`./walk-course DRONE map` does this, and keeps everything the solve did in the run's `slam/` folder for analysis
([Logging a solve for analysis](slam-how-to-run.md#logging-a-solve-for-analysis)). By hand, in the `aigp` env on the laptop:

```
python tools/slam/slam_run.py walk "$LOGS/quick/gollum/NNNN_walk" --out "$LOGS/quick/gollum/NNNN_walk/slam"
python tools/slam/gate_slam.py --walk "$LOGS/quick/gollum/NNNN_walk" --out map.json       # the same solve, nothing logged
```

Read the first lines before the table:

| Line | What you want |
|---|---|
| `camera:` | this drone's file. `NOT the file the drone ran on` appears when `--camera` overrode it |
| `sightings:` | most of them with corners. A sighting with none is left out |
| `re-solved against the board's own fixes` | range well under 1 %, normal under about 2 deg. Worse means the corner pixels and the camera file disagree: suspect the tap width |
| `standing still` | about one window per stop |
| `roll/pitch` | the FC against the raw IMU, usually a degree or two: a disarmed FC leans on every footstep (below) |

Then the table scores the map against `flight_client/course_map_pq1.json`; `--reference none` prints the map alone. The tilt it prints is the mount's error against the file.

**A better calibration later needs no new walk**: `--camera calibration/gollum/new_camera_intrinsics.json` solves the same pixels through it.

The map is written in the frame of the first keyframe, the place the drone sat, nose along north. The solve does not name the gates, so `map.json` is not yet a `--gate-map-file`: `./walk-course gollum course` makes the flight's course from it ([below](#from-the-map-to-the-course-day-one)).

## From the map to the course (day one)

Design note (2026): day one "will be largely the same [as PQ1]... they're going to be rebuilding the course, so there's going to be
some small discrepancies, which is why we're going to be using Slam to find the new course, and then we'll use that as the map".
Walk at **0 deg** (steeper mounts are for fast flights only). Then, after `./walk-course gollum map`:

```
./walk-course gollum course [NNNN_walk] [--name NAME] [--drop-landmark K]
python tools/course/walked_course.py "$LOGS/quick/gollum/NNNN_walk" [--name NAME]      # the same, by hand
```

1. **Names every landmark** as the PQ1 opening it is, by geometry: the plan fit that takes the walk onto PQ1's survey (tried from every
   10 deg, the least turn of the near-best kept, as the solve's own score does), then one-to-one on 3-D distance. Heights separate
   9t from 9b.
2. **Refuses** (nothing is written), saying which gate and what to do: an opening with no landmark within 1 m after the fit (the walk
   missed it, or it moved more than a small change; a 9t seen only from far merges into 9b: stop close in front of and under the
   stack), a landmark that matches nothing (look at `map.html`; `--drop-landmark K` if it is not a gate), a match whose runner-up is
   within 1 m of it, a gate turned more than 20 deg, a stack whose openings do not stand on each other, a walked height more than
   0.5 m off its stand, a drone with no `pad_camera_height_m`.
3. **The frame is the walk's**: the start box where the drone sat, nose north, which is where the flight starts (the start pose
   comes from gate 1 against this map). The plan fit is only for naming; the course's offset from PQ1's survey as a whole is printed,
   and WARNED over 0.5 m or 3 deg (did the walk start in the start box, nose north?). Heights: the walk's are above the drone as it sat,
   so the drone's `pad_camera_height_m` (its calibration file) is taken off to put them above the floor; each opening is then flown at
   PQ1's stand height (1.394 / 4.093 m: the same frames on the same stands) with the walked height printed beside it (`--heights
   walked` flies the walk's). The stack is one frame: 9t and 9b share the sigma-weighted plan centre and through-line of their two
   landmarks, each keeping PQ1's direction of travel (9t southbound), so GSC's stack hypotheses and the map fusion see one stack.
4. **Prints each gate's shift** from PQ1's survey (N, E, up, plan, turn), its walked height, its sigma (the solve's own), sightings
   and crossings, and **writes** `courses/NAME/` (default `pq1_walked_NNNN`): `course_map.json` (PQ1's labels, race order and both laps;
   `_walk` holds the report), `knots.json` (PQ1's spline: each gate knot on its walked opening, each via knot carried by the gates
   either side of it), `walk_map.json`, `course.json` (every file by sha256), a heading table per camera tilt 0-45 deg (as PQ1 has; the startup and the pad pair
   the tilt with its table), the paced 0 deg table and their manifest (`tools/traj/make_tilt_tables.py --course NAME --tilts 0:0:5 --paced lap60 --gen-args "--v-max 4.5"`: heading and predicted gaps
   planned on THE WALKED MAP; on a Windows laptop through WSL, local.yaml `wsl_distro`), and
   `runs/planned/ml_gsc_NAME_tilt00_lap60.yaml` (the day-one run file with `course: NAME` and that table). It ends with the
   preflight's check 10 (`course`, `tilt table`) on that file.

The map is never edited by hand: a moved gate means a new walk, or the same walk solved again, and the command again.

## How it measures

The whole solve, stage by stage, with flight 0185 worked through: [Course mapping (SLAM)](../architecture/course-mapping.md).

- **Distance and orientation come from the camera file.** Each sighting is re-solved from its pixels (`tools/slam/camera_measure.py`): the same corners, K and distortion as the flight detector, at the detector's tap, with the file's tilt and lever arm. Its covariance comes from the camera's geometry, so a far gate's range is trusted as little as its pixels deserve.
- **Roll and pitch come from the raw IMU, not the FC.** A disarmed Betaflight runs its accelerometer correction at 10 x the gain (`imuCalcKpGain`: `imu_dcm_kp` 2500, so kP 2.5, a time constant of 0.4 s), so each footstep tilts its attitude. The solve filters the raw IMU forward and backward over 3 s instead. `--fc-attitude` uses the FC's.
- **The gate's mid-plane is the landmark**, so its two printed faces, 10 cm apart, land in one place.
- **Nothing in the solve knows the course.** Gates are found where the sightings land and placed from the sightings, the
  IMU and the baro alone. The only course knowledge it takes is the stand heights, and only when you give them:
  `--gate-heights 1.394,4.093` (PQ1's, m above the floor) holds each gate solved within 0.6 m of one to it, and the
  map's heights are then above the floor. Without them (the default since 2026-11-18) heights come from the data and
  are above the start, the drone's own height as it sat there; on 0185 they read about 16 cm high as a group.

## What has been checked

| Check | Result |
|---|---|
| Walk 0212 on Frodo, 2026-12-07: recorded by `sysid_logger.py`, sightings made in the PQ1 repository, solved by this repository's `gate_slam.py --walk` | 11 openings; it is the course we fly (`measured_maps/2026-12-07_frodo_walk0212/README.md`) |
| Real detector process on a rendered gate | corner pixels cross the pipe; re-solved to within a millimetre of the detector's own fix |
| The flight detector's own `estimate_pose_solvepnp`, at the tap | the same position and normal, within 3 mm and 0.1 deg (`tools/slam/test_walk.py`) |
| Synthetic walk of the PQ1 gates through gollum's lens file | 11 of 11 gates, 2 cm plan rms, the mount's tilt to 0.15 deg |
| The same, walking round the gates instead of through them, 2026-11-11 | 11 of 11 gates, 1.5-1.9 cm plan rms ([Walking round the gates](#walking-round-the-gates)) |
| Synthetic walks of ten other courses (`tools/slam/tracks.py`: loops, a slalom, lanes, a figure of eight, stacks, a double-wide pair, random layouts), frames hiding what is behind them, 2026-11-28 | with the full walk, every gate on 10 of 11 courses and the map's shape 0.6-2.4 cm. No gate's way through was ever scored wrong. A course with gates 40 m apart does not map (`diagnostics/2026-11-28_slam_tracks/`) |
| The flight solve of 0185 | unchanged, 0.109 m; 0.111 m since the stand heights stopped being assumed (2026-11-18); 0.099 m since a stack (9t over 9b) is one frame (2026-12-06) |
| The team's env from `environment.yml` (Python 3.10, numpy 2.2, pandas 2.3, OpenCV 5.0), 2026-11-11 | `tools/slam` 32 of 32, the demo and 0185 unchanged |

**The record step this page used to describe (`./run DRONE walk`) was never run on a real drone**, and it is gone; its fake-walk test (`onboard/test_walk.py`) went with it. A rendered corner has no glare, blur or detector error, so 2 cm is what the pipeline can do with clean corners, not what a walk will get. Flight 0185's own solve, on real sightings, is 0.111 m.
