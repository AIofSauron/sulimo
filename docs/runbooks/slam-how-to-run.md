# How to run the course mapping (SLAM)

Everything that builds a gate map without a survey: the hand-carried walk on a drone, the rehearsal with no drone, a map
from a flight's own log, the map page and the tests. Nothing flies. How to carry the drone and how to read the map are in
[Walk the course to map it](walk-the-course.md); this page is the commands. What the solve does, stage by stage, and flight
0185 worked through: [Course mapping (SLAM)](../architecture/course-mapping.md).

**New to this?** Run [flight 0185, start to finish](#flight-0185-start-to-finish) first. It needs nothing but this checkout: the
flight's sightings are in the repository, and it takes under a minute.

!!! warning "Not yet done on a real drone"
    The record step this page used to describe was removed on 2026-12-08 without ever running on a real drone. The solve has run
    on synthetic walks and on one real walk, 0212 on Frodo, which was recorded and detected outside this repository
    ([Recording a walk](walk-the-course.md#recording-a-walk)).

## What you need

| | |
|---|---|
| A terminal | Git Bash on Windows, or a Linux, macOS or WSL shell, in the repository's root |
| Python | the `aigp` env: `conda env create -f environment.yml` (Python 3.10 with numpy, scipy, pandas, OpenCV and PyYAML) |
| `local.yaml` | `flightlogs:` (`flightlogs_windows:` under Windows) for where fetched runs land; without it, `~/Documents/AI Grand Prix/flightlogs`. `python:` (`python_windows:`) if your env is not found by itself |
| ssh to the drone | the alias `DRONE-wifi` with your key on the board ([Setup](../getting-started/setup.md#reaching-a-board)); `--usb` uses `DRONE`, `--host ALIAS` any other |
| The drone's calibration | `calibration/DRONE/camera_intrinsics.json` in this checkout. `./walk-course DRONE prep` refuses without it, and every distance in the map comes from it |
| On the day | props off, a charged battery, the transmitter with someone and disarmed |

`./walk-course` picks the first Python that imports numpy, pandas, cv2 and yaml, in this order: `--python PY`,
`local.yaml`'s `python_windows:` / `python:`, `python3` and `python` on the PATH, then `envs/aigp` under `~/miniconda3` or
`~/anaconda3`. The Microsoft Store's `python3` stub fails the import and is skipped.

## 1. Rehearse with no drone

```
./walk-course demo
```

This builds a synthetic walk of the PQ1 gates through gollum's lens file, solves it the way a real walk is solved, scores
it against `flight_client/course_map_pq1.json` and opens the map. It takes under a minute. Expect `landmarks 11/11` and a
plan rms of about 2 cm. A real walk will do worse, because rendered corners have no glare, blur or detector error (flight
0185's own solve is 0.099 m).

The files go to `aigp_walk_demo` in your home folder (`~/aigp_walk_demo`; on Windows `C:\Users\<you>\aigp_walk_demo`).

## 2. At the course

`./walk-course` does not record the walk (the record step was removed on 2026-12-08). [Recording a walk](walk-the-course.md#recording-a-walk) says how
a walk is recorded and where its sightings come from. What it runs:

| Command | What it does |
|---|---|
| `./walk-course gollum prep` | checks this laptop and the camera file and pushes this checkout (`./sync-drone.sh gollum push`). It stops at the first problem and says what it is |
| `./walk-course gollum map RUN` | solves the copy of RUN on this laptop that has its sightings and opens the map. Without one, or with no RUN (the newest `NNNN_walk`), it first fetches the run without its video (`./sync-drone.sh gollum quick RUN`) |
| `./walk-course gollum course` | the mapped walk to the course the drone flies ([From the map to the course](walk-the-course.md#from-the-map-to-the-course-day-one)) |

A step is required: `./walk-course gollum` alone prints the usage.

Options go after the step, for example `./walk-course gollum map --reference flight_client/course_map_pq1.json`:

| Option | |
|---|---|
| `--usb` | the USB cable (ssh `DRONE`) instead of Wi-Fi |
| `--host ALIAS` | another ssh name for the board |
| `--python PY` | the Python to solve with |
| `--reference MAP` | score the map against a course map you already have. The default is none, since the course may be new |
| `--camera JSON` | solve through another camera file than the one the drone ran on |
| `--no-open` | write the page and leave the browser alone |

`./walk-course --help` prints the same.

## 3. What you get

In the run's folder, `<flightlogs>/quick/DRONE/NNNN_walk/`, beside the fetched log:

| File | |
|---|---|
| `map.html` | the map: one file with nothing to fetch, so it opens with no internet and can be sent as it is |
| `map.json` | the solved gates: each opening's centre (`opening_centre_ned`, m), the way through it (`through_axis_yaw_deg`), their one-sigma (`sigma_ned_m`, `sigma_yaw_deg`), `sightings` and `crossings`; the camera's tilt error; the walked path and the stops |
| `solve.txt` | the solver's printout. Its first lines are the checks ([Solving it](walk-the-course.md#solving-it)) |
| `slam/` | everything the solve did, for analysis: inputs, stages, residuals, plots ([Logging a solve for analysis](#logging-a-solve-for-analysis)) |

The frame is the drone's start: north is the way the nose pointed, and heights are above the start, down positive. It is
not compass north. `map.json` does not name the gates, so it is not yet a `--gate-map-file` for a flight.

Running `map` again re-solves the same log, so a walk can be solved as often as you like.

## If something goes wrong

| You see | Do |
|---|---|
| `no Python on this laptop has numpy, pandas, cv2 and PyYAML` | create the `aigp` env, or pass `--python PY` |
| `no calibration/DRONE/camera_intrinsics.json` | calibrate the drone first ([Calibrate a drone](calibrate-a-drone.md)) |
| `no answer from DRONE-wifi` | check that the laptop and the board are on the same Wi-Fi, and that the ssh alias and key work (`ssh gollum-wifi`). Or use `--usb` |
| `... has no gate sightings ...: nothing to map` | the run has no `walk_sight` table. A logger's recording has none until its sightings are made ([Recording a walk](walk-the-course.md#recording-a-walk)) |
| `the solve failed` | its output is in `solve.txt` |
| A Python tool dies with `0xc06d007f`, or exit 127 and no message (Windows) | a conda-forge numpy run without `conda activate`. Activate the env first. `./walk-course` does this for itself |

## By hand

What `./walk-course` runs, for when you want one piece:

```
./sync-drone.sh gollum push --wifi
./sync-drone.sh gollum quick NNNN_walk --wifi
python tools/slam/slam_run.py walk "<flightlogs>/quick/gollum/NNNN_walk" --out "<flightlogs>/quick/gollum/NNNN_walk/slam" --reference none
python tools/slam/show_map.py "<flightlogs>/quick/gollum/NNNN_walk/slam/map.json"
```

On Windows, `./sync-drone.sh` needs `python_windows:` in `local.yaml` (`./walk-course` supplies its own).
`python tools/slam/gate_slam.py --walk DIR --out map.json` is the same solve with nothing logged.

`gate_slam.py` for a walk:

| Option | |
|---|---|
| `--walk RUN_DIR` | the run's folder. It reads `csv/`, exporting `flight.aigplog` first when there is none |
| `--out map.json` | write the map |
| `--reference MAP` | score against a course map (default `flight_client/course_map_pq1.json`). `none` prints the map alone |
| `--camera JSON` | re-solve the same pixels through another calibration, for example a better one made later. No new walk is needed |
| `--fc-attitude` | roll and pitch from the FC instead of the raw IMU. A disarmed FC leans on every footstep, so this is for comparison only |
| `--verbose` | more of the solver's working |

`show_map.py map.json` writes `map.html` beside the map and opens it. `--out PAGE` writes elsewhere, and `--no-open`
leaves the browser alone. It draws any `gate_slam.py` map, a flight's included.

## A map from a flight's log

The same solver builds a map from a flight, with no walk and no survey map:

```
python tools/slam/gate_slam.py --out map.json                       # flight 0185, from regression/baseline/gollum_0185
python tools/slam/gate_slam.py --run-csv RUN/csv --out map.json     # any run exported by onboard/export_aigplog.py
python tools/slam/show_map.py map.json
```

0185 gives `landmarks 11/11` and a plan rms of 0.099 m against the survey (0.111 m with `--free-stacks`: [A stack is one
frame](#a-stack-is-one-frame)).

## What the solve knows about the course

Nothing, by default. Gates are found where the sightings land in the world and placed from the sightings, the IMU and
the baro; the course map is read only afterwards, to score the result (`--reference`). What it does assume is about
gates, not a course: they stand upright (only their yaw is solved), the detector knows their size (its range comes from
it), two gates are at least 1.2 m apart in plan unless one stands at least 1.3 m above the other, and such a stack is one
frame ([below](#a-stack-is-one-frame)).

It can take course knowledge in two forms, both only when you give them: the stand heights, and a whole course map as a
prior ([below](#a-course-map-as-a-prior)). The stand heights, when you know them:

```
python tools/slam/gate_slam.py --gate-heights 1.394,4.093 --out map.json     # PQ1's stands, m above the floor
```

Each gate solved within 0.6 m of a given height is then held to it (3 cm), after a first solve with every height free,
and the map's heights are above the floor. Without them they are above the start: the drone's own height as it sat
there, 8.5 cm up on the synthetic walk. On 0185 the heights move the plan from 0.099 to 0.100 m (from 0.111 to 0.109 m
with 9t and 9b solved apart) and put the gates on their stands; without them they read about 16 cm high as a group, and
9t and 9b's separation is 12 cm off. On the
synthetic walk the gates' heights against each other are within 1.5 cm either way. Give heights only for the course in front of you: a stand of
another height within 0.6 m of one given is pulled to the wrong one. `slam_run.py` takes the same flag, and a scenario's
`slam:` block `gate_heights: [1.394, 4.093]`.

A flight whose FC altitude never moves (a simulated Betaflight has no barometer) is read as having no baro, not as a
height of 0, so its only height datum is the start.

### A stack is one frame

On by default since 2026-12-06. Two gates within 1.2 m of each other in plan and at least 1.3 m apart in height, as PQ1's 9t over
9b, are two openings of one frame: from the second pass they share one plan position and one axis, and each keeps its own height
and its own direction of travel (9t is flown the other way). `map.json` lists each tied gate's partner in `stack_with`, and the
solve's log says `stacks_tied` per pass. On 0185 it takes the plan from 0.111 to 0.099 m and the heading from 2.50 to 1.67 deg
(9b's heading error from 6.2 to 1.7 deg); on the synthetic walks it changes a centimetre map by a millimetre
([what it does](../architecture/course-mapping.md#8-the-passes-run)).

```
python tools/slam/gate_slam.py --free-stacks --out map.json      # the openings of a stack solved apart, as before 2026-12-06
```

`slam_run.py` takes the same flag, and a scenario's `slam:` block `rigid_stacks: false`.

### A course map as a prior

Off unless asked for. A course map you already have, such as the PQ1 survey, holds the solved gates to its shape:

```
python tools/slam/gate_slam.py --walk RUN_DIR --prior-map flight_client/course_map_pq1.json --reference none --out map.json
python tools/slam/slam_run.py walk:RUN_DIR --prior-map flight_client/course_map_pq1.json --prior-seed --out OUT
```

| Option | |
|---|---|
| `--prior-map MAP` | the map. From the second pass each gate within 1.5 m of one of its openings is held to it; the map is turned and shifted onto the solve by unknowns of its own, so only the shape is held, never where the map sits against the start |
| `--prior-sigma M` | how hard, m each axis (default 0.5, about the largest move a rebuilt course is expected to have); `0` holds nothing (the seed alone) |
| `--prior-yaw-sigma DEG` | the same for each gate's axis (default 5) |
| `--prior-seed` | also start the front end from the map's openings |

A scenario's `slam:` block takes `prior_map`, `prior_seed`, `prior_sigma` and `prior_yaw_sigma`. `map.json` then names, per gate,
the opening it was held to (`prior_opening`) and how far it sits from it (`prior_offset_ned_m`).

Two cautions:
- **The course may have moved.** On a rebuilt course with moves of 0.15-0.5 m, a 0.5 m prior kept every move (95-104 %), and so did
  0.2 m; a tighter prior pulls harder. Check `prior_offset_ned_m` for gates the data moved.
- **Do not score a map against its own prior.** `--prior-map` and `--reference` the same map makes the score meaningless, and both
  tools warn when they are. A walk's default is `--reference none` anyway.

What it was tested on: [Course mapping, a course map as a prior](../architecture/course-mapping.md#a-course-map-as-a-prior-off-by-default).

The solver is built for slow passes (a walk, 0185's 1.5 m/s course law). On a simulated se3 flight at up to 8 m/s
(`scenarios/course_gazebo_default.yaml`, 2026-11-11) it found 22 landmarks for the 11 gates and a plan rms of 3.4 m: a
fast flight is not yet a source for a map.

## A video of a map being made

```
python tools/slam/map_video.py synthetic baseline:regression/baseline/gollum_0185 --out slam.mp4
python tools/slam/map_video.py walk:"$LOGS/quick/gollum/NNNN_walk" --out walk.mp4     # a real walk
```

One act a source (`synthetic`, `walk:DIR`, `baseline:DIR`, `csv:DIR`): the walk or flight played back from above, each
sighting drawn as the ray the camera measured, the map solved again on the data so far ten times along the way
(`gate_slam.run`'s time window), then the finished map against the course's own, gate by gate. In the `aigp` env; a
minute or two of solving a source.

## Logging a solve for analysis

`tools/slam/slam_run.py` runs the same solve as `gate_slam.py` and `./walk-course`, and writes everything it did into one
folder: what went in, what each stage did, the solution with every residual, the map, its score, plots, and where it all
came from. Nothing in it changes a number: flight 0185 scores 0.099 m, as `gate_slam.py` does.

```
python tools/slam/slam_run.py synthetic --out OUT                                 # the rehearsal walk
python tools/slam/slam_run.py synthetic:open@60 --steps 12 --out OUT               # round the gates, 60 deg limit, the map over time
python tools/slam/slam_run.py walk:"$LOGS/quick/gollum/NNNN_walk" --out OUT         # a real walk (no reference by default)
python tools/slam/slam_run.py baseline:regression/baseline/gollum_0185 --out OUT    # flight 0185's sightings
python tools/slam/slam_run.py flight:RUN_DIR --truth truth_NNNN_auto.csv --out OUT   # a Gazebo flight against its truth
```

The folder defaults to `local.yaml`'s `results:` (else `~/aigp_results`), under `slam/NAME_STAMP`; `--out DIR` puts it
elsewhere. Its `README.txt` lists every file and column. The main ones:

| File | What |
|---|---|
| `summary.json` | the headline numbers, the warnings, the timings, the command, the git commit, the package versions and the whole `Cfg` |
| `solve.log` | everything printed, including each pass's iterations |
| `input/` | the IMU, the attitude, the baro, the standing-still windows, and every sighting loaded with the reason any was dropped |
| `frontend/stages.csv` | each stage: the front end's landmarks, then each pass (landmarks, sightings, cost, iterations, tilt) and re-association |
| `solution/keyframes.csv.gz` | the solved path, and with a truth its error at each keyframe, nothing fitted |
| `solution/gates.csv` | per landmark: position, way through, sigmas, sightings, ranges, residuals, and its score against the reference |
| `solution/sightings_solved.csv.gz` | every usable sighting: its landmark, its residual in metres and in sigmas, its robust weight, where the solution puts it |
| `solution/residual_blocks.csv` | the cost by kind of residual: IMU, biases, baro, heights, sightings, normals, standing still |
| `map_over_time/` | with `--steps N`: the solve on the sightings up to N moments |
| `plots/` | the plan, the residuals, per landmark, the slow nuisances and the cost, the map over time |

Other options: `--reference MAP` or `none`, `--camera JSON`, `--fc-attitude`, `--gate-heights H,H`, `--prior-map MAP` and its
options ([a course map as a prior](#a-course-map-as-a-prior)), `--oracle`, `--seed`,
`--track TRACK` and `--occlusion` (a synthetic walk on another course, [below](#courses-that-are-not-pq1)),
`--jobs`, `--no-plots`, `--no-map-page`. A warning goes into `summary.json` and the log when the FC's altitude never
moves (no height datum), when a landmark matches no gate or a gate is not found, or when the prior map is the reference.

A scenario of kind `slam` runs this (`tools/scenario.py`), so its attempt folder holds the same files. Beyond the keys
above, its `slam:` block takes `pattern` and `max_off_axis` (a synthetic walk), `truth`, `steps`, `plots`, and `prior_map`,
`prior_seed`, `prior_sigma` and `prior_yaw_sigma`. See
`scenarios/slam_walk_round_gates.yaml`.

## Step through a solve

`tools/slam/trace_solve.py` runs the same solve and prints what each stage kept and dropped, in `gate_slam.run`'s order: what
was loaded, the screen with a count per reason, the IMU, every front-end landmark with its support and whether it was kept (and
which were merged and why), the back end's size, each pass, the map and the score. It takes the same sources as `slam_run.py`:

```
python tools/slam/trace_solve.py baseline:regression/baseline/gollum_0185              # flight 0185 (about 25 s)
python tools/slam/trace_solve.py flight:RUN_DIR                                        # a flight exported to csv/
python tools/slam/trace_solve.py walk:RUN_DIR                                          # a real walk (no reference by default)
python tools/slam/trace_solve.py synthetic --out DIR                                   # the rehearsal walk, made into DIR
python tools/slam/trace_solve.py baseline:regression/baseline/gollum_0185 > trace.txt  # keep it
```

Options: `--reference MAP` or `none`, `--camera JSON`, `--fc-attitude`, `--gate-heights H,H`, and for a synthetic walk
`--out DIR`, `--seed`, `--track` and `--occlusion`. It writes nothing but its printout, and a synthetic walk's own files into
`--out`.

It checks itself: its front end's counts must equal those of `gate_slam.run`'s own trace, and the line
`the front end above agrees with run()'s: yes` says they do. If they do not, `run()` has changed and `trace_solve.py` has not:
it exits 1. The `logged_as` column names each landmark by what the flight's onboard fusion called its sightings (a flight's
`mapgate` gate and status). It is printed for the reader and never read by the solve; a walk has none.

## Draw a map against its course map

`tools/slam/score_plots.py` reads a `slam_run.py` folder that was solved with a reference and draws two figures into its
`plots/`:

```
python tools/slam/score_plots.py OUT                       # OUT/plots/plan_error.png and heading_error.png
python tools/slam/score_plots.py OUT --out FIGS            # somewhere else
python tools/slam/score_plots.py OUT --reference MAP       # when summary.json's reference path is not on this machine
```

| Figure | Left | Right |
|---|---|---|
| `plan_error.png` | from above, in the reference's frame: the solved path, each reference gate's frame, and an arrow from it to where the solve put that gate, `--plan-mag` (20) times its real length | the plan error per gate, cm, with the rms |
| `heading_error.png` | each reference gate's frame, and the solved gate's frame on the same centre turned by its heading error x `--heading-mag` (5) | the signed heading error per gate (+ is turned clockwise, seen from above), whiskers at the solve's own one sigma, and each gate's sightings |

The map is put into the reference's frame by `gate_slam.score`'s own fit (a turn and a shift in plan, no scale), and the plan rms
computed here must equal `score.json`'s before anything is drawn, so the figures show the score's numbers. The errors are
after that fit: they measure the map's shape, not how it sits against the start
([what the error means](../architecture/course-mapping.md#10-the-score-score-and-what-its-error-means)). A folder solved with
`--reference none`, a real walk's default, has no score: `score_plots.py` says so. Solve it again with `--reference MAP`.

The figures for 0185 and what they show: [Course mapping, worked example](../architecture/course-mapping.md#worked-example-flight-0185).

## Flight 0185, start to finish

Everything here is in the repository: `regression/baseline/gollum_0185/` holds flight 0185's FC stream and its 10,506 sightings
(2026-09-22, `V1pV2`, the course law in ANGLE). From the repository's root, with a Python that has numpy, scipy, pandas, OpenCV and
matplotlib (the `aigp` env):

```
python tools/slam/trace_solve.py baseline:regression/baseline/gollum_0185                         # 1. every stage, printed
python tools/slam/slam_run.py baseline:regression/baseline/gollum_0185 --out ~/aigp_results/slam/0185   # 2. every number, to files
python tools/slam/score_plots.py ~/aigp_results/slam/0185                                         # 3. the two figures
python tools/slam/show_map.py ~/aigp_results/slam/0185/map.json                                   # 4. the map page, in a browser
```

What to expect (2026-12-06, a stack as one frame, on Windows with Python 3.12.14 and numpy 2.5.2; each step 25-80 s, by machine):

| Step | Look for |
|---|---|
| 1 | `usable: 5448`; `landmarks made 23`; `merged: front-end landmarks [17, 19]`; `stacks_tied 1` on passes 2 and 3; `the front end above agrees with run()'s: yes`; `final: 11 gates`; `plan rms 0.099 m rigid` |
| 2 | the same score as its last line; `summary.json` with no warnings; `README.txt` lists every file and column |
| 3 | `plan rms 9.9 cm (score.json agrees); heading rms 1.67 deg; the fit turned the map -2.07 deg` |

With `--free-stacks` on steps 1 and 2, the numbers before 2026-12-06: `plan rms 0.111 m rigid`; `11.1 cm`, `2.50 deg`, `-2.77 deg`.

Any other number means the solver, the baseline or the Python has changed: read `summary.json`'s `provenance` (the commit and the
package versions) and compare with the line above.

On Windows in Git Bash, `python` can be the Microsoft Store's stub, which fails. Run the env's own `python.exe` (the path
`local.yaml`'s `python_windows:` names), or activate the env first. A conda-forge numpy run without `conda activate` dies with
`0xc06d007f` ([If something goes wrong](#if-something-goes-wrong)).

## The map being made, in the 3D simulator

`tools/slam/gz_slam_show.py` plays a walk or a simulator flight into Gazebo's course. Each sighting is drawn as a ray
from the drone, and each gate of the map stands in the world as a cyan outline. The outlines appear and settle onto
Gazebo's own gates as the map is solved again on the data so far. It runs in two steps:

```
python tools/slam/gz_slam_show.py prep synthetic:open@60 --out walk.npz                         # the aigp env, a few minutes
python tools/slam/gz_slam_show.py prep flight:RUN_DIR@TRUTH_CSV --out flight.npz                # a scenario's attempt
python3 -s tools/slam/gz_slam_show.py play walk.npz --bundle RUN_DIR/bundle.json --out DIR --speed 3 --slow 2   # WSL, ROS sourced
```

- **Sources.** `synthetic[:PATTERN][@DEG]` is a synthetic walk made on the spot, with `synthetic_walk.py`'s
  `--pattern` and `--max-off-axis`. `flight:RUN_DIR@TRUTH_CSV` is a Gazebo flight: an attempt's `runs/NNNN_auto` and
  its `truth_NNNN_auto.csv`, from `~/aigp_results/<scenario>/<stamp>/attempt_NN/`.
- **prep** solves the map at `--solves` moments (24 by default), in parallel. The solve reads nothing from the truth or
  the course map; those are read afterwards, to place the map and score it.
- **Placement.** The map is put into the world by the drone's true pose at the solve's first keyframe, and by nothing
  else: no fit to the gates. So an outline off its gate is the solve's own error, drift included.
- **Height on a flight.** The simulated Betaflight has no barometer: `fc_altitude` is 0 throughout a Gazebo flight, so
  its map has no height datum. Its outlines are raised by one constant, the median height error, and the picture says so.
- **play** needs a bundle of the Gazebo profile for the world, such as any Gazebo attempt's `bundle.json`. It writes
  `DIR/gazebo_slam.mp4` at 1920 x 1080, with four panels: an orbiting camera on the course, the chase camera, the
  drone's own camera (with V3's fixes on a flight), and a per-gate scorecard. Stills go in `DIR/stills/`.
- **Speed.** `--speed` sets the video's pace. `--slow 2` renders at half that pace for twice the pictures per second
  of video, and takes twice as long.

From 2026-11-11, both in the course's own frame with no fit:

- The `open` walk with the 60° limit finished at 11/11 gates and 2.7 cm plan rms.
- The full-course flight `course_gazebo_rate_v3` attempt 1 (the course law in RATE, V3, two laps) finished at 11/11
  gates and 0.31 m plan rms. Fitted as `gate_slam.py` scores it, that's 0.093 m.

## Synthetic walks

To work on the solver without a drone:

```
python tools/slam/synthetic_walk.py OUT_DIR             # a walk's run folder: the PQ1 gates through gollum's lens file
python tools/slam/gate_slam.py --walk OUT_DIR --out OUT_DIR/map.json
```

`--pattern` picks the route: `gates` (the default) stops before each gate and walks through it; `open` stops before and
behind each gate on its line, goes round it and turns on the spot, never through one; `full` is the whole of
[The walk](walk-the-course.md#the-walk): a stop before each gate, through it, a stop behind it facing back, the turn on the
spot, and at the end back to the first gate; `middle` only turns on the spot in the middle of the course. Every leg from
one gate to the next goes round any gate in its way. `--max-off-axis DEG` drops every sighting of a gate more than DEG
off its axis, as a detector that cannot see an opening side-on (default: no limit). `--occlusion` hides a corner behind
another gate's frame (default: every gate is seen through every other, as the PQ1 numbers on these pages were made).
What each route gets is in [Walking round the gates](walk-the-course.md#walking-round-the-gates).

The folder holds the CSVs a real walk exports, and beside them `track.json` (the course it was made on, a course map) and
`truth.json` (what the walk did: its length, each gate's true crossings and sightings).

### Courses that are not PQ1

`--track` walks another course (default PQ1's): a name from `tools/slam/tracks.py`, `random:SEED`, or any course map
file. `python tools/slam/tracks.py` lists them with their checks, and `python tools/slam/tracks.py oval --out oval.json`
writes one as a course map.

| Track | What it tests |
|---|---|
| `oval` | eight gates round a 28 x 16 m loop; the same turned round, so a fitted score can swap the gates' names |
| `slalom` | seven gates weaving north, one way out to 48 m, each seen through or past the ones before it |
| `lanes` | two straight lanes of five identical gates, up one and down the other: the hardest layout to match a sighting by place |
| `figure8` | eight gates on a figure of eight, 30 m across, the walk crossing its own path |
| `stacks` | two double stacks, a gate 2.6 m up (out of reach, gone round), a double-wide pair 2.9 m apart, and a start that sees no gate |
| `big` | six gates about 41 m apart round a 100 x 50 m loop: stretches with no gate in range |
| `tight` | nine gates 4.5-6 m apart at every angle |
| `random:SEED` | ten gates at least 6 m apart in a 36 x 30 m field, raced in nearest-neighbour order, one with a top opening |

`slam_run.py synthetic:full@60 --track oval --occlusion --out DIR` solves one and scores it against the track itself (a
`--reference` still overrides). With a truth, `summary.json`'s `gates_vs_truth` and `solution/gates.csv`'s `truth_gate`
and `err_*_unfitted` columns compare each gate with where it really stands, in the start's frame with nothing fitted.

`tools/slam/track_study.py --out DIR` runs every track by every route, with and without the 60 deg detector, frames
hiding what is behind them, and writes `results.csv`, `gates.csv`, `summary.md` and two figures. Its results and what
they mean: `diagnostics/2026-11-28_slam_tracks/README.md`.

What it found (2026-11-28):
- **The full walk.** On ten of the eleven courses every gate is found, with no extra landmark, and the map's shape is 0.6-2.4 cm.
- **The way through.** Over 119 walks, no gate's way through was ever scored wrong.
- **The tie to the start box.** It depends on what the start box sees:
  - 1-6 cm when a gate 6-8 m away is in view;
  - 6-58 cm when the first gate comes into view 13-20 s into the walk.
- **What fails.** A course with gates 40 m apart does not map. Walked facing ahead only, a figure of eight's two halves are 28-37
  cm apart.
- **Three faults in the solve found and fixed.**
  - A slow first turn was read as the gyro's bias.
  - A start that sees no gate put the map's origin off the pad.
  - A course that looks the same turned round was scored with its names swapped.

## Tests

```
python -m pytest -q tools/slam                                                   # Python 3.10 with pytest (WSL: about 4 minutes)
```

- `tools/slam` covers the solver on synthetic walks, each sighting re-solved through the camera file against the flight
  detector's own pose, the map page, and the refusals. `test_tracks.py` covers the other courses:
  - each track's checks;
  - each walk crosses only the gates it means to;
  - frames hide what is behind them;
  - a symmetric course is not scored turned round;
  - a slow first turn is not taken for the gyro's bias;
  - one course with stacks, a gate out of reach, a double-wide pair and a start that sees no gate, solved and compared with its
    truth.
- `tools/slam/test_slam_run.py` solves flight 0185 through `slam_run.py` and checks every file and the score (0.099 m). On
  the same folder it checks that `score_plots.py` draws both figures with the score's own plan and heading rms and refuses a
  folder with no score, and that `trace_solve.py`'s front end agrees with `gate_slam.run`'s.

## Where it lives

| Path | What |
|---|---|
| `walk-course` | the course-day script |
| `runs/walk.yaml`, `onboard/start_sequence.py` (`--walk`) | the recording on the board until 2026-12-08. Nothing launches them now ([Recording a walk](walk-the-course.md#recording-a-walk)) |
| `tools/slam/gate_slam.py` | the solver, for a walk or a flight |
| `tools/slam/camera_measure.py` | each sighting re-solved from its pixels through the camera file |
| `tools/slam/show_map.py`, `map_view.html` | the map page |
| `tools/slam/slam_run.py` | the same solve, everything it did logged into one folder |
| `tools/slam/trace_solve.py` | the same solve stepped through, stage by stage, printed |
| `tools/slam/score_plots.py` | a logged folder's map against its course map: `plan_error.png`, `heading_error.png` |
| `tools/slam/synthetic_walk.py` | synthetic walks, for the demo and the tests (`--pattern`, `--max-off-axis`, `--track`, `--occlusion`) |
| `tools/slam/tracks.py` | test courses that are not PQ1, as course maps, and their checks |
| `tools/slam/track_study.py` | every track walked and solved, each gate against the truth |
| `tools/slam/map_video.py` | a video of a map being made, from above |
| `tools/slam/gz_slam_show.py` | the same in Gazebo's 3D course |
| `tools/slam/test_*.py` | the tests |
