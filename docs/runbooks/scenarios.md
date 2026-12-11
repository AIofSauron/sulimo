# Run anything from a yaml

One yaml file says what to run and what counts as a pass: a SLAM solve, a fake flight, a simulated hover or course, the
replay regression, a test suite, or building the simulator. One command runs it, on any machine:

```
python tools/scenario.py scenarios/slam_demo.yaml
python tools/scenario.py sim/scenarios/course_gazebo_tilt00_lap60.yaml --repeat 10     # a reliability batch
python tools/scenario.py sim/scenarios/hover_sim_rate.yaml --dry-run                   # the commands only, nothing runs
python tools/scenario.py --list                                # what is in scenarios/ and sim/scenarios/
```

Nothing comes from the environment. The scenario holds every option of the run. What differs between machines (where ROS,
Betaflight and the results live) is in `local.yaml`, never in the scenario. Every key is checked, so a misspelt one stops
the run before anything starts.

## The scenarios in the repository

Those that need a simulator are in `sim/scenarios/`, with what they start and score with in `sim/tools/`; the rest are in
`scenarios/`. Nothing under `sim/` is pushed to a drone.

| File | Kind | What it runs | Where |
|---|---|---|---|
| `slam_demo.yaml` | slam | a synthetic walk of the PQ1 gates through gollum's lens file, solved and scored (`./walk-course demo`) | any machine |
| `slam_flight_0185.yaml` | slam | the map from flight 0185's own sightings (the regression baseline) | any machine |
| `slam_walk.yaml` | slam | the map from a recorded walk: copy it and set `path:` | any machine |
| `slam_walk_round_gates.yaml` | slam | a synthetic walk round the gates, never through one, with the map over time | any machine |
| `slam_track_stacks.yaml` | slam | a synthetic full walkthrough of a test track that is not PQ1 (two double stacks, a gate out of reach, a double-wide pair, a start that sees no gate), scored against it | any machine |
| `fake_hover.yaml` | fake | the hover law against the fake FC and toy plant | the flight stack's Python |
| `fake_course.yaml` | fake | the course law in ACRO to gate 1 against the fake FC | the flight stack's Python |
| `sim/scenarios/hover_sim_rate.yaml` | sim | a 20 s hover on Betaflight 4.4.3's SITL in RATE, no Gazebo | Linux + ROS 2 |
| `sim/scenarios/course_gazebo_tilt00_lap60.yaml` | sim | **day one's first autonomous run**: `runs/planned/ml_gsc_course_tilt00_lap60.yaml` itself (se3 in RATE, `ml_gsc`, camera 0 deg up, about a minute a lap) on Gazebo with the camera stage, lockstep Betaflight. The smoke run after a change | Linux + ROS 2 + Gazebo, CUDA |
| `sim/scenarios/course_gazebo_tilt00_lap60_face_gate.yaml`, `..._worst_blur.yaml` | sim | the same with the face-gate heading; the same at the worst-case exposure (15 ms) | Linux + ROS 2 + Gazebo, CUDA |
| `sim/scenarios/course_gazebo_tilt05.yaml`, `tilt10`, `tilt15`, `tilt20`, `tilt25` | sim | `runs/course.yaml` (se3 in RATE, `ml_gsc`) with the heading table and the camera mount for that tilt: the tilt ramp, 25 deg being the competition table | Linux + ROS 2 + Gazebo |
| `replay_check.yaml` | replay | the regression replay against `regression/baseline/` | the flight stack's Python |
| `unit_tests.yaml` | tests | the quick suites (SLAM, the runner, the no-environment check, ...) | Python 3.10 with pytest |
| `setup_sim.yaml` | setup | builds Betaflight's SITL both ways, Gollum's configurations, the ROS workspace and native modules | Linux + ROS 2 |

The scenarios cut on 2026-12-08 (the flights in ANGLE, the course law in ACRO, V3 and V3_LEVEL, se3 on the 15 deg table, the
map from a Gazebo flight) are at the tag `archive/pq2-full-research`.

On Windows, a `sim` or `setup` scenario runs in WSL by itself: the same script, started inside the distribution named by
`local.yaml`'s `wsl_distro`.

## First time on a machine

1. **Python.** The `aigp` env (`conda env create -f environment.yml`) for slam, fake and tests. On Windows, `conda activate
   aigp` first. A conda-forge numpy run without activation dies with no message; the runner then prints `exit
   0xC06D007F ... conda activate`.
2. **`local.yaml`** at the repository root (copy `local.example.yaml`). For the simulator it needs only what differs from the
   defaults:

    | Key | Default | What |
    |---|---|---|
    | `results` | `~/aigp_results` | where results go; on WSL keep it on the Linux disk, since a sim logs to it while it flies |
    | `wsl_distro` | WSL's default | Windows: the distribution with ROS 2 Humble and Gazebo |
    | `ros_setup` | `/opt/ros/humble/setup.bash` | ROS 2's own setup script |
    | `ros_ws` | `~/aigp_ros2` | the workspace `ros2_ws/build.sh --base DIR` built |
    | `betaflight_lockstep` / `betaflight` | `~/betaflight-4.4.3-lockstep` / `~/betaflight-4.4.3` | the two SITL builds |
    | `sitl_configs` | `~/bf_sitl` | one folder per configuration `sitl_setup.py` made |
    | `flightlogs` | none | recorded runs, for replay cases that read one |

3. **The simulator**, once (and again after changing C++): `python tools/scenario.py scenarios/setup_sim.yaml`. It clones
   Betaflight 4.4.3 and installs Betaflight's own ARM compiler inside the clone (its Makefile refuses even the SITL
   without one; nothing system-wide, no sudo). Then it applies the repository's patches, builds both SITLs, loads
   Gollum's FC dump into the four configurations the scenarios name, and builds the ROS workspace and native modules from
   this checkout. A sim scenario warns when the workspace is older than the C++ it was built from.

## What a scenario holds

```yaml
kind: sim                      # slam | fake | sim | replay | tests | setup
description: one line for --list
drone: gollum
profile: gazebo                # runs/<profile>.yaml (fake, sim)
args: [--law, hover, ...]      # start_sequence options, one item each (fake, sim)
params: {ESKF15_IMU_LAG_S: 0.005}   # flight_client/params.yaml keys for this run (fake, sim)
sim:
  world: gazebo                # gazebo (headless, the camera) | none (sim.launch.py, no pictures)
  fc: betaflight               # betaflight (the SITL) | model (sim_node's own FC)
  lockstep: true               # Betaflight's lockstep build under Gazebo (the default there)
  sitl_config: gollum_lockstep # a folder under local.yaml's sitl_configs
  rtf: 0.5                     # lockstep only: the most the clock runs, x real time
  stage: false                 # the CUDA camera stage (needs nvcc and a GPU)
  look: venue
  plant_file: tools/ros2/plant/gollum_plant.yaml
  launch: {disturbance: pq1_0185_fit}   # more launch arguments
  record_truth: true           # /sim/truth to truth_<run>.csv beside the run (default)
score: [gates, freeze, link]   # sim/tools scorers to run on each attempt
repeat: 1
timeout_s: 880
expect:                        # the pass mark; every attempt is judged on it
  exit_code: 0
  phases: [TAKEOFF, HOVER, COURSE, LAND]     # in this order (others may sit between)
  land_reason: stop reached                  # part of LAND's reason
  checks: [seq_check]                        # these scorers must exit 0
  max: {strikes: 0, gates_outside: 0}
  min: {landmarks: 11}
  pass_rate: 1.0                             # the share of attempts that must pass (default all)
```

`slam:` takes `source` (synthetic, walk, flight or baseline), `path`, `camera`, `reference` (or `none`), `fc_attitude`,
`gate_heights` (the course's stand heights, m above the floor, when known), `oracle`, `show_map`, `pattern` and `max_off_axis` (a synthetic walk's route and detector limit), `track` (a synthetic walk's
course: a `tools/slam/tracks.py` name, `random:SEED` or a course map file, then also the reference) and `occlusion` (frames hide
what is behind them), `truth`
(a Gazebo flight's truth csv), `steps` (the map solved at N moments along the way) and `plots`. It runs
`tools/slam/slam_run.py`, which logs everything the solve did into the attempt's folder
([Logging a solve for analysis](slam-how-to-run.md#logging-a-solve-for-analysis)). `replay:` takes `cases` (none listed means all) and `keep`. `tests:` is a list of
files or folders: pytest where a file has test functions, otherwise the file run as a script, with `flight_client`,
`onboard` and `onboard/msp` on its import path. `setup:` takes `betaflight` (lockstep, realtime), `sitl_configs` (name,
drone, build, rate, dshot), `ros_ws`, `ros_workers` and `native`.

What a pass mark can name:

| Metric | From |
|---|---|
| `phases`, `land_reason`, `course_s`, `airborne_s` | the run's `events.txt` |
| `hover_alt_err_m` | `csv/cmd.csv`: the settled half of HOVER, estimate minus reference |
| `hover_drift_m` | the hover's farthest point from where it began: the simulator's truth when there is one, else the estimate |
| `cross_track_rms_m`, `cross_track_max_m` | `csv/course.csv` |
| `gates_forward`, `gates_inside`, `gates_outside`, `gate_margin_min_m` | `sim/tools/gates.py` on the true path |
| `strikes` | `STRIKE` lines in the launch's log (the plant hit something) |
| `plan_rms_m`, `yaw_rms_deg`, `tilt_deg`, `landmarks` | `score.json` from `slam_run.py` (`gate_slam.py --score-out`'s keys) |
| `checks.<scorer>` | each `score:` scorer's exit code |

## What you get

`RESULTS/<name>/<YYYYmmdd_HHMMSS>/`:

- `attempt_NN/`: each command's log (`launch.log`, `slam_run.log`, `score_gates.log`, ...), the run itself (`runs/NNNN_auto/`),
  the truth (`truth_<run>.csv`), and `attempt.json` (every metric, the reasons it failed, every command and its exit code).
- `summary.json`: the scenario as it was read, this machine's settings, the git commit and whether the tree had uncommitted
  changes, the pass rate and each metric's min, median and max over the attempts.

The console prints a line an attempt and the summary. The exit code is 0 when the pass rate reaches `expect.pass_rate`.

## The scorers by hand

`sim/tools/*.py` (gates, track, freeze, seq_check, link, fixes, esterr, clocks, timing, and `valid_gaps` by hand) read
`DIR/runs/RUN` and `DIR/truth_RUN.csv` with `--root DIR`, so they score any attempt:
`python3 sim/tools/seq_check.py 0001_auto --root ~/aigp_results/course_gazebo_tilt00_lap60/<stamp>/attempt_01`.

## No environment variables

`tools/test_no_environment.py` (in `unit_tests.yaml`) reads every file of the tree, no directory exempt, and fails on any
read or write of the environment, with two fixed rules and no list: ROS 2's own setup scripts may be sourced, and `gz sim`
(Mesa's GPU choice, which it reads from a variable alone) is handed the value of the committed `tools/ros2/gz_child.yaml` by
the two files that start it. Simulator runs that share a machine pick a committed slot (`--slot`, `tools/ros2/sim_isolation.yaml`: ROS domain,
gz-transport partition, Fast DDS port mapping); the bundle's `ros` section records it and the launch gives it to the graph's processes.
