# `runs/` -- one yaml per kind of run, one yaml per attempt

A run resolves four layers **on the board** (`onboard/seqlib/args.py`):

| layer | file | who writes it |
|---|---|---|
| 1 | `onboard/autonomy.yaml` | drone and board facts: `defaults:` then `drones.<name>:` |
| 2 | `runs/<profile>.yaml` | the run type. Complete and self-contained. Changed rarely, reviewed |
| 3 | `runs/attempts/<YYYY-MM-DD>_<am,pm>/<name>.yaml` | one attempt in one cage slot. May override **anything** |
| 4 | the command line | always wins |

The ROS 2 graph (`ros2 launch aigp_nodes drone.launch.py run:=...`, the default since 2026-11-11) reads one more file on top of
these: the **run file** `runs/planned/<name>.yaml`, a profile layer that names the drone and the profile it builds on and adds
`launch:` (the launch arguments), `node_params:` (the C++ nodes' parameters) and `ros:` (the DDS transport). See "Planned runs" below
and `docs/runbooks/run-file.md`.

**Every key is an argparse `dest`** -- `start_sequence.py`'s long option with `-` as `_`
(`--course-cruise` is `course_cruise`). `start_sequence.py --help` is the list. A key that is
not an option is refused at load, naming the file; so is a value outside an option's choices.

Two keys are not options:

- `params:` -- a mapping of parameters of `flight_client/params.yaml` (the same names:
  `DET_V2_BUDGET_MS: 30`, `LOC_MAX_RANGE_M: 18`), layered over that file by the board itself
  under this file's name (`params.override`; `meta.json` `params_snapshot` records every
  parameter with its value and its source). An unknown name, a value of the wrong type and a
  key some module has already read are refused, naming the file. Allowed in a profile or an
  attempt, not in `autonomy.yaml`. **`env:` is refused since 2026-09-21**, and nothing reads the
  environment (2026-11-11, `tools/test_no_environment.py`): a variable spelt like a parameter
  (`ESKF15_*`, `DET_*`, `LOC_*`, ...) does nothing.
- `fly:` and `dry_run:` are **refused at every layer**, naming the file. Props-on is a typed
  decision every time: `fly:=true` on the launch's command line.

The five profiles are the five runs `gate_hover.sh --mode` used to build:

| profile | was | what it is |
|---|---|---|
| `hover` | `--config hover_box.yaml` (mode 2, `hold_m 0`) | the 30 s hover in the small box, the gate outside it as the landmark |
| `gate_hold` | `--mode 2` | the hover cascade held `gate_hold_m` in front of the latched gate |
| `level` | `--mode 1` | level sticks, yaw 0, throttle only, on a gate-corrected ESKF |
| `circle` | `--mode 3` | one lap from the hover point, nose on the gate |
| `course` | `--mode 4` | the PQ1 course from the start box on the map fusion |

Which spline a `course` run flies is an attempt key: `course_knots: straight` (the nominal with a
straight run-in before each gate, METHOD §8; default `nominal`, the names are `course_path.KNOTS`).
`runs/course.yaml` pins `course_yaw: handoff` (since 2026-09-21), which reads no per-spline file, so that
one key is the whole swap. A plan yaw law (`--course-yaw plan`) reads that spline's own plan file.

How far to fly is the profile's `course_gates: 23` since 2026-09-21 (both laps, gate 1 crossed
three times; the board's own default too). A shorter attempt sets `course_gates: N`, or a
`course_stop_after_gate` knot: with both, the HIGHER layer flies (flag > attempt > profile) and the
record says so; a count and a knot from one layer are refused at load, naming both. The profile also pins the 10 min a
course attempt may take (`max_flight_s` 600, `max_session_s` 1500, `course_timeout_s` 600) and
`native: both`.

The declared list is `flight_client/aigp/registry.py` `PROFILE_NAMES`, which the
board and `onboard/test_run_profiles.py` read; a file here without a name there (or the
other way round) is a test failure, not a surprise on the pad. A profile that flies only in a
simulator (`gazebo.yaml`) is declared in `SIM_PROFILE_NAMES` instead: the parser
refuses it without `--fake`.

An attempt is committed to git next to `flight_plans/<same session>.md`, so the exact
configuration that flew is in the repo with the plan that asked for it.

## Planned runs (`runs/planned/`, 2026-11-20)

`ros2 launch aigp_nodes drone.launch.py run:=runs/planned/ml_gsc_course.yaml` (a dry run; `fly:=true` typed: props on) -- ONE file fully determines a drone run: the drone, the profile it
builds on, every launch argument (`launch:`), every C++ node parameter (`node_params:`) and the DDS transport (`ros:`). Examples:
`ml_gsc_course.yaml` (the default: `detector_mode ml_gsc` on `runs/course.yaml`), `ml_gsc_course_tilt00_lap60.yaml` (day one's first run), `ml_gsc.yaml`.
**Every file there flies ML + GSC, and every new one must** (Alexander, 2026-12-10; `tools/ros2/test_run_file.py` checks it), the ones still
named after another detector included (`v3*`, `ml.yaml`, `ml_course*`, `ml_pq1*`, `v1pv2_gsc*`); another detector is
`docs/runbooks/use-gsc.md`, "Flying another detector". What a file resolves to, without launching:
`python3 -s tools/ros2/bundle.py --run runs/planned/ml_gsc_course.yaml --print`. Every run records the file's content and the resolution
(`bundle.json`, `resolved_run.json`). A bare name is looked for in `runs/` only. See `docs/runbooks/run-file.md`.
