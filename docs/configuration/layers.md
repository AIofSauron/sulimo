# Configuration layers

A run's settings come from two independent stacks, both resolved **on the board** by
`seqlib/args.py parse_args` (the parser of `start_sequence.py`, which flew 0185; the launch calls it through
`tools/ros2/bundle.py`), never flattened into flags on the laptop:

- **Options**: the ~220 `start_sequence.py` options (`--hover-alt`, `--course-cruise`, ...), from
  four layers, and in the ROS 2 graph a fifth: the run file (below).
- **Parameters**: the 160 keys of `flight_client/params.yaml` that the estimator, the detectors
  and the vision path read (`ESKF15_SIGMA_A`, `LOC_MAX_RANGE_M`, ...). A run yaml's `params:`
  block layers over that file ([Parameters](params.md)).

```mermaid
flowchart TB
    subgraph options["Options (argparse dests)"]
        d0["board default<br/>seqlib/args.py build_parser"] --> d1["1. onboard/autonomy.yaml<br/>defaults: then drones.NAME:"]
        d1 --> d2["2. runs/PROFILE.yaml"] --> d3["3. runs/attempts/SESSION/NAME.yaml"] --> d4["4. the command line"]
    end
    subgraph prm["Parameters (params.yaml keys)"]
        p0["flight_client/params.yaml"] --> p1["params: of the profile"] --> p2["params: of the attempt"]
        p2 --> p3["derived: from options<br/>(#8209;#8209;native, #8209;#8209;gate-detector,<br/>#8209;#8209;drone, ...)"]
    end
    d4 --> run(["the run: meta.json config_provenance,<br/>params_snapshot, params_provenance"])
    p3 --> run
```

Nothing reads the environment (2026-11-11, `tools/test_no_environment.py`): no layer can come from the shell.

**The run file** (`runs/planned/<name>.yaml`, 2026-11-20; [One run file](../runbooks/run-file.md)): the ROS 2 graph's runs are
launched with `run:=runs/planned/<name>.yaml`, which names the drone and the profile it builds on (`profile: course`), may set any
option or `params:` key over the profile, and adds `launch:` (every launch argument), `node_params:` (the C++ nodes' parameters that are
not launch arguments) and `ros:` (the DDS domain and transport). A detector mode's options (`detector_mode`, `run_file.DETECTOR_MODES`)
go on the command line and outrank every yaml. `python3 -s tools/ros2/bundle.py --run FILE --print` shows what a file resolves to; the
run records it in `bundle.json` and `resolved_run.json`.

Every value lands in the run's `meta.json` naming the layer it came from: `config_provenance`
for options, `params_snapshot` (every key, its value, its source) and `params_provenance` (the
keys a layer changed) for parameters.

## See what a run resolves to

```
python3 -s tools/ros2/bundle.py --run runs/planned/ml_gsc_course.yaml --print     # what the launch would resolve, without launching
```

A launch resolves the same way and records it in the run (`bundle.json`, `resolved_run.json`).

!!! tip "What 0185 flew is the option defaults; the default profile is se3 (2026-11-11)"
    Since 2026-09-24 the board's own defaults and `autonomy.yaml` say what Gollum 0185 flew, and
    `start_sequence.py --drone gollum --print-config` resolves to the same arguments with or without
    `--profile course_0185` ([Provenance](../history/provenance.md)). Since 2026-11-11 (owner) the
    default profile, `runs/course.yaml`, is se3 in RATE (with `ml_gsc`, the launch's detector mode, since 2026-11-23): a change from what flew, for the ROS 2 graph
    ([Where the repository stands](../status.md)).

## Layer 1: `onboard/autonomy.yaml`

Drone and board facts. `defaults:` for every drone, then `drones.<name>:` on top, the name from
`~/.drone_name` on the board or `--drone` on the laptop. The per-drone entries carry what differs
per airframe: the accelerometer scale, the gyro-bias prior, the hover throttle and its battery
reference. Pushed with `./sync-drone.sh DRONE push`. Every key, its value, the board default and
the reasoning: [autonomy.yaml reference](autonomy-reference.md).

`params:` is **not** allowed in `autonomy.yaml`.

## Layers 2 to 4, as `runs/README.md` states them

!!! note "Included from `runs/README.md`"
    The text below is that file, included at build time, so it has one source. Two things in it
    describe the old repository rather than this one: only `runs/course.yaml` is carried of
    the five profiles in its table (the registry's `PROFILE_NAMES` declares `course` alone; the
    simulator's `gazebo.yaml` is in `SIM_PROFILE_NAMES`), and
    `course_knots: straight` needs `pq1_knots_straight.json`, which is not carried either
    ([Provenance](../history/provenance.md), "Left behind").

--8<-- "runs/README.md:3:"

## What the command line cannot carry

`fly:` and `dry_run:` are refused in every yaml: props-on is `fly:=true` on the launch's command line, typed
each time. And a parameter can no longer come from the shell: nothing reads the environment
(2026-11-11, `tools/test_no_environment.py`), so a variable spelt like one (`ESKF15_*`, `DET_*`, `LOC_*`, ...)
does nothing. On the command line a parameter is not an option of `start_sequence.py`
either; laptop tools take `--param NAME=VALUE`. How to change one for a flight:
[Tune a parameter](../runbooks/tune-a-param.md).

## Guards between layers

`parse_args` validates the resolved run before anything arms. Examples from `seqlib/args.py`
and the course profile's comments:

- a key that is not an option, or a value outside an option's choices, is refused at load,
  naming the file;
- `course_gates` (a count) and `course_stop_after_gate` (a knot) from the **same** layer are
  refused; from different layers the higher layer flies and the record says so;
- `--course-kx-xy` above 3 needs `--course-att-slew-dps` of at least 25;
- `LOC_MAX_RANGE_M` above 18 is refused on a course run (owner's rule, 2026-09-21);
- `--native-cuda require` (the default) is refused with `--native off`, so a laptop fake types
  `--native-cuda allow`;
- `--fence-up` must clear `--hover-alt`; a yaw law must be one the registry knows.
