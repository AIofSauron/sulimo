# One run file: `run:=runs/planned/<name>.yaml`

Neel, 2026-11-20: environment variables "did screw us the last competition ... We want to be able to run like a JSON file or something. That'll make it very easy to see exactly what settings every single run uses. And also to plan those runs in advance."

```
ros2 launch aigp_nodes drone.launch.py run:=runs/planned/ml_gsc_course.yaml              # a DRY RUN: props off, the throttle never leaves idle
ros2 launch aigp_nodes drone.launch.py run:=runs/planned/ml_gsc_course.yaml fly:=true    # PROPS ON
```

and **nothing else** determines the run (except `fly:=true`, below): the drone, the profile it builds on, every launch argument, every output-affecting parameter of every C++ node, the DDS domain. The bench replay is the same launch with `bench_replay:=CASE.json` (its content is recorded too).

## The file

`runs/planned/ml_gsc_course.yaml` (the default drone run: ml_gsc on `runs/course.yaml`), `ml_gsc_course_tilt00_lap60.yaml` (day one's first autonomous run, Neel 2026-12-05: the same with the camera 0 deg up and the paced 59 s-a-lap table), `ml_gsc.yaml` (on `course_0185`) are examples; each lists every launch argument and node parameter with the value it flies today. Every file there flies ML + GSC, and a test fails on one that does not (Alexander, 2026-12-10; [Flying another detector](use-gsc.md#flying-another-detector)). A run file is a profile (`drone:`, `profile:`, any start_sequence setting, `fc_dump:`, `params:`) plus three sections:

| section | what | checked against |
|---|---|---|
| `launch:` | the launch arguments | `onboard/seqlib/launch_keys.py` `LAUNCH_KEYS`; every argument's default is `run_file.LAUNCH_DEFAULTS` |
| `node_params:` | the parameters of the C++ nodes that are not launch arguments: `estimator`, `fc_link`, `gate_detector`, `image_source`, `gsc`, `ml_gsc`, `logger` | `run_file.NODE_PARAMS` (the full list with today's values; a test checks it against what the nodes read) |
| `ros:` | `domain_id`, `rmw`, `fastdds_profile` (`none` / `shm` / `local` / `derived`) | `run_file.ROS_DEFAULTS` |

A planned run names its drone: it never takes it from the machine (`~/.drone_name`). A parameter that is also a launch argument (`gsc_policy`, `frame_deadline_ms`, `cuda_graph` ...) is set in `launch:`, once: setting it in both is refused.

## One course per run

Neel, 2026-12-06: day one's course is PQ1 rebuilt, with small discrepancies, "which is why we're going to be using Slam to find the
new course, and then we'll use that as the map". A run file names ONE course, `course: NAME` (`--course`, default `pq1`), and
everything that says where the gates are derives from it (`onboard/seqlib/course.py`):

| what | from the course | named in the run file |
|---|---|---|
| the fusion's map (`gate_map_file`) | its `map` | must be one of its `fusion_maps` (PQ1: `survey`, `cam`), by sha256 |
| guidance's gates and progress | its `map` (`bundle.py`, `guidance.course.gates`) | - |
| guidance's spline (`course_knots`) | its `knots.nominal` | must be one of its `knots`, by sha256 |
| the se3 table (`course_se3_table`, `camera_tilt_planned_deg`, `course_se3_heading`) | its tilt-table manifest (`tables`) | must be in that manifest, unedited (sha256), and planned on its map and on the spline flown |
| the openings (labels, order, the 9t/9b stack) | its `openings`, `stacks` | the map must have exactly these |

`courses/pq1/course.json` is PQ1 (its files stay where they always were, `courses/pq1/traj_loop21_yaw_tilts.json` its tables; a PQ1
run's resolution is unchanged). A walked course is `courses/NAME/` ([Walk the course](walk-the-course.md#from-the-map-to-the-course-day-one)):
`course_map.json`, `knots.json`, `tilt_tables.json` and its tables, `course.json` hashing them. A file of a course that is not the
content it recorded (hand-edited, regenerated alone) is refused. The judgement is made four times: start_sequence's parser (so
`bundle.py`), `bundle.py` again on the bundle it made (from the bundle's own gates, spline and table), the preflight's check 10
(`course`, beside `tilt table`), and the drone launch on the bundle it is about to run (`aigp_launch_common.check_course`; a bundle
with no `course` record, made before 2026-12-06, is PQ1's). Every bundle records `course`: the name, and the path and sha256 of the
definition, the map, the fusion map, the knots and the table flown.

Before this a run file naming a new map alone was accepted, and the estimator flew it while guidance and the se3 table flew PQ1's
(`diagnostics/2026-12-06_newcourse_timing_readiness`, step 7c).

## The heading: `course_se3_heading: table | face_gate`

se3 flies the heading in its table (`psi`, `psi_d`, `psi_dd`). Neel, 2026-12-06: keep the day-one heading ("it works in Sim"), and
"having them be easily flagged is perfect". One key picks which heading flies; nothing is computed at run time:

| `course_se3_heading` | the table that flies | the heading |
|---|---|---|
| `table` (default; what `ml_gsc_course_tilt00_lap60.yaml` writes out) | the table named (`course_se3_table`) or picked by `camera_tilt_planned_deg` | the table's own: since 2026-11-22 `yaw_se3.py --objective find`, planned for what the detector can find. On the way into a gate the camera points well off the direction of travel (67-89 deg at 3 m in the lap60 simulator runs), so it sees the gates beyond the one it flies through |
| `face_gate` | that table's FACE-GATE TWIN, `<table>_face.csv` (day one's: `courses/pq1/traj_loop21_yaw_tilt00_lap60_face.csv`) | facing the gate being flown through, as the course law that flew 0185 did (`yaw_se3.py --objective face`): the bearing to the next opening's centre, its through axis inside 1.5 m, under the planner's 80 deg/s ceiling and 100 deg/s^2 (day one's twin, on the 3 m half loop, peaked at 85 deg/s and 97 deg/s^2 after smoothing, the table's own heading 76 and 94). The same positions, speeds and timing as the table, to the digit |

The twin is made with the table's own options plus `--heading face_gate` (`tools/traj/make_tilt_tables.py`; day one's:
`--drag 0.243 0.243 0.0 --tilts 0:0:5 --paced lap60 --gen-args "--v-max 4.5" --heading face_gate`; `tools/course/walked_course.py`
makes it for a walked course beside its table) and listed in the course's manifest (`paced`, with `heading: face_gate` and `twin_of`),
hashed. Since 2026-12-07 every table of PQ1's manifest has its twin (42). `onboard/seqlib/tilt_tables.py` `with_heading` swaps the table for its twin in the startup's parser, in the preflight's check
10 (both rows) and so in the bundle (`guidance.course.se3.heading`, checked against the table by the launch's course check); the twin
is then judged like any table (in the course's manifest, sha256, planned on its map and spline). A table with no twin, or `face_gate`
without se3, is refused at startup with the command that makes it. In the simulator: `sim/scenarios/course_gazebo_tilt00_lap60.yaml`
(table) and `sim/scenarios/course_gazebo_tilt00_lap60_face_gate.yaml`.

## The same file on another drone: `drone:=NAME`

Typed on the command line (2026-12-08), `drone:=gimli` flies the file as Gimli: its calibration, its `drones.<name>` entry and its FC dump.
The file's `fc_dump:` is the other drone's, so it is dropped unless `fc_dump:=` is typed too, and Gimli's only dump is read. The change is
listed under `overrides`. The same for `bundle.py --run FILE --set drone=gimli`, and `--drone` of `tools/preflight_day_one.py` and `tools/time_detector.py`.

## See what a file resolves to, without launching

```
python3 -s tools/ros2/bundle.py --run runs/planned/ml_gsc_course.yaml --print
python3 -s tools/ros2/bundle.py --run runs/planned/ml_gsc_course.yaml --print --set probe=false --override gsc.gsc_threads=2
```

Every launch argument and node parameter with its source (the run file, a layer, a launch default, the command line), the transport, the sha256 of every yaml layer, and the overrides.

## What every run records

The bundle (`bundle.json`, copied into every run) holds `run` (the run file's and its layers' **content** and sha256, the bench case's), `launch_args` (all of them, explicit, with `launch_args_source`), `node_params` (all, with `node_params_source`), `ros`, `overrides`. The launch prints the resolution and writes `resolved_run.json` beside the bundle; the logger copies it into the run's folder. Each node emits a `node_params` event with the value it used for every parameter (and whether a launch overrode the bundle's), and the DDS domain, the RMW identifier read from the rmw API, the Fast DDS profile file in its working directory (path, sha256). The launch adds the power mode, the GPU clock and the cores at launch (`launch_settings.machine_*`, read only).

`run:=<a run's resolved_run.json>` launches that record again: the same bundle (its `bundle_sha256` is checked). What is
typed beside it applies as it would on a fresh launch (`run:=.../resolved_run.json v3_cuda:=false`; until 2026-12-08 the 21 launch
arguments that are also node parameters were ignored there), and wins over the record's `node_params`.

## Overrides

A launch argument typed on the command line (`probe:=false`) and `override:="gsc.gsc_max_hz=20;estimator.fuse_on_arrival=false"` still win. Each is listed under `overrides` (key, value, what it replaced, source) in the bundle and in `resolved_run.json`.

## Dry by default: props on only with `fly:=true`, typed

Neel, 2026-12-05 ("we need to do dry runs potentially with no props running"). The rule of the launcher that flew 0185 (`./run`, removed 2026-12-08;
`onboard/seqlib/args.py` `NOT_IN_YAML`: props-on is typed every time) holds for the drone launch: without `fly:=true` **typed on the
command line** the run is start_sequence's `--dry-run` (the whole graph runs as in flight, the throttle never leaves idle, the phases
after the engage run on their timers; the sequencer's own dry run, no new mode).

- `fly` and `dry_run` are refused in every yaml, at every layer (a top-level key, or under `launch:`).
- `run:=<a run's resolved_run.json>` relaunches **dry**, whatever the record flew: `fly:=true` is typed again or it does not fly.
- An argument `drone.launch.py` (or `look.launch.py`) does not have is refused, naming it: `dry_run:=true` used to be ignored silently.
  `bundle.py --set` refuses the same (`--set nonsense_arg=7`, `--set dry_run=true`); `bundle.py --run FILE --print` shows the drone
  launch's resolution, dry unless `--set fly=true`.
- `fly:=` exists only on `drone.launch.py`, the one launch that can arm a real FC (the look's FC link is read-only; the simulators arm a
  simulated FC). `bundle.py -- OPTIONS` (plain start_sequence options, the simulators' and tests' bundles) takes them as given.
- The banner says `DRY RUN` or `FLY -- PROPS ON`; the bundle and `resolved_run.json` record `flight` (`fly`, `dry_run`, why) and
  `seq.dry_run`; the sequencer's session line says `DRY RUN`.
- `bench_replay` is typed every time too: refused in every yaml, and never taken from a record. A recorded bench replay launched again
  in the cage would otherwise play its log in place of the FC link and the camera.
- A bench replay (`bench_replay:=`) follows the same rule. It sends nothing to an FC either way (the FC link is replaced by the
  recording): dry, it exercises the rehearsal's sequence; `fly:=true` replays the sequence as flown (what scoring a flight against its
  references needs: the climb and the landing judged on the estimate, not timers).

## The drone's graph stays on the drone

Neel, 2026-12-05. `drone.launch.py` and `look.launch.py` always run the **localhost-only** transport (`ros: fastdds_profile local`;
`derived`, what the planned files say, is `local` in these two launches): EVERY process starts in `share/aigp_nodes/config/fastdds_local/`,
whose `DEFAULT_FASTRTPS_PROFILES.xml` Fast DDS loads from the working directory (no environment variable). The profile turns Fast DDS's
builtin transports off and keeps shared memory (the 128 MB segment GSC's picture needs) and UDPv4 on `127.0.0.1` only, with discovery by
unicast to `127.0.0.1`: no multicast, no socket on any other interface. A laptop on the Wi-Fi running a simulator or a replay on domain 0
can neither discover the drone's graph nor be discovered by it (before, it could, both ways: the 2026-12-05 audit saw a simulator feed a
replay on one machine). There is one drone, so the domain stays 0.

- A run file or a recorded bundle that asks these launches for `none` or `shm` is refused (make the bundle again). A simulator's launch
  (`gazebo`, `replay`, `sim`, `racing`) keeps its own isolation: `derived` is still `shm` with GSC, else `none`, and the slots of
  `tools/ros2/sim_isolation.yaml` are unchanged.
- The bundle's `ros` records `fastdds_profile local`, the profile file, its sha256 and the transport in words; the launch refuses an
  installed profile whose sha256 is not the repository's (build again), and each node refuses to start outside that directory
  (`aigp::init`, before any DDS participant exists) and records the file it loaded with its sha256 in its `node_params` event.
- `ros2` on the drone sees the graph only when started in that directory too, for example
  `cd ~/ros2_ws/install/aigp_nodes/share/aigp_nodes/config/fastdds_local && ros2 topic echo /seq/events --no-daemon` (a daemon started elsewhere
  uses the defaults and sees nothing). From the laptop nothing does: nothing on the day-one list needs it (runs come back with
  `sync-drone.sh`, the look and the flight are read from their logs). Live Foxglove or `ros2 topic` from the laptop over the Wi-Fi is
  what this gives up.

## A node never runs on a code default

A node launched from a bundle that has `node_params` but lacks one of its parameters **refuses to start**, naming it. The C++ defaults remain only for unit tests: `dev_defaults:=true` on the node. The DDS domain id is set in each node process from the bundle (`--aigp-bundle FILE`, read before `rclcpp::init`: `rclcpp::InitOptions::set_domain_id`), never from `ROS_DOMAIN_ID`. The RMW cannot be picked without an environment variable: it is read from `rmw_get_implementation_identifier()`, recorded, and WARNED about when it is not the run file's `ros: rmw`.

## The self-check times the flying configuration

`mode_probe` reads `gsc_max_hz`, `gsc_threads`, `gsc_fp16`, `frame_deadline_ms`, `cuda_graph`, the solver switches, `gsc_green_sms`, `gsc_cam`, `net_topk`, `net_engine`, `net_refine`, `net_refine_foreign_bar` and `net_refine_max_range_m` from the bundle's `node_params` (the same values the nodes read); the drone launch passes `--require-node-params 1`, so a bundle without them is refused. Its cache key holds the GPU clock cap (min/max of the devfreq nodes, not the instantaneous clock), the power mode, the thresholds, the solver switches, the camera and the GSC ONNX, so a changed power mode or clock lock never reuses a verdict.

## The per-frame decision log

Every wall-clock frame decision is an event `frame_decision` in the run's `events.txt`: `{"stamp_ns": <frame capture>, "stage": ..., "decision": ..., "reason": ...}`. Stages: `net_input` (newest-frame skip, `gsc_max_hz` throttle), `solver_input` (newest wins, already past the out-of-sequence window), `solver` (deadline cut), `publisher_input` (backstop drop), `owner_wait` (GSC waited for the primary's verdict: `primary_found`, `primary_skipped_frame`, `timeout_abstain`, with the ms waited), `publish` (rows dropped stale), `detector` (deadline cut or overrun). Recording only: no decision reads it.

## Engines

Each node that loads a TensorRT engine writes an `engine_loaded` event (path, sha256 of the file actually loaded; for GSC also `built_here`, `gsc_threads`; for the gate detector the dense stage, `cuda` or `cpu`). An engine built by `gsc_node` leaves a `<engine>.json` sidecar with its sha256, the ONNX's and the builder. The node facts reach the log through the logger, which holds the start-up ones until the run opens. The drone launch (not a bench replay) refuses to start when an engine file is missing and prints the build command (`tools/preflight_day_one.py`'s text).
