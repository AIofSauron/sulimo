# Use GSC (the out-of-frame gate net)

Status (2026-12-06): GSC runs in the ROS graph on the laptop (WSL) in replay and in Gazebo, in the modes `ml_gsc` (the default),
`v3_gsc` and `v1pv2_gsc`. It has not run on an Orin yet: there is no board until the competition.

**No environment variable configures anything.** Every setting below is a launch argument, a node parameter, a run or scenario
yaml key, a `local.yaml` key or a command-line flag. Nothing in the repository reads or sets an environment variable
(`tools/test_no_environment.py`, whole tree). If a page or an old note tells you to `export` something for GSC, it is out of date.

**Partial updates are on in every GSC mode, and they are the recommended configuration** (Neel, 2026-12-06). GSC's rows are rank-k
partial rows; the filter fuses them only with partial updates (`--gate-map-partial`), which every GSC mode turns on through
`--gate-map-preset gpn`: `ml_gsc` (the default), `v3_gsc` and `v1pv2_gsc`. Without them the filter drops every GSC row. They are off
only where there is no GSC: detector mode `v3`.

## What GSC is

GSC is the out-of-frame gate net, E2 L, plus a GPU solver. It finds gates that are cut off by the picture's edge or too close to
fit in the frame, where the primary detector has nothing to range.

- It is C++ / CUDA (`ros2_ws/src/aigp_nodes/src/gsc_node.cpp`) beside the primary detector. Under `ml_gsc` (the default) the main
  net and GSC run in ONE process, `ml_gsc_node` (`ml_gsc_combined:=true`, the default in every launch file since 2026-11-12).
  Under `v3_gsc` / `v1pv2_gsc` GSC is its own process, `gsc_node`, beside `vision_node` (V3 or V1pV2); `ml_gsc_combined:=false`
  puts it beside `ml_vision_node` the same way.
- It reads `/camera/image`, `/est/state` and the primary's `/vision/sightings`. It publishes rank-k partial rows on
  `/vision/sightings`, with the method name `amodal+gsc...` and `part_k` > 0.
- **The cascade** (`gsc_policy:=frame`, the default): GSC runs on every frame. Its rows reach the fusion only on frames where the
  primary detector published no range-trusted sighting. On a frame the primary has ranged, a GSC row cannot shorten the gap and
  could only add a wrong row, so it is dropped (counted as "dropped on frames the primary ranged").
- The fusion takes partial rows only with `--gate-map-partial` on. The modes below turn that on for you
  (`--gate-map-preset gpn`). Without it the estimator drops them and logs
  `estimator: a partial row (part_k ..., ...) dropped: no --gate-map-partial`.

## 1. Get the models and build

Follow [Get the models](get-the-models.md): `tools/fetch_models.sh --from <folder>` checks and installs
`models/learned/gsc_e2l_640x384.qb_int8.onnx` (qb INT8, the GSC default in every form; the FP16 `gsc_e2l_640x384.onnx` is OBSOLETE, Neel 2026-11-17) (and the main net and the self-check clip). `v3` needs none of them.

Build the workspace and the native modules (the bundle step imports them):

```bash
ros2_ws/build.sh                                                     # Jetson: JetPack's TensorRT is found by itself
ros2_ws/build.sh --base ~/aigp_ros2 -DAIGP_TRT_ROOT=/opt/trt103      # laptop/WSL: -D... right after --base, before other colcon options
for m in eskf sequencer control logging fc_link detector detector_v2; do native/build.sh $m; done
```

- TensorRT's location is the CMake option `-DAIGP_TRT_ROOT=DIR`. The workspace no longer falls back to `$TRT_ROOT`.
- Without nvcc or TensorRT the build skips `gsc_node` and `mode_probe` with a message, and `v3_gsc` / `ml_gsc` have no GSC node to
  start.
- The installed nodes keep TensorRT's and CUDA's library directories in their RUNPATH (`-DAIGP_TRT_ROOT` included; before
  2026-11-11 the install step dropped the TensorRT one), so the launch needs nothing set in the shell.

**GSC's engine** is built per machine (an engine belongs to one TensorRT version and one GPU):

- **Jetson (untested):** `gsc_node` builds `gsc_e2l_640x384.qb_int8.int8.engine` beside the ONNX on its first start, with the ONNX
  parser JetPack ships. The first build can take longer than the self-check's 120 s: that first launch then warns "could not run"
  and runs anyway.
- **Laptop (pip wheels, no ONNX parser header):** `gsc_node` stops with
  `gsc net: no engine at ...int8.engine (this build has no ONNX parser ...)`. Build it once:

  ```bash
  python3 onboard/net_engine.py --trt-root /opt/trt103 build models/learned/gsc_e2l_640x384.qb_int8.onnx \
      --out models/learned/gsc_e2l_640x384.qb_int8.int8.engine --builder python --precision int8 --decode none
  ```

  `--trt-root DIR` puts the wheels on the tool's own import path and loads their libraries from there, so no `PYTHONPATH` or
  `LD_LIBRARY_PATH` is set. It is an option of the tool, so it goes before `build`. The build takes about 1 minute.

`ml_gsc` also needs the main net's engine. The launch never builds it, and `ml_detector_node` refuses to start without it:
`python3 onboard/net_engine.py --trt-root /opt/trt103 build models/learned/sim90_exposure_wide_epoch_1_head_only.l0.top64.dcccpu.onnx --decode rtmo_dcc_cpu --builder python`
on a laptop. On a Jetson, use the same command without `--trt-root` and `--builder python`. It writes `sim90_exposure_wide_epoch_1_head_only.l0.top64.dcccpu.engine`
(+ `.engine.json`, and `.engine.dcc`: the DCC's weights, since the main net of 2026-11-23 runs its DCC on the CPU for the NMS survivors,
decode `rtmo_dcc_cpu`, selected by the engine's sidecar; `net_dcc_threads`, default 3, is a node parameter in the bundle).

## 2. Choose the mode

One launch argument, `detector_mode:=`, picks the gate nodes and the fusion that goes with them
(`onboard/seqlib/run_file.py`, `DETECTOR_MODES`; `aigp_launch_common.py` reads it from there):

| `detector_mode:=` | gate nodes | bundle options it adds | GSC |
|---|---|---|---|
| `v3` | `vision_node` (V3) | `--gate-detector V3 --gate-map-preset none` | no |
| `v3_gsc` | `vision_node` + `gsc_node` | `--gate-detector V3 --gate-map-preset gpn` | yes; V3 is the primary |
| `ml_gsc` | `ml_gsc_node` (one process; `ml_gsc_combined:=false`: `ml_vision_node` + `gsc_node`) | `--run-config runs/detector/ml_main_net.yaml --gate-detector learned --gate-map-preset gpn` | yes; the main net is the primary |
| `ml` (2026-12-06) | `ml_vision_node` (the camera + the main net, TensorRT) alone | the same as `ml_gsc` | no: the main net alone, the backup if GSC misbehaves on the Orin |
| `v1pv2_gsc` (2026-12-06) | `vision_node` (V1pV2) + `gsc_node` | `--gate-detector V1pV2 --gate-map-preset gpn` | yes; V1pV2 (what 0185 flew, none of V3's arms) is the primary |
| `none` (or empty) | the graph as before 2026-11-09: `detector:=` and `gsc:=` as given | none | only with `gsc:=true` |

The view correlation: from 2026-11-11 to 2026-12-06 the GSC modes also added `--no-gate-map-view-corr` (the parser refused gpn's
partial rows beside it). Since 2026-12-06 the view correlation covers partial rows, so no mode adds it: the profile's or the run
file's `gate_map_view_corr` is what runs. By run file (checked 2026-12-06 in the bundles `tools/ros2/bundle.py --run FILE` makes,
`est.settings.view_corr`, and in the files' own `gate_map_view_corr` key):

| run file | mode | view correlation |
|---|---|---|
| `runs/planned/ml_gsc_course_tilt00_lap60.yaml` (the day-one file) | `ml_gsc` | on |
| `runs/planned/ml_gsc_pq1_walked_frodo_0212_tilt00_lap60.yaml` (the venue course) | `ml_gsc` | on |
| `runs/planned/ml_gsc_pq1_walked_frodo_0212_tilt00_lap60_asflown_fusion.yaml` (2026-12-08) | `ml_gsc` | off (as flown on 0185) |
| `runs/planned/ml_gsc_course.yaml` | `ml_gsc` | on |
| `runs/planned/ml_gsc_course_tilt00_lap60_asflown_fusion.yaml` | `ml_gsc` | off (as flown on 0185) |
| `runs/planned/manual.yaml` | `ml_gsc` | off |
| `runs/planned/ml_gsc.yaml` (on `course_0185`) | `ml_gsc` | off (the profile's default) |

`ml` and `v1pv2_gsc` (Neel, 2026-12-06: "yes add the ML-only mode"; "can we add a v1pv2 + GSC mode then, no reason not to"). `ml` is
the main net exactly as `ml_gsc` runs it (the same run config, engine and decode) with no GSC node, and `--gate-map-preset gpn` as
`ml_gsc`, so the fusion treats the main net's rows exactly as under `ml_gsc` (there are simply no partial rows). `v1pv2_gsc` is
`v3_gsc` without V3's arms: V1pV2 in `vision_node` (on V3's GPU stages with `v3_cuda:=true`, as `v3_gsc`) beside the same `gsc_node`.
How to fly either: [Flying another detector](#flying-another-detector); the 0185 replays of both:
`diagnostics/2026-12-06_ml_only_mode/README.md`.

What GSC and its partial updates add, measured (2026-12-06, `diagnostics/2026-12-06_ml_only_mode`). These are real logs through the
full graph with the day-one run file `ml_gsc_course_tilt00_lap60.yaml` and its twin `ml_course_tilt00_lap60.yaml`, scored at the
flown tilt. The main net's rows are the same in both runs (all 1776 frames of 0135; all but 11 of 4501 on 0185 and 1 of 1817 on 0200,
through the estimate the detector reads), so the difference is GSC:

| log | GSC + partial updates (`ml_gsc`) | without (`ml`) |
|---|---|---|
| 0185 | 4434 valid / 13 wrong; worst valid gap 3.70 s; fused p90 0.171 m | 4088 / 13; 7.37 s; 0.185 m |
| 0200 | 1194 / 3; 1.47 s; 0.181 m | 1095 / 3; 2.10 s; 0.213 m |
| 0135 | 901 / 17; 8.33 s; 0.239 m | 814 / 16; 8.33 s; 0.242 m |

GSC's rows added no wrong row on any of the three logs.

The mode that is set is the mode that runs. `detector_mode:=auto` was removed and is refused, and nothing ever switches the mode.
An `args:=` option that contradicts the mode (`--gate-detector V3` under `ml_gsc`) is refused. So is a `bundle:=` made for another
mode.

### Flying another detector

**Every file in `runs/planned/` flies `ml_gsc`, and so does every one to come** (Alexander, 2026-12-10;
`tools/ros2/test_run_file.py` fails on one that does not). The nine files named after another detector (`v3`, `v3_gsc`,
`v3_gsc_course`, `ml`, `v1pv2_gsc`, and the `ml_` and `v1pv2_gsc_` files of the day-one and venue courses) keep their names and fly
their `ml_gsc` twin's run: **they are not fallbacks any more.** To fly another detector:

- **The main net without GSC:** type `detector_mode:=ml` on any planned file.
- **V3 or V1pV2:** they need a run file of their own, because a file that says `gate_detector: learned` refuses them. Copy the planned
  file to `runs/`, change its two lines `detector_mode:` (`v3`, `v3_gsc` or `v1pv2_gsc`) and `gate_detector:` (`V3` or `V1pV2`; for `v3`
  also `gate_map_preset: none`), push, and launch it with `run:=runs/NAME.yaml`. Dry run it first.

**Defaults.** The default detector is **`ml_gsc`, run as one process with GSC on qb INT8** (`ml_gsc_combined:=true`) in every
launch file with a mode (Neel, 2026-11-12: "whichever one is more suitable for the default, make it the default"; for a few hours on
2026-11-23 it was `v3_gsc`, then Neel reversed that: "ML GSC not v3", `docs/history/decisions.md`). `v3_gsc`, `v3`, `ml` and `v1pv2_gsc` stay
selectable ([Flying another detector](#flying-another-detector)). `aigp_launch_common.py` holds it once (`DEFAULT_MODE`,
`DEFAULT_COMBINED`):

| launch | `detector_mode` default | `ml_gsc_combined` default | `probe` default |
|---|---|---|---|
| `drone.launch.py` | `ml_gsc` | `true` | `true` |
| `gazebo.launch.py` | `ml_gsc` | `true` | `false` |
| `replay.launch.py` | `ml_gsc` | `true` | `false` |

`detector_mode:=none` (empty means the same; Humble's `ros2 launch` refuses an empty value typed on the command line) is still the graph as before 2026-11-09. A `bundle:=` made by another mode (the case bundles of
`tools/ros2/fly.py replay`) is refused by the `ml_gsc` default, so that caller types `detector_mode:=none` with it.

```bash
source ~/aigp_ros2/install/setup.bash                    # ROS's own setup script (the one environment ROS itself needs)

# on the drone: ml_gsc, one process, qb (no detector argument needed; run:=runs/planned/ml_gsc_course.yaml is the same with every setting listed).
# Each is a DRY RUN (props off, the throttle at idle) unless fly:=true is typed at the end
ros2 launch aigp_nodes drone.launch.py args:="--drone gollum --profile <profile>"
ros2 launch aigp_nodes drone.launch.py detector_mode:=v3_gsc args:="--drone gollum --profile <profile>"

# in Gazebo
ros2 launch aigp_nodes gazebo.launch.py args:="--drone gollum --fake --profile gazebo_se3 --runs-dir /tmp/runs"
ros2 launch aigp_nodes gazebo.launch.py detector_mode:=v3 args:="--drone gollum --fake --profile gazebo_se3 --runs-dir /tmp/runs"

# a recorded run through the graph (tools/ros2/fly.py replay fills the FC arguments from tools/replay/cases.yaml)
ros2 launch aigp_nodes replay.launch.py run:=~/flightlogs/frodo/0200_auto \
    args:="--drone frodo --profile course_0185 --native-cuda allow --runs-dir /tmp/runs" box_ids:="..." rc_tuning:="..."
```

`runs/course.yaml` is the default course profile (se3 in RATE, owner 2026-11-11). The parser's simulator-only guard on se3 is gone
(owner, 2026-11-20), so `--profile course` launches on the drone once Gollum's FC is in RATE (day one, step 1); on the drone the run is
normally given as one run file, `run:=runs/planned/ml_gsc_course_tilt00_lap60.yaml` on day one ([One run file](run-file.md)).
`drone.launch.py` has no default profile: with no `run:=`, `args:=` or `bundle:=` it refuses, and `args:="--drone gollum"` alone resolves
`onboard/autonomy.yaml` and the option defaults, which launches. `start_sequence.py` (a test reference since 2026-12-08) has no GSC; GSC is the ROS
graph's only.

**From a scenario** (`tools/scenario.py`, `docs/runbooks/scenarios.md`): put the launch arguments under `sim.launch`. For example,
in a copy of `sim/scenarios/course_gazebo_tilt00_lap60.yaml`:

```yaml
sim:
  launch: {detector_mode: ml_gsc}          # or v3_gsc; any gsc_* argument below goes here too
```

`tools/ros2/fly.py replay CASE` hands the launch a ready-made `bundle:=` made with V3, so it types `detector_mode:=none` (the graph
as before) with it. For GSC in replay, use `replay.launch.py` directly with `args:=`, as above.

### One file controls a flight

A run yaml says how the graph runs as well as how the drone flies: the profile (`--profile NAME`, `runs/NAME.yaml`) or the run
config (`--run-config FILE`) named in `args:=` may carry a `launch:` section, whose keys are launch arguments:

```yaml
# runs/attempts/my_attempt.yaml (given as --profile runs/attempts/my_attempt.yaml)
law: se3
launch:
  detector_mode: ml_gsc        # v3 | v3_gsc | ml_gsc | ml | v1pv2_gsc | none (the graph as before; "" is the same)
  ml_gsc_combined: true        # one process (qb INT8 GSC); false: ml_vision_node + gsc_node
  gsc_policy: frame
  probe: false
```

The keys and their types are `onboard/seqlib/launch_keys.py` (`LAUNCH_KEYS`): `detector_mode`, `ml_gsc_combined`, `detector`,
`gsc`, `net_runtime`, `net_engine`, `net_topk`, `gsc_onnx`, `gsc_engine`, `gsc_cam`, `gsc_policy`, `gsc_jpeg_q`, the
`gsc_fast_*` solver settings, `gsc_green_sms`, `cuda_graph`, V3's `v3_cuda` and `v3_classical_thread` ([fly-v3.md](fly-v3.md#v3-on-the-gpu-and-its-frame-time-2026-11-14)), and the self-check's `probe`, `probe_strict`, `probe_clip`, `probe_camera_hz`,
`probe_margin`, `probe_force`, `probe_timeout_s`. An unknown key, a value of the wrong type or a choice not in the list is refused,
by the launch and by `start_sequence.py`'s parser alike (which reads nothing else from `launch:`: it flies nothing from it).

**Precedence**, highest first:

1. a launch argument typed on the command line (`detector_mode:=v3`), including a scenario's `sim.launch`, which is typed for you;
2. the run config's `launch:` (`--run-config`);
3. the profile's `launch:` (`--profile`);
4. the launch file's default (the table above).

With `bundle:=`, the profile and run config are those of the bundle's recorded `argv`. Under `ml_gsc` the mode adds its own
`--run-config` (`runs/detector/ml_main_net.yaml`) and a different one typed is refused, so with that mode the
profile is where the yaml launch choices go.

**The record.** Every run's bundle has `launch_settings`: for each key the launch file declares, the resolved value and its source
(`command line`, `<file> (profile)`, `<file> (run config)` or `launch default`). A given `bundle:=` is not changed: the launch
records into a copy. With `verbose:=true` the console prints the mode and its source (`[aigp launch] detector_mode ml_gsc (launch
default)`) and each key that came from a run yaml; without it, the mode alone (`detector     ML + GSC`).

No profile in `runs/` carries a `launch:` section (2026-11-12), so every profile resolves exactly as before; only the detector
default changed. No environment variable is read for any of this.

## 3. The self-check (`ml_gsc` only)

With `detector_mode:=ml_gsc` and `probe:=true` (the default on `drone.launch.py`, where the default mode `ml_gsc` is probed; `v3`, `v3_gsc`, `ml` and `v1pv2_gsc` are not probed by the launch), `mode_probe` times the main net and GSC as two
processes on a canned clip at the camera rate, before the graph is built ([the self-check](mode-probe.md)). It is advisory. This is the
console with `verbose:=true`; without it a pass prints nothing and the other two are one `WARNING` line each:

| console | meaning | what runs |
|---|---|---|
| `[aigp launch] self-check passed: ml_gsc keeps up [verdict FILE]` | every check held | `ml_gsc` |
| a `!! WARNING  SELF-CHECK FAILED: ml_gsc may NOT keep up on this machine` banner with the reasons | a check failed | `ml_gsc`, as set |
| the banner headed `SELF-CHECK COULD NOT RUN`, with the reason | no probe binary, no clip, timeout, crash | `ml_gsc`, as set |

- `probe_strict:=true` aborts the launch instead of warning. `probe:=false` skips the check. A `v3` / `v3_gsc` / `ml` / `v1pv2_gsc` launch runs no probe; `mode_probe --mode v3_gsc | v3 | ml | v1pv2_gsc` times them by hand, and `tools/preflight_day_one.py --drone gollum --all-modes` times all five modes on the board in one table ([Day-one preflight](day-one-preflight.md#every-mode-timed-all-modes)).
- Other arguments: `probe_clip:=` (default `<repo>/models/probe/probe_clip.mkv`), `probe_camera_hz:=` (default the bundle's camera
  fps, else 30), `probe_margin:=` (0.85), `probe_force:=true` (measure again over a cached verdict), `probe_timeout_s:=` (120).
- The verdict goes in the run's `bundle.json` under `mode_probe` (with `advisory: true`, `outcome` pass | fail | unrunnable,
  `mode_run`), and in `<runs_dir>/mode_probe/`.
- The probe times the solver with its default switches, the same defaults `gsc_node` has.

## 4. GSC's settings

Each is a `gsc_node` parameter. The ones with a launch argument of the same name are set on the launch command line (or in a
scenario's `sim.launch`). Empty means the node's default.

| parameter | launch argument | default | effect |
|---|---|---|---|
| `gsc_onnx` | `gsc_onnx:=` | `models/learned/gsc_e2l_640x384.qb_int8.onnx` | the GSC ONNX (E2 L INT8 QAT; the FP16 `gsc_e2l_640x384.onnx` is OBSOLETE: it still runs, with a loud warning and `obsolete: true` in launch_settings), or a TensorRT engine file. Relative paths are from the repository |
| `gsc_engine` | `gsc_engine:=` | `models/learned/gsc_e2l_640x384.qb_int8.int8.engine` | the engine to load (built there from the ONNX when missing and the parser is installed) |
| `gsc_cam` | `gsc_cam:=` | the detector's calibration file | the camera: a drone's name (its `calibration/<name>/camera_intrinsics.json`), `gollum_old` or a calibration file. Required when the detector runs the sim pinhole (`DET_CALIB 0`) |
| `gsc_policy` | `gsc_policy:=` | `frame` | `frame`: the cascade above. `owner`: the near-owner rule (a GSC row of a gate the primary ranged, or not nearer than the frame's nearest ranged row, is dropped) |
| `gsc_jpeg_q` | `gsc_jpeg_q:=` | `0` (off) | > 0: the picture round-tripped through JPEG of that quality first, as the training batch's pictures were |
| `gsc_stats` | `gsc_stats:=` | none | a JSON file of counts and per-frame timings, written every 100 frames and at exit |
| `gsc_fast_preempt` | `gsc_fast_preempt:=` | `8,64` | the solver's preemptive supports, `stride,top`. A stride <= 1 gives every pose its full support |
| `gsc_fast_print_pre` | `gsc_fast_print_pre:=` | `4,16` | the print registration's preemption, `stride,top`. A stride <= 1 correlates every shift fully |
| `gsc_fast_ref_sub` | `gsc_fast_ref_sub:=` | `1,2` (off) | the refine's subset phase, `stride,last` (opt-in, docs/architecture/perception-60fps-25w.md lever 3) |
| `gsc_fast_preempt_check` | `gsc_fast_preempt_check:=` | `false` | diagnostics: also every pose's full support, the candidates compared (costs time) |
| `gsc_fast_print_check` | `gsc_fast_print_check:=` | `false` | diagnostics: also every shift's full correlation (costs time) |
| `gsc_green_sms` | `gsc_green_sms:=` | `0` (off) | > 0: the solver's kernels in a CUDA green context of that many SMs (occupancy studies on a big GPU) |
| `cuda_graph` | `cuda_graph:=` | `true` | GSC's net (H2D, resize, TensorRT, decode, D2H) and the main net's TensorRT call each replayed as ONE captured CUDA graph instead of one launch per kernel: the same kernels on the same buffers, so the rows are bit-identical (0127 / 0135 / 0200, on against off). The one-process frame at 8 SMs: 10.9 against 11.4 ms. Watch item: inside that frame the main net's own latency (frame start to its sightings) rises 7.65 -> 8.01 ms (+0.35 ms), GSC's graph landing its kernels as one block beside it despite the stream priorities; `cuda_graph:=false` gives the old figures. Captured at set-up only, before any worker starts (the main net in its driver's constructor; GSC in gsc_node's, for the bundle's tap size and 640 x 360), never mid-run: a picture size without a graph runs the plain launch, and a capture, instantiate or launch error is logged once and that net runs the plain launch from then on. `false`: the per-kernel launch. The same parameter on the main-net node; the bundle's `ml_gsc_form` records it, the stats JSONs (`ml_stats`, `gsc_stats`: `cuda_graph`, `cuda_graph_active`, `cuda_graph_runs`, `cuda_plain_runs`) how many frames ran each way |
| `gsc_fp16` | none | `true` | the engine's precision when it is built from the ONNX |
| `gsc_threads` | none | `4` | the chain's groups solved in parallel |
| `frame_deadline_ms` | `frame_deadline_ms:=` | `33.3` | each stage's time on a frame from its own pick-up; `0` off. See [The frame deadline](#the-frame-deadline) |
| `gsc_max_hz` | none | `30` | the most frames a second GSC takes (it always takes the newest). Judged on the frames' capture stamps (a frame closer than 0.75 / `gsc_max_hz` s after the last one taken is skipped), not by sleeping |
| `gsc_near_owner` | none | `true` | under `gsc_policy owner`: the near-owner rule on, else all rows |
| `gsc_owner_wait_s` | none | `0.5` | the longest wait for the primary's frame of the same capture, and never past the out-of-sequence window less 20 ms (the rows could no longer be fused); no verdict by then, the frame abstains |
| `gsc_max_age_ms`, `gsc_frame_slack_ms` | none | `40`, `33.3` | the row-age check when the estimator has no out-of-sequence window |
| `gsc_oosm_ms` | none | `-1` (the estimator's `est.settings.oosm_s`) | the freshness window for rows; 0 off; never above the estimator's |
| `gsc_e2g_bg_max` | none | `0.50` | E2g's ring-bg check: the largest share of a hypothesis' face ring (the cells at least 0.1 m inside its edges) that the net's segmentation may call background before the row abstains. 0.25 flew 0185; 0.50 since 2026-12-08, from the venue study (see [the decision log](../history/decisions.md)). Set it in a run file's `node_params: gsc:` |

A parameter without a launch argument is changed in `gate_nodes()` of `aigp_launch_common.py`, or with
`ros2 run aigp_nodes gsc_node --ros-args -p bundle:=FILE -p gsc_max_hz:=20` when running the node by hand.

**Renamed 2026-11-11.** The solver's switches used to be environment variables. They are now these parameters (and `set_options`
in the Python bindings):

| was | now |
|---|---|
| `GSC_FAST_PREEMPT` | `gsc_fast_preempt` / `_gsc_native.set_options(fast_preempt=)` |
| `GSC_FAST_PRINT_PRE` | `gsc_fast_print_pre` / `set_options(fast_print_pre=)` / `run_chain.py --gsc-fast-print-pre` |
| `GSC_FAST_REF_SUB` | `gsc_fast_ref_sub` / `set_options(fast_ref_sub=)` |
| `GSC_FAST_PREEMPT_CHECK`, `GSC_FAST_PRINT_CHECK` | `gsc_fast_preempt_check`, `gsc_fast_print_check` / `set_options(...)` |
| `GSC_GREEN_SMS` | `gsc_green_sms` / `set_options(green_sms=)` |
| `GSC_CUDA_CHECK`, `GSC_CUDA_WAVE`, `GSC_CUDA_GATHER_US` | `set_options(cuda_check=, cuda_wave=, cuda_gather_us=)` (the certified CUDA path; offline tools only) |
| `GSC_CUDA`, `GSC_FAST` | `_gsc_native.set_cuda(True)` / `set_fast(True)` (both off by default; `gsc_node` always runs `set_fast(true)`) |
| `GSC_NATIVE_DIR` | `--gsc-native-dir` on the offline GSC tools, which are at the tag `archive/pq2-full-research` |
| `NET_OCC_DEBUG` | removed (a dead stderr diagnostic) |

The C++ side is `native/gsc/gsc_options.hpp`.

## The frame deadline

Neel, 2026-11-17: 33.3 ms "for all detector types and combinations", and the frame's estimate applied in the past, at its capture
time, as the physical qualifier did. One parameter, `frame_deadline_ms` (default `33.3`, `0` off), on the launch command line
(`frame_deadline_ms:=25`) or in a run yaml's `launch:` section (`frame_deadline_ms: 25`); the bundle's `launch_settings` records the
value and where it came from, and `mode_probe` (the self-check) times its children with it.

**Per stage, from its own pick-up.** Each stage finishes a frame within `frame_deadline_ms` of the moment IT picked the frame up, so
every stage keeps up with the 30 Hz camera and nothing queues behind a slow frame:

| stage | what the deadline cuts | always done |
|---|---|---|
| V3 (`vision_node`) | the observe budget is capped by it (the existing `vis_budget` / truncation path) | the stage already under way |
| the main net (`ml_vision_node`, the `ml_gsc` process) | its observe budget, the same way | the TensorRT call |
| GSC's net | nothing (one TensorRT call) | all of it |
| GSC's chain | whole groups that are not near: the rest run longest-dropped first, then most cells first; a frame starts only the groups its measured cost says fit, and a group not finished by the cut is dropped whole (never half a group's stages) | every NEAR group (its depth vote and the range its pixel extent implies agree within x 1.5 and say under 6 m) and the group with the most cells: they run first and the frame overruns rather than drop one |
| GSC's publisher | nothing: it waits for the primary's verdict on the same capture while the rows could still be fused (not bounded by the deadline: the primary may itself run long), then abstains | |

Minimum one: the deadline never makes a frame publish nothing. A stage that runs past it anyway (the uncuttable part alone overran) is
flagged and counted, never an error. A small reserve, learnt from the overruns of cut frames, is taken off the deadline so the cut
lands on time.

**Newest frame only.** The camera topic keeps one picture (best effort, depth 1): a stage that is busy when a frame comes misses it
and takes the next. GSC's net takes the newest picture, its chain the newest netted frame, its publisher keeps at most 4 solved
frames. Every miss is counted (`camera_frames_not_seen`, from the gaps in the capture stamps).

**Fused at its capture time.** Every row carries its frame's capture stamp (`t_cap` = the picture's capture clock + `cam_dt_s`, the
exposure's middle row, as in the physical qualifier); the estimator applies it at that time through its rewind buffer (1.2 s), the
producers' frames offered oldest first. At start-up the estimator checks that a row's longest path (exposure to stamp, two stages at
the deadline, the wait for the control tick, 10 ms) fits its out-of-sequence window and the rewind with margin, and refuses to start
otherwise. `fuse_on_arrival` (default `true` since 2026-11-17; `fuse_on_arrival:=false` the old way) fuses each sighting frame when it
arrives instead of at the next 50 Hz control tick: the primary's capture -> fused p50 / p99 went 50 / 63 -> 40 / 50 ms on the
laptop, with no change in correct fixes, wrong rows, gaps or pose error on 0127 / 0135 / 0200 (v3_gsc 0200 repeated: 1883 - 1893
correct fixes at the tick against 1877 - 1893 on arrival, the run-to-run spread). Either way each frame is fused at its capture time.

**What it records.** `det_stats:=FILE` (the detector node) and `gsc_stats:=FILE` (its `deadline` object): each stage's time from
pick-up p50 / p90 / p99 / max, frames cut, overruns, groups not admitted / cut late, frames abstained without the primary's verdict,
frames already too old before solving, camera frames not seen. The estimator logs capture -> fused p50 / p90 / p99 / max per source at
exit (and an event), with one warning if a source's rows come within 20 % of the out-of-sequence window.

Why cells and not the depth vote: on the busy frames of 0200 and 0135 the net makes 8 - 14 sparse groups voting 0.2 - 0.8 m that
publish nothing (61 % of all groups); ordered nearest vote first they took the cut's protected slot and the real gate's group was
dropped. The first version of the cut did exactly that, and lost GSC's fix at 1.5 - 2.3 m on the frames before a pass through the
gate (0200: 16 near fixes). Most cells first puts the group that gives the valid fix first in its frame 88 - 95 % of the time.

`frame_deadline_ms:=0` turns the cuts off (every group, every budget as configured). Three changes of 2026-11-17 stay on either way: `gsc_max_hz` judged on capture stamps instead of a sleep (the sleep made GSC's latency a 28 -> 62 ms sawtooth), a GSC row stamped with exactly its primary's capture time (it was 1 ulp off on about a third of the frames), and the estimator offering the producers' frames oldest first.

**Evidence (2026-11-17; laptop, WSL Ubuntu-22.04, live ROS replays of 0127 / 0135 / 0200, gate 9 out; scored with the anygap /
fbmsb rules).** Deadline 33.3 ms against off and against main before the change:

- V3 alone: the same correct fixes and wrong rows on all three logs.
- GSC's correct fixes by range, 0 - 3 / 3 - 6 / 6 - 10 / 10+ m:
  - ml_gsc 0200: 71 / 22 / 1 / 12 before, 72 / 22 / 1 / 7 with the deadline (far groups are what it cuts);
  - ml_gsc 0135: 68 / 14 / 5 / 4 before, 69 / 14 / 5 / 4 with it;
  - v3_gsc 0200: GSC 32 against 29, within the run-to-run spread (27 - 29 over three runs).
- No new wrong row anywhere.
- Per-gate and any-gate gaps: unchanged beyond the spread between two runs of the same code (0127's gate 1: 0.08 - 0.33 s with
  the deadline off).
- Capture -> fused p50 / p99, with fuse_on_arrival:
  - primary: 41 / 49 - 59 ms (49 / 63 - 71 at the tick);
  - GSC: 45 / 72 - 81 ms (57 - 62 / 86 - 97 with the deadline off; 110 / 160 with the old `gsc_max_hz` sleep).
- On the laptop the deadline cuts GSC's chain on 6 - 12 % of the frames of 0200 / 0135; it cuts V3 and the main net on at most
  about 1 % of frames.

**At the Orin's speed** (the replay at `time_scale:=3.05` with `frame_deadline_ms:=10.92`, every stage 3.05 times slower in the
graph's clock, the CPU figure; GPU stages are 2.15 - 2.92, so this is the pessimistic case):

- The main net keeps up (0.7 % of camera frames unseen).
- V3 does not: 9 - 18 % of camera frames unseen, 33 - 62 % of its frames past 33.3 ms. Its cost is in the uncuttable part (the
  masks and the segmentation), not in the observe loop the deadline caps.
- GSC's chain skips about 13 % of frames and overruns on about 32 % (protected near groups). Its rows reach the fusion at p99
  141 - 150 ms, against the 150 ms out-of-sequence window, with the deadline on or off.
- Correct GSC fixes, deadline off / on, two runs each:
  - v3_gsc gains: 0200 54, 68 / 71, 70; 0135 83, 84 / 106, 90.
  - ml_gsc holds: 0200 46, 40 / 51; 0135 47, 41 / 45, 44.
- But two per-gate longest gaps grew in both repeats:
  - ml_gsc 0135 gate 2: 0.17 s / 0.27 - 0.33 s;
  - v3_gsc 0135 gate 6: 0.50 - 0.80 s / 0.97 - 1.30 s.
- v3_gsc 0135 had 2 more wrong rows in one of its two runs.
- A watch item for the Orin, not established either way.

The deadline is therefore a backstop, not the fix, for the Orin: what keeps the frame inside 33.3 ms there is the stages' own cost
(docs/architecture/perception-60fps-25w.md).

## 5. Check that it worked

- **At start**, `gsc_node` prints one line with what it loaded:
  `gsc: E2 L <engine> (...) on the GPU, chain C++ / CUDA (4 group threads), camera ... at most 30.0 Hz, JPEG q 0, rows only on
  frames the primary did not range (gsc_policy frame), ...; warm-up N s`.
- **While it runs**, every 50 published frames, and at exit:
  `gsc: N frames in, N solved (N replaced by a newer one), N published with N rows, N stale (...), N dropped on frames the primary
  ranged, ...; capture -> rows p50/p95/max ... ms`. Frames in, and above zero published, mean the pictures arrive and GSC
  contributes. Lines starting `gsc: ` with `stale` warnings mean its rows came too late for the fusion.
- **The estimator** logs `a partial row ... dropped: no --gate-map-partial` if the fusion is not taking GSC's rows (a mode
  without gpn, or a hand-made bundle).
- **The run's `bundle.json`**: `argv` holds the mode's options (`--gate-map-preset gpn`, and for `ml_gsc` the `--run-config`
  above). `mode_probe` holds the self-check's verdict (`ml_gsc` with `probe:=true`).
- **The log**: `python3 onboard/export_aigplog.py RUN/flight.aigplog` writes `RUN/csv/mapgate.csv`. Its rows whose `method`
  starts with `amodal+gsc` are GSC's rows as the fusion judged them (`accepted` 1: fused). With `sink:=rosbag2` the raw
  `/vision/sightings` (with `part_k`) are in the bag too (`tools/ros2/bag_to_csv.py`).
- `gsc_stats:=FILE` writes the counts above and the per-frame timings as JSON.

## Troubleshooting

- **`check: FAILED -- ...` at the end of `onboard/net_engine.py build`.** Harmless when the engine and its `.engine.json` are
  written: that check belongs to the old Python net path (`_gate_net_native` not built).
- **The build fails or a path breaks under a directory with a space** (e.g. `.../AIGP Live/...`). Clone and build in a path with
  no spaces. On WSL keep the build on the Linux filesystem (`--base ~/aigp_ros2`).
- **`colcon: error: unrecognized arguments: -DAIGP_TRT_ROOT=...`.** The `-D` option must come right after `--base DIR`, before any
  other colcon option: `ros2_ws/build.sh` passes it on after `--cmake-args`.
- **`error while loading shared libraries: libnvinfer.so.10`.** A workspace built before 2026-11-11 with `-DAIGP_TRT_ROOT`:
  rebuild `aigp_nodes`.
- **`gsc: no E2 L engine at ... and no ONNX to build it from`.** `models/` is not installed: step 1.
- **`gsc: the detector runs the sim pinhole (DET_CALIB=0): give gsc_cam:=NAME|FILE`.** Give the camera explicitly.
- **GSC sees few of the frames.** The camera's picture reaches `gsc_node` through shared memory: the launch starts the camera
  process and `gsc_node` in `share/aigp_nodes/config/fastdds_shm/`, where Fast DDS loads `DEFAULT_FASTRTPS_PROFILES.xml` (a
  128 MB segment) by itself. A node started by hand from another directory falls back to UDP fragments and loses a third or more
  of the pictures. Start it from that directory. On the drone (`drone.launch.py`, `look.launch.py`) every process starts in
  `config/fastdds_local/` instead (the same segment, localhost only: [One run file](run-file.md#the-drones-graph-stays-on-the-drone)).
- **`ml_detector: the main net's engine ... is not there`.** Build the main net's engine (step 1).
- **`ml_detector: net_topk 128 asks for another graph ...`.** The main net is a top-64 graph; `net_topk:=0` / `128` needed the full graph, obsolete since 2026-11-23.

## No environment variables

All configuration goes through launch arguments, node parameters, run and scenario yaml, `local.yaml` (`local.example.yaml`
lists the keys) and command-line flags. `tools/test_no_environment.py` scans the whole tree and fails on any read or write of the
environment. It has no allow list: only ROS 2's own setup scripts and the committed `tools/ros2/gz_child.yaml` (Mesa's GPU for `gz sim`)
are fixed exceptions, plus the simulator isolation slots (`tools/ros2/sim_isolation.yaml`). None of these is a GSC setting.
