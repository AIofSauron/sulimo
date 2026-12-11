# The startup self-check (`probe:=true`, mode_probe)

Status (2026-11-10): built and tested on the laptop (WSL, RTX 4090 Laptop GPU). It has not run on an Orin yet: there is no board
until the competition.

**The mode that is set is the mode that runs.** `detector_mode:=auto` was removed on 2026-11-10 and is refused with an error: the
mode is never switched, silently or otherwise. Every launch file defaults to `detector_mode:=ml_gsc`, one process (Neel 2026-11-12; for a few hours on 2026-11-23 the default was `v3_gsc`, then Neel reversed that: "ML GSC not v3"), and `v3_gsc` is selectable with `detector_mode:=v3_gsc`. **The default is probed by default:** `drone.launch.py` has `probe:=true`, so the launch runs `mode_probe` for `ml_gsc` before the graph is built; the check is advisory (`probe_strict` aborts instead of warning), and nothing ever switches the mode.

The self-check is advisory. With `detector_mode:=ml_gsc` and `probe:=true` (the default on `drone.launch.py`; off on
`gazebo.launch.py` and `replay.launch.py` unless given), `mode_probe` times `ml_gsc` on this machine, at this camera rate, before
the graph is built. Then:

| outcome | launch console | the mode |
|---|---|---|
| every check passed | one line: `[aigp launch] self-check passed: ml_gsc keeps up [verdict FILE]` | ml_gsc |
| a check failed | a multi-line `WARNING` banner: ml_gsc may NOT keep up, the failing reasons | ml_gsc, as set |
| it could not run (no binary, no clip, timeout, crash, no verdict) | the same banner, headed COULD NOT RUN, with the reason | ml_gsc, as set |
| any of the above with `probe_strict:=true` | the launch aborts with the reasons (`RuntimeError`) | none runs |

The launch probes `ml_gsc` only: a `v3`, `v3_gsc`, `ml` or `v1pv2_gsc` launch runs no probe (unchanged on 2026-11-23, so a V3 launch
never waits on a timing it does not act on; the same for the two modes added on 2026-12-06). `mode_probe` itself times every mode
(`--mode v3_gsc | v3 | ml | v1pv2_gsc`, [Every mode](#every-mode-mode-2026-11-23)), and `tools/preflight_day_one.py --all-modes`
times all five on the board before the first flight. `probe:=false` skips the check.
`mode_probe`'s own verdict field `choice` (`ml_gsc` / `v3_gsc`) is read by the launch only as pass / fail.

Example of the banner (a failed check):

```
!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
!! WARNING  SELF-CHECK FAILED: ml_gsc may NOT keep up on this machine
!!
!!   - main: p99 processing 31.0 ms (need <= 28.3 ms)
!!   verdict: /home/aigp/runs/mode_probe/verdict_20261110T101500Z.json
!!
!! Running ml_gsc ANYWAY, as set (detector_mode:=ml_gsc): the self-check never changes the mode.
!! Frames may be dropped or late. Add probe_strict:=true to abort the launch instead; probe:=false to skip the check.
!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
```


The probe changes no system setting. It runs no `nvpmodel -m`, no `jetson_clocks`, no DDS profile and no `/dev/shm` cleanup beyond
its own files. It only reads system state: nvpmodel's mode (`/var/lib/nvpmodel/status`, else `nvpmodel -q`), the GPU devfreq
clock, `/proc` and the Jetson GPU load file.

## What it measures

`mode_probe` (`ros2_ws/src/aigp_nodes/src/mode_probe.cpp`) is C++ only, and no Python runs in the measurement or the decision.

- **Two processes, as in the live graph.** It forks and execs itself twice, as `--role main` and `--role gsc`, so there are two
  processes with two CUDA contexts. The main role builds `gnet::LearnedFrameDriver` + `gv2::NetStage`, the same as `ml_vision_node`.
  The GSC role builds `GscNetGpu` + `gsc::Chain` with the real-time solver, the same as `gsc_node`. Both use the same bundle and
  engine resolution as the nodes. A missing GSC engine is built from its ONNX by the node's own loader, and that time counts against
  the timeout. A missing main-net engine is refused, as `ml_vision_node` refuses it.
- **Or one process (`--form one`, 2026-11-11).** With `ml_gsc_combined:=true` (the drone launch's default since 2026-11-11; replay
  and gazebo default to false) the launch runs `ml_gsc_node` (the main net and GSC in one process) and passes `--form one`: ONE child (`--role both`) runs the same two loops as threads of one process, one CUDA
  context, the main net's TensorRT stream at the highest priority and GSC's at the lowest, as `ml_gsc_node` does. The checks are the
  same. The verdict's `inputs.form` names the form that was timed, the launch prints it on the pass line ("timed as one process
  ..."), and the bundle's `mode_probe` key carries `form_run` and `form_timed`. In this form the CPU check's split is one process's
  (all under `main`, `gsc` 0). The cache key includes the form.
- **One decoded clip, presented at the camera rate.** The parent decodes the clip once, with no CUDA, into raw 960 x 540 tap frames.
  They go in its own scratch directory, `/dev/shm/aigp_mode_probe.<pid>.XXXXXX/`. The parent presents the frames at `camera_hz` and
  loops the clip. Each child takes the newest frame when it is free (newest wins, as the nodes do).
- **gsc_node's threading.** The GSC role keeps the node's worker and chainer threads, the one-slot handoff between them and the
  `gsc_max_hz` throttle (30).
- **The flown attitude.** GSC gets the flown estimator's attitude for each clip frame (`CLIP.pose.csv`) through `gsc::att_record`.
  Without a pose every group abstains, which would understate GSC's cost, so a clip without its pose file is refused.
- **Warm-up.** The first `--warmup-s` (3 s) are excluded, then it measures for `--measure-s` (10 s).

| Recorded per frame | main | GSC |
|---|---|---|
| processing wall time, latency from presentation, thread CPU time | yes | net and chain separately |
| GPU time | TensorRT call wall: H2D, enqueue, D2H, sync. `LearnedFrameDriver` has no CUDA events | net CUDA events (H2D, resize, TensorRT, decode, D2H) + `fast_counts` gns_* (IPPE, support, refine, print) |
| stage split | letterbox, TensorRT, decode, pose stage | s1, E2f/E2g, E2h, decide, groups |
| presented vs processed | yes | netted, solved, replaced, skipped |
| late (2026-12-06; counts, never a check) | `late_frames`: results more than one frame period after their frame's presentation; `over_budget_processing`: frames whose processing alone took longer | `late_frames` (presentation to solved) |

A longer real clip than the canned one is timed by `tools/time_detector.py` ([Day-one preflight](day-one-preflight.md), "Time a
detector"): `--clip-max-frames` its length, `--measure-s` its duration.

The parent also samples, from `/proc`:

- the two children's process CPU: the window mean and the peak 1 s;
- the whole system's busy cores;
- on a Jetson, the GPU load.

**Not reproduced** (it is the same in both modes, or it is not the detectors' cost):

- the camera itself (gst decode, tap resize, DDS);
- the estimator, guidance and the logger;
- the GSC publisher's near-owner wait, which is off the solver's path in the node.

The CPU check's 25 % headroom is for these.

## The decision

The budget is B = 1000 / camera_hz ms. The probe picks `ml_gsc` only when every check below holds. Each threshold is a
`mode_probe` option, listed with its default.

| check | default |
|---|---|
| main net processed / presented | >= 0.98 (`--min-main-frac`) |
| main net p99 processing wall time | <= B x 0.85 (`--margin`, launch `probe_margin:=`) |
| GSC solved rate | >= 0.95 x min(gsc_max_hz 30, camera_hz) (`--min-gsc-hz`) |
| GSC p99 latency, presentation to solved | <= the bundle's `est.settings.oosm_s` - 50 ms (100 ms with the gpn fusion); without OOSM 40 + 33 ms (`--gsc-p99-ms`) |
| the two processes' CPU | <= 0.75 x online cores (`--cpu-frac`) |
| GSC frames with a pose | >= 0.9 (`--min-att-frac`) |
| errors, crashes, timeout | none |

Any failed check is reported as a fail (the WARNING banner lists every failing reason); the mode does not change. The verdict's `for_60fps` block holds the numbers a future 60 fps
choice would turn on:

- the main net's p50 and p99 against 16.7 ms;
- the TensorRT p99;
- GSC's capacity and solved rate;
- the CPU.

Measured at `probe_camera_hz:=60`, the verdict itself is the 60 fps verdict.

## Every mode (`--mode`, 2026-11-23)

`mode_probe --mode ml_gsc | v3_gsc | v3 | ml | v1pv2_gsc` times any detector mode the same way (default `ml_gsc`, so the launch's own call is unchanged):

| `--mode` | children (as the live graph) | the primary | GSC checks |
|---|---|---|---|
| `ml_gsc` | `--form one`: one process (`ml_gsc_node`); `--form two`: main + gsc | the main net | yes |
| `v3_gsc` | two processes: `--role v3` (`vision_node`'s V3) + `--role gsc` (`gsc_node`) | V3 | yes |
| `v3` | one process: `--role v3` | V3 | no (there is no GSC) |
| `ml` (2026-12-06) | one process: `--role main` (`ml_vision_node`'s main net; the main engine only, no GSC engine) | the main net | no (there is no GSC) |
| `v1pv2_gsc` (2026-12-06) | two processes: `--role v3` (`vision_node`'s V1pV2) + `--role gsc` (`gsc_node`; GSC's engine only) | V1pV2 | yes |

`--role v3` builds the classical driver from the bundle, so it runs V3 or V1pV2 as the bundle says (V3 is V1pV2 plus the arms in
`vision.detector`); a classical bundle made with the other `--gate-detector` (V3 for `v1pv2_gsc`, V1pV2 for `v3` / `v3_gsc`) is
refused, and `--form one` (`ml_gsc_node`'s) is refused for every mode but `ml_gsc`.

- **Concurrent, never a sum.** The primary and GSC take the same presented frames at the camera rate, each the newest when it is free,
  as in flight: GSC runs on every frame and its rows are used only where the primary has no range-trusted fix, so the two compete for
  the GPU and the CPU on every frame. The probe measures that contention; it never adds the two costs.
- **V3 as the node builds it.** `gv2::FrameDriver` from the bundle's `vision.detector` with the node's `v3_cuda` and `v3_classical_thread`
  (the bundle's `node_params.gate_detector`, `--v3-cuda` / `--v3-classical-thread` to override), `frame_deadline_ms`, the upright and
  the level frame of `DET_V3_PARTIAL_LEVEL_MAX_TILT_DEG` from the clip's pose. Not reproduced: the rolling-shutter motion hint (the node's
  comes from the gyro). `v3_cuda` on with no V3 GPU stages is refused, as the node refuses it.
- **The same checks**, with the primary in place of the main net (the reasons say `v3:` or `v1pv2:` instead of `main:`); `v3` and `ml`
  drop the GSC rows.
- **The verdict** says `mode` and `pass` (true / false). `choice` keeps its old words for `ml_gsc` (the launch reads it); for every other mode
  it is the mode on a pass and `fail` on a fail. The cache key holds the mode and, for V3, the whole `vision.detector` section.
- **Advisory, and the launch is unchanged.** A launch probes `ml_gsc` only, as before: a `v3` / `v3_gsc` / `ml` / `v1pv2_gsc` launch is not delayed by a
  timing it would not act on (nothing ever switches the mode). The team times every mode once, on the board, with
  `tools/preflight_day_one.py --drone gollum --all-modes` ([Day-one preflight](day-one-preflight.md#every-mode-timed-all-modes)).

By hand: `mode_probe --bundle V3_GSC_BUNDLE --repo REPO --clip CLIP --mode v3_gsc --require-node-params 1 --force 1` (the bundle from
`tools/ros2/bundle.py --set detector_mode=v3_gsc --out FILE -- --drone gollum --profile course`).

Laptop (2026-11-23, RTX 4090 Laptop GPU, 32 cores, TensorRT 10.3, the stage-D main net, GSC qb INT8, 30 Hz, the GPU shared with another
session's jobs: indicative only, not the Orin's):

| | v3_gsc | ml_gsc (one process) | v3 |
|---|---|---|---|
| primary latency p50 / p99 ms, whole GPU | 12.0 / 21.2 | 13.7 / 18.9 | 14.4 / 23.4 |
| the same in a green context of 8 SMs (`--gsc-green-sms 8`) | 11.2 / 15.7 | 14.8 / 16.6 | 17.0 / 26.0 |
| kept up at 30 fps | 300 / 300 | 300 / 300 | 300 / 300 |
| GSC latency p50 / p99 ms, whole GPU / 8 SMs | 17.3 / 26.8, 17.5 / 23.5 | 15.9 / 24.7, 17.3 / 20.6 | - |
| the detector processes' CPU, cores | 1.24 | 1.02 | 0.71 |

The spread between runs is a few ms at p99 here (V3 alone came out slower than V3 beside GSC in both runs: other GPU work on the
laptop); the Orin at 25 W is the measurement that counts.

## Safety when it runs unattended

- **A hard timeout.** `probe_timeout_s:=120` covers the whole probe, engine builds included. The probe gives up when its processes
  are not ready with 21 s left (the 3 s warm-up, the 10 s window and 8 s for the stop), kills the children and reports it as not checkable (the banner).
- **The launch's own bound.** The launch waits at most `probe_timeout_s + 30` s. Then it sends SIGTERM (the probe cleans up and
  writes an "interrupted" verdict), and after 5 s SIGKILL. The children die with the probe (`PR_SET_PDEATHSIG`). A probe killed
  outright leaves its scratch directory behind, and the next probe removes it: only its own `aigp_mode_probe.<pid>.*` names whose
  pid is gone.
- **A missing probe, a missing clip or a bad verdict.** A missing binary or clip, a crash or an unreadable verdict is "could not run" with the reason (the banner, or an abort with probe_strict). The launch
  never blocks without a bound.
- **The GSC engine build.** It counts against the 120 s. On the Orin a GSC engine build can take longer than that. That boot then
  warns "could not run" and runs ml_gsc as set (`gsc_node` builds the engine); the next launch's probe finds it. Build the engines at install
  time (`docs/runbooks/dla-engines.md`, `onboard/net_engine.py build`).

## The verdict and where it goes

The verdict is a JSON file. It holds:

- the choice, the reasons it failed and the checks that passed;
- the thresholds and the measurements;
- the inputs:
  - the engine paths with size, mtime and FNV-1a hash;
  - the clip and its pose file;
  - camera_hz and where it came from;
  - nvpmodel's mode, the GPU clock, the TensorRT version, the GPU and the online cores;
- a UTC timestamp. There is no RTC on the board, so the wall clock may restart at every boot.

It is written to:

- **the bundle**, under the `mode_probe` key. The logger copies the bundle into every run, so each run's `bundle.json` says what
  was measured (with `advisory: true`, `outcome` pass | fail | unrunnable and `mode_run`);
- **`<runs_dir>/mode_probe/`**, as `verdict_<stamp>.json` and `latest.json`, with each child's log beside them. The directory name
  does not start with a number, so the run counter ignores it;
- **stdout**, plus the one-line pass message or the WARNING banner on the launch console.

## The cache

The measurements are kept in `~/.cache/aigp/mode_probe/<key>.*`. The key covers:

- the content hashes of the main engine (and its `.json`), the GSC engine, the clip and the pose file;
- camera_hz, nvpmodel's mode, the online cores and the TensorRT version;
- the bundle's net section, the tap and the upright mode;
- the probe's own settings and version.

A launch with the same key reuses the measurements in about 1 s. The decision is made again with the thresholds given now, so a
changed `probe_margin:=` needs no new run. Only a PASS is cached: a FAIL, an error or a timeout is never stored (the key does not hold the machine's load, so a FAIL measured on a busy machine would be replayed as fresh). The launch banner labels a reused PASS "(cached, age N)". A GSC engine built during
the run is hashed after the build, so the next boot hits the cache.

## Forcing and overriding

| want | how |
|---|---|
| measure again | `probe_force:=true` |
| another clip | `probe_clip:=FILE`, with `FILE.pose.csv` beside it. Default `<repo>/models/probe/probe_clip.mkv` |
| another rate | `probe_camera_hz:=60`. Default: the bundle's `vision.camera.fps`, else 30 |
| a stricter or looser budget | `probe_margin:=0.8` |
| no self-check | `probe:=false`, or `detector_mode:=v3_gsc` / `v3` (never probed) |
| abort on a failed or unrunnable check | `probe_strict:=true` |
| the auto mode | gone (2026-11-10): `detector_mode:=auto` is refused |
| the graph as before 2026-11-09 | `detector_mode:=none` (empty means the same): vision_node on the camera, no GSC |
| run the probe by hand | `mode_probe --bundle ML_GSC_BUNDLE --repo REPO --clip CLIP [--camera-hz 60] [--force 1]`. The option list is at the top of `mode_probe.cpp` |
| time v3_gsc or v3 | `mode_probe ... --mode v3_gsc` (a v3_gsc bundle) or `--mode v3`; every mode at once: `tools/preflight_day_one.py --drone gollum --all-modes` |

`args:=` may not type an option that `ml_gsc` would refuse, such as `--gate-detector V3` or another
`--run-config`; the launch refuses it before any probe. A given `bundle:=` must have been made for `ml_gsc` (a bundle for another
mode is refused); the self-check writes its verdict into a copy, so the given file is not touched.


A command line that flies no camera in map mode is refused under `ml_gsc`; give `detector_mode:=none` for the graph as before.

## The clip

The board ships its own clip at `models/probe/probe_clip.mkv`. `models/` is deployed with the engines, not committed. Cut one
from a recorded run that is not a held-out test log (0185, 0200, 0135 and 0127 are refused):

```bash
python3 -s tools/ros2/probe_clip.py ~/aigpdata/AIGP-Physical-Qualifier/Logs/gollum/0122_auto models/probe/probe_clip.mkv --frames 150
```

The tool picks the 150-frame window with the most flown detector records (`mapgate`) inside the estimator's records. It writes the
H.264 clip and `probe_clip.mkv.pose.csv`, the flown estimator's pose at each frame. The laptop clip is gollum 0122_auto, camera
frames 476 to 625: 17.8 MB, 233 MB of raw frames in `/dev/shm` while the probe runs.

## Laptop numbers (2026-11-09, RTX 4090 Laptop GPU, 32 cores, TensorRT 10.3, top-128 main engine, GSC FP16)

| | 30 Hz | 60 Hz |
|---|---|---|
| verdict | ml_gsc | ml_gsc |
| main processed / presented | 300 / 300 | 600 / 600 |
| main processing p50 / p99 ms | 6.2 / 17.1 (budget x 0.85: 28.3) | 5.7 / 13.0 (budget x 0.85: 14.2) |
| main TensorRT p50 / p99 ms | 3.7 / 14.4 | 3.5 / 10.6 |
| GSC solved / s | 29.9 | 29.9 |
| GSC latency p50 / p99 ms | 30 / 48 | 52 / 62 |
| GSC net wall p50, chain wall p50 / p99 ms | 2.3, 7.1 / 17.0 | 2.3, 7.2 / 13.6 |
| the two processes' CPU, cores | 0.79 | 1.01 |
| probe wall time (cached: about 1 s) | 18 s | 18 s |

The main net's p99 is 3 to 4 times its p50: TensorRT waits behind GSC's kernels on the shared GPU. That is the contention the probe
exists to measure. At 60 Hz the laptop passes with 1.2 ms to spare, so on the Orin at 25 W the 60 Hz verdict is expected to be
a failed self-check or very close. The board decides.
