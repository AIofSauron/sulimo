# Regression testing the `params-yaml` branch without the drone

2026-09-24. The branch replaces every environment read on the flight path with
`flight_client/params.yaml` ([Parameters](../configuration/params.md)). It must be a pure move: for the same command line
and the same recording, `main` (the environment) and `params-yaml` (the file) must behave the
same. Five layers of evidence, cheapest first, all run on this laptop; what each proves and what
it cannot is stated with it. Run 0185's recording (`flightlogs/gollum/0185_auto`, the flight the
repository is built from, 165 MB of video, 4965 frames) is the material.

A fact that shaped the checks: the vision path carries three **wall-clock budgets**
(`VIS_OBSERVE_BUDGET_MS` 25, `DET_V2_BUDGET_MS` 30, `DET_V2_OBSERVE_BUDGET_MS` 35). Where a
budget binds, the frame's result depends on how fast the machine was that instant, so no two
runs are bit-identical even on one tree. Every equivalence below was therefore run twice: with
the budgets as flown, and with all three off (`--param NAME=0`), where identity is the bar.

## 1. Module constants (`tools/params_audit.py`)

Every module-level constant of the 17 flight modules, plus the call-time reads, dumped on each
tree for one command line and diffed. Absolute paths and three globals that no longer exist
(`camera_model._offset_override`, `_tilt_override`, `gate_v2_native._SPEED_ENV_DEFAULTS`) are
the only lines that differ in every case.

| Configuration | Lines | Differing |
|---|---|---|
| `--profile course --native off` (Windows, no C++) | 477 | 0 |
| bare defaults, `--native off` | 474 | 0 |
| `--profile course --native both` (WSL, C++ built) | 471 | 0 |
| `--profile course --native both --gate-detector classical --native-cuda allow` | 474 | 0 |
| `--profile course --run-config` an attempt with a `params:` / `env:` override (`LOC_MAX_RANGE_M 15`, `ESKF15_SIGMA_A 0.05`) | 471 | 0 |

The first bare-defaults run is what found four yaml defaults that predated this tree
(`LOC_MAX_RANGE_M`, `ESKF15_LEVEL_FC_SIGMA_DEG`, `DET_V2_PIPELINE`, `DET_V2_BUDGET_MS`); fixed,
re-run, identical. Proves the values land. Says nothing about the code that consumes them.

## 2. The ported test suites, both trees

(The counts below are the raw port, main against branch. The suite was then curated for this
repository the same evening: [Running the tests](running-tests.md) has the current files, runners and counts.)

The old repository's tests, copied from the tree this one was cut from (`918bc24`) into a
worktree of `main`, and into the branch with the adaptations a teammate made for the same move
on 2026-09-21 (`afecd4d`: environment writes become `params.override` / `--param`, `env:` test
yamls become `params:`, `env_snapshot` becomes `params_snapshot`), plus two of this branch's own:
`AIGP_DRONE` is a parameter and refused in the shell, and the file has 160 keys, not 165. Run
in the `aigp` env through `python tools/with_pythonpath.py "flight_client;onboard;onboard/msp" ...` (no environment variable). The tests now live in
the branch at their old paths (they use `HERE`-relative paths).

| Test | main | params-yaml | Failing on one tree only |
|---|---|---|---|
| `onboard/test_start_sequence.py` | 44 pass / 73 fail | 44 / 73 | none |
| `onboard/test_run_config.py` | 70 / 20 | 76 / 20 | none; 6 new passes on the branch (the shell refusals, the `env:` refusal, typo, type and late-override errors) |
| `onboard/test_run_profiles.py` | 1 / 1 | 1 / 1 | none |
| `onboard/test_gate_detector_modes.py` | 47 / 9 | 52 / 9 | none; 5 new passes (the worker's parameter rows) |
| `onboard/test_run_dirs.py` | 9 / 0 | 9 / 0 | none |
| `onboard/test_topic_log.py` | 22 / 0 | 22 / 0 | none |
| `onboard/test_sysid_logger.py` (3 runs each) | 147-149 / 7-8 | 147-149 / 6-8 | none; the failing set is the laptop's timing and varies run to run the same way on both |
| `onboard/msp/test_fc_cli.py` | 12 / 0 | 12 / 0 | none |
| `onboard/msp/test_fc_override_mask.py` | 19 / 0 | 19 / 0 | none |
| `flight_client/` pytest, 14 files | 219 pass / 28 fail / 45 skip | 219 / 28 / 45 | none, the same failed list |
| `flight_client/test_edge_refine.py`, `test_map_fusion.py` | 12 / 0, 39 / 0 | 12 / 0, 39 / 0 | none |

**The branch fails nothing that `main` passes; it passes 11 checks more.** The shared failures
are this repository's own choices, not the branch: `--native-cuda require` is the default (it
refuses the test suite's `--native off` flights and `--gate-detector classical` with the C++,
which is why `test_start_sequence.py` reaches only its parse section), the flown gains and
guards are the defaults where the tests expect 1.2 / 2.0 / 15 / 2.5 / 780 and a hover throttle of
0.236, only `runs/course.yaml` exists of the six profiles the registry declares, only Gollum's
calibration is here (the detector-path and verdict tests render with the simulator pinhole and
find nothing), and `pq1_knots_straight.json` / `pq1_yaw_plan*.json` are not carried. Not
copied: `test_eskf15_native.py`, `test_gate_native.py` (the C++ modules), and the three that
import `toy_quad.py` (`test_gate_hold`, `test_geo_tracker`, `test_hover_controller`; not in this
repository). `onboard/msp/test_msp_loopback.py` needs `termios` (Linux only). Proves the
sequence, the config layering and the parameter mechanics; the fake bypasses the camera and the
detector.

## 3. The detector on recorded frames (`tools/detector_equiv.py`)

What the vision worker does per frame (`onboard/vision_proc.py`, map mode): the configuration
through the tree's own `parse_args`, the frame scaled to the 960 px tap, `detect()` then
`observe_all()`, every field of every observation as one JSON line per frame. The old tree is
told its drone with `AIGP_DRONE=gollum` in the shell (its way), the branch with `--drone gollum`
(its way); the tap width goes in before `parse_args` because `camera_model` reads it once, at
import, which the params tree refuses to have done in the other order.

| Path | Frames of 0185 | Budgets | Differing lines |
|---|---|---|---|
| C++ (WSL, `--native both`) | 800-1099 | off | **0** (897 observations) |
| C++ | 3000-3299 | off | **0** (902) |
| C++ | 800-1099 | as flown | 10 (main 902 obs, branch 897; frames 800-803 and 811) |
| C++ | 3000-3299 | as flown | 2 (frame 3000) |
| C++, **main against main**, second run | 800-1099 | as flown | 2 |
| Python (Windows, `--native off`) | 800-1099 | off | **0** |
| Python, main with the board's `VIS_OBSERVE_BUDGET_MS` 25 | 800-1099 | as flown | 230 (115 frames) |

Reading: with the budgets off both detector paths are bit-identical on both trees. With them on,
the differences sit on the first frames of a span (the C++ warm-up is the slow part) and the same
tree differs from itself by the same kind of line, so they are the budget's timing, not the
branch. The Python path at ~1 s a frame on Windows blows a 25 ms budget on every frame, hence
the 115 frames; the board runs the C++.

One harness fault caught on the way and worth knowing: on the old tree `VIS_OBSERVE_BUDGET_MS`
25 was set by `start_sequence.py` at import, so a tool that imports the detector without it
(this harness, the replay sweep) ran unbounded on `main` and at 25 on the branch. The yaml
carries the 25 now; on the old tree it has to be typed. The replay in section 4 was re-run for
exactly this.

## 4. The full replay of 0185

The old repository's `tools/replay/replay_vision.py` (its 2026-09-23 version, the same copy on
both sides, in a harness directory beside each tree with that tree's `flight_client/`,
`onboard/` and `calibration/`), run the way the replay skill's driver runs it for this recording:
the corners-v2 sweep, then the fusion with `--seed-s 5 --accel-scale 0.9979 0.997 0.9975
--sigma-wb0 0.0015 --first-gate 1 --assoc-max-sigma 6 --tau-c 0 --cam-dt-ms -37 --tilt-from-pad`
against `flight_client/course_map_pq1.json`. Windows Python (the Python detector and estimator),
every fifth frame, budgets off, the drone named each tree's way.

| Output | main | params-yaml | Same? |
|---|---|---|---|
| `pnp_obs.csv` (the sweep: 977 frames, 16,817 observations) | md5 `84e42ddf67…` | the same | **identical** |
| `replay_vision_fixes.csv` (1,985 fixes) | md5 `6b95cfad23…` | the same | **identical** |
| `replay_vision_track.csv` (34,440 ESKF states) | md5 `987a62189c…` | the same | **identical** |
| `replay_vision_report.md` (the scoreboard: 731 fixes accepted of 731 matched, NIS median 0.63, 4.1 fixes/s, lost 19.9 s, per-gate table) | | | identical text apart from the tree's path |

!!! warning "The frames were a second early (found 2026-09-26)"
    This replay stamped `camera.mkv`'s file frame k as camera frame k; the file begins at camera
    frame 30 ([The replay driver](replay.md)), so every picture was offered one second before it
    was taken. Both trees were given the same wrong frames, so the equivalence below stands; the
    scoreboard's absolute numbers (fixes accepted, time lost) are not 0185's.

So the whole pipeline the board runs, detector to estimator to association, gives the same
numbers on both trees over the full flight, with the Python implementations. The C++ pair of the
same replay was started under WSL and lost when the WSL virtual machine hung (below); the C++
detector is covered by section 3 and the C++ estimator by the constants audit.

Two harness notes: the tool is newer than this tree (it expects the spline to name its map and
`map_fusion.course_maps`), so the map is passed explicitly and one report line was patched in
both copies; and the run has no `meta.json` (never fetched from the board), so the tool's last
step, the 3D page, fails on both trees after the report is written.

## Environment notes from this session

- WSL Ubuntu-22.04 (root: numpy 1.21.5, OpenCV 4.5.4, the boards' versions) built all three C++
  modules for both trees in about a minute each and ran the native detector pairs. It hung when
  drive C: filled (0 bytes free, 934 GB used; the test suites' temporary flight directories were
  1 GB of it and were removed) while a `nvidia-cuda-toolkit` apt install, the replay and the
  detector runs were all on it, and did not answer `wsl --shutdown` afterwards. Restarting the
  WSL service needs an administrator.
- The CUDA dense stage: the laptop has an RTX 3050 Ti and the WSL driver, but no `nvcc` until the
  toolkit install completes. With it, `bash native/build.sh --cuda 1 detector_v2` in each
  harness and the section-3 pair again with `--param DET_V2_GPU=1` is the remaining check.

## 5. The worker hand-off (`onboard/test_vision_worker_params.py`)

The detector's process is spawned; it inherits nothing. The parent ships `params.export()` in
the spawn config and the worker applies it before its first import. The test starts a worker the
way `seqlib/sources.py` does, sends one black frame (the banner comes before any detection), and
reads the worker's `gate detector:` banner: with `LOC_MAX_RANGE_M 13` in the rows it says
`range 2-13 m`, without it `2-18 m` (the file's), the mode and the publish gate are the parent's,
and the parent's own parameter and its snapshot are unchanged afterwards. 10 checks, all pass,
under WSL (the worker calls `os.nice`, which Windows lacks; the board is Linux).

## What none of this covers

The Argus camera, the CUDA dense stage on the Orin (the WSL builds are the CPU stub; the
kernels are integer-exact and were measured to give the same digest, but this branch's
`DET_V2_GPU` reaches `set_gpu` only on a CUDA build), and the timing of a real run. The
props-off dry run on the bench is the step that reads every parameter through the
real worker and prints the `gate detector:` lines.

## Reproducing

Historical (2026-09-24): the commands as run then. The `env` side of step 1 needs a checkout of a revision from before the move,
with its own copy of `tools/params_audit.py` (that file's docstring); this tree has only the `params` side. `--profile course` was
then what 0185 flew, today `course_0185`.

```
# 1. constants (a worktree of the pre-move revision beside the branch; the drone named by --drone)
python tools/params_audit.py parse-args-env    --out cfg.json -- --drone gollum --profile course --native off --native-cuda allow   # on the pre-move revision
python tools/params_audit.py dump --mode env    --config cfg.json --out before.txt
python tools/params_audit.py parse-args-params --out cfg.json -- --drone gollum --profile course --native off --native-cuda allow   # on the branch
python tools/params_audit.py dump --mode params --config cfg.json --out after.txt
diff before.txt after.txt

# 3. the detector, budgets off, same frames on each tree
python tools/detector_equiv.py RUN --out obs.jsonl --start 800 --frames 300 \
    --param DET_V2_BUDGET_MS=0 --param VIS_OBSERVE_BUDGET_MS=0 --param DET_V2_OBSERVE_BUDGET_MS=0 -- --native both
diff main/obs.jsonl branch/obs.jsonl

# 5. the worker (Linux)
python3 onboard/test_vision_worker_params.py
```
