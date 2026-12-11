# Parameters: one yaml, no environment variables

Branch `params-yaml`, 2026-09-24. Every environment variable the flight path read (148 names,
listed with their reading lines in `docs/ENV_VARS.md` of that time, no longer in the repository) is gone. In its place:

- **`flight_client/params.yaml`** holds every tunable with its default: 160 keys, grouped by the
  module that reads them, each with the comment its reading line used to carry. The keys keep
  their old names (`ESKF15_SIGMA_A`, `LOC_MAX_RANGE_M`, ...) so logs, docs and memories still
  mean the same thing, and the module constants keep theirs (`eskf15.SIGMA_A`).
- **`flight_client/params.py`** reads it: `params.get('NAME')` at import, as the environment
  reads were; `params.get('NAME', live=True)` for the few call-time readers (the v2 speed
  knobs, `detector_mode`, the drone name). 300 lines, stdlib + yaml, importable on the board, in
  the spawned vision worker and in PREFLIGHT's throwaway `python -c` import.
- **A run yaml layers `params:` over it** (`runs/course.yaml` carries the four values 0185 flew,
  which are also the file's defaults). The old `env:` block is refused with a message.
- **The environment is not read at all** (2026-11-11). No code in the repository reads or sets an environment variable
  (`tools/test_no_environment.py` scans the whole tree), so a variable spelt like a parameter in the shell does nothing.
- **`meta.json` records every key**, its value and which file set it (`params_snapshot`), and
  the keys some layer changed (`params_provenance`), replacing the prefix-filtered
  `env_snapshot` that never held `LOC_MAX_RANGE_M`.

## How a value reaches the flight

1. `params.py` loads `params.yaml` on first use: the file's value is the default of every key.
2. `seqlib/args.py parse_args` applies the run yaml's `params:` block (profile, then attempt)
   with `params.override(mapping, label)`, then the switches it derives from its own options
   under `derived: <option>` labels: `ESKF15_NATIVE` and `DET_NATIVE` from `--native`,
   `DET_CORNERS_V2`, `DET_V2_NATIVE` and `GATE_DETECTOR_MODE` from `--gate-detector`,
   `DET_VERIFIED_ONLY` from `--allow-unverified`, `DET_V2_FAR_BEARING` from
   `--far-gates-bearing`, and `AIGP_DRONE` from `--drone` (or `~/.drone_name` on the board).
   These used to be `os.environ[...]` writes.
3. The flight modules import after that and read their constants once. An override that
   arrives after a module has read the key, to a different value, raises and names the module:
   the import-order silence of the environment is gone.
4. The detector's process does not inherit anything: `start_sequence._worker_params()` ships
   `params.export()` plus `DET_CALIB_FRAME_W` (the tap width `camera_model` scales the
   intrinsics to) in the spawn arguments, and `vision_proc.worker` applies them before its
   first import. PREFLIGHT's `native modules` check does the same in its `python -c`.
5. The C++ has no `getenv` and never had: every C++ knob still arrives through Python
   (`gate_v2_native.speed_config()` reads the `_SPEED_ENV` table from params).

`python3 -s tools/ros2/bundle.py --run FILE --print` shows the parameters a run file resolves to; a run's
`bundle.json` (the Python sequence's `meta.json`) has the full record.

## Rules the module enforces

- An unknown name raises, in `get()` and in `override()`, with the near misses.
- A value that does not parse as the key's type raises at the override (the old readers
  disagreed: `eskf15._envf` fell back silently, `gate_detector`'s `float(...)` crashed at import).
- Types come from the yaml default: `true`/`false`, `3`, `3.0`, `'x'`, `[a, b, c]`. A `null`
  default means "not set" (the C++ default, a value the module derives, the calibration file's
  own number) and `_nullable:` names its type. Write `1.0e-4`, never `1e-4`.

## What changed in the code

The move is a port of the old repository's `no-env-params` branch (a teammate's, 2026-09-21,
commits `6a12c91`, `6de6ae1`, `afecd4d`), applied to this tree: its patch placed all but seven
hunks, which were redone by hand on the lines that had changed since (the 0192 defaults). On
top of it: `AIGP_DRONE` is a parameter (the old branch left it in the environment);
`VIS_OBSERVE_BUDGET_MS` defaults to 25 in the yaml instead of being set by `start_sequence.py`;
the six `RELOC_*` keys of `reloc.py` (not in this repository) are dropped; `DET_V2_BUDGET_MS`
defaults to 30, `DET_V2_PIPELINE` to on, `LOC_MAX_RANGE_M` to 18 and
`ESKF15_LEVEL_FC_SIGMA_DEG` to 10, the code's own defaults on this tree (the old branch's yaml
predated them).

Files: `flight_client/params.py` and `params.yaml` (new); `eskf15.py`, `gate_detector.py`,
`gate_corners_v2.py`, `gate_localize_filter_v2.py`, `gate_prior.py`, `gate_v2_native.py`,
`camera_model.py`, `qprint.py`, `yaw_plan.py`, `onboard/gate_hold.py`, `seqlib/args.py`,
`seqlib/sources.py`, `start_sequence.py`, `vision_proc.py` (reads and writes moved); `run`
(prints `params:`), `runs/course.yaml` and `runs/README.md` (`env:` to `params:`);
`tools/params_audit.py` (the check below).

Not touched by that move, and gone since 2026-10-02 (branch `ros2-port`): the build-time and
laptop-side variables. Nothing in the repository reads an environment variable of ours any more:

| Was | Is |
|---|---|
| `PYTHON`, `CXX`, `OUT`, `EXTRA_CXXFLAGS`, `NVCC`, `GATE_V2_CUDA`, `GATE_V2_CUDA_ARCHS` (`native/build.sh`) | `--python`, `--cxx`, `--out`, `--cxxflags`, `--nvcc`, `--cuda auto\|0\|1`, `--cuda-archs` |
| `AIGP_FLIGHTLOGS` (`sync-drone.sh`, the launcher `./run`, the replay, the detector's frame test) | `flightlogs:` in `local.yaml`, or `--flightlogs DIR` |
| `PYTHON` (the launcher `./run`, removed 2026-12-08) | `python:` in `local.yaml` (`sync-drone.sh`), or `--python PATH` (`./cal`, `./walk-course`) |
| `AIGP_VIRTUAL_CLOCK`, `AIGP_NATIVE_FC`, `AIGP_NATIVE_EST`, `AIGP_NATIVE_CTL` (`onboard/test_start_sequence.py`) | `--virtual-clock`, `--native-fc`, `--native-est`, `--native-ctl` (and `--native-log`, `--native-seq`) |
| `AIGP_FRAME_TEST_N`, `AIGP_FRAME_TEST_CONTROL` (`flight_client/test_detector_frame_native.py`) | `--frames N`, `--control` |

`local.yaml` is this machine's own file at the repository root, gitignored, flat `key: value`
lines (`local.example.yaml` documents it; `tools/localcfg.py` reads it in Python, `sync-drone.sh`,
`./cal` and `./walk-course` with sed). On Windows `<key>_windows` is read first, so one checkout used from WSL
and from Git Bash can name the same directory both ways. Nothing of the interpreter's is set
either: the replay driver starts its Python children with `python3 -s` (no user site) and gives
them no variable. The hash seed was fixed (`PYTHONHASHSEED=0`) until 2026-11-12; no output depends
on the hash order (each child now draws its own seed and the fake cases, the native twins and the
detector on a recorded run come out the same), so nothing fixes it. `tools/params_audit.py --mode env` still
writes parameter names into the environment, but only to drive a checkout from before the move
(the audit's "old tree"); in this tree `params.py` refuses them.

## How it was checked

[Regression testing](../testing/regression.md) has the full regression run of 2026-09-24 (five layers, both trees). The
first layer is described here.

The move must be a pure move: for the same command line, every flight module must end up
with identical constants whether the values came through the environment (`main`) or through
params (this branch). `tools/params_audit.py` dumps every module-level plain-data global of the
17 flight modules plus the call-time reads, for one configuration:

```
# on main (a worktree), the environment carrying what parse_args would have set
python tools/params_audit.py parse-args-env    --out cfg.json -- --drone gollum --profile course_0185 --native off --native-cuda allow
python tools/params_audit.py dump --mode env    --config cfg.json --out before.txt
# on this branch
python tools/params_audit.py parse-args-params --out cfg.json -- --drone gollum --profile course_0185 --native off --native-cuda allow
python tools/params_audit.py dump --mode params --config cfg.json --out after.txt
diff before.txt after.txt
```

Result, for the profile run and for the bare defaults alike: identical apart from absolute
paths and three globals that no longer exist (`camera_model._offset_override`,
`camera_model._tilt_override`, `gate_v2_native._SPEED_ENV_DEFAULTS`, all replaced by params
keys). The first bare-defaults diff is what found the four yaml defaults that predated this
tree; they were fixed and the diff re-run. `--native off` because the laptop has no C++ module:
the native-only call-time reads (`DET_V2_THREADS`, `DET_V2_GPU`, `DET_V2_STACK_SPLIT`,
`speed_config()`) are covered by the dump's `call` lines where the module imports, and were
read against the code by hand where it does not.

Also run on the branch: `start_sequence.py --drone gollum --print-config` resolves to the same
arguments as on `main` (zero differing keys) with `params_snapshot` of 160 keys in the output;
`./run gollum course_0185 --fake` (the launcher, removed 2026-12-08); a fake course flight with the laptop's substitutes (`--native off
--native-cuda allow --camera off --gate-source fake --cells 4 --hover-throttle 0.38
--hover-v-ref 16.0`) through PREFLIGHT, TAKEOFF, HOVER, COURSE, the gate 1 to 2 handoff and
LAND, its `meta.json` carrying `params_snapshot` and `params_provenance`.

Not checked here: the board. The vision worker's `apply_export` path and PREFLIGHT's
`python -c` import run only with the camera and the C++ modules; the first push should be
followed by a props-off dry run and a read of `events.txt` for the
`gate detector:` and `gate screens:` lines.
