# Tune a parameter

How to change one number for a flight, choose the right place for it, and prove afterwards that
it flew. First decide which kind of setting it is:

| It is | Examples | Where it lives | Reference |
|---|---|---|---|
| an **option** of `start_sequence.py` | `--hover-alt`, `--course-cruise`, `--course-kx-xy`, `--min-cell-v` | `autonomy.yaml`, or a run yaml's top-level keys | [autonomy.yaml reference](../configuration/autonomy-reference.md) |
| a **parameter** of the estimator, the detector or the vision path | `ESKF15_SIGMA_A`, `LOC_MAX_RANGE_M`, `DET_V2_BUDGET_MS` | `flight_client/params.yaml`, or a run yaml's `params:` block | [params.yaml reference](../configuration/params-reference.md) |

Both are resolved on the board and both are recorded in the run's `bundle.json` with the file that
set them. Neither ever comes from the shell.

## Choose the layer

| Scope of the change | Put it in | Commit? |
|---|---|---|
| **one run**: try a value on the next flight | a run file of its own: a copy of the `runs/planned/<name>.yaml` you would fly, with the key changed, launched with `run:=` ([One run file](run-file.md)) | yes: the exact configuration that flew stays in the repository |
| **every course run** from now on | `runs/course.yaml` (the profile: complete, self-contained, reviewed) | yes |
| a **drone fact** (calibration, hover throttle) | `onboard/autonomy.yaml` `drones.<name>:` | yes |
| the **default of a parameter** for everything, laptop tools and tests included | `flight_client/params.yaml` | yes, with the regenerated wiki pages (below) |

The flown configuration (0185's, `runs/course_0185.yaml`) is the board's option defaults (2026-09-24; the default
profile `runs/course.yaml` is se3 in RATE since 2026-11-11): anything you set above
`params.yaml` and the board's option defaults is a **change from what 0185 flew**. Say so in the
file's comment, with the date and why, as the existing files do.

## Change a parameter for one run

A copy of the run file you would fly, `runs/planned/ml_gsc_course_tilt00_lap60_range15.yaml`, with:

```yaml
# 2026-09-26 am: does a 15 m far bound cut the long-range fixes before gate 3?
params:
  LOC_MAX_RANGE_M: 15
```

```
python3 -s tools/ros2/bundle.py --run runs/planned/ml_gsc_course_tilt00_lap60_range15.yaml --print     # resolve it: the parameter shows
./sync-drone.sh gollum push --wifi                                                                     # the board must have the file
ros2 launch aigp_nodes drone.launch.py run:=runs/planned/ml_gsc_course_tilt00_lap60_range15.yaml       # on the board: the dry run; fly:=true flies it
```

Nothing compares the board's copy with this checkout before a launch (the launcher `./run`, which did, was removed on 2026-12-08):
push after writing the file.

What the loader refuses, naming the file: an unknown name (with the near misses), a value that
does not parse as the key's type, `null` for a key whose default is not null, a parameter in
`autonomy.yaml`, an `env:` block, and an override of a key some module has already read at
import (it would silently do nothing there). Some parameters carry rules of their own:
`LOC_MAX_RANGE_M` above 18 is refused on a course run (owner, 2026-09-21).

Several parameters are **derived from options** and set by `parse_args`, so set the option, not
the key: `ESKF15_NATIVE` and `DET_NATIVE` from `--native`; `DET_CORNERS_V2`, `DET_V2_NATIVE` and
`GATE_DETECTOR_MODE` from `--gate-detector`; `DET_VERIFIED_ONLY` from `--allow-unverified`;
`DET_V2_FAR_BEARING` from `--far-gates-bearing`; `AIGP_DRONE` from `--drone`.

## Change an option for one run

The same file, top-level keys (the option's long name with `_`):

```yaml
course_gates: 6          # the first six gates only
course_cruise: 1.2
```

A count and a knot from the same layer (`course_gates` and `course_stop_after_gate`) are
refused; across layers the higher one flies and the record says so. The kx/slew pairing and the
other cross-checks are on [Configuration layers](../configuration/layers.md).

## Change a default in `params.yaml`

1. Edit the value and its trailing comment (units, date, why; a changed default says what it
   was): `DET_V2_BUDGET_MS: 30.0   # ms: ...; 30 on every course run since 2026-09-20`.
   Write floats with a dot and exponents as `1.0e-4`, never `1e-4` (YAML reads that as a string,
   and `params.py` refuses it).
2. Regenerate the wiki's reference and commit it with the change:
   ```
   python tools/gen_docs.py
   ```
   `flight_client/test_docs_generated.py` fails until you do.
3. Run the tests that cover the module ([Running the tests](../testing/running-tests.md)).
   `runs/course.yaml` restates four parameters in its `params:` block (`DET_V2_BUDGET_MS`,
   `DET_V2_PIPELINE`, `LOC_MAX_RANGE_M`, `ESKF15_LEVEL_FC_SIGMA_DEG`, each equal to the file's
   default): a value there wins over the file on a course run, so change both or know why not.
4. Push. The board reads its own copy of `params.yaml`; the vision worker gets the parent's
   layers through `params.export()`, not the file.

## On a laptop tool

Every laptop tool that imports the flight modules takes `--param NAME=VALUE` (repeatable) and
applies it before the imports; `tools/detector_equiv.py` and `tools/params_audit.py` are the
examples in this repository:

```
python tools/detector_equiv.py RUN --out obs.jsonl --param DET_V2_BUDGET_MS=0 -- --native both
```

A string is parsed as the old environment was: `float()`, `int()`, and for a switch 1/0,
true/false, on/off.

## Prove it flew

The run's `bundle.json` on the board (and in the fetched copy):

- `params`: **every** parameter, its value and its source;
- `provenance.params`: only the parameters some layer changed, with the layer
  (`runs/planned/ml_gsc_course_tilt00_lap60_range15.yaml`, `derived: --gate-detector learned`);
- `provenance.config`: every option and the layer it came from;
- `run.file` and `run.layers`: the run file and each yaml under it, content and sha256.

Before the flight, the same resolution without launching:

```
python3 -s tools/ros2/bundle.py --run runs/planned/ml_gsc_course_tilt00_lap60_range15.yaml --print
```

The Python program printed the vision worker's own reading of the detector parameters in its `gate detector:` lines
(`localize filter ... range 2-15 m` for the example above); whether the ROS 2 graph's console prints the same was not checked.
