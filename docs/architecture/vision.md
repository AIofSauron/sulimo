# Vision

!!! abstract "At a Glance (Live ROS 2 Stack)"
    - **Role:** Monocular gate-corner perception converting raw camera frames into 3D body-frame gate sightings (range, bearing, normal, or partial close-range edges).
    - **Live ROS 2 nodes & C++ libraries:** `ml_gsc_node` (default GPU TensorRT FP16 main net + INT8 GSC in one process, `native/gate_net/` + `native/gsc/`) or `vision_node` (zero-GPU classical `v3`, `native/detector/` + `native/detector_v2/`).
    - **Inputs / outputs:** Camera frames (Jetson Argus/GStreamer or Gazebo transport) → capture-timestamped gate sightings (`/vision/sightings`) to `estimator_node`.
    - **Key references:** [Choosing a Gate Detector](../detectors.md), [Main Net Real-Time](mlnet-realtime.md), [GSC Real-Time](gsc-realtime.md). *(The sections below detail the classical v1/v2/V1pV2 geometry, PnP localization, and run-0185 parity baseline.)*

Vision is the only live source of gate positions. The detector finds the red gates in the
camera frame and uses the known gate size and the calibrated camera to turn each one into a
body-frame position, gate normal and bearing. [Map fusion](mapping-guidance.md) then feeds
those sightings to [the estimator](estimation.md). There are two detectors. **v1**, the
classical cascade, runs an HSV/red-dominance mask, then contours, a quad and solvePnP. **v2**,
the corner pipeline, segments the frame, extracts corners, gives a verdict and applies a
localize filter. `--gate-detector` picks how they combine. Both have C++ ports that must
reproduce the Python output. The detector runs in a process of its own, `onboard/vision_proc.py`.
Gollum 0185 (2026-09-22) flew `V1pV2` in C++ ([provenance](../history/provenance.md)).

## Where it lives

| File | Role |
|---|---|
| `flight_client/gate_detector.py` | v1: `GateDetector.detect` / `observe` / `observe_all`; the `--gate-detector` mode dispatch, the publish gate, the far bound, the v2 glue (`detect_and_observe_v2`, `_merge_v2_into`) |
| `flight_client/gate_native.py` + `native/detector/` | v1's live path in C++ (`_gate_native`): `detect`, `observe`, `_observe_all_classical`, the chamfer prior. `observe_all` stays Python, so the mode dispatch is not shadowed |
| `flight_client/gate_prior.py` | The chamfer (model-to-mask) pose refinement behind `DET_PRIOR`, imported by `gate_detector` |
| `flight_client/gate_segment_v2.py` | v2 stage 1: one BGR frame to every gate candidate, with merged blobs split among their openings |
| `flight_client/gate_corners_v2.py` | v2 stage 2: eight corners per candidate (inner TL,TR,BR,BL then outer), per-corner visibility, subset PnP |
| `flight_client/gate_verdict_v2.py` | v2 stage 3: is this detection a gate (`gate` / `uncertain` / `reject`) |
| `flight_client/gate_localize_filter_v2.py` | v2 stage 4: which detections may be localized from, with 2-of-10 persistence on the flight path |
| `flight_client/gate_v2_native.py` + `native/detector_v2/` | The four v2 stages in C++ (`_gate_v2_native`), the speed knobs, frame pipelining |
| `native/detector_v2/cuda/` | The CUDA dense stage (`mask_cuda.cu`) and its CPU stub (`mask_cuda_stub.cpp`) |
| `flight_client/camera_model.py` | The camera in force: intrinsics, distortion, frame scale, mount tilt, lever arm |
| `onboard/vision_proc.py` | The detector's process: spawn, parameter hand-off, frame protocol |
| `onboard/seqlib/sources.py` (`CameraGateSource`) | The parent's side: taps frames and hands the newest one to the worker |
| `onboard/gate_hold.py` (`GateMeasurement`) | The single-gate path, and the object the worker measures with |

## How it works

```mermaid
flowchart TB
    subgraph parent["Parent process: start_sequence.py"]
        CAM["Argus camera"] --> TAP["CameraGateSource<br/>tap 960 px wide"]
    end
    subgraph worker["Worker process: vision_proc (spawned)"]
        DET["GateDetector.detect"] --> OA["observe_all<br/>mode dispatch"]
        OA --> V1["v1 cascade<br/>_observe_all_classical"]
        OA --> V2["v2: segment, corners,<br/>verdict, localize filter"]
        V2 --> PG["publish gate<br/>DET_VERIFIED_ONLY"]
        V1 --> MERGE["V1pV2: _merge_v2_into<br/>v2 only where v1 found no fit"]
        PG --> MERGE
        MERGE --> FAR["_far_bound<br/>LOC_MAX_RANGE_M"]
    end
    TAP -- "newest frame, t_cap,<br/>roll, pitch" --> DET
    FAR -- "map_fusion.Sighting list" --> P["MapFusion.offer<br/>then the ESKF at t_cap"]
```

### The vision worker

Until 2026-09-19 the detector ran as a thread. About 100 ms of Python per frame at the 960
tap stalled the MSP poller and the ESKF under the GIL: Gollum 0087–0099 logged the IMU at
46 Hz with 100–160 ms gaps. It now runs in its own process (`vision_proc.start`, spawn
context, niced 5). The camera stays in the parent, because Argus admits one process and the
parent records `camera.mkv`. The parent sends the newest tapped frame whenever the worker is
free. The protocol is one duplex `Pipe`:

- parent → worker: `("frame", t_cap, roll, pitch, shape)` followed by the frame's bytes, or
  `("stop",)`;
- worker → parent: `("ready",)` once, then after each frame `("result", item, det_ms)` or
  `("error", text)`, plus `("event", level, text)`.

In map mode, `item` is `(t_cap, [map_fusion.Sighting …], det_ms, (roll, pitch))`. On the
first frame the worker prints two lines. `_announce` gives the calibration, fx, frame size,
tilt, lever arm and gate size. `_screens` gives the mode, `DET_VERIFIED_ONLY` and the localize
filter state, and, under `DET_V2_NATIVE`, the C++ thresholds checked against the Python ones.
A v2 mode with the publish gate off in the worker is reported as a `FAIL` event.

**Parameters reach the worker explicitly.** A spawned interpreter inherits nothing, and every
flight module reads its parameters at import. So `start_sequence._worker_params()` sends
`params.export()` (every override in force, with its source label) plus `DET_CALIB_FRAME_W`
(the tap width, labelled `derived: --gate-tap-width`) in `cfg['params']`.
`vision_proc.worker` calls `params.apply_export(...)` before it imports anything else. Until
2026-09-21 the worker inherited these through `os.environ`. PREFLIGHT's `native modules`
check imports the detector the same way in a throwaway `python -c`, so a module that is
missing or refuses a flag fails the check rather than flying without sightings. See
[Parameters](../configuration/params.md).

**Frame pipelining** (`DET_V2_PIPELINE`, on since 2026-09-20). This needs `DET_CORNERS_V2`
and `DET_V2_NATIVE`, and is ignored with a warning otherwise. The worker submits frame k and
polls frame k−1. The C++ segments k+1 while the corners and verdict of k run
(`pipeline_async_v2.cpp`), so a frame completes every max(seg, corners) instead of
seg + corners. The per-frame output is identical. Each result arrives one frame later and
carries its **own** `t_cap`, which is the epoch the ESKF rewinds to.

### v1: the classical cascade

The `gate_detector.py` docstring gives the design. The gates render as saturated red squares,
so detection is a colour threshold plus contours. A zero-shot open-vocabulary detector
(YOLO-World) was tried first and found nothing usable. Each blob goes through the `observe`
cascade: quad fit (`approxPolyDP` contour corners), solvePnP IPPE_SQUARE with polish, the edge
refiner (`DET_EDGE_REFINE`), the inner opening, the chamfer prior (`DET_PRIOR`,
`gate_prior.py`), the near-field constructions, and a bearing-only fallback. `observe_all`
sorts largest-first (nearest-first) and is capped by `VIS_OBSERVE_BUDGET_MS` (25 ms). The cap
exists because an uncapped multi-gate frame produced 316–386 ms stalls.

`gate_native` (`DET_NATIVE`) replaces that body with the C++ in `native/detector/`
(`detect.cpp` for the mask, `observe.cpp` for the cascade, `chamfer.cpp` for the prior,
`npcompat.hpp` for numpy-order arithmetic). The docstring says the outputs are the Python
reference's, not approximations. Flags that default off and are not ported (`LINE_CORNERS`,
`DET_HYST`, `DET_SHAPEOK`, `DET_SEGGUARD`, `DET_CLIPCOV`, `DET8`, `DET_P8`, `DET_PNP8`,
`DET_PRIOR_CLIPCOV_DEPTH`) raise, by name, when a native detector is built with them on.

`gate_prior.py` fits a known wireframe to the red mask's distance transform over the 3-DOF
translation. The prior only seeds the optimiser and decides accept or reject. It is never
blended into the output. [Provenance](../history/provenance.md) notes that it was measured on
2026-09-18 to change nothing on eight flights, and that it is still on the import path.

### v2: the corner pipeline

v2 exists because v1 drops corners for policy reasons. Measured on session 0044 against
human-verified labels: 59 % of misses were clipped blobs (the quad path is skipped at the
frame edge), 31 % merged blobs whose hull is not square, and 11 % edge-on gates past
`max_aspect`. The inverted principle: **corners are the product and the pose is QA.** A
2-corner gate is a valid result.

1. **Segment** (`gate_segment_v2.segment_gates`): v1's strong mask as the core, a hysteresis
   mask, merged components split among their openings, and a `trace` for every decision.
   Nothing is deleted for failing the opening test (`opening_ok=None` means unresolvable).
2. **Corners** (`gate_corners_v2.extract_corners`): IPPE_SQUARE with LM polish and a DLT
   fallback, a per-corner edge refiner, a concentric derivation, and subset PnP with
   leave-one-out demotion. Slot order is inner first (D-01), unlike `gate_detector`'s
   outer-first `_PNP8_OBJ_8`.
3. **Verdict** (`gate_verdict_v2.judge`): the non-gate classes measured on 0044 are white-dot
   fragments, crowd barriers, the drone's own airframe, lens flare and slivers. A resolved
   opening, or a trusted pose that agrees with the apparent size, is proof. The verdict never
   reads the corner count.
4. **Localize filter** (`gate_localize_filter_v2.LocalizeFilter`, `DET_V2_LOCALIZE_FILTER`,
   on the flight path since 2026-09-20). Per detection it checks the verdict, reprojection,
   confirmed corners, normal tilt, facing, the range window `[2 m, LOC_MAX_RANGE_M]`, size
   against pose, and the colour tests. Across frames it requires persistence
   (`DET_V2_FILTER_MIN_HITS` 2 of a 10-frame window on the flight path). On the flight path a
   refused candidate is **demoted to bearing-only**, not deleted. The colour tests are off
   (`DET_V2_FILTER_CENTRE_RED` false), because on 2026-09-20 they rejected gate 1 with gate 2
   filling its opening, the picture at every course start.

`gate_v2_native` (`DET_V2_NATIVE`) swaps all four stages for `native/detector_v2/`. Every
threshold is read from the Python config objects when a core is built, and a renamed field
raises. The strong mask is not re-ported: `detector_v2` links `native/detector/detect.cpp`,
so the two masks cannot drift. The C++-only speed knobs go in through
`gate_v2_native.speed_config()` from the `_SPEED_ENV` table (`DET_V2_BUDGET_MS`,
`DET_V2_PRUNE_*`, `DET_V2_MAX_CANDIDATES`, `DET_V2_FAR_BEARING`, …). `DET_V2_SPEED` false
empties the table (the exact port). `DET_V2_THREADS` sets the pool size, and the output is
bit-identical at every count.

**CUDA dense stage.** `native/detector_v2/cuda/mask_cuda.cu` runs the strong red mask, the
hysteresis head and `red_dominance_f32` on the GPU. They are integer-exact, so the result is
bit-identical to the CPU. Connected components stay on the CPU. `native/build.sh` compiles
the kernels when nvcc is present (`GATE_V2_CUDA` unset means auto, since 2026-09-20; sm_87 for
the Orin), and otherwise compiles `mask_cuda_stub.cpp`, whose entry points all decline.
`DET_V2_GPU` false forbids the stage at run time. `--native-cuda require` (the default since
2026-09-24, and what 0185 flew) makes PREFLIGHT fail unless `gpu_status()` names a device.

### The `--gate-detector` modes

`seqlib/args.py` derives `GATE_DETECTOR_MODE`, `DET_CORNERS_V2` (any mode but classical) and
`DET_V2_NATIVE` (a v2 mode with `--native detector|both`). `gate_detector.observe_all`
dispatches on the mode for a map run. `gate_hold.GateMeasurement.mode()` restates the same rule
for the single gate, and `test_gate_detector_v2_path` asserts that the two agree.

| Mode | On a map run (`observe_all`) |
|---|---|
| `classical` | v1 alone, returned before the far bound: byte for byte what it always published |
| `v2` | v2 alone, through the publish gate |
| `hybrid-v2-first` | v2; if no candidate has a pose v2 trusts, v1 on the same frame |
| `hybrid-v1-first` | v1; if v1 published nothing, v2 on the same frame (per frame) |
| `V1pV2` | every v1 fit, unchanged, **plus** v2 on the blobs v1 did not fit, per blob (`_merge_v2_into`, `DET_MERGE_IOU` 0.5). It cannot lose a fix `classical` would make. It is the default since 2026-09-21 pm (Frodo 0192), and on the single gate it is `hybrid-v1-first` |

`hybrid-merge` is accepted as the old name of `V1pV2` (renamed 2026-09-20). The reason
`V1pV2` exists, from runs 0122–0129 (2026-09-19): `hybrid-v2-first` claimed 24–50 % of frames
for 7–22 % of the ranged fixes on the three shortest runs of that session.

### The publish gate: `DET_VERIFIED_ONLY`

`_observation_verified` decides what reaches `map_fusion`. A v2 observation is judged on its
corners. The hard refusal is the verdict's `reject`, with a carve-out for far bearing-only
emits whose only complaint is `no_evidence`. v2 still returns rejects, unpublished, so that a
sweep can see them. `parse_args` writes the key explicitly: true, or false only with
`--allow-unverified` in a v2 mode. In a v2 mode it refuses a false value from any layer unless that flag is given.
The reason is 2026-09-19: the board flew with no publish gate by accident, offering 10.6
sightings a frame, 75 % of them pose-less, and `MapFusion.offer` spent 24–41 % of wall-clock
time under the estimator lock. v2's output is also capped per frame by
`DET_V2_OBSERVE_BUDGET_MS` (35 ms), `DET_V2_MAX_SIGHTINGS` (6) and `DET_V2_MAX_BEARING` (2).

### The far bound: `LOC_MAX_RANGE_M`

One key feeds three readers: the far-publish bound (`gate_detector.FAR_PUBLISH_MAX_RANGE_M`,
applied by `_far_bound` to the final list of every mode but `classical`), the far-bearing
window, and the localize filter's `range_max_m`. A sighting past it keeps its bearing and its
`range_m`, but `range_trusted` is cleared, the normal is dropped and `localize_reason` says
why. **Owner's rule, 2026-09-21: never above 18 m.** Before that it was 20 m in the code, and
80 m flew unrecorded, from `runs/course.yaml`, on every run up to 0180. The reason measured on
0134: `V1pV2` at 80 m published 39 range-trusted fits at 31–76 m from blobs 25–57 px across.
`parse_args` refuses any layer that sets it above `LOC_MAX_RANGE_CEILING_M` (18.0).
`--far-gates-bearing` (`DET_V2_FAR_BEARING`) also has the C++ emit pruned far candidates as
bearings.

### The per-frame orchestration in C++ (`--native-det on`)

Stage 4 of [the C++ port](cpp-port-and-ros2.md#stage-4-in-steps) (2026-09-28). What flew 0185 was
already C++ where the pixels are: the classical cascade (`_gate_native`) and v2's segmentation,
corners, verdict and localize filter (`_gate_v2_native`). The Python between them, about 550
lines of `observe_all`'s `V1pV2` branch, is C++ too with `--native-det on`
(`DET_FRAME_NATIVE`, which reaches the worker with its parameters), on top of `--native
detector|both` and a v2 mode:

| Step | C++ (`native/detector_v2/`) | What it ports |
|---|---|---|
| 4a | `publish_v2.cpp` (`_gate_v2_native.V2Frame`) | `_v2_observation`, `detect_and_observe_v2`, `_v2_localize` (on its own filter core, as the flown filter object had), `_observation_verified`, `_v2_cap` |
| 4b | `frame_v2.cpp` (`_gate_v2_native.FrameV2`) | the classical stage on v2's strong mask, the budgeted observe loop, the partial fit (its `np.linalg.lstsq` is the system LAPACK's `dgelsd`, called as numpy calls it: the same workspace query and `rcond`), the stacked-pair and tall-blob demotions, `_merge_v2_into`, `_far_bound` |

`gate_native.NativeGateDetector` keeps `observe_all` itself Python's: its mode dispatch is what
PREFLIGHT's `native modules` check and `test_gate_detector_v2_path` require. The C++ frame
runs at the first step of the `V1pV2` branch (`_classical_dets`) and the next two hand its
results on; the far bound then finds everything past it already untrusted. The Python objects
(`GateObservation`, with the `_v2_gc` the stacked-pair rule reads) are built by the same code
that built them before, so their types are the flown ones, down to which ranges are numpy
scalars.

Held to `flight_client/test_detector_frame_native.py`: two detectors of the class that flew,
one each way, on 0185's own frames in order, every field of every observation bit for bit,
the whole v2 list, the filter's frame count and the sightings made from them (budgets off; each
detector on its own v2 core, since the corner extractor carries an edge bias from frame to
frame). And `tools/replay/run.py check --native-det`.

### Rolling shutter (`DET_RS_CORRECT`, off by default, not flown)

The IMX477 reads its rows top to bottom, so at racing speed each corner of a gate is seen at a
different instant. On Blender truth of 0185's path (`tools/learned/rolling_shutter/`), the
flight's PnP on rolling-shutter corners is off by 0.09 / 0.61 m (median / p95) at 10x the flown
speed and 0.18 / 1.17 m at 20x; the localize filter accepts 98 % of those fits anyway.
`DET_RS_CORRECT` moves every sighting of a frame to its capture time before it leaves the
worker.

**Where.** After the detector has made its sightings: `GateDetector.rs_correct(obs, motion,
img_shape)` (`flight_client/gate_detector.py`, `rs_correct_observations`), called by the vision
worker right after `observe_all` (`onboard/vision_proc.py` `item_for`), whatever the mode: under
`--gate-detector learned` that is the net's sightings (tagged `v2+net+pnp...`, posed like v2's) or,
on a fallback frame, the V1pV2/V3 list (`test_rolling_shutter.py`
`test_learned_net_sighting_gets_the_same_pose_correction`). The C++ frame driver (V1pV2 only, the
ROS node's) does the same in `frame_driver.cpp` `rs_apply`. The motion is an argument, never read from
another object. The parent builds it per frame (`onboard/seqlib/motion_hint.py`
`MotionHintSource`) from a ring of FC gyro samples, fed only with the switch on. Body rate =
the estimator's gyro map, scale and bias applied, averaged over the readout window around
`t_cap`. Velocity = the ESKF's, rotated back to `t_cap` by the integrated gyro. The hint rides
the frame message as a sixth field only when it exists, so with the switch off the protocol and
every output are the flown ones (`tools/replay/run.py check gollum_0185`: SAME).

**What it does** (`flight_client/rolling_shutter.py`, C++ `native/detector_v2/rolling_shutter.cpp`,
bit-identical):

- row time `dt = ((v + 0.5)/H − 0.5)·R`. Top row first: lower rows are read later. `t_cap` is
  taken to be the middle row.
- each corner's ray is turned by `exp(ω_cam·dt)` and shifted by `v_cam·dt` at its depth. The
  depth comes from the sighting's own pose, then from the first corrected pass.
- the pose is solved again on the corner subset the fit used: v2 / V3 / learned GateCorners use
  `_v2_gc.pose`; a v1 `+solvepnp` fit uses the IPPE twin whose normal is the sighting's. The
  sighting is moved by the DIFFERENCE between that solve and the same solve on the uncorrected
  corners, so the pose itself stays the detector's.
- a sighting without a pose (bearing-only, partial, near-field) is moved as one point at its
  centre's row.
- `pos_body`, `normal_body`, `range_m` (with its sigma scaled by the range ratio), az and el
  change. The far bound is applied again. No publish or trust decision is revisited. A
  failure leaves the sighting unchanged and counts `rs_error`.

**Measured.**

- Blender fixture (`correction_fixture_0185_blender.npz`, 3–30 m), with the true motion:
  - 10x: 0.090 / 0.613 → 0.006 / 0.051 m
  - 20x: 0.183 / 1.170 → 0.020 / 0.192 m
- 1x replay of 0185 with the switch on: neutral. Fixes 7023 → 7025, NIS p95 1.53 → 1.50,
  crossings 16 → 16. Range moved by 1 mm median and 6 cm p95.
- V3 on the racing variants `0185_auto~k{10,15,20}t0.1r9.8`, with each frame's own motion:
  - position error against 0185's label PnP falls from 0.08 / 0.52, 0.10 / 0.75 and
    0.15 / 0.89 m to 0.014 / 0.19, 0.015 / 0.18 and 0.021 / 0.23 m.
  - NIS p95 falls from 2.35, 3.36 and 6.07 to 1.67, 1.89 and 2.01.
  - Fixes and crossings are unchanged.
- Laptop cost, 1x frames with sightings: 2.2 / 4.8 ms a frame with the C++ kernels, against
  2.8 / 5.9 ms for the Python reference. The parent's hint costs 0.3 ms. On the Orin the cost
  is not measured.

**Assumed, not measured.**

- The readout `DET_RS_READOUT_MS` = 9.8 ms comes from footage (0185, gate-post lean against
  the gyro, CI 7.6–11.4), not from the hardware. A bench check is owed.
- For a 60 fps mode the readout is unknown.
- That `t_cap` (the buffer stamp plus `cam_dt_ms` −22, measured from whole-image flow) is the
  middle row.
- The FC IMU poll is 200 Hz by default (not 665), and the window mean is taken from it.
- The ESKF's velocity is the camera's motion. It is wrong when the estimate is.
- The single-gate `gate_hold.GateMeasurement` path is not corrected.

### The camera model

`camera_model.py` is the single source of truth, numpy-only. It loads
`calibration/<drone>/camera_intrinsics.json`, with the drone taken from `AIGP_DRONE`
(`--drone`, or `~/.drone_name` on the board), or `DET_CALIB_JSON`. `DET_CALIB` false keeps the
old simulator pinhole.

- **Frame scale.** The intrinsics belong to the calibration's image size (Gollum's: 1920×1080,
  fx 1267.5). `DET_CALIB_FRAME_W` scales them to the width actually fed. Distortion
  coefficients are on normalised coordinates and are never scaled. The worker gets the tap
  width (`--gate-tap-width`, default 960), so it runs at fx ≈ 634 px. The parent's
  `camera_model` stays at the file's width and uses only what does not scale.
- **Tilt.** `camera_tilt_deg` in the same JSON is the camera's pitch relative to the IMU body
  frame (up-positive). It is not an intrinsic. The docstring says a drone's value comes from
  its own flight past two gates, never from the mount. `DET_CAMERA_TILT_DEG` overrides it.
- **Lever arm.** `camera_offset_body_m`, tape-measured 2026-09-17 at (0.12, 0.02, 0.013) m
  (forward/right/down of the CG). It is added to every camera-frame **position** after the tilt
  rotation (`gate_detector._camera_pos_to_body`) and never to a direction.
  `VIS_CAM_OFFSET_M` overrides it. Two decisions from the same day: the IMU is taken to be at
  the CG, and the sensor-to-lens offset is neglected.

Each drone's numbers are on its page ([Gollum](../drones/gollum.md)).

## Parameters that shape it

In [the parameter reference](../configuration/params-reference.md), sections camera_model,
gate_detector, gate_prior, gate_v2_native and rolling_shutter:

| Group | Keys |
|---|---|
| Camera | `DET_CALIB`, `DET_CALIB_FRAME_W`, `DET_CALIB_JSON`, `DET_CAMERA_TILT_DEG`, `VIS_CAM_OFFSET_M`, `AIGP_DRONE` |
| Mode (derived) | `GATE_DETECTOR_MODE`, `DET_CORNERS_V2`, `DET_NATIVE`, `DET_V2_NATIVE`, `DET_V2_FAR_BEARING`, `DET_VERIFIED_ONLY` |
| Budgets and caps | `VIS_OBSERVE_BUDGET_MS`, `DET_V2_OBSERVE_BUDGET_MS`, `DET_V2_MAX_SIGHTINGS`, `DET_V2_MAX_BEARING`, `DET_V2_BUDGET_MS` |
| Far bound | `LOC_MAX_RANGE_M` (≤ 18) |
| Localize filter | `DET_V2_LOCALIZE_FILTER`, `DET_V2_FILTER_*` |
| v1 cascade | `DET_C2SEG`, `DET_C2BLOOM`, `DET_OPENING`, `DET_EDGE_REFINE`, `DET_PRIOR`, `DET_PUBLISH_*`, `DET_MIN_QUAD_AREA`, … |
| C++ v2 | `DET_V2_SPEED`, `DET_V2_THREADS`, `DET_V2_STACK_SPLIT`, `DET_V2_GPU`, `DET_V2_PIPELINE`, `DET_V2_PRUNE_*` |
| Rolling shutter | `DET_RS_CORRECT`, `DET_RS_READOUT_MS` |

The derived keys are written by `parse_args` from `--native`, `--gate-detector`,
`--allow-unverified` and `--far-gates-bearing`. The build-time variables `GATE_V2_CUDA` and
`GATE_V2_CUDA_ARCHS` are read by `native/build.sh` and are not parameters.

## What flew on 0185

From the console of Gollum run 0185, 2026-09-22 ([provenance](../history/provenance.md)):

- Detector `V1pV2` in C++, with `DET_VERIFIED_ONLY` on, the localize filter at 2–18 m and frame
  pipelining on.
- Calibration gollum, fx 634 px at 960×540, mount tilt −2.2°. The pad measured +3.47° that
  day.
- `--native-cuda require`, with modules `_gate_native 4fdafeaa8277` (built 2026-09-20T18:58)
  and `_gate_v2_native f2a90543d524` (2026-09-22T17:16 UTC).
- `runs/course.yaml` `params:` `DET_V2_BUDGET_MS` 30, `DET_V2_PIPELINE` true,
  `LOC_MAX_RANGE_M` 18.
- The Python classical body did not execute (the C++ did), but `gate_detector.py` was
  imported and partly executed, because `gate_native` subclasses it.

!!! note "Documentation roadmap"
    - The v1 cascade regimes one by one (quad, clipped, near-field, inner opening, partial,
      bearing), and the flags that are on by default.
    - The v1/v2 overlap rule inside `_merge_v2_into`, including `_stacked_pair_demote`.
    - The per-stage timing of the C++ v2 on the Orin (native `SPEED.md` was left in the old
      repository), and what `DET_V2_BUDGET_MS` 30 truncates.
    - Stale docstrings to reconcile. `gate_localize_filter_v2` still says `LOC_MAX_RANGE_M`
      defaults to 20 m and `normal_max_range_m` is 5.0 (the board builds `MapFusion` with 6.0).
      `gate_prior` says `DET_PRIOR` is default-off (the yaml says true). `gate_segment_v2`
      says nothing in the flight path calls it. `gate_detector.detector_mode` and
      `vision_proc` still say "environment".
    - The single-gate path (`gate_hold.GateMeasurement.measure`) and how its sighting differs
      from a map sighting.
    - Measured recall and range error per mode, once the flights' logs are pulled.
