# Estimation

!!! abstract "At a Glance (Live ROS 2 Stack)"
    - **Role:** 15-state Error-State Kalman Filter (`eskf15`) fusing high-rate IMU telemetry with monocular gate sightings and hierarchical out-of-sequence measurement (OOSM) rewind (`1.2 s` IMU ring buffer / `0.15 s` multi-detector OOSM window).
    - **Live ROS 2 node & C++ library:** `estimator_node` (`ros2_ws/src/aigp_nodes/`) wrapping `native/eskf/` (`aigp_core`).
    - **Inputs / outputs:** 200+ Hz IMU & FC attitude from `fc_link_node` + gate sightings from `ml_gsc_node`/`vision_node` → NED/FRD state estimate to `guidance_node` and `sequencer_node`.
    - **Key references:** [State Estimation Mathematics](estimation-math.md) *(full equations & derivations)*, [Architecture Overview](overview.md), [Glossary & Notation](../glossary.md), [ROS 2 Nodes](../reference/nodes.md), [`params.yaml` reference](../configuration/params-reference.md). *(The sections below detail the filter equations, reference Python parity twin, and run-0185 empirical baseline.)*

The estimator is `eskf15`: a 15-state error-state Kalman filter (Solà 2017, arXiv:1711.02508;
the known-gate-map racing form of Foehn et al., AlphaPilot, 2022). It propagates on the FC's
IMU and is corrected by the pad (at-rest, ZUPT), the FC's own roll/pitch in flight, and the
gate sightings the vision worker sends back. The hover and course laws fly on its state alone.
The Python class in `flight_client/eskf15.py` is the reference. `native/eskf/` is a
line-for-line C++ port of its hot numerics, and `flight_client/eskf15_native.py` wraps that
port as a subclass of the reference. Gollum 0185 (2026-09-22) flew the C++
([provenance](../history/provenance.md)).

## Where it lives

| File | Role |
|---|---|
| `flight_client/eskf15.py` | The reference filter (`ESKF15Base`, `PythonESKF15`), the module constants read from params, and `make_estimator` |
| `flight_client/eskf15_native.py` | `make_native_class`: builds the drop-in `eskf15.ESKF15` on the C++ `Core`, keeping the reference's own Python for the non-hot methods |
| `native/eskf/eskf15_core.hpp`, `eskf15_core.cpp` | `eskf::Core`: the state, predict, `_correct`, the landmark, gate-normal and pad updates, and the rewind buffer |
| `native/eskf/eskf15_native.cpp` | The pybind11 module `_eskf15_native`, which exposes `Core` as a Python base class with numpy views of its buffers |
| `onboard/start_sequence.py` (`Estimator`) | The board's driver: IMU conversion to FRD, predict, pad updates, FC attitude, seed, arm |
| `flight_client/map_fusion.py` | Feeds a frame's matched sightings into the filter at their capture epoch |
| `onboard/gate_hold.py` | The single-gate version of the same thing |

## How it works

```mermaid
flowchart TB
    subgraph inputs["Inputs"]
        direction LR
        IMU["MSP_RAW_IMU<br/>poll 200 Hz"]
        ATT["MSP_ATTITUDE<br/>poll 50 Hz"]
        VW["vision worker<br/>gate sightings"]
    end
    IMU --> AX["Estimator.convert<br/>ImuAxes.to_frd"]
    AX --> PR["predict(a, w, dt)"]
    PR --> PAD{"armed?"}
    PAD -- "no: on the pad" --> REST["update_at_rest<br/>ZUPT, level, gyro bias"]
    ATT --> LVL["update_level_fc<br/>at most every 0.10 s"]
    VW --> MF["MapFusion.offer"]
    MF --> SC["rewind_scope(capture time)"]
    SC --> LM["update_landmark_body<br/>+ R5 along-ray gate"]
    SC --> NB["update_normal_body<br/>or update_yaw"]
    PAD -- "yes" --> ST
    REST --> ST
    LVL --> ST
    LM --> ST
    NB --> ST
    ST["state: p, v, q, a_b, w_b, P"] --> LAW["hover / course law"]
```

### State and frames

- Nominal state `[p(3), v(3), q(4), a_b(3), w_b(3)]`, with p and v in world NED and q
  body-to-world as a Hamilton quaternion (w,x,y,z). The error state is 15-dimensional
  `[dp, dv, dθ, da_b, dw_b]`, with dθ a **local (body)** error. The quaternion helpers are
  imported from `aigp.rotations` rather than
  copied. They moved there on 2026-09-20 to break the repo's only import cycle.
- Gravity is a constant, not a state. Its magnitude comes from the at-rest seed (see below)
  when `ESKF15_G_FROM_SEED` is on and the seed is within `ESKF15_G_SEED_TOL` of 9.81. The
  docstring's reason: a fixed 9.81 against a sensor that reads 9.79 is 0.02 m/s² of permanent
  free fall.
- Frame contract (the "two-frames trap"): `predict()` takes body-frame specific force and rate
  that are **already mapped**. On the board, `Estimator.convert` does the mapping. It scales
  the raw MSP counts and applies `ImuAxes.to_frd`, the signed permutation `--imu-axes`
  (default `x,-y,-z`). Reflections are refused.
- The accelerometer is the input, not a measurement. The module has no thrust model, no
  hand-gained residual feedback and no velocity clamp (docstring, "WHAT IS DELIBERATELY NOT
  HERE"). Only `a_b` can absorb a constant specific-force error, and only through the Kalman
  gain.

### IMU propagation

`predict(a_m, w_m, dt, t_us)` integrates one sample (midpoint by default) and propagates
`P ← F P Fᵀ + F_i Q_i F_iᵀ` (Solà eqs. 269–271, with the gravity block removed). The
process-noise values have been densities per √Hz since 2026-09-17, so Q per second no longer
depends on the IMU rate. The present values (`ESKF15_SIGMA_A` 0.0624, `ESKF15_SIGMA_W`
0.00624) come from a sweep on run 0044 with the board-faithful replay. The comment's finding:
at the old per-sample values the filter was overconfident. A sample with `dt ≤ 0` (a
duplicate stamp) is rejected. A gap above `ESKF15_DT_MAX` is skipped, and P is inflated as if
the gap had been propagated blind (`_inflate_for_gap`). Every sample is also pushed into the
rewind ring buffer (`ESKF15_REWIND_S`, 1.2 s).

`ESKF15_ACCEL_SCALE` and `ESKF15_SIGMA_WB0` are per drone. `start_sequence` sets them as module
globals from `--accel-scale` / `--sigma-wb0` (from `calibration/<drone>/`) before it builds the
filter, because `reset()` re-reads them.

**The samples' age (C++ estimator only: `--native-est on` or the ROS 2 graph; 0, as flown, by default).**
Betaflight filters both sensors before `MSP_RAW_IMU` reports them, and the accelerometer far more
than the gyro. The lockstep sim measured both against the plant on 2026-11-11
(`diagnostics/2026-11-11_estimator_error/README.md`): the gyro is 5.5 ms old and the
accelerometer 18-19 ms (`acc_lpf_hz 10` on the dump the drones fly: a PT2, `sensors/acceleration.c`; its analytic
age is a reference number in the [decision log](../history/decisions.md) 2026-12-06).

- `ESKF15_IMU_LAG_S` stamps each sample this long before its MSP reply, at the gyro's age (5.5 ms in the sim,
  `runs/gazebo_se3.yaml` 0.005). The flight profile `runs/course.yaml` sets **0**, as 0185 flew (design decision): unmeasured on the drone.
- `ESKF15_ACC_LAG_S` is the accelerometer's age beyond that, 13 ms in the sim (`runs/gazebo_se3.yaml`). The flight
  profile `runs/course.yaml` sets **0**, as 0185 flew (design decision): the real age is unmeasured, and measuring it on a
  real log comes before any non-zero lead (an open item, [Where the repository stands](../status.md)). `EstimatorCore::on_imu`
  takes it out of the specific force it predicts with: `a + lag * (a - a_prev) / dt`, a first-order
  lead, once the filter is armed (the liftoff). Before that, on the pad, the predict, the at-rest test and
  the at-rest updates all read the raw sample: the specific force there is the ground's constant reaction, and
  the one-sample lead only multiplies the armed pad's vibration and the replies' stamp jitter (`lag / dt`
  up to ~9; Gollum's accelerometer sd 0.25 -> 1.1 m/s² idle, 1.1 -> 7 in the ramp), which the pad ZUPT
  turned into up to 1.9° of roll / pitch at the liftoff on 0122-0135 and Frodo 0180 (2026-11-22, the
  `rest-fix` pre-push note). A sample after a gap of more than 50 ms gets no lead. Uncorrected, the lag
  shows as the vertical speed trailing the truth by 15 ms.

### On the pad: seed, at-rest updates, pad ZUPT

- **Seed** (`seed_from_rest`, spec §5.7). Before takeoff, `start_sequence` collects a rest window
  and calls `Estimator.seed`. Roll and pitch come from the mean specific force, yaw from the
  known spawn heading. `w_b` is set to the mean at-rest gyro, `a_b` to zero, and |g| is taken
  from the sample. `at_rest_residual` is the two-frames-trap guard: below 0.10 m/s² at rest,
  and about 3 m/s² when a mount is composed wrongly.
- **At rest** (`update_at_rest`, spec §5.4c): ZUPT, levelling against gravity and a gyro-bias
  update. It runs only when the rest detector (`ESKF15_REST_W`, `ESKF15_REST_A`, held for
  `ESKF15_REST_HOLD_S`, on the raw sample: `predict(..., a_rest)`, replayed with each sample by a rewind) says
  the drone is still, only while the throttle is below 0.05, and
  **never once armed**. The docstring calls this the only place a gravity-referenced attitude
  correction is permitted: in flight, thrust dominates the specific force.
- **Pad ZUPT** (`update_zupt`). With the motors running on the pad (the `ARMED_IDLE` and
  `RAMP` phases), vibration defeats the rest detector. Run 0023 (2026-09-18) lifted off with
  vz −0.25 m/s after 8 s armed on the pad. So while `Estimator.on_pad` is true, the
  zero-velocity update alone runs, ungated. Levelling does not run there.
- `start_sequence` rate-limits the at-rest and pad updates to `PAD_UPDATE_MIN_DT` (0.02 s,
  `seqlib/consts.py`), whatever the IMU rate, because each one is fused at a fixed
  per-sample sigma (2026-09-19).
- **Arm** (`set_armed`). It is called in TAKEOFF once liftoff is seen (height above
  `--liftoff-m` or climb rate above `--liftoff-mps`), not when the FC arms. It latches `armed` and closes the levelling path.
  It re-inflates the accel-bias-z prior by `ESKF15_SIGMA_AB0_Z_SCALE` (3.0, to cover the
  props-on rectification step). It also anchors the R5 launch baseline. Since 2026-09-18 the
  inflation is written into the rewind buffer too. Before that, the first vision fix after
  liftoff rewound past it and undid it (frames are fused 30–70 ms after their stamp).

### In flight: the FC's attitude as the gravity direction

`update_level_fc(roll, pitch)` fuses Betaflight's roll/pitch as a gravity-direction
measurement. It is rank 2 and says nothing about yaw. Once armed, the filter otherwise has no
attitude reference except the gate normals. `Estimator.on_attitude` calls it for every
`MSP_ATTITUDE` sample, with the pitch sign flipped (Betaflight's pitch is positive
nose-down). It is decimated to `ESKF15_LEVEL_FC_MIN_DT` (0.10 s), because the FC's filter lags
and its error is coloured, and it is skipped while at rest. The sigma is
`ESKF15_LEVEL_FC_SIGMA_DEG`: 2.0 until 2026-09-21, 10 since (flown on Frodo 0192 and
Gollum 0185).

### Vision fusion: rewind/replay and capture-epoch batching

A sighting is stamped at its frame's capture time (less `cam_dt_ms`, −22 ms in
`autonomy.yaml`, measured 2026-09-19) and reaches the filter tens of milliseconds later. The
filter fuses it **at the capture epoch**:

- `apply_at(cap_us, fn)` (spec §5.5) restores the buffered state nearest `cap_us`, runs the
  update there, and re-propagates the buffered IMU samples back to now. A `cap_us` newer than
  the buffer is applied at now (`rewound_ms = nan`). One older than the buffer, or than the
  last `mark_reset()`, is dropped as stale (`n_stale`).
- `rewind_scope(cap_us)` (VIS_CAP_BATCH, "captsperf", 2026-07-30) does **one** rewind and
  replay for every measurement that shares a frame's epoch. Before it, each `apply_at`
  restored the pre-correction snapshot, so a second update at the same epoch discarded the
  first. Only the last update of each frame survived. The docstring says the batched form is
  exact, not an approximation (test_capts PART 4). `VIS_CAP_BATCH` is a kill switch only.
- Pad and `level_fc` updates made in the rewound window are recorded (`_mark_pad`) and
  re-applied by the replay (2026-09-19).

`map_fusion.MapFusion.offer` opens one scope per frame and, for each matched sighting, calls
`update_landmark_body` (the gate centre in the body frame against the landmark's frozen map
position; primary correction, spec §5.4a). It then fuses the gate normal:
`update_normal_body` (rank-2 attitude anchor, spec §5.4b; the sign branch is chosen, and a
sighting within 60° of edge-on is rejected), or `update_yaw` past `normal_max_range_m`.
`start_sequence` builds `MapFusion` with 6.0 m. `gate_hold` does the same for the single
gate. `LM_ATT_COUPLE` (`ESKF_LM_ATT_COUPLE`, 0.0) keeps the landmark position residual off
the attitude state unless a caller passes a gain. Association and gating are covered in
[mapping and guidance](mapping-guidance.md).

### R5: honest R along the sight line

`R5_HONEST_ALONG_GATE` (on by default since commit `d1a0594`, 2026-07-22) applies
`_along_gate_V` before each landmark correction. The monocular pose is weak along the sight
line (the IPPE range-degenerate axis). The along-ray innovation `r_a = u·r` is gated at 1-dof
χ²₉₅ (`R5_ALONG_GATE_CHI2`, 3.841). If it exceeds the gate, variance is **added on that one
axis** until the innovation sits at the gate. The excess is carried as uncertainty, not
injected, and the tangential and vertical axes keep full gain. The commit record in the
source: with the four honest-R flags on, fix NIS/dof went from 3.6× to about 1.0 and the stack
threaded gates 0–11. Without them, vision-on regressed below IMU-only.

### Drag and model fusion

Two pseudo-measurements are implemented on the class:

- `update_drag_body`: rotor drag on the horizontal body axes (Faessler 2018; PX4 EKF2).
  Only body-y is fused by default (`DRAG_KX` 0). The accel-bias gain row is zeroed
  (`DRAG_BIAS_COUPLE` 0), because drag and the x/y accel bias share a signature. `DRAG_QUADRATIC`
  switches to `k_eff = DRAG_KQ·|v_h|`.
- `update_model_fuse` ("RUNG 5"): all three axes against a calibrated thrust-and-drag model
  (`MODEL_A0`, `MODEL_A1`, `MODEL_KQ`, `MODEL_DZ`, …), decimated to `MODEL_FUSE_DT`.
  Opt-in with `MODEL_FUSE`.

Neither is called from `onboard/` on this tree: a search of `start_sequence.py`, `seqlib/` and
`gate_hold.py` finds no caller. The `DRAG_*` and `MODEL_*` keys are read at import and shape
only a caller that invokes these methods.

### Python and C++

`eskf15.ESKF15` is chosen at import: `PythonESKF15`, or, when `ESKF15_NATIVE` is true, the
class `eskf15_native.make_native_class` builds. `make_estimator('python'|'native'|'auto')`
returns either explicitly, and it raises rather than falls back when the C++ module is not
built.

- **C++** (`eskf15_core.cpp`): state, predict (transition matrix, covariance, strapdown step,
  rest detector, rewind buffer), `_correct` (gates, Joseph form, injection, reset), the
  landmark, gate-normal and pad updates, `_along_gate_V`, `joint_landmark_nis`, and the
  rewind begin/end with every re-applied change.
- **Python** (the reference's own functions, bound onto the native class): `apply_at`,
  `rewind_scope`, the `UpdateResult` log, `seed_from_rest`, `set_armed`, `update_at_rest`,
  `update_zupt`, `update_level_fc`, `update_yaw`, `update_position`, the drag and model
  fusion, and the rest listed in the `eskf15_native` docstring.
- **Numerics**: bit-identical to the reference on numpy linked to the reference BLAS/LAPACK
  (Ubuntu's numpy 1.21.5, the boards' version). Against OpenBLAS (pip numpy 2.x) they agree
  to rounding. `eskf15_core.hpp` lists how: products summed in numpy's order, no FMA
  (`-ffp-contract=off`), LAPACK `dgesv` reproduced, and `pow(x, 2)` kept distinct from
  `x*x`.
- **Configuration**: the C++ copies what it reads from `eskf15`'s module globals at
  construction and at every `reset()`. A global changed after construction therefore needs a
  `reset()`. `RELOC_ARM_SIG_V` / `RELOC_ARM_SIG_TH` are read at arm time through the `_envf`
  hook, which now reads params (`live=True`).
- Built by `native/build.sh eskf` into `flight_client/_eskf15_native<EXT_SUFFIX>.so`, per
  Python ABI. `sync-drone.sh push` builds it on the board with `--if-changed`.

### The whole estimator in C++ (`--native-est on`)

Stage 2 of [the C++ port](cpp-port-and-ros2.md#stage-2-in-steps) (2026-09-26), on top of
`--native eskf/both`; off, the default, is what flew. Four steps, one switch:

| Step | C++ | Python face | Held to (beside the regression baseline) |
|---|---|---|---|
| 2a | `native/eskf/eskf15_orch.cpp`: the orchestration listed as Python above (`apply_at`, `rewind_scope` and the stale drop, `reanchor`, `mark_reset`, `update_yaw`, `update_level_fc`, `update_at_rest`, `update_zupt`, `seed_from_rest`, `at_rest_residual`, `set_armed`, `euler`), with CPython's own `math.hypot` ported | `eskf15_native.make_full_class` (`ESKF15_NATIVE_FULL`); a callable `pos_body` (gate_hold) still runs through its `apply_at` | `flight_client/test_eskf15_full.py`: against the flown class, random sessions, bit for bit after every call |
| 2b | `native/eskf/map_fusion.cpp`: `MapFusion`, `Reloc`, `Noise.V`, `implied_pose`, the pad candidate | `flight_client/map_fusion_native.py` (`NativeMapFusion`, the same interface; it writes the normalised normals back into the sightings as the Python does) | `flight_client/test_map_fusion_native.py`: every record key of every frame, the hypotheses, the counters |
| 2c | `native/eskf/estimator.cpp`: `start_sequence.Estimator`'s work (the counts to SI and the axes, the predict and pad-update cadence, the `est` record, the motion window, the FC attitude channel, the rest window's statistics, the seed) | `onboard/seqlib/native_est.py` (`NativeEstimator`) | `onboard/test_native_est.py` |
| 2d | hard spots 1 and 2 | `NativeEstimator`: `on_imu` / `on_attitude` only queue; the estimator's own thread predicts; the lock drains the queue on acquire | the replay, twice (every read sees every sample that arrived before it, so no number can move); a wall-clock probe: 399 of 400 samples predicted on the estimator's thread, none on the FC poller's |

The update log of the flown class (`updates`, `_nis_acc`, `last_update`) is not kept for the
updates the C++ makes; nothing in flight reads it. Two reads in `start_sequence` took the lock
for 2d (the PREFLIGHT at-rest sampling, and a drain before a run opens and before it closes, so
the pre-roll's record count and the run's last `est` records are the same).

### GPN's fusion options (off in the base fusion; on in every GSC mode, the recommended config)

**Where they are on.** Every option below is off in the base fusion (the parser's defaults, what 0185 flew) and in the runs without
GSC: detector mode `v3` and the profile `course_0185` (what 0185 flew). They are ON in every GSC
mode, through `--gate-map-preset gpn`, which the mode adds: `ml_gsc` (the default), `v3_gsc` and `v1pv2_gsc` (2026-12-06). That is
the recommended configuration (design decision): partial updates are how GSC's rank-k rows reach the filter, and without
`--gate-map-partial` the filter drops every GSC row. `ml` (the main net alone, 2026-12-06) also runs the preset, so the main net's rows
are fused exactly as under `ml_gsc`; with no GSC node there are simply no partial rows.

Ported 2026-11-08 from checkpoint/2026-11-05's `map_fusion.py` (the fusion GPN was scored with on the anygap tables) into
both fusions: the Python `MapFusion` and the C++ one (`native/eskf/map_fusion.cpp`: `--native-est on` and the ROS
estimator node). With every option off the constructor call is the one that flew, and the C++ fusion is main's to the bit
(`flight_client/test_map_fusion_native.py test_frames`). On, the C++ is held to the Python bit for bit
(`test_partial_frames`, `test_partial_corr_frames`, `test_gpn_frames`, `test_partial_update_bitwise`, `test_eigh_bitwise`,
`test_row_cov_noise_bitwise`). `--gate-map-preset gpn` turns on the set GPN was scored with; an option typed explicitly
still wins (`--no-gate-map-partial`, `--no-gate-map-row-cov`, ... turn a preset switch back off). The glue is
`onboard/seqlib/map_noise.py` (`map_noise`, `map_gates`, `map_kwargs`): `start_map`, the native-fusion twin and
`tools/ros2/bundle.py` build their fusion from it.

| Option | `MapFusion` / `Noise` | In the preset |
|---|---|---|
| `--gate-map-partial` | `partial`: GSC's rank-k partial rows (`Sighting.partial`, ROS `Sighting.part_k > 0`) scored with k dof and fused by `update_landmark_body_partial` (a 9t/9b alias as the stack's mixture). Off: the rows are never read (the ROS node drops them with a warning) | on |
| `--gate-map-partial-map-sigma`, `--gate-map-sigma-hv` | `partial_map_sigma`, `map_sigma_hv`: the partial rows' map term | 0.055, measured |
| `--gate-map-alias-consider`, `--gate-map-stack-kind-assoc`, `--gate-map-stack-margin` | `alias_consider`, `stack_kind_assoc`, `stack_margin` | on, on, 13.8 |
| `--gate-map-partial-corr TAU,ETA`, `-corr-map`, `-corr-consider`, `--gate-map-partial-tau` | `partial_corr_tau_s` / `_eta` (the ColoredBias OU states), `partial_corr_map`, `partial_corr_consider`, `partial_tau_s` | 0.454,0.25 (the default with `--gate-map-partial`), iso |
| `--gate-map-point mid` | `point`: every face fix moved to the gate's mid-plane (`to_mid_plane`) | mid |
| `--gate-map-main-sigma-hv` | `Noise.map_hv`: the main model's map term as the map's measured (h, h, v) | measured |
| `--gate-map-floors measured/method`, `--gate-map-bearing-floor`, `--gate-map-v3-floors` | `Noise` `r_floor` / `t_floor` (`FLOORS_MEASURED`), `bearing_t_floor`, `floors_by_method`, `floors_by_prefix` | measured (bearings keep 0.20 m) |
| `--gate-map-row-cov` | `Noise.row_cov`: a ranged row's own covariance bounds the fixed model's sigmas | on |
| `--gate-map-near-field-m` | `near_field_m`: a bearing on a gate this close is not fused | 2.0 |
| `--gate-map-capture-epochs` | `capture_epochs`: each capture epoch of a call in its own rewind, an older one refused `late` | on |
| `--gate-map-oosm-s` | `oosm_s`: out-of-sequence fusion (below); needs `capture_epochs`; 0 off | 0.15 |
| `--gate-map-states` | `map_states`: each opening's map error a constant filter state (`mapstate` records). Not for flight | off |
| `--gate-map-file` | the fusion's map (`survey`, default; `cam`; a path) | (per run) |

**Out-of-sequence fusion (`--gate-map-oosm-s W`, 2026-11-09).** In the ROS graph the main net's rows and GSC's reach the
estimator as separate messages, GSC's 70-180 ms after the capture and so often after the main net's next frame. With
`capture_epochs` alone such a row is refused `late`. With `oosm_s` W, a group captured at most W before the newest fused epoch, or
behind a group offered but not fused (whose decisions were made without it), is fused where it was captured: the fusion goes back
to its own state before the first group offered after it (`MapFusion._STATE`; C++ `FusState`), offers the group (the filter
rewinds to its epoch, and the replay drops the later fixes), then offers every later group again at its own epoch, oldest first.
Groups of the same epoch keep their arrival order. Each decision is then the one in-order delivery makes. The later groups' new
records come back in `FrameResult.redo` and are logged again as `mapgate` rows with status `redo:<status>`; a row's LAST record is
the one in effect. Outside W, or once the filter's buffer no longer holds the epoch, the group is `late` as before. The window
needs the filter's rewind buffer (1.2 s) to cover it.
- Checked: `flight_client/test_map_fusion_oosm.py` (Python and C++, bit for bit against in-order delivery and against each
  other). On frodo 0200's replay with every main and GSC row delivered at a latency drawn from the live ROS run's (main p50 69 /
  p95 105 ms, GSC p50 110 / p95 182 ms, each stream in order; GSC rows over W dropped as gsc_node does), 122 of 1847 groups
  arrive behind a later capture. Against the same rows delivered in capture order: every one of the 2771 rows' last records
  equal in every field, the estimate bit-identical wherever both runs have received the same rows (1951 of 2356 `est` records;
  the rest are the moments one run has a row the other has not yet), and the final state equal. The Python and C++ fusions agree
  bit for bit. With the switch off the same delivery refuses 154 rows `late` and the estimate moves up to 7.6 cm.
- `tools/replay/harness.py`: a `--sightings` parquet with a `lat_s` column hands each picture's rows over at the capture +
  `lat_s`, one group per distinct value, as the ROS graph's separate messages.

The Python fusion's multi-hypothesis stack (`stack_mh`, `reacquire`, `mh_v2`) is not in the C++ (`NativeMapFusion` refuses
it). `--gate-map-file` sets the fusion's map only: guidance's spline (`--course-knots`) and its gate planes stay on `course_map_pq1.json`, whose check refuses knots fitted to another map (checkpoint/2026-11-05's `race_path` `gate_map` coupling is guidance's, not ported).

### The fusion's glue in C++ (`FusionHost`)

What `StartSequence` does around the map fusion each control tick (`start_map`, `_poll_map`, the
pad's camera pitch, the start pose and its check, the `mapgate` and `assoc` records, the lost-fix
landing rule) also exists as one C++ class, `eskf::mf::FusionHost`
(`native/eskf/fusion_host.cpp`, `_eskf15_native.FusionHost`): the object the ROS estimator node
will own. It is not switched into this process. It is held to the Python by twin flights
(`seqlib.native_fusion.shadow`, `onboard/test_fusion_native.py`): a second C++ estimator and map
fusion fed the same samples and sightings, every record, event and decision and the two filters'
whole state compared bit for bit. See
[the port page](cpp-port-and-ros2.md#the-glue-the-nodes-need-after-stage-6).

## How params reach it

Every constant above is a key in `flight_client/params.yaml`, in the
`flight_client/eskf15.py` section. `eskf15` reads each once, at import, with
`params.get(...)`. A run yaml's `params:` block layers over the file. The one derived switch is
`ESKF15_NATIVE`, set by `seqlib/args.py parse_args` from `--native` (`eskf` or `both`; the
default is `both` since 2026-09-21 pm) before anything imports `eskf15`. An override that
arrives after the import, to a different value, raises and names the module. PREFLIGHT's
`native modules` check fails when `--native` asked for the C++ and `eskf15.ESKF15` is not the
native class. See [Parameters](../configuration/params.md) and
[Layers](../configuration/layers.md).

## Parameters that shape it

All in [the parameter reference](../configuration/params-reference.md), eskf15 section:

| Group | Keys |
|---|---|
| Process noise | `ESKF15_SIGMA_A`, `ESKF15_SIGMA_W`, `ESKF15_SIGMA_AW`, `ESKF15_SIGMA_WW`, `ESKF15_SIGMA_PRW`, `ESKF15_SIGMA_PRW_Z_SCALE`, `ESKF15_SIGMA_AW_Z_SCALE` |
| Initial covariance | `ESKF15_SIGMA_P0`, `ESKF15_SIGMA_V0`, `ESKF15_SIGMA_RP0_DEG`, `ESKF15_SIGMA_Y0_DEG`, `ESKF15_SIGMA_AB0`, `ESKF15_SIGMA_WB0`, `ESKF15_SIGMA_AB0_Z_SCALE` |
| Sensor model | `ESKF15_ACCEL_SCALE`, `ESKF15_GYRO_SIGN_X/Y/Z`, `ESKF15_GYRO_SCALE_X/Y/Z`, `ESKF15_MOUNT_MODE`, `ESKF15_IMU_LAG_S`, `ESKF15_ACC_LAG_S` |
| Guards | `ESKF15_DT_MAX`, `ESKF15_AB_SANITY` (log and flag, never clamp) |
| Pad | `ESKF15_REST_W`, `ESKF15_REST_A`, `ESKF15_REST_HOLD_S`, `ESKF15_G_FROM_SEED`, `ESKF15_G_SEED_TOL`, `ESKF15_SIGMA_ZUPT`, `ESKF15_SIGMA_LVL`, `ESKF15_SIGMA_GB` |
| FC attitude | `ESKF15_LEVEL_FC_SIGMA_DEG`, `ESKF15_LEVEL_FC_MIN_DT` |
| Vision | `ESKF15_REWIND_S`, `VIS_CAP_BATCH`, `R5_HONEST_ALONG_GATE`, `R5_ALONG_GATE_CHI2`, `ESKF_LM_ATT_COUPLE` |
| Drag / model | `DRAG_KY`, `DRAG_KX`, `DRAG_SIG_Y`, `DRAG_SIG_X`, `DRAG_BIAS_COUPLE`, `DRAG_ATT_COUPLE`, `DRAG_MIN_DT`, `DRAG_QUADRATIC`, `DRAG_KQ`, `DRAG_QUAD_VMIN`, `MODEL_*` |
| Arm | `RELOC_ARM_SIG_V`, `RELOC_ARM_SIG_TH` (read at call time) |
| Backend | `ESKF15_NATIVE` (derived from `--native`) |

To change one, follow [Tune a parameter](../runbooks/tune-a-param.md).

## What flew on 0185

From the console of Gollum run 0185, 2026-09-22 ([provenance](../history/provenance.md)):

- The C++ ESKF (`--native both`), module `_eskf15_native 0361dd4096ae`, built
  2026-09-20T18:57 (`build.sh --if-changed` found its sources unchanged at the 2026-09-22
  push).
- IMU polled at 200 Hz and attitude at 50 Hz. `acc_lpf_hz` 10 on the FC (dump
  `2026-09-22_1_acclpf10`).
- `ESKF15_LEVEL_FC_SIGMA_DEG` 10 (the `params.yaml` comment and `runs/course.yaml`).
- The Python `eskf15.py` did not execute on 0185, but it was imported, and the native class
  derives from it.

For the drone's calibration inputs (`--accel-scale`, `--sigma-wb0`), see
[Gollum](../drones/gollum.md).

!!! note "Documentation roadmap"
    - The predict step in detail: midpoint integration, `transition_matrix`, the gyro-bias
      and accel-bias blocks, and how `ESKF15_SIGMA_PRW` (coast-gated position walk) is meant
      to be used.
    - `_correct`: the χ² gates (`CHI2_95`, `CHI2_999`), the soft-gate inflation,
      `allow_rewind_flag`, and the Schmidt-style `att_gain_scale` / `bias_gain_scale`.
    - `joint_landmark_nis`, `inject_collision_burst` and `reanchor`: who calls them on this
      tree.
    - The gyro-sign section of the `eskf15.py` docstring names `ekf.ESKF.predict` and
      `ekf.gyro_sign` as where the sign lives. `ekf.py` is not in this repository, and on the
      board the mapping is `start_sequence.ImuAxes` (`--imu-axes`). Reconcile the docstring,
      and say whether `GYRO_SIGN_TARGET` is read anywhere on the flight path.
    - Whether `update_drag_body` / `update_model_fuse` should be wired into
      `Estimator.on_imu` or their keys marked inert.
    - NIS and consistency numbers from a real flight (`nis_stats`), once 0185's `meta.json`
      and logs are pulled.
