# Control

!!! abstract "At a Glance (Live ROS 2 Stack)"
    - **Role:** Turns the ESKF state estimate and trajectory reference into Betaflight `RATE`-mode body-rate + voltage-compensated throttle stick commands (`MSP_SET_RAW_RC`).
    - **Live ROS 2 node & C++ library:** `guidance_node` (`ros2_ws/src/aigp_nodes/`) wrapping `native/control/` (`aigp_core`, including SE(3) + tilt-prioritized SO(3) tracking).
    - **Inputs / outputs:** State estimate from `estimator_node` + phase commands from `sequencer_node` + SHA-256-verified trajectory CSV → clamped AETR stick commands to `fc_link_node`.
    - **Key references:** [Control & Trajectory Mathematics](control-math.md) *(full equations & derivations)*, [What to Turn](../configuration/tuning.md), [SE(3) Limits](../configuration/se3-limits.md), [Mapping and Guidance](mapping-guidance.md). *(The sections below cover the full control laws, thrust/rate mappings, and historical ANGLE/course-law baseline.)*

The arithmetic between a state estimate and the four sticks and throttle sent to the
Betaflight FC over MSP. Three laws fly: the level law (sticks level, an altitude loop on the
throttle, inside `start_sequence.py`), the hover law's position cascade
(`onboard/hover_controller.py`, which flies TAKEOFF, HOVER and LAND on a course run), and the
course law (`flight_client/geo_tracker.py`, COURSE; its guidance half is on
[Mapping and guidance](mapping-guidance.md)). All of them share one plant layer: rates to sticks
through the FC's own rate curve, or an attitude demand to ANGLE-mode sticks, and thrust to
throttle through a one-number map anchored at the hover throttle. `start_sequence.py` owns the
phases and the watchdogs that can land or kill the flight around them
([Flight sequence](flight-sequence.md)).

## Where it lives

| File | Role |
|---|---|
| `onboard/hover_controller.py` | `HoverController` cascade, `HoverGains`; plant layer (`RateCurve`, `RateSticks`, `thrust_to_throttle`); `alt_gains_from`, `hover_throttle_at`; circle references |
| `onboard/gate_hold.py` | single-gate hold (`GateMeasurement`, `GateAnchor`, `GateHold`); still imported on a course run |
| `flight_client/geo_tracker.py` | the course law: `GeoGains`, `GeometricTracker.step` |
| `flight_client/aigp/control/kernels.py` | `tilt_from_accel`, `rate_shape`: the blocks the two laws share byte for byte |
| `flight_client/aigp/types.py` | `State`, `Reference`, `RefMode`, `Command` value objects |
| `onboard/start_sequence.py` | `FlightLaw` (the level law), `cascade_sticks`, `command_course`, the watchdogs |
| `onboard/seqlib/args.py` | every option below, `COURSE_GAIN_DESTS`, `COURSE_GAIN_BOUNDS` |
| `onboard/autonomy.yaml` | the fleet's throttle and altitude settings, per-drone hover throttle ([autonomy reference](../configuration/autonomy-reference.md)) |

## How it works

```mermaid
flowchart TB
    BAT["battery voltage"] --> HT["hover_throttle_at<br/>u_hover"]
    EST["ESKF<br/>p, v, attitude, w_body"]
    EST --> CL["course law<br/>GeometricTracker.step"]
    EST --> HL["hover law<br/>HoverController.step"]
    HT -- "u_hover" --> TT
    HT -- "u_hover" --> HL
    CL -- "specific thrust" --> TT["thrust_to_throttle<br/>+ thr_slew"]
    CL -- "att_des, rates" --> CS
    HL -- "att_ref, w_cmd" --> CS["cascade_sticks<br/>ANGLE: tilt / level_limit, yaw as rate<br/>ACRO: RateSticks"]
    TT -- "throttle" --> RC["MSP RC frame"]
    CS -- "roll, pitch, yaw" --> RC
    HL -- "throttle" --> RC
```

### The hover law's cascade

`HoverController.step()` in five stages (module docstring):

1. **Position to acceleration** (NED, horizontal): `a = pos_kp e + pos_kd ev + pos_int`, the
   error clamped at `pos_err_max`, the integral at `pos_int_max`, the result at
   `g tan(tilt_max)`. `hold="velocity"` keeps only the damping, `"level"` neither.
2. **Acceleration to attitude reference** in the heading frame (`tilt_from_accel`), slewed at
   `tilt_slew`; the slew step is the rate feed-forward.
3. **Attitude to body rates**: `w = w_ff + Kp (att_ref - att) - att_kd w_meas`, then
   `rate_shape`: clip to the rate limits, bound the change by `ang_accel_max`, low-pass at
   `rate_tau`, so no tick asks the FC for a step in rate.
4. **Altitude to throttle**: `u_hover + alt_kp ez + alt_kd evz + alt_int`, divided by
   `cos(tilt)` (capped at 20 deg), floored at `thr_floor_frac x u_hover`, capped at
   `max_throttle`, slewed at `thr_slew`.
5. **Rates to sticks** through the exact inverse of each axis's Betaflight rate curve
   (`RateSticks`).

`hold` and `hover_throttle` arrive per tick rather than being written onto the controller from
outside.

### Altitude gains from physics

`alt_gains_from(omega, zeta, hover_throttle, thrust_map_exp)` derives the altitude gains from a
natural frequency and a damping ratio, so the response is the same on every airframe once its
hover throttle is known. With `s = hover_throttle / (exp g)`: `kp = omega^2 s`,
`kd = 2 zeta omega s`, `ki = omega^3 s / 8` (an integral time of 8/omega). The reason (decision
2026-09-18, run 0023): the fixed 0.08/m tuned at the simulator's 0.38 hover was 2.7 rad/s and
undamped at Frodo's 0.22. `thrust_map_exp` 2 is the measured map (0023's four segments fit
0.21-0.23 with it). `autonomy.yaml` sets `alt_omega: 1.5`, `alt_zeta: 0.8`: what run 0035 flew
on 2026-09-18, the first 30 s hold, 1.13 +- 0.05 m for a 1.14 m reference. `parse_args` does
the derivation and records it in `config_provenance`; `alt_kp`/`alt_kd` in the yaml apply only
with `alt_omega 0`. See [decisions](../history/decisions.md).

### Hover throttle and the battery

`hover_throttle_at(v_bat, u_ref, v_ref, exp)` scales the hover throttle as
`u_ref (v_ref / v_bat)^exp`, clamped to 0.8-1.25 x `u_ref`: duty goes as 1/V under load.
`start_sequence.hover_throttle_now` low-passes the battery voltage (`--hover-v-tau-s` 2 s) and
counts only readings taken 1 s after the throttle first reached liftoff, since the unloaded pack
on the pad reads about 1.5 V high (Gollum 0090: 24.74 V resting, 23.19 V at hover). The result,
`u_hover`, is handed to whichever law flies that tick. Gollum's entry in `autonomy.yaml`:
`hover_throttle: 0.215`, `hover_v_ref: 23.2`, `hover_v_exp: 1.0`.

### The course law's gains

`GeometricTracker.step()` (the law is on [Mapping and guidance](mapping-guidance.md)) outputs
body rates and specific thrust. Every tunable number is a `--course-*` option mapped onto a
`GeoGains` field by `COURSE_GAIN_DESTS` (since 2026-09-21; before that kx and kv were literals
and `--pos-kp` never reached the course):

- **Outer loop**: `kx` and `kv` per axis (xy / z), an integral `ki` clamped at `a_int_max` and
  frozen while the demand is clamped or the error is past `e_x_max`; seeded at the handover from
  the hover law's `pos_int` and `alt_int`.
- **Demand clamps**: `e_x_max` (position error), `e_v_max` (`--course-ev-max`, velocity error),
  `a_z_lim` (`--course-az-max`, vertical demand), tilt at `--course-tilt-max-deg`.
- **Attitude slew**: `att_slew` (`--course-att-slew-dps`) on the attitude demand; a fix that
  jumps the estimate reaches the tilt limit in no less than tilt / slew.
- **Governor**: speed `<= sqrt(a_lat_max / curvature)` over a 4 m preview, `a_stop` into the
  end, `speed_rate` on the commanded speed. PREFLIGHT warns when `a_lat_max` is over 80 % of
  `g tan(tilt)`.
- **Lead**: the reference leads the drone's closest point by at most `max_lead`.

`parse_args` holds the numbers to `COURSE_GAIN_BOUNDS` (from `tools/course_sim.py` on Frodo's
identified plant, 2026-09-21), refuses `--course-kx-xy` above 3 with a slew under 25 deg/s (kx 4
at 15 deg/s left the course in 4 of 6 simulated runs), and requires the hover law's
`--pos-kp/kd/ki` to equal the course's `kx/kv/ki` xy (owner's rule, 2026-09-21: 0177-0180 took
off on other hover gains and hovered at 1.04-1.09 m rms error).

The course's thrust becomes throttle through `thrust_to_throttle`: `u_hover x T / g`, clamped
to `idle_throttle .. max_throttle`, then slewed at `thr_slew`. This linear map is "the only map
available" (its docstring); the altitude gains above use the quadratic one.

### Shared kernels and the value objects

`aigp/control/kernels.py` holds only the blocks that were identical in both laws:
`tilt_from_accel` and `rate_shape`. The rate demand and the altitude-to-throttle policies differ
by law and are left where they are. `aigp/types.py` defines `State`, `Reference` (with
`RefMode` FULL, VELOCITY or LEVEL) and `Command` (sticks, throttle, `att_ref` for ANGLE,
`w_cmd`, `diag`). Today `FlightLaw.step` returns a `Command`; the cascade and the tracker still
return dicts, and the `Controller` ABC in `aigp/control/__init__.py` enforces `reset()`,
`step()` and a name but not one `step()` signature (the migration is to happen "behind a
flight, not a refactor").

### Single-gate hold

`gate_hold.py` is the GATE_HOLD phase of `--law hover --gate-hold-m`: `GateMeasurement` (one
frame to one body-frame sighting), `GateAnchor` (latch the first consistent sightings as a
landmark, fuse the rest with attitude coupling), and `GateHold` (approach, hold, optional
transit, turn and rehover, all through an unchanged `HoverController`). No profile in this
repository flies it (`PROFILE_NAMES` is `course` only), but the module is on the course's import
path: the vision worker (`vision_proc.py`) and `seqlib/sources.py` build a `GateMeasurement`,
which constructs the detector pair and answers the range window, and the single-gate pad
camera-pitch path uses `gate_hold.pad_candidate` and `retilt`
([provenance](../history/provenance.md)).

### FC modes

- **ANGLE** (`--fc-mode angle`, the argparse default and `autonomy.yaml`'s: "ANGLE is always
  on, on every drone"). The level law sends centred sticks and closes only altitude. The hover
  cascade and the course law send their attitude reference as tilt sticks,
  `att / level_limit`, with yaw as a rate through the FC's rate curve (`cascade_sticks`);
  Betaflight's own attitude loop closes the rest. `--level-limit-deg` (55) must match the FC's
  active PID profile: Gollum's saved dump `2026-09-22_1_acclpf10` selects profile 2, whose
  `level_limit` is 55. Losing ANGLE while airborne lands the run.
- **ACRO** (`--fc-mode acro`): the level law closes a P attitude loop (`--att-kp`,
  `--max-rate-dps`); the cascade and the course law send body rates through `RateSticks`, with
  bench-measured `--stick-signs`.

### Throttle bands, caps and slew

From `autonomy.yaml` `defaults:` (the argparse defaults in brackets where they differ):

| Key | Value | Where it applies |
|---|---|---|
| `idle_throttle` | 0.06 (argparse) | floor of every law |
| `liftoff_throttle` | 0.18 [0.9 x hover] | RAMP ends here |
| `thr_band` | 0.10 | level law: hover +- this, floor only once lifted |
| `max_throttle` | 0.55 [0.60] | hard cap, every law |
| `thr_slew` | 0.30 [0.5] | throttle per second, hover law and course |
| `thr_floor_frac` | 0.7 [0] | hover law: never under 0.7 x hover (a descent, not a drop; run 0023 was cut to 47 %) |
| `hover_throttle` | 0.215 | the thrust map's anchor (Gollum) |

### Watchdogs

The docstring's list, while engaged: tilt, telemetry stall, link loss, pilot disarm, override
off, flight time, NaN or runaway estimate, geofence, position uncertainty; and a stall
guard that streams a level frame at the last commanded throttle if the control loop
stops for `--stall-s`. Since 2026-11-18 (owner: nothing stops a flight, a low battery included) the
lost-fix landing is opt-in (`--course-lost-land-s`, default 0), a serial or MSP error never ends
the flight (the link reopens, an ERROR is raised at most every 2 s), a silent controller in the air
repeats the last frame (never the idle frame, never ARM low) and a failed `set_control` is counted,
not a kill. The fence box and the 4 m corridor still land. In the code (`start_sequence.py`, airborne phases):

| Rule | Option | Action |
|---|---|---|
| tilt | `--max-tilt-deg` 60 | kill |
| telemetry stale (the FC attitude or the IMU older than `--stall-s`) | `--stall-s` 0.5 | since 2026-11-18 (owner) no land, no kill: level sticks at the hover throttle (battery-compensated) with a rate-limited ERROR and a counter; the law resumes when it is back. Since 2026-12-07 each check waits only for its own source: the tilt for a fresh attitude; the fence, ceiling, cap and corridor for a fresh IMU |
| control loop or estimate silent in RATE | `--rate-stall-s` 0.2 | level on the FC's own attitude at the hover throttle (the ROS 2 graph; [what stops, who notices](ros2.md)) |
| ANGLE mode lost (ANGLE runs) | | land |
| battery | `--min-cell-v` 3.4, `--cells` 6 | on the pad only (PREFLIGHT, engage); no floor in flight since 2026-10-27 |
| flight time | `--max-flight-s` 600 | land |
| NaN estimate (hover, course) | | kill |
| speed over cap for `--v-cap-s` | `--v-cap` 3.0, `--v-cap-factor` 3 | kill (hover), land (course) |
| geofence | `--fence-xy`/`--fence-up`; the path's box on the course | land |
| position 1-sigma | `--sigma-p-max` (0 = off) | land |
| cross-track | `--course-corridor-m` 4 | land |
| lost track | `--course-lost-land-s` 0 (off since 2026-11-18; was 10) | a rate-limited ERROR; opt-in: land |
| pilot disarm / override off | | WAIT_CLOSE / HANDBACK |

On the course these land level rather than cut the throttle, because it is the estimate that is
doubted. An exception inside the course law lands on the hover law (2026-09-22) instead of
ending the process.

### The control laws in C++ (`--native-ctl on`)

Stage 3 of [the C++ port](cpp-port-and-ros2.md#stage-3-in-steps) (2026-09-27): `native/control`,
built as `_control_native` (`native/build.sh control`); off, the default, is what flew. The
Python faces are in `onboard/seqlib/native_ctl.py`, each taking what the flown class takes and
returning what it returns, so the sequence does not know which one it holds:

| Step | C++ (`native/control/control_core.cpp`) | Python face |
|---|---|---|
| 3a | the kernels (`tilt_from_accel`, `rate_shape`), the plant layer (`RateCurve`, `RateSticks`, `thrust_to_throttle`, `hover_throttle_at`, `alt_gains_from`), `YawReference`, the yaw plan's lookup, the level law | `NativeFlightLaw` |
| 3b | the course path's per-tick lookups, `CourseProgress`, the four yaw laws, the geometric tracker | `NativeGeometricTracker` (and `NativeCourseProgress`) |
| 3c | the hover cascade, `CircleReference`, `CircleFollower`, `StepReference` | `NativeHoverController`, `NativeCircleReference`, `NativeCircleFollower` (`make_circle`), `NativeStepReference` |
| 3d | the gate hold's references: `LineSlew`, `YawSlew`, the approach, hold, transit, turn and re-hover | `NativeGateHold` |

What stays Python, and why:

- **The course path's construction.** The spline (scipy's `BPoly`) and its arc tables are built
  once, at COURSE entry, and handed to the C++ as tables: configuration, resolved in Python like
  every other parameter. Every per-tick lookup on them (`at`, `project`, `kappa_max`) is C++.
- **The gate anchor** (`gate_hold.GateAnchor`). It is fusion, not control: under `--native-est`
  its updates already run in the C++ filter. `NativeGateHold` reads its state (latched, landmark,
  normal) as values, the seam a ROS message will take.
- **The sequencer's glue** (`thrust_to_throttle` and the stick mapping in `command_course`, the
  hold's yaw sweep). It moves with the sequencer, stage 6.

The numerics are Python's own, restated in `native/control/pynum.hpp`: CPython's `float_rem`,
`float_pow` and `math.hypot`, `math.*`'s domain errors (the port raises `ValueError`,
`ZeroDivisionError` and `OverflowError` where the flown code does: an exception in the course
law is what lands the drone), numpy 1.21's `np.clip` (a scalar NaN bound is ±inf, an array one
propagates), `np.interp`, `np.argmin` and `np.searchsorted`. Held to
`onboard/test_control_native.py` (every law beside its flown class, bit for bit, state and
output after every call) and `tools/replay/run.py check --native-ctl`.

### The laws' glue in C++ (`Guidance`)

What `StartSequence` does around the laws each tick (`command`, `command_course`,
`cascade_sticks`, the lost-track hold, the law parts of the entries) also exists as one C++
class, `ctl::Guidance` (`native/control/guidance.cpp`, `_control_native.Guidance`): the object
the ROS guidance node will own. It is not switched into this process. It is held to the Python
by twin flights (`seqlib.native_guidance.shadow`, `onboard/test_guidance_native.py`): a second
set of laws flown in it beside the flying sequence, every tick's sticks, throttle, records,
events and state compared bit for bit. See
[the port page](cpp-port-and-ros2.md#the-glue-the-nodes-need-after-stage-6).

## Options and parameters that shape it

Layering: [Configuration layers](../configuration/layers.md); every key:
[autonomy reference](../configuration/autonomy-reference.md). The main ones:
`--fc-mode`, `--level-limit-deg`, `--stick-signs`; `--hover-throttle`, `--hover-v-ref`,
`--hover-v-exp`, `--hover-v-tau-s`; `--alt-omega`, `--alt-zeta`, `--thrust-map-exp`;
`--pos-kp`, `--pos-kd`, `--pos-ki`, `--tilt-max-deg`, `--tilt-slew-dps`, `--att-kd`,
`--control {p,pd,pid}`; `--course-kx-xy`, `--course-kv-xy`, `--course-kx-z`,
`--course-kv-z`, `--course-ki-xy`, `--course-ki-z`, `--course-tilt-max-deg`,
`--course-att-slew-dps`, `--course-a-lat-max`, `--course-max-lead`, `--course-k-att`,
`--course-k-damp`; `--max-throttle`, `--thr-slew`, `--thr-floor-frac`. To change one safely:
[Tune a parameter](../runbooks/tune-a-param.md).

## What flew on 0185

From the board's console ([provenance](../history/provenance.md)): hover law position kp 4.0,
kd 2.5, ki 0.15; altitude from omega 1.5 rad/s, zeta 0.8, hover throttle 0.215 at 23.20 V
loaded. Course law kx 4 / 1.6, kv 2.5 / 2.5, ki 0.15 / 0.25 (xy / z); tilt 10 deg; slew
25 deg/s; governor a_lat 0.8 m/s2; lead 0.5 m. kx 4, kv 2.5, both position gains and the slew
25 were typed after `--` on that run and are in no committed file of that day; they are the
defaults since 2026-09-24. FC mode ANGLE (`runs/course.yaml`), override mask 15.

!!! note "Documentation roadmap"
    - The level law (`FlightLaw`): its integrator band, liftoff latch and barometer filter.
    - `RateCurve`: Betaflight's rate formula and the stick inversion, with Gollum's
      `MSP_RC_TUNING` values.
    - The attitude stage of the course law (`k_att`, `k_ff`, `k_damp`) and how it maps to ANGLE
      sticks, where Betaflight closes the loop instead.
    - `--control p/pd/pid` presets and the toy results behind them.
    - The kill versus land distinction for each watchdog, with the run that motivated it.
    - A fitted throttle-to-thrust map to replace `thrust_to_throttle`'s linear one.
