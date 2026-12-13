# Mapping and guidance

!!! abstract "At a Glance (Live ROS 2 Stack)"
    - **Role:** Associates monocular gate sightings to the known course map (`MapFusion`, with view correlation and chi-squared gating) and tracks course progress, heading, and SE(3) reference look-ahead along the race path.
    - **Live ROS 2 nodes & C++ libraries:** `estimator_node` (map fusion / association in `native/eskf/`) and `guidance_node` (trajectory progress & tracker in `native/control/`).
    - **Inputs / outputs:** Verified `courses/<name>/` map + trajectory CSV + gate sightings → accepted ESKF pose updates and continuous trajectory references (`TAKEOFF → HOVER → COURSE → LAND`).
    - **Key references:** [Estimation](estimation.md), [Control](control.md), [Course Mapping (Gate SLAM)](course-mapping.md), [What to Turn](../configuration/tuning.md). *(The sections below detail association rules, progress tracking, and the run-0185 course-law reference.)*

What turns a gate sighting into a position fix, and a position into "where the nose and the
drone go next". Four pieces: the map fusion matches each sighting to one of the surveyed
course's 11 openings and fuses it into the ESKF; the course path is the spline the drone flies,
a hover approach joined onto the race spline; the progress counter says where on that path the
drone is and which of the 23 crossings comes next; and the geometric tracker turns all of that
into an attitude and thrust demand, with a yaw law choosing where the camera points. On
`--law course` (the default since 2026-09-24, what Gollum 0185 flew on 2026-09-22) all four run
between HOVER and LAND. The control arithmetic below the tracker is on [Control](control.md);
the ESKF it all feeds is on [Estimation](estimation.md).

## Where it lives

| File | Role |
|---|---|
| `flight_client/map_fusion.py` | sightings associated to the map's openings and fused; the pad's start pose; its own `Reloc` for a lost filter |
| `flight_client/course_map_pq1.json` | the surveyed map: 23 crossings (two laps and gate 1 of a third), 11 physical openings |
| `flight_client/course_path.py` | `CoursePath`: the approach quintic joined to the race spline; `KNOTS`, `race_span`, the stop station |
| `flight_client/pq1_spline.py` + `pq1_knots.json` | the race spline (`Path`) through the gate and shaping knots |
| `flight_client/course_progress.py` | `CourseProgress`: the arc length `s` and the corroborated crossing counter `k` |
| `flight_client/geo_tracker.py` | `GeometricTracker`, `GeoGains`: the course law; `note_fix`, `note_sighting` |
| `flight_client/aigp/traj/yaw.py` | the yaw laws (`tangent`, `next_gate`, `handoff`, `plan`, `plan_occl`) and `YawReference` |
| `flight_client/yaw_plan.py` | the precomputed yaw trajectory the `plan` laws read |
| `flight_client/aigp/registry.py` | `Registry`, `YAW_NAMES`, `PROFILE_NAMES`, `CONTROL_NAMES` |
| `flight_client/aigp/names.py` | prints a declared name list (stdlib only) |
| `onboard/seqlib/geometry.py` | `course_fence_box`: the geofence from the path |

## How it works

```mermaid
flowchart TB
    subgraph data["Data files"]
        direction LR
        MAP[("course_map_pq1.json<br/>11 openings")]
        KN[("pq1_knots.json")]
    end
    VW["vision worker<br/>a Sighting per gate"] --> MF["MapFusion.offer<br/>score, joint assign, fuse"]
    MAP --> MF
    MF -- "landmark + normal updates" --> ESKF["ESKF15"]
    MF -- "accepted ranged fix" --> NF["tracker.note_fix<br/>tracker.note_sighting"]
    KN --> CP["CoursePath<br/>approach + race"]
    CP --> PR["CourseProgress<br/>s, crossing k"]
    ESKF -- "p, v, attitude" --> TRK["GeometricTracker.step"]
    NF --> TRK
    PR --> TRK
    TRK --> YAW["YawSource<br/>handoff, tangent, ..."]
    TRK -- "att_des, rates, thrust" --> CTL["plant layer<br/>(Control)"]
```

### Map fusion

`MapFusion.offer(sightings, eskf, t_now)` runs once per frame under the estimator's lock, on the
filter rewound to the frame's capture epoch, so what is decided does not depend on how late the
frame arrives (the board fuses 150-300 ms after capture; 2026-09-19). A frame captured before
the last reset or the rewind buffer is dropped whole. The module docstring's four steps:

1. **Score** each sighting against the 11 openings: the position innovation's NIS on the
   filter's own `S = H P H^T + V`, plus the gate-plane normal against the map's through-axis
   (sign-free) as a fourth degree of freedom. A bearing-only sighting (`range_trusted` False)
   is scored on the transverse innovation only.
2. **Joint**: with two or more sightings, the assignment that fits jointly
   (`eskf15.joint_landmark_nis`) wins; a sighting whose gate differs between the best and the
   runner-up assignment is skipped as ambiguous. One gate per sighting, one sighting per gate.
3. **Fuse** every match inside one `rewind_scope`: `update_landmark_body` with attitude
   coupling, then `update_normal_body`. Consecutive fixes on a gate are correlated (lag-1
   0.8-0.98 on run 0019), so the k-th fix within `tau_c` is fused with k x V. The board runs
   `--gate-map-tau-c 0` (off): the default since 2026-09-21, and every course flight since 0081
   flew 0.
4. **Lost**: past `lost_sigma_m` of horizontal sigma nothing is matched and the sightings feed
   `Reloc`, a hypothesis list of (gate, side) poses carried across frames on the filter's
   odometry. A unique survivor supported by two or more gates is a snap (position only,
   attitude untouched). `Reloc` lives in `map_fusion.py`; `flight_client/reloc.py` was not
   carried because nothing imported it ([provenance](../history/provenance.md)).
5. **Lost exit** (`--gate-map-lost-exit-frames`, default 3 since 2026-11-22; 0 = the latch as
   flown). Without a snap (`--gate-map-reloc land`, the default) step 4 is absorbing: nothing
   fuses, so the sigma only grows. Over real blind spells the sigma stays honest (0.86 m stated,
   0.80 m real); what a large one costs is identity. So a lost frame's ranged rows with a normal
   are scored against every opening on the filter's own covariance (the heading term widened by
   the filter's yaw variance) and assigned jointly (`joint_landmark_nis`); when the best full
   assignment passes the joint gate and every other is at least `--gate-map-lost-exit-margin`
   (13.8, a likelihood ratio of 1000) worse, on 3 such frames implying the same pose (Reloc's
   `tol_m` + `drift_mps` x age; an abstaining frame between them neither counts nor resets), that frame's rows go through steps 1-3 unchanged: no
   reset, no bypass of the gates. An ambiguous frame abstains; bearings and partial rows (GSC
   k 1-3) never open it and wait in the exit frame. Nothing runs before the filter is first lost,
   so a flight that never goes lost is bit for bit what it was. Gates 1/2 (parallel, 9.6 m),
   4/5, 7/8 and 9t/9b/10 alone are usually ambiguous at sigma 6-8 m; one of them with a second
   gate in view, or gate 3 or 6 alone, is not. Evidence: `tools/pose_unc/lost_exit_replay.py`
   (a 9-12 s blind spell injected into a Gazebo flight's own inputs), `flight_client/test_lost_exit.py`.

The noise model (`Noise`) sizes the along-ray sigma from the fit's own reprojection error
(`fit_sigma`, on since 2026-09-17 after run 0044: closure 0.89 to 0.70 m). A normal past
`normal_max_range_m` gives heading only; the board builds `MapFusion` with 6.0 m.

On the pad, `init_from_gate` sets the start pose from the largest clean ranged sighting of the
gate the drone faces (`--gate-map-init-gate 1`), and `pad_pitch` measures the camera's tilt
from the same gate; with no clean sighting, `start_lost` opens the pose (50 m, 180 deg) and
leaves recovery to `Reloc`. Map, frame and heights: the map's `_README` says it is the teams'
range-network survey, the flown map since 2026-09-21, saved under the default name on
2026-09-22 (commit `230d2a0`).

### The course path

`course_path.race_path()` builds a `pq1_spline.Path` (quintic, C2) from the first gate knot of
`pq1_knots.json`; the leading `spawn` and `hover` knots are dropped, so nothing about where the
drone starts reaches the race spline. `CoursePath(hover_ned, race)` then prepends a separate
quintic from the hover point to the first knot, matching position, tangent and curvature there
(G2), and concatenates the two arc-length tables under one parameter `s`. By construction the
race tables are identical whatever the hover point, and the joined table past `s_race0` is the
race table shifted.

- `KNOTS` is the one list of splines: `nominal` (`pq1_knots.json`, every flight so far) and
  `straight` (`pq1_knots_straight.json`, not carried in this repository).
- `stop_at()` is the one stop station: `--course-stop-past-m` past a named gate knot, never
  past the last knot plus the 2.0 m run-out. `race_span()` is how much race path the tracker
  will read, which is what a yaw plan must cover.
- `project()` refuses to search without a hint: the laps overlap and lap 2's return leg passes
  about 1.4 m from the hover point, so progress is always a windowed search.
- 23 gate knots (`gate_0` .. `gate_22`): both laps, the stacked gate 9 counted twice, and gate 1
  of a third lap. `--course-gates 23` (the default since 2026-09-21) derives
  `--course-stop-after-gate gate_22`; a smaller N stops at `gate_(N-1)` and raises
  `--max-flight-s` to at least 40 + 15 s a gate.

### Progress

`CourseProgress` owns `s` and a cursor `k` over the 23 crossings. `s` advances on the
along-track speed and is corrected by a projection bounded to `BACK_M` 0.5 m behind and the
speed-explained distance ahead; a bare projection jumps between the path's arms where it
doubles back (measured over 8,860 ticks with 1 m of position error: up to 8.5 m wrong, against
1.6 m with the bound). `k` advances only on a corroborated crossing: the opening was seen within
`PASS_RANGE_M` 7 m, then the drone passed its plane and its station by 0.5 m each. Sightings
are cleared on every crossing, since every opening is flown at least twice. The record's
`confidence` is `sighted` within `BLIND_S` 0.5 s of a sighting, else `dead_reckoned`.

Until 2026-09-20 nothing on the board fed `note_sighting`, so `crossing` stayed 0 and "course
complete" meant an arc length reached, not gates flown (`GeometricTracker.note_sighting`).

### The geometric tracker

`GeometricTracker.step()` is Round 1's `update_geometric_spline` with the simulator removed:
a speed governor `v_cmd = min(cruise, sqrt(a_lat / kappa_max) over the preview,
sqrt(2 a_stop d_to_end))`, rate-limited; a reference that leads the drone's closest point by at
most `max_lead`; an outer loop `a_cmd = kx (x_d - p) + kv (v_d - v) + a_d` with an integral
term; the exact tilt decompose; attitude to body rates; and thrust `T = (g - a_cmd_z) / cos(tilt)`.
Output is body rates and specific thrust; the plant layer makes sticks of them
([Control](control.md)). At engage `reset()` is bumpless and `seed_integral()` starts the
integral at what the hover law had found.

Two feeds from the vision thread, both called by `start_sequence.py` for every accepted
**ranged** fix (bearing-only fixes feed neither):

- `note_fix(label)`: stamps the gate's last fix time, which `handoff` watches.
- `note_sighting(label, range_m)`: feeds `CourseProgress.note_sighting` for the crossing count.

### The yaw laws

A `YawSource` returns a heading or `None` (hold); `YawReference` slews toward it at the
source's rate. Returning `None` is the only way a source stops the nose, and the decision never
reads the held value: the old follow guard did, and on 0134/0135 it froze the nose 19 m before
gate 6 and the drone crossed it backwards (`aigp/traj/yaw.py` docstring, 2026-09-20).

| Name | Law |
|---|---|
| `tangent` | the path tangent `yaw_horizon_m` (3 m) ahead; `None` where the tangent has no azimuth |
| `next_gate` | the next opening, back to the tangent within `yaw_gate_release_m` (2 m) |
| `handoff` | the gate ahead until it has had no accepted fix for `handoff_s` while within `within_m` of its plane, then the next gate; a fresh fix on the handed-away gate releases the handoff |
| `plan`, `plan_occl` | `yaw_plan.Plan` keyed on race arc length; `validate` refuses a plan shorter than `race_span` |

`handoff` and the plan laws feed their reference's rate forward (`feed_forward = 1.0`, passed as
`k_yaw_ff`), so the nose follows a 45 deg/s reference instead of trailing it by rate/kyaw.
The tracker is built at PREFLIGHT, so an unknown `--course-yaw` name stops the run on the pad.

The plan laws' files (`pq1_yaw_plan.json`, `pq1_yaw_plan_occl.json`,
`pq1_yaw_plan_straight.json`) are not carried: the modes still parse and PREFLIGHT refuses them
for the missing file. `yaw_plan.py` itself is still imported, by `seqlib/args.py` for that file
check and by the registry ([provenance](../history/provenance.md)).

### The registry

`aigp.registry.Registry` maps a name to a class; `YAW_SOURCES.register` refuses a name not in
the declared `YAW_NAMES`, and `build()` raises on an unknown one. The declared tuples exist so
the launcher can read legal names without numpy: `python3 flight_client/aigp/names.py
{yaw|profile|control}` prints `YAW_NAMES`, `PROFILE_NAMES` or `CONTROL_NAMES`, all defined in
`registry.py`. `PROFILE_NAMES` is `("course",)` since 2026-09-24: this repository carries the
course profile alone for a drone. `SIM_PROFILE_NAMES` (`("gazebo",)`, 2026-10-02) declares the
profiles that fly only in a simulator: the launcher does not offer them and the board's parser
refuses one without `--fake`. The reason for one list: before 2026-09-19 the launcher's loader refused
`plan` while `start_sequence.py` accepted it, and sixteen flights flew the old yaw law.

### Lost track

With no accepted map fix, COURSE behaves per `--course-lost` and `--course-lost-land-s`
(both added 2026-09-22):

- `fly_on` (default, what flew): dead-reckon on the ESKF inside the corridor and the fence box.
- `hold`: after `--course-lost-after-s` (3 s) hover on the estimate, sweep the camera
  +-`--course-lost-yaw-span-deg` (90) at `--course-lost-yaw-dps` (15), resume at the same arc
  length after `--course-lost-resume-k` (2) ranged fixes within 1 s, land after
  `--course-lost-max-s` (15 s).
- Independently, `--course-lost-land-s` > 0 lands after that many seconds without an accepted
  fix (0 = off, the default again since 2026-11-18 -- owner: nothing lands for lost fixes, a rate-limited ERROR instead; 10 from 2026-09-24).

The map fusion's own loss rule (`--gate-lost-s`) lands only from TAKEOFF, HOVER, CIRCLE or SYSID,
not from COURSE (2026-09-18), and `--gate-map-reloc land` does not land anything in COURSE: the
relocaliser's hypothesis is logged there. A lost exit logs a `lost_exit` event (the gate, the
sigma before and after).

### The course fence box

`course_fence_box(a)` (2026-09-18, replacing a whole-course +-26 m / 5 m box) builds the same
`CoursePath` from a hover point over the pad, samples it every 0.1 m up to `stop_at()`, adds the
pad, and returns `(n_min, n_max, e_min, e_max, up_max)`: the N/E extent +- `--fence-margin-m`,
reaching at least `--fence-back-m` behind the start box, and the path's top plus
`--fence-up-margin-m`. `parse_args` computes it once and overwrites `fence_up` with its ceiling
(recorded as `derived` in `config_provenance`). In flight a position outside the box lands the
run, as does a cross-track error past `--course-corridor-m`.

## Options and parameters that shape it

All are `start_sequence.py` options; the layering (argparse default, `autonomy.yaml`, the
profile, the command line) is on [Configuration layers](../configuration/layers.md) and every
value on the [autonomy reference](../configuration/autonomy-reference.md).

| Option | Default | What it does |
|---|---|---|
| `--gate-map` | on | match sightings to the map and fuse them |
| `--gate-map-lost-sigma` | 6.0 m | horizontal sigma past which single gates are not matched (the class default is 3.5) |
| `--gate-map-tau-c` | 0 | fix deweighting window; 0 = off |
| `--gate-map-reloc` | `land` | `land` or `snap` when a hypothesis survives |
| `--gate-map-lost-exit-frames` | 3 | unique lost frames that leave LOST (0 = off: the latch) |
| `--gate-map-lost-exit-margin` | 13.8 | NIS by which every other assignment must fit worse |
| `--gate-map-init-gate` | `1` | the gate the start pose comes from |
| `--course-knots` | `nominal` | a name in `course_path.KNOTS` |
| `--course-gates` / `--course-stop-after-gate` / `--course-stop-past-m` | 23 / '' / 2.0 | where the course stops |
| `--course-yaw` | `handoff` | a name in `YAW_NAMES` |
| `--course-yaw-handoff-s`, `--course-yaw-dps` | 0.5 s, 45 deg/s | the handoff's time gate and turn rate |
| `--course-corridor-m` | 4.0 | land past this cross-track |
| `--course-lost`, `--course-lost-land-s` | `fly_on`, 0 (off since 2026-11-18; was 10) | lost-track behaviour |
| `--fence-margin-m`, `--fence-back-m`, `--fence-up-margin-m` | 3.0, 2.0, 1.0 | the fence box |

`LOC_MAX_RANGE_M` (a `params.yaml` key, 18 in `runs/course.yaml`) is the farthest gate the
estimator may take a ranged fix from; `parse_args` refuses anything above 18 m set by any layer
([params reference](../configuration/params-reference.md)).

## What flew on 0185

From the board's console ([provenance](../history/provenance.md)): path 267.2 m race, 39 knots,
23 gate passes, stop at s 274.2 m; cruise 1.50 m/s; tightest radius 0.82 m. Yaw `handoff`: the
gate ahead until 0.5 s without a fix within 1 m of its plane, then the next at 45 deg/s. Lost
track `fly_on`, land after 10 s without a fix. The nose handed past all ten gates of lap 1 and
gates 1 to 7 of lap 2 (17 by the board's estimate, 195.6 m of path in 137.5 s) before the
pilot's disarm.

!!! note "Documentation roadmap"
    - The association thresholds (`assoc_conf`, `assoc_margin`, `bearing_margin`,
      `normal_tilt_max_deg`) and what each status in `MapFusion.STATUSES` means in a log.
    - `Reloc` in detail: the hypothesis prune, `window_s`, `drift_mps`, and why `n_snap` and
      `prior_k` are off.
    - The governor's numbers against the path: where `a_lat_max` 0.8 binds, per bend.
    - The `course` log record's fields, and how to read `crossing`, `overshoot_m` and
      `confidence` after a run.
    - A worked `course_fence_box` for the flown path, with its numbers.
    - The `hold` lost-track mode has not flown; say so with a run ID once it has.
