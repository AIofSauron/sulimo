# Flight Test Log Summary, Blip Diagnoses & Trajectory / Speed-Tuning Guide

**Date:** 2026-12-08 | **Airframe:** `gimli` (ROS 2 C++ stack, `se3` RATE + `ml_gsc` + `g04`) | **Courses:** `cage_gate_7m10`, `pq1_walked_frodo_0212`

This runbook documents the 2026-12-08 `gimli` hover and full-course flight logs (`0039`–`0051`), diagnoses the two `se3` blips observed on hardware, explains how to extend the finish run-out safely past Gate 2 so timed Lap 2 does not brake early, and provides a practical guide for generating new trajectories, creating run YAMLs, and relaxing conservative speed limits step by step. For the full end-to-end trajectory contract (20/28-column CSV schema, SysID-to-optimization loop, external planners, 3D visualization, and 5-gate validation checklist), see [Tutorial 4: Creating, Simulating, and Validating Trajectories](../tutorials/custom-trajectories.md). For the underlying SE(3) limit derivations see [se3-limits.md](../configuration/se3-limits.md).

---

## Part 1 — Flight Test Log Summary (`0039`–`0051`)

### 1.1 Run-by-Run Overview

| Run | Mode / Pace | Props | Outcome | Tracking & Gates | Vision & Health | Key Notes |
|---|---|---|---|---|---|---|
| `0039_manual` | Cage hover (`law: hover`) | Off | `MANUAL` (armed early) | — | `629` video frames, `0` err | Preflight safety gate worked (armed ~4 s after launch before camera warmup finished). |
| `0040_auto` | Cage hover (`law: hover`) | Off | `RAMP (1.9 s) -> HANDBACK` | `200 Hz` IMU, `100 Hz` cmd, `30 Hz` cam | `1,270` video frames, `0` err | **Caught 1-gate `map_fusion` segfault (`SIGSEGV -11`)** on `order[1]` OOB read. Fixed on `main` (`4e6cee2` + `18a00d5`). |
| `0041_auto` | Cage hover (replay) | Off | `ARMED_IDLE` (refused engage) | — | `0` drops | Pad-altitude safety gate worked (`z_up 0.37 m`, not on pad). |
| `0042_auto` | `0040` bench replay | Off | `RAMP (1.9 s) -> HANDBACK` | `10/10` pad fixes | `483/483` matched (`nis_f max 0.03`) | Confirmed 1-gate fix cleanly. |
| **`0043_auto`** | Cage classical hover | **ON** | Full 20 s hover + auto-land | `px/py +-7 cm`, `max_tilt 2.0 deg` | `1,119/1,119` fixes, `1,945` vid frames | First live hover. `camera_pitch +2.53 deg`. `hover_thr 0.2239 @ 21.46 V` -> **`0.2071 @ 23.2 V`**. |
| **`0044_auto`** | Cage `se3` hover | **ON** | Full 20 s `se3` + auto-land | Post-bridge **`+-3.2 cm`**, `max_tilt 2.2 deg` (bridge `11.9 deg`) | `1,357/1,357` fixes, `1,676` vid frames | First live `se3`. 1.0 s handoff ring at `HOVER -> COURSE`, then spotless. `0.2082 @ 23.2 V`. |
| **`0045_auto`** | Cage `se3` hover | **ON** | Full 20 s `se3` + auto-land | Post-bridge **`+-3.6 cm`**, `max_tilt 2.1 deg` (bridge `15.2 deg`) | `1,303/1,303` fixes, `1,570` vid frames | Repeat `se3`. Same 1.0 s bridge ring, then spotless. `0.2066 @ 23.2 V`. |
| **`0046_auto`** | Cage classical hover | **ON** | Full 20 s hover + auto-land | `px/py +-7 cm`, `max_tilt 2.0 deg` | `1,268/1,268` fixes, `1,637` vid frames | Clean repeat on low pack (`20.48 V` min loaded). `0.2065 @ 23.2 V`. |
| **`0047_auto`** | **Full course `lap60`** (`0 deg`, `table`) | **ON** | **2 laps (`114.8 s`, `293.1 m`)** | **`23/23` gates** (`|lat| <= 18 cm`, `|dz| <= 16 cm`), `|e_3d| p50 8.3 cm`, `v_max 3.93 m/s` | `6,422` fixes (`27%` GSC), `0` relocs, worst gap `0.77 s`, `4,706` vid frames | First full 2-lap course run. `camera_pitch +2.41 deg`, `thr max 0.238`, `max_tilt 22.4 deg`. |
| **`0048_auto`** | **Full course `lap45`** (`0 deg`, `table`) | **ON** | **2 laps (`86.4 s`, `293.1 m`)** | **`23/23` gates** (`|lat| <= 13 cm`, `|dz| <= 17 cm`), `|e_3d| p50 9.6 cm`, `v_max 5.30 m/s` | `4,500` fixes (`33%` GSC), `0` relocs, worst gap `0.43 s`, `3,734` vid frames | First `lap45` run — `13 cm` max lateral gate error. `camera_pitch +2.46 deg`, `thr max 0.246`. |
| **`0049_auto`** | **Full course `lap45`** (`0 deg`, `table`) | **ON** | **2 laps (`86.3 s`, `293.1 m`)** | **`23/23` gates** (`|lat| <= 16 cm`, `|dz| <= 19 cm`), `|e_3d| p50 9.5 cm`, `v_max 5.31 m/s` | `4,597` fixes (`33%` GSC), `0` relocs, worst gap `0.53 s`, `3,525` vid frames | Clean repeat `lap45`. `camera_pitch +2.28 deg`, `thr max 0.235`, `max_tilt 31.3 deg`. |
| **`0050_auto`** | **Full course `lap45`** (`0 deg`, `table`) | **ON** | **2 laps (`86.3 s`, `293.1 m`)** | **`23/23` gates** (`|lat| <= 16 cm`, `|dz| <= 17 cm`), `|e_3d| p50 10.6 cm`, `v_max 5.24 m/s` | `4,582` fixes (`31%` GSC), `0` relocs, worst gap `0.40 s`, `3,607` vid frames | **Camera mount shifted `-4.1 deg` (`+2.28 -> -1.81 deg`)** — auto-corrected cleanly on pad. `thr max 0.242`. |
| **`0051_auto`** | **Full course `lap45`** (`0 deg`, `table`) | **ON** | **2 laps (`86.2 s`, `293.1 m`)** | **`23/23` gates** (`|lat| <= 16 cm`, `|dz| <= 20 cm`), `|e_3d| p50 10.6 cm`, `v_max 5.15 m/s` | `4,638` fixes (`32%` GSC), `0` relocs, worst gap `0.56 s`, `3,704` vid frames | 4th straight clean `lap45`. `camera_pitch -1.81 deg`, `thr max 0.253`, `max_tilt 29.0 deg`. |

### 1.2 Measured `gimli` Airframe Baselines

- **True `hover_throttle` at `23.2 V`:** **`0.207 +- 0.001`** across all 4 cage flights (`21.46 V -> 20.62 V`), confirming `hover_v_exp = 1.0` voltage compensation is exact. The current borrowed `0.215` in `onboard/autonomy.yaml` is ~4% high (causing mild `+0.35 m` takeoff overshoot).
- **Propulsion headroom:** At `lap45` (`5.3 m/s`, `31 deg` tilt), `gimli` only reached **`thr max = 0.253`** out of `max_throttle = 0.55` (`17–28 A` peak on 6S). Substantial thrust headroom remains for faster paces.
- **Vision & GSC (`ml_gsc` + `g04`):** Main net `det_ms p50 = 28 ms` (`p95 = 40 ms`); GSC `det_ms p50 = 41 ms` (`p95 = 73 ms`, `max = 119 ms`, triggering 1 benign `> 0.8 x OOSM` warning per flight). GSC (`amodal+gsc`) contributed **~32% of all accepted fixes**, keeping real blind gaps under `0.56 s` on `lap45` with **`0` relocs**.
- **Real-hardware rate-loop delay:** Measured directly from `cmd.csv` vs `fc_attitude.csv` on `0044`/`0045` as **`~65–80 ms`** (vs SITL's `30 ms`).
- **Camera mount shift:** Mount pitch moved from `+2.4 deg` (`0043`–`0049`) to **`-1.81 deg`** (`0050`–`0051`, `IQR 0.02 deg`). Check mount screws before high-G runs.

---

## Part 2 — Diagnosis of Both `se3` Blips

### 2.1 Blip A: Initial `HOVER -> COURSE` Kick (`t = 0..1 s`)

- **What happened:** On tick 1 of `COURSE`, `RefTable::bridge_from` (`native/control/traj/se3_tracker.cpp`) builds a `0.76–0.81 s` quintic bridge (`1.85 m/s^2` peak accel) from the hover point to `(0, 0, -1.40)`. Because `Se3Tracker::step` evaluates feedforward `predict_s (30 ms) + ff_lead_s (50 ms) = 80 ms` ahead (`u ~= 0.11`), desired tilt jumps instantaneously from `0 deg` to `10–15 deg` (`w_cmd = 133–181 deg/s`), ringing once for `~1.0 s` against `gimli`'s `~70 ms` hardware delay.
- **Mitigation:** Place `gimli` accurately on `(0, 0)` to keep the bridge short, and soften `bridge_from`'s peak accel (`1.85 -> 0.6 m/s^2`) in `native/control/traj/se3_tracker.cpp`.

### 2.2 Blip B: Recurring Blip Near the Hover Point / Start Box on Subsequent Laps (`t ~= 42.6–43.7 s`, `s ~= 143–146 m`)

> **Root cause confirmed across all four `lap45` flights (`0048`–`0051`):** This is **not** a trajectory kink — the table is completely smooth through the start box (`|j| = 1.1–2.4 m/s^3`, speed `4.86 -> 3.65 m/s`). It is a **35–43 cm ESKF ping-pong snap between far Gate 7 and oblique Gate 6** triggered by the sideways/backwards `table` yaw plan right after a `0.40–0.56 s` blind gap.

**Exact sequence on Lap 1 -> Lap 2 (repeated on `0048`, `0049`, `0050`, `0051`):**

1. **Sideways/backwards yaw over the start box:** While flying straight North from Gate 10 (`N = -4.5 m`) across the start box (`N = 0..+5 m`) toward Gate 1 (`N = +7.3 m`), `yaw_se3.py --objective find` keeps the nose rotated **`+114 deg` to `+159 deg` off North** (looking East-Southeast / backwards across the arena instead of forward at Gate 1).
2. **Two back-to-back blind gaps (`t = 41.8..42.7 s`):** Panning across that region produces two consecutive gaps (`0.33 s` + `0.43–0.56 s`), inflating `sig_h`.
3. **Gate 7 vs Gate 6 ESKF ping-pong snap (`35–43 cm` in `50 ms`):** Right as `gimli` passes over the start box (`N ~= +1.2 m, E ~= +0.2 m`):
   - First, a far **Gate 7** fix (`v2+net+pnp+trusted+outer`, `nis_f ~= 0.01`) pulls the ESKF **`+18..+21 cm North, -6 cm East`** (`0048: +20.5 cm`, `0049: +23.3 cm`, `0050: +22.3 cm`).
   - **30–70 ms later**, an oblique/far **Gate 6** fix (`v2+net+corners+mixed` / `amodal+gsc+k2` at high **`nis_f = 1.7–3.0`**) yanks the ESKF the opposite way by **`-30..-39 cm North, +15 cm East`** (`0048: 33.8 cm`, `0049: 43.4 cm`, `0050: 40.8 cm`).
4. **High-gain `se3` amplification + rate saturation:** With `kp = 10.0`, `kR = 12.0`, and `~70 ms` hardware delay, that `40 cm` step commands `+-25–34 deg` roll/pitch steps and hits the `w_max = 200 deg/s` saturation cap (`0049: r_des -27 deg / p_des +31 deg`, `0050: p_des +34 deg`, `0051: r_des -28 deg -> +24 deg`). The same spot triggers again on Lap 2 finish (`t ~= 82.5–83.5 s`, `s ~= 285 m`).

**How Blip B is fixed (`tools/traj/yaw_se3.py`):**

1. **GSC-findability fallback in `find_dp()` (implemented):** Previously `score_at()` required the next gate's whole outer ring inside `lim_in` (`whole[nxt]`), and dropped the requirement entirely (`req[:] = True`) whenever pitch or close range clipped the outer ring — letting `find_dp` spin `+114°..+159°` sideways toward distant oblique Gates 6/7. `find_dp()` now falls back to `f[:, nxt]` (requiring the next gate to stay findable by `--find-rule`) whenever `whole[nxt]` is empty. Verified on `tilt00_lap45`: `G10 -> G1` heading changed from `+114°..+159°` to `+11°..+24°` straight at Gate 1 (next-gate center-in-frame `28.7% -> 75.0%`). Also verify Gate 6's walked position vs Gate 7 in `courses/pq1_walked_frodo_0212/course_map.json`.
2. **Match `se3` gains/prediction to real hardware delay:** Once sysID measures the airframe's delay (`~65–80 ms` on `gimli`), tuning `course_se3_kr` (`12 -> 9–10`) and `course_se3_predict_s` (`0.03 -> 0.05–0.06 s`) damps attitude overshoots on any residual fix jump.

---

## Part 3 — Pushing the Landing Point Past Gate 2 (Full-Speed Timed Finish)

### 3.1 Why the Current Table Slows Down During Timed Lap 2

In `tools/traj/keyframes.py`, the route ends at `Gate 1 (3rd crossing) + --stop-past-m` (default **`2.0 m`**):

- Gate 1 finish line is at `N = +7.32 m, E = +0.15 m` (crossed at `t = 83.60 s` on `lap45`).
- The trajectory must reach **`v = 0.00 m/s`** at `N = +9.32 m, E = +0.17 m` (`t = 85.34 s` — only `1.74 s` and `2.0 m` later).
- Even at `lap45`, `gimli` is **already braking at `2.3–2.6 m/s^2` before crossing Gate 1** (`v` drops from `4.8 m/s` to `3.2 m/s` at the finish line). At unpaced speeds (`6.6+ m/s`), braking into a `2 m` run-out costs even more timed seconds.

### 3.2 Critical Geometry Warning Before Extending `--stop-past-m`

- **Gate 1:** `(N = +7.32, E = +0.15)`, axis `(+1.000, +0.010, 0)`.
- **Gate 2:** `(N = +17.09, E = +1.63)` — **`9.77 m` North and `+1.48 m` East** of Gate 1.
- **Do not simply pass `--stop-past-m 12.0` along Gate 1's axis.** Extending straight along Gate 1's axis passes `(N = +17.1, E = +0.25)`, which is **`1.38 m` left of Gate 2's center** — directly on **Gate 2's left frame post** (outer frame half-width is `1.35 m`).

### 3.3 Implemented Fix: `--runout-gate 2 --stop-past-m 4.0`

`tools/traj/keyframes.py` now supports `--runout-gate LABEL` (repeatable), which appends a full 3-keyframe pass through the named opening after the last knot and places the final rest keyframe `--stop-past-m` past that run-out gate.

- **Default for new `pq1_walked_frodo_0212` trajectories:** `courses/pq1_walked_frodo_0212/course.json` sets:
  ```text
  keyframes_args: --approach-m 9t=3.5 --half-loop-m 4.0 --gate6-north --runout-gate 2 --stop-past-m 4.0
  ```
- **Gate 6 north cut (`--gate6-north` in `tools/traj/keyframes.py`):** Replaces the wide southern loop between Gates 5 and 6 (whose bottom hairpin at `N = -1.5, E = +3.5` was `gen_traj`'s global acceleration bottleneck) with a level 3-waypoint northern arc relative to Gate 6 (`+1.0 m` along / `+3.4 m` left, `-3.3 m / +2.6 m`, `-3.3 m / 0.0 m`: `>= 2.0 m` clear of Gate 6's north outer frame, `~6.3 m` shorter per lap, `~2.1 s` faster at the same `38.2°` tilt while keeping `--pass-m 1.0` and full `+0.479 m` gate clearance).
- **Existing 44 venue tables kept intact:** The original `lap60`, `lap45`, and unpaced tables (which went `115/115` gates on `gimli`) are preserved untouched in `courses/pq1_walked_frodo_0212/`. New `tilt15` tables (`lap35`, `lap30`, `lap25` + `_face` twins) and short-named YAMLs (`runs/planned/cage_hover_15deg.yaml`, `runs/planned/cage_se3_hover_15deg.yaml`, `runs/planned/venue_15deg_lap{35,30,25}.yaml`) use `--gate6-north --runout-gate 2 --stop-past-m 4.0` and the Blip B yaw fix. To reproduce the legacy Gate 1 stop + southern Gate 6 loop, pass `--kf-args "--approach-m 9t=3.5 --half-loop-m 4.0"`.
- **Verified geometry & finish speed (`gen_traj` + `yaw_se3` + `vis_gaps`):**
  - **Run-out path:** Crosses Gate 1 at cruise speed, passes dead-center (`0.000 m` lateral/vertical error, `+0.479 m` clearance) through Gate 2, and stops at **`(N = +21.09, E = +1.62, D = -1.39)`** (`4.0 m` past Gate 2, `7.8 m` clear of Gate 3, inside the existing venue fence box). `se3` triggers `LAND` automatically at the end of the table (`o.done = true`).
  - **Gate 1 finish crossing speed (old `2 m` stop -> new Gate 2 run-out):** `lap60`: `2.37 -> 2.87 m/s` (`-7.1 s` timed 2-lap); `lap45`: `3.17 -> 3.82 m/s` (`-5.3 s` timed 2-lap); unpaced: `4.11 -> 4.58 m/s` (braking at Gate 1 cut from `-4.28` to `-1.48 m/s^2`).

---

## Part 4 — Teammate Guide: Making New Trajectories, Run YAMLs & Pushing Speed Limits

### 4.1 Generating New Trajectories (`tools/traj/make_tilt_tables.py`)

All `se3` trajectories are generated by one pipeline (`keyframes.py -> gen_traj (C++) -> yaw_se3.py -> vis_gaps.py`) and registered with SHA-256 hashes in `courses/<course>/tilt_tables.json`.

**Run from WSL / Linux in the repository root:**

1. **Make a new paced speed variant** (e.g., `lap38` at `--v-max 6.0`, or `lap35` at `--v-max 7.0`, for tilts `0 deg`–`25 deg`):

    ```bash
    python3 tools/traj/make_tilt_tables.py \
      --course pq1_walked_frodo_0212 \
      --tilts 0:25:5 \
      --paced lap38 \
      --gen-args "--v-max 6.0" \
      --drag 0.243 0.243 0
    ```

    - Writes `courses/pq1_walked_frodo_0212/traj_pq1_walked_frodo_0212_yaw_tilt{00..25}_lap38.csv` and updates `tilt_tables.json` automatically (printing duration, peak speed/tilt, and predicted `gsc` / `v3` worst blind gaps for each tilt).
    - **Reference speeds on `pq1_walked_frodo_0212`:**
      - `lap60` (legacy south G6, `tilt00`): `53.7 s` flying lap (`113.8 s` total, `3.82 m/s` peak, `13.4 deg` max tilt)
      - `lap45` (legacy south G6, `tilt00`): `40.3 s` flying lap (`85.3 s` total, `5.10 m/s` peak, `23.1 deg` max tilt)
      - **`lap35` (`--gate6-north --runout-gate 2`, `tilt15`, `--v-max 6.85`):** **`34.9 s` flying lap** (`77.3 s` total, `5.82 m/s` peak, `27.6 deg` max tilt, `1.25 g`, `76 deg/s`)
      - **`lap30` (`--gate6-north --runout-gate 2`, `tilt15`, `--tilt-deg 45 --v-max 12.0`):** **`29.2 s` flying lap** (`64.7 s` total, `6.96 m/s` peak, `38.2 deg` max tilt, `1.37 g`, `103 deg/s`)
      - **`lap25` (`--gate6-north --runout-gate 2`, `tilt15`, `--tilt-deg 58 --c-max-g 2.5 --rate 5.5 --margin 0.10`):** **`24.9 s` flying lap** (`55.1 s` total, `8.16 m/s` peak, `52.2 deg` max tilt, `1.54 g`, `151 deg/s`)

2. **Make an aggressive/faster variant** (relaxing `gen_traj` physical limits — see Section 4.3):

    ```bash
    python3 tools/traj/make_tilt_tables.py \
      --course pq1_walked_frodo_0212 \
      --tilts 10:35:5 \
      --paced fast55 \
      --gen-args "--tilt-deg 55 --c-max-g 2.8 --rate 5.5 --v-max 12.0 --margin 0.10" \
      --drag 0.243 0.243 0
    ```

3. **Optional: generate the `face_gate` yaw twin** (same positions, nose faces active gate):
   Add `--heading face_gate` with the exact same `--course`, `--tilts`, `--paced`, `--gen-args`, and `--drag` flags.
4. **Optional: customize route geometry (`--kf-args`):**
   - Default for new `pq1_walked_frodo_0212` tables is `--approach-m 9t=3.5 --half-loop-m 4.0 --runout-gate 2 --stop-past-m 4.0` (from `course.json`), so new tables automatically fly through Gate 2 and land `4.0 m` past it.
   - To reproduce the legacy stop `2.0 m` past Gate 1 instead, pass `--kf-args "--approach-m 9t=3.5 --half-loop-m 4.0"`.
   - **Never hand-edit a CSV or `tilt_tables.json`:** preflight verifies every table's SHA-256 against `tilt_tables.json` and against the course map and knots hashes.

---

### 4.2 Creating & Validating a New Run YAML (`runs/planned/*.yaml`)

1. **Copy the working baseline:**

    ```bash
    cp runs/planned/ml_gsc_pq1_walked_frodo_0212_tilt00_lap60.yaml \
       runs/planned/ml_gsc_pq1_walked_frodo_0212_tilt15_lap38.yaml
    ```

2. **Update these 4 keys together** (`camera_tilt_planned_deg` and `params.DET_CAMERA_TILT_DEG` must match — `bundle.py` refuses to launch if they differ):

    ```yaml
    drone: gimli                                  # or override at launch with drone:=frodo
    course: pq1_walked_frodo_0212
    camera_tilt_planned_deg: 15                   # MUST match physical mount (nearest 5 deg) and table
    course_se3_table: courses/pq1_walked_frodo_0212/traj_pq1_walked_frodo_0212_yaw_tilt15_lap38.csv
    course_se3_heading: table                     # table (look-ahead, lowest blind gaps) | face_gate
    params:
      DET_CAMERA_TILT_DEG: 15                     # MUST equal camera_tilt_planned_deg
    ```

    To override controller or safety limits for just that run YAML without editing `runs/course.yaml`, add keys at top level of the run YAML (e.g., `max_throttle: 0.70`, `course_se3_tilt_max_deg: 60`, `course_se3_kr: 10.0`, `course_se3_predict_s: 0.05`).

3. **Validate on the laptop before syncing to the drone:**

    ```bash
    python3 tools/ros2/bundle.py --run runs/planned/<your_new_file>.yaml --print
    python3 tools/preflight_day_one.py --laptop --drone gimli --run runs/planned/<your_new_file>.yaml
    ```

    Confirm **`0 FAIL`** (checks course/map/table SHA-256, tilt match, FC dump, and launch keys).

4. **Sync to the Jetson:**

    ```bash
    ./sync-drone.sh gimli push
    ```

    YAML and table changes only need a quick file push; `ros2_ws/build.sh` on the Jetson is only needed if C++ under `native/` or `ros2_ws/` changed.

---

### 4.3 Every Speed & Safety Limit (Where It Lives & How to Relax It Safely)

#### A. Offline Trajectory Generation Limits (`native/control/traj/gen_traj.cpp`, passed via `--gen-args`)

| Flag | Current Default | What It Limits | Safe Progression for Faster Laps |
|---|---:|---|---|
| `--v-max` | `12.0 m/s` *(lowered in paced runs)* | Peak path speed | `5.1` (`lap45`) -> `6.0` -> `7.0` -> `8.5` -> `10+` |
| `--tilt-deg` | `45 deg` | Planned peak tilt (before `--margin`) | `45 deg` -> `55 deg` -> `60 deg` *(match camera tilt up to `15–30 deg`)* |
| `--c-max-g` | `2.0 g` | Planned peak specific thrust | `2.0 g` -> `2.5 g` -> `3.0 g` *(6S quad has ~4–5 g peak)* |
| `--c-min-g` | `0.3 g` | Min specific thrust (drop safety) | Keep `0.3 g` (prevents motor desync / airmode lift in 9t->9b drop) |
| `--rate` | `4.0 rad/s` (`229 deg/s`) | Planned peak body rate | `4.0` -> `5.5 rad/s` (`315 deg/s`) |
| `--margin` | `0.15` (`15%`) | Headroom subtracted from all limits above | `0.15` -> `0.10` once tracking error is proven tight |

#### B. On-Board Flight Controller & Safety Guard Limits

| Parameter | Where It Lives | Current Value | Notes & Safe Relaxation |
|---|---|---:|---|
| `hover_throttle` (`gimli`) | `onboard/autonomy.yaml` | `0.215` *(borrowed)* | **Update to `0.207`** (measured across `0043`–`0046` at `23.2 V`). |
| `max_throttle` | `onboard/autonomy.yaml` / run YAML | `0.55` | `gimli` peaked at `0.253` on `lap45`. Raise to **`0.70–0.80`** when pushing past `2.0 g` / `55 deg` tilt. |
| `course_se3_tilt_max_deg` | `onboard/seqlib/args.py` / run YAML | `50.0 deg` | Feedback tilt cap. Keep **`+10 deg` above `gen_traj --tilt-deg`** (e.g., `60–65 deg` when planning at `50–55 deg`). |
| `Se3Gains::w_max` | `native/control/traj/se3_tracker.hpp` *(C++)* | `300 deg/s` | Raised from `200 deg/s` (2026-12-08) so `lap25` (`151 deg/s` planned FF rate) keeps `~150 deg/s` feedback margin inside Betaflight's `440 deg/s` full stick. *(Rebuild `ros2_ws/build.sh` on board.)* |
| `course_se3_kr` | `onboard/seqlib/args.py` / run YAML | `12.0 rad/s` | Attitude rate gain. Slightly aggressive for `gimli`'s `~70 ms` hardware delay; test **`9.0–10.0`** if corners or ESKF snaps ring. |
| `course_se3_predict_s` | `onboard/seqlib/args.py` / run YAML | `0.030 s` | SITL delay was `30 ms`; `gimli` measured `~65–80 ms`. Test **`0.050–0.060 s`** in hover first before high-G corners. |
| `course_se3_v_cap_factor` | `onboard/seqlib/args.py` | `1.5x` | Automatically scales speed abort cap to `1.5 x table_peak_speed` — **no manual change needed.** |
| `course_corridor_m` | `runs/course.yaml` | `4.0 m` | Cross-track abort boundary. Keep at `4.0 m`. |
| `pad_pitch_max_deg` | `onboard/seqlib/args.py` | `+-10.0 deg` | Pad camera-pitch refusal tolerance from `camera_tilt_planned_deg`. Keep at `+-10 deg` and match YAML tilt to real mount (nearest `5 deg`). |

---

### 4.4 Safe Step-Up Protocol for Faster Laps

1. **When to tilt the camera up:**
   - `lap60`–`lap45` (`<= 23 deg` planned tilt): **`0 deg` or `5 deg` mount** (`0.03–0.33 s` worst GSC gap).
   - `lap35`–unpaced (`25–40 deg` planned tilt): tilt mount up to **`15–25 deg`** so forward cruise pitch keeps upcoming gates centered in the vertical FOV (and verify `gsc_gap` in `tilt_tables.json` after generating).
2. **After every speed step, check these 5 log red flags** (`python3 onboard/pad_run_report.py <run_dir>`):
   - Gate lateral/vertical error creeping past **`0.35 m`** (gate half-width is `0.75 m` minus `0.27 m` prop radius = `0.48 m` physical clearance).
   - Worst real blind gap > **`0.8 s`** or `sig_p > 1.0 m` or any `reloc > 0`.
   - `throttle` approaching `max_throttle` (`> 85%` of cap) or battery sagging below `3.5 V/cell` (`21.0 V` loaded on 6S).
   - Sustained roll/pitch oscillation (`att_err p95 > 8 deg`) or repeated `w_max` clipping in corners.
   - Main-net `det_ms p95 > 40 ms` or frequent OOSM warnings (`> 120 ms`).
