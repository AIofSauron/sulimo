---
description: Generate custom minimum-snap quadcopter racing trajectories and camera-tilt-aware heading plans with blind-gap analysis using Sulimo's C++ trajectory planner.
---

# Tutorial 4: Generating Custom Trajectories

!!! abstract "Tutorial Overview"
    - **Goal:** Generate minimum-snap position tables and camera-tilt-aware heading plans with blind-gap verification using `tools/traj/make_tilt_tables.py`.
    - **Tutorial level:** Intermediate
    - **Estimated time:** ~15 minutes

Sulimo's SE(3) geometric controller tracks precomputed, SHA-256-verified minimum-snap trajectory CSV tables paired with a camera-tilt-aware heading plan. Because the repository ships a compact curated set of reference tables (`courses/`), you can regenerate any camera tilt (`0°–45°`), lap speed, or heading style on demand using `tools/traj/make_tilt_tables.py`.

!!! tip "Building a brand-new track or using your own planner?"
    To design a completely new custom gate layout from scratch (`courses/<my_track>/`) or fly trajectories from an external optimizer (custom CSV), see [Tutorial 5: Building Custom Tracks, Worlds, and Simulation Experiments](custom-tracks-and-sim.md).

---

## How the Trajectory Pipeline Works

```mermaid
flowchart LR
    MAP["courses/&lt;course&gt;/course_map.json + knots.json"] --> KF["1. tools/traj/keyframes.py (Gate shaping &amp; approach knots)"]
    KF --> GEN["2. native/control/traj/gen_traj (C++ min-snap timing &amp; drag scaling)"]
    GEN --> YAW["3. tools/traj/yaw_se3.py (Tilt-aware heading optimization)"]
    YAW --> VIS["4. tools/traj/vis_gaps.py (Predicted blind-gap analysis)"]
    VIS --> MAN["5. CSV tables + tilt_tables.json (SHA-256 manifest)"]
```

1. **`keyframes.py`** converts the course's gate map and spline knots into 3D race keyframes (including approach straightaways such as `--approach-m 9t=3.5` and half-loop clearances such as `--half-loop-m 4.0`).
2. **`gen_traj`** (automatically compiled from `native/control/traj/` with `g++`) solves the minimum-snap trajectory under your speed, tilt, thrust, and rotor-drag bounds (`--v-max`, `--tilt-deg`, `--drag`).
3. **`yaw_se3.py`** optimizes heading (`psi`, `psi_d`, `psi_dd`) for each requested camera mount tilt without changing position or timing, maximizing gate visibility under your detector's field-of-view model (`--objective find` for look-ahead or `--objective face` for gate-facing).
4. **`vis_gaps.py`** predicts the longest blind gap (time with no detectable gate in view) under both `ml_gsc` and `v3` visibility rules.
5. **`make_tilt_tables.py`** writes the CSV table(s), computes SHA-256 hashes, and updates the course's tilt manifest (`traj_loop21_yaw_tilts.json` or `tilt_tables.json`) with exact provenance (`map_sha256`, `knots_sha256`, `made_with`).

---

## Example 1: Regenerating All Base Tilt Tables for PQ1 (`0°–45°`)

```bash
python3 tools/traj/make_tilt_tables.py \
    --course pq1 \
    --drag 0.243 0.243 0.0 \
    --tilts 0:45:5 \
    --jobs 4
```

This writes `courses/pq1/traj_loop21_yaw_tilt00.csv` through `traj_loop21_yaw_tilt45.csv` and updates `courses/pq1/traj_loop21_yaw_tilts.json`.

---

## Example 2: Generating a Custom Paced Table (`--paced`)

Use `--paced NAME` with `--gen-args` to create a slower checkout table or a faster race table without overwriting the base tilt tables:

```bash
# Example A: Gentle 0 deg checkout table (~4.5 m/s cap, ~60 s/lap) on the walked venue course
python3 tools/traj/make_tilt_tables.py \
    --course pq1_walked_frodo_0212 \
    --drag 0.243 0.243 0.0 \
    --tilts 0:0:5 \
    --paced lap60_custom \
    --gen-args "--v-max 4.5"

# Example B: Fast 25 deg race table (55 deg max tilt, 10 m/s cap) on the walked venue course
python3 tools/traj/make_tilt_tables.py \
    --course pq1_walked_frodo_0212 \
    --plant tools/ros2/plant/gollum_plant.yaml \
    --tilts 25:25:5 \
    --paced fast25 \
    --gen-args "--tilt-deg 55 --v-max 10.0"
```

What `--paced` writes:
- `courses/pq1_walked_frodo_0212/traj_pq1_walked_frodo_0212_yaw_tilt25_fast25.csv`
- A new `paced` entry (with SHA-256, duration, arc length, and predicted visibility gaps) and `aliases` entry in `courses/pq1_walked_frodo_0212/tilt_tables.json`.

---

## Example 3: Generating a Face-Gate Heading Twin (`--heading face_gate`)

By default (`--objective find`), `yaw_se3.py` leads corners aggressively to keep upcoming gates in view. To generate a twin table with identical positions and timing whose nose points directly at the gate being flown through:

```bash
python3 tools/traj/make_tilt_tables.py \
    --course pq1 \
    --drag 0.243 0.243 0.0 \
    --tilts 0:0:5 \
    --paced lap60 \
    --gen-args "--v-max 4.5" \
    --heading face_gate
```

Fly the twin by adding `course_se3_heading: face_gate` to your run YAML.

---

## Example 4: Inspecting Coverage, Blind Gaps, and Plotting Tables

Before flying any new table in Gazebo or on hardware, inspect its predicted blind gaps and 3D shape:

```bash
# Plot all tables in a manifest as an interactive HTML chart
python3 tools/traj/plot_tables.py /tmp/tables.html --manifest courses/pq1_walked_frodo_0212/tilt_tables.json

# Check visibility gaps directly on a single table
python3 tools/traj/vis_gaps.py courses/pq1_walked_frodo_0212/traj_pq1_walked_frodo_0212_yaw_tilt25_fast25.csv
```

Look for:
- **Worst valid gap (`gsc` / `v3`):** aim for `<= 0.25–0.60 s` (longer blind stretches increase ESKF drift before tight gates).
- **Peak tilt & throttle margin:** ensure your run YAML's `se3_tilt_max_deg` and `max_throttle` give comfortable headroom above the table's peak demands ([SE(3) limits](../configuration/se3-limits.md)).

---

## Step 5: Wire Into a Run File & Verify Hashes

1. Create a run file (for example `runs/planned/fast25_custom.yaml`) based on `runs/planned/race16_25.yaml` and point `course_se3_table:` to your new CSV.
2. Verify all course hashes and run-file resolution:

```bash
python3 tools/check_fast.py
python3 -s tools/ros2/bundle.py --run runs/planned/fast25_custom.yaml --print
```

3. Fly it in Gazebo first (by creating a scenario YAML under `sim/scenarios/` pointing to your new table) before ever flying it on a real aircraft!

---

## Mapping a Brand-New Physical Course (Gate SLAM)

To generate a completely new `courses/<my_course>/` folder from a hand-carried walk-through of a new venue:

```bash
# Test the SLAM pipeline offline on synthetic data first
python3 tools/scenario.py scenarios/slam_demo.yaml

# On a real venue walk: solve the map and generate the course package
./walk-course <drone> map <run_dir>
./walk-course <drone> course
```

See [Walk the course](../runbooks/walk-the-course.md) and [SLAM how-to](../runbooks/slam-how-to-run.md) for full details.

## Next Steps

- Design a brand-new track from scratch or fly external CSV planners in [Tutorial 5: Building Custom Tracks, Worlds, and Simulation Experiments](custom-tracks-and-sim.md).
- Inspect tracking error and gate clearances on your generated trajectory in [Tutorial 7: Reading and Analyzing Flight Logs](analyzing-flight-logs.md).
