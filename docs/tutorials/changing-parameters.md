---
description: Learn Sulimo's 4-layer zero-environment-variable configuration system to safely tune SE(3) controller limits, ESKF parameters, gate detectors, and ROS 2 node settings.
---

# Tutorial 3: Changing Drone, Controller, and Trajectory Parameters

!!! abstract "Tutorial Overview"
    - **Goal:** Override airframe, SE(3) controller, ESKF, detector, and ROS 2 node settings cleanly across Sulimo's 4-layer zero-environment-variable configuration system.
    - **Tutorial level:** Intermediate
    - **Estimated time:** ~10 minutes

Sulimo uses a strict, deterministic configuration system with **zero environment variables**. Every value that flies is traceable to an exact file or CLI flag in `resolved_run.json`. This tutorial explains the four configuration layers and walks through concrete examples of changing airframe, controller, detector, estimator, and trajectory settings.

---

## The 4 Configuration Layers (Lowest to Highest Precedence)

```mermaid
flowchart TB
    L0["Layer 0: Code Defaults (seqlib/args.py & flight_client/params.yaml)"] --> L1["Layer 1: Airframe Config (onboard/autonomy.yaml -> defaults + drones.&lt;drone&gt;)"]
    L1 --> L2["Layer 2: Flight Profile (runs/course.yaml, runs/gazebo_se3.yaml, runs/course_0185.yaml)"]
    L2 --> L3["Layer 3: Planned Run File (runs/planned/&lt;name&gt;.yaml) or Scenario YAML"]
    L3 --> L4["Layer 4: Command-Line Overrides (drone:=..., override:=node.param=val, fly:=true)"]
```

- **Where machine-specific paths live:** `local.yaml` (gitignored; `ros_ws`, `flightlogs`, `betaflight_lockstep`). Never affects flight behavior.
- **Where low-level detector & ESKF constants live:** `flight_client/params.yaml` (overridden per run under a YAML's `params:` mapping). See [params.yaml reference](../configuration/params-reference.md).
- **Where airframe-specific calibration lives:** `onboard/autonomy.yaml` and `calibration/<drone>/camera_intrinsics.json`. See [autonomy.yaml reference](../configuration/autonomy-reference.md).
- **Where ROS 2 node-level knobs live:** `node_params:` inside a `runs/planned/*.yaml` file, or `override:=<node>.<param>=<value>` on the CLI. See [Nodes reference](../reference/nodes.md).

---

## Example 1: Changing Airframe Settings (`onboard/autonomy.yaml`)

Suppose you swapped propellers on `<drone>` and measured a new hover throttle of `0.224` at `23.2 V`.

1. Edit `onboard/autonomy.yaml` under `drones.<drone>:`:
   ```yaml
   drones:
     gimli:
       accel_scale: [0.99900, 0.99603, 0.99580]
       sigma_wb0: 0.001
       hover_throttle: 0.224
       hover_v_ref: 23.2
   ```
2. Regenerate `docs/configuration/autonomy-reference.md` so `tools/gen_docs.py --check` stays green:
   ```bash
   python3 tools/gen_docs.py
   ```
3. Verify the change reached the resolved bundle:
   ```bash
   python3 -s tools/ros2/bundle.py --run runs/planned/race16_25.yaml --set drone=gimli --print | grep hover_throttle
   ```

---

## Example 2: Tuning SE(3) Controller Limits & Gains

SE(3) safety limits and controller tuning keys (`se3_tilt_max_deg`, `tilt_kill_deg`, `max_throttle`, `course_se3_table`, `course_se3_heading`, etc.) belong in your planned run file under `runs/planned/` (or in a scenario YAML's `args:` list for simulation).

For example, open `runs/planned/race16_25.yaml` to see how a competition profile overrides `runs/course.yaml`:

```yaml
drone: gimli
profile: course
course: pq1_walked_frodo_0212
course_se3_table: courses/pq1_walked_frodo_0212/traj_pq1_walked_frodo_0212_yaw_tilt25_race16.csv
camera_tilt_planned_deg: 25
max_throttle: 0.85
params:
  DET_CAMERA_TILT_DEG: 25
```

### Important Safety Pairings

- **Camera tilt pairing:** `camera_tilt_planned_deg`, `params.DET_CAMERA_TILT_DEG`, and the tilt of `course_se3_table` **must agree**—startup refuses any mismatch!
- **Heading mode:** Add `course_se3_heading: face_gate` to fly a table's face-gate twin (if present in the course's tilt manifest) instead of the default `table` look-ahead heading.
- **SE(3) limits reference:** See [SE(3) limits](../configuration/se3-limits.md) and [What to turn](../configuration/tuning.md) for safe bounds on tilt caps, throttle ceilings, and attitude gains.

---

## Example 3: Overriding `flight_client/params.yaml` Keys

You can change any ESKF or detector parameter in two ways:

1. **For a single run file or simulation scenario** (recommended for experiments): add it under `params:`:
   ```yaml
   params:
     LOC_MAX_RANGE_M: 18.0
     DET_V3_T_VER_RING_RED_REL: 0.26
     ESKF15_LEVEL_FC_SIGMA_DEG: 10.0
   ```
   *(Note: `LOC_MAX_RANGE_M` above `18.0` is rejected by startup guards on course runs.)*

2. **Globally across the stack:** edit `flight_client/params.yaml`, then regenerate the parameter reference and verify:
   ```bash
   python3 tools/gen_docs.py
   python3 tools/check_fast.py
   ```

---

## Example 4: One-Off ROS 2 Node Parameter Overrides (`override:=`)

To tweak a ROS 2 node parameter for a single test without editing a YAML file, pass `override:=<node>.<param>=<value>` on the launch command line or in `bundle.py`:

```bash
# Preview the override and confirm its provenance before launching
python3 -s tools/ros2/bundle.py \
    --run runs/planned/ml_gsc_course_tilt00_lap60.yaml \
    --set probe=false \
    --override gsc.gsc_max_hz=20 \
    --print
```

The `overrides:` section in the output explicitly lists every key that differed from the run file along with its previous value and source:

```text
overrides:
  launch.probe = false   (was true <- runs/planned/ml_gsc_course_tilt00_lap60.yaml)
  node_params.gsc.gsc_max_hz = 20.0   (was ... <- ...)
```

On the drone or in Gazebo, pass the same syntax directly to `ros2 launch`:

```bash
ros2 launch aigp_nodes drone.launch.py \
    run:=runs/planned/ml_gsc_course_tilt00_lap60.yaml \
    drone:=gimli \
    override:=gsc.gsc_max_hz=20
```

!!! warning "No duplicate ownership"
    If a setting is controlled by a launch argument (such as `gsc_policy:=owner`), you cannot set it simultaneously in `node_params.gsc.gsc_policy`—Sulimo refuses ambiguous configurations at startup (`tools/ros2/test_run_file.py`).

---

## Example 5: Re-Running a Past Flight Exactly (`resolved_run.json`)

Every launch writes a cryptographic `resolved_run.json` inside the flight log directory recording every resolved parameter, launch argument, and course/table SHA-256. You can relaunch that exact configuration later:

```bash
ros2 launch aigp_nodes drone.launch.py run:=/path/to/0015_auto/resolved_run.json
```

For safety, `fly:=true` is **never** inherited from a recorded `resolved_run.json`—re-launching from a record is always a props-off dry run unless you explicitly type `fly:=true`.

---

## Verification Checklist After Editing Parameters

```bash
python3 tools/gen_docs.py          # if flight_client/params.yaml or onboard/autonomy.yaml changed
python3 tools/check_fast.py        # verifies hashes, no-env invariant, and generated docs
python3 -m pytest -q tools/ros2/test_run_file.py
```

## Next Steps

- Generate faster or slower minimum-snap trajectory tables in [Tutorial 4: Generating Custom Trajectories](custom-trajectories.md).
- Review every SE(3) controller bound and its empirical basis in [Limits on the SE(3) Course Law](../configuration/se3-limits.md) and [What to Turn](../configuration/tuning.md).
