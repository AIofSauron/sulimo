---
description: Build brand-new custom drone racing tracks in Gazebo, fly external CSV trajectory planners, record synthetic vision datasets, and plug custom ROS 2 nodes into Sulimo.
---

# Tutorial 5: Building Custom Tracks, Worlds, and Simulation Experiments

!!! abstract "Tutorial Overview"
    - **Goal:** Create a custom race track package (`courses/<my_track>/`), generate its dynamic Gazebo world, fly external CSV trajectories, and run custom ROS 2 simulation experiments.
    - **Tutorial level:** Intermediate
    - **Estimated time:** ~20 minutes

You do **not** need our competition track, our quadcopters, or even an NVIDIA GPU to use Sulimo as a simulation testbed. This guide shows how to:

1. Pick the right simulator mode for your experiment (fast headless physics, CPU Gazebo, or full GPU Gazebo).
2. Create a **brand-new custom race track** (`courses/<my_track>/`) from scratch and generate trajectories for it.
3. Fly **your own external trajectory planner** (custom CSV tables).
4. Run **open-ended simulator experiments**—plain vs. venue worlds, custom spawn poses, map-mismatch tests, disturbances, dataset recording, and plugging in your own ROS 2 detector, estimator, or controller node.

---

## 1. Choose the Right Simulator Mode

Sulimo ships three closed-loop simulation modes depending on how fast you want to iterate and whether you need camera images:

| Mode | Launch / Scenario Setting | Needs Gazebo? | Needs GPU? | Best For |
|---|---|---|---|---|
| **Topic-level physics + synthetic sightings** | `sim.world: none` (`sim.launch.py`, `--gate-source fake`) | No | No | Fastest iteration on hover, SE(3) control, ESKF tuning, plant changes, and fault injection (`fault:=link_loss:...`) |
| **CPU-only visual Gazebo** | `sim.world: gazebo`, `detector_mode: v3`, `stage: false` | Yes | No | Full vision-in-the-loop races on any Linux/WSL2 machine without CUDA or TensorRT |
| **Full-fidelity GPU Gazebo** | `sim.world: gazebo`, `detector_mode: ml_gsc`, `stage: true` | Yes | Yes (CUDA + TRT) | Sim-to-real parity with TensorRT perception plus rolling shutter, motion blur, and sensor noise |

Inside any mode, you can also choose the flight controller:
- `fc: betaflight` (`lockstep: true` under Gazebo) — runs real Betaflight 4.4.3 SITL firmware in lockstep with the first-principles quadcopter plant.
- `fc: model` — runs `sim_node`'s built-in C++ flight controller model (faster setup; no Betaflight EEPROM required).

---

## 2. Build a Brand-New Custom Race Track from Scratch

Gazebo does **not** use a hand-crafted `.sdf` world file for the gates. Every launch generates the 3D Gazebo world dynamically from a course package under `courses/<my_track>/` (`tools/ros2/gazebo_world.py`).

### Coordinate Convention (World NED)

All course maps and trajectories use **World NED** (North-East-Down, in meters):

- `+x` = **North** (the direction the drone faces on the start pad at yaw `0°`)
- `+y` = **East** (right of the drone on the start pad)
- `+z` = **Down** (so `1.5 m` above the floor is **`-1.5`**)

Gazebo's internal NWU frame (`x` North, `y` West, `z` Up) is converted automatically by `gazebo_world.py` and `gz_pose.py`.

### Step A: Create `courses/my_oval/course_map.json`

Create a folder `courses/my_oval/` and define your gates in race order. Each gate has an opening center (`opening_centre_ned`) and a unit forward normal pointing through the gate (`through_axis_ned`).

Here is a complete, minimal **4-gate oval** (1 lap = 4 gates, plus a finish crossing through gate 1; repeat `lap: 1` if you want a 2-lap race):

```json
{
  "schema_version": 1,
  "course": "my_oval",
  "frame": "world_ned",
  "gates": [
    {
      "gate_id": 0,
      "lap": 0,
      "lap_gate": 1,
      "opening_centre_ned": [8.0, 0.0, -1.5],
      "through_axis_ned": [1.0, 0.0, 0.0]
    },
    {
      "gate_id": 1,
      "lap": 0,
      "lap_gate": 2,
      "opening_centre_ned": [16.0, 8.0, -2.0],
      "through_axis_ned": [0.0, 1.0, 0.0]
    },
    {
      "gate_id": 2,
      "lap": 0,
      "lap_gate": 3,
      "opening_centre_ned": [8.0, 16.0, -2.0],
      "through_axis_ned": [-1.0, 0.0, 0.0]
    },
    {
      "gate_id": 3,
      "lap": 0,
      "lap_gate": 4,
      "opening_centre_ned": [0.0, 8.0, -1.5],
      "through_axis_ned": [0.0, -1.0, 0.0]
    }
  ]
}
```

!!! tip "Stacked or elevated gates"
    In `look:=venue` mode, any gate whose center is more than `3.0 m` above the floor (`d < -3.0`) renders without floor stands (`gate_top.gltf`), or you can add `"mesh": "top"` / `"mesh": "stand"` explicitly to a gate entry. If you use a stacked pair, label the openings `"9t"` and `"9b"` and list `[["9t", "9b"]]` in `course.json` so GSC's stack rules recognize them.

### Step B: Create `courses/my_oval/knots.json`

`knots.json` defines the ordered route through your gates, starting at `spawn` and `hover`, plus optional `via` shaping waypoints between gates so the spline clears tight turns cleanly:

```json
{
  "frame": "world_ned",
  "course": "my_oval",
  "knots": [
    {"name": "spawn", "pos_ned": [0.0, 0.0, 0.0]},
    {"name": "hover", "pos_ned": [0.0, 0.0, -1.5], "tangent_ned": [1.0, 0.0, 0.0]},
    {"name": "gate_0", "gate_id": 0, "lap": 0, "lap_gate": 1, "pos_ned": [8.0, 0.0, -1.5], "tangent_ned": [1.0, 0.0, 0.0]},
    {"name": "via_1_2", "pos_ned": [15.0, 1.0, -1.8]},
    {"name": "gate_1", "gate_id": 1, "lap": 0, "lap_gate": 2, "pos_ned": [16.0, 8.0, -2.0], "tangent_ned": [0.0, 1.0, 0.0]},
    {"name": "via_2_3", "pos_ned": [15.0, 15.0, -2.0]},
    {"name": "gate_2", "gate_id": 2, "lap": 0, "lap_gate": 3, "pos_ned": [8.0, 16.0, -2.0], "tangent_ned": [-1.0, 0.0, 0.0]},
    {"name": "via_3_4", "pos_ned": [1.0, 15.0, -1.8]},
    {"name": "gate_3", "gate_id": 3, "lap": 0, "lap_gate": 4, "pos_ned": [0.0, 8.0, -1.5], "tangent_ned": [0.0, -1.0, 0.0]},
    {"name": "via_4_1", "pos_ned": [0.0, 1.0, -1.5]},
    {"name": "gate_0_finish", "gate_id": 0, "lap": 1, "lap_gate": 1, "pos_ned": [8.0, 0.0, -1.5], "tangent_ned": [1.0, 0.0, 0.0]}
  ]
}
```

### Step C: Write `courses/my_oval/course.json` with Verified SHA-256 Hashes

Every course package locks its map and knots by SHA-256 so the estimator, Gazebo world, and trajectory planner can never silently disagree. Generate `courses/my_oval/course.json` automatically with this one-liner:

```bash
python3 - <<'PY'
import hashlib, json, pathlib

course = "my_oval"
root = pathlib.Path("courses") / course
def h(p): return hashlib.sha256(p.read_bytes()).hexdigest()

m_path = root / "course_map.json"
k_path = root / "knots.json"
gates = [g for g in json.loads(m_path.read_text())["gates"] if g["lap"] == 0]

doc = {
    "name": course,
    "based_on": None,
    "what": "Custom 4-gate oval test track",
    "map": {"file": f"courses/{course}/course_map.json", "sha256": h(m_path)},
    "fusion_maps": {
        "measured": {"file": f"courses/{course}/course_map.json", "sha256": h(m_path)}
    },
    "knots": {
        "nominal": {"file": f"courses/{course}/knots.json", "sha256": h(k_path)}
    },
    "tables": f"courses/{course}/tilt_tables.json",
    "keyframes_args": "",
    "openings": [str(g["lap_gate"]) for g in gates],
    "stacks": [],
    "init_gate": str(gates[0]["lap_gate"]),
}
(root / "course.json").write_text(json.dumps(doc, indent=1) + "\n")
print("Wrote", root / "course.json")
PY
```

*(Setting `"keyframes_args": ""` disables the PQ1-specific `9t` approach/half-loop defaults when planning your custom track.)*

### Step D: Generate Trajectories & Tilt Manifest for Your New Track

Run `make_tilt_tables.py` pointing at your new course:

```bash
# 1. Generate base tilt tables (0 deg and 25 deg camera mounts)
python3 tools/traj/make_tilt_tables.py \
    --course my_oval \
    --plant tools/ros2/plant/gollum_plant.yaml \
    --tilts 0:25:25 \
    --kf-args "" \
    --gen-args "--v-max 8.0 --tilt-deg 45" \
    --jobs 2

# 2. Optional: also add a gentle 0 deg checkout pace
python3 tools/traj/make_tilt_tables.py \
    --course my_oval \
    --plant tools/ros2/plant/gollum_plant.yaml \
    --tilts 0:0:5 \
    --kf-args "" \
    --paced gentle \
    --gen-args "--v-max 4.5"

# 3. Verify all course and table SHA-256 hashes
python3 tools/check_fast.py
```

### Step E: Fly Your Custom Track in Gazebo

Create `sim/scenarios/my_oval_cpu.yaml` (using `look: plain` so there is no fixed 45 m venue backdrop sphere clipping large custom tracks):

```yaml
kind: sim
description: Custom 4-gate oval track on CPU-only Gazebo + Betaflight lockstep
drone: gollum
profile: course
args:
  - --course
  - my_oval
  - --fake-camera-real
  - --camera-fps
  - "30"
  - --camera-pitch
  - file
  - --min-free-gb
  - "0"
  - --native-cuda
  - allow
  - --cam-dt-ms
  - "-11"
  - --course-se3-table
  - courses/my_oval/traj_my_oval_yaw_tilt00_gentle.csv
  - --camera-tilt-planned-deg
  - "0"
  - --pad-max-reproj-px
  - "2.5"
params:
  DET_CALIB: 1
  DET_CAMERA_TILT_DEG: 0.0
sim:
  world: gazebo
  fc: betaflight
  lockstep: true
  sitl_config: gollum_lockstep_rate
  rtf: 0.5
  stage: false
  look: plain
  plant_file: tools/ros2/plant/gollum_plant.yaml
  launch:
    detector_mode: v3
    v3_cuda: "false"
    frame_deadline_ms: "0"
    gui: "true"
score: [gates, track, freeze, seq_check, esterr]
timeout_s: 600
expect:
  exit_code: 0
  phases: [TAKEOFF, HOVER, COURSE, LAND]
  land_reason: stop reached
  checks: [seq_check]
  max: {strikes: 0, gates_outside: 0}
```

Run it:

```bash
python3 tools/scenario.py sim/scenarios/my_oval_cpu.yaml
```

---

## 3. Bring Your Own External Trajectory Planner (CSV Format)

You do not have to use `gen_traj` if you want to test trajectories from your own optimizer (time-optimal MPC, reinforcement learning, polynomial splines, etc.). The C++ SE(3) tracker (`native/control/traj/ref_table.hpp`) reads a plain comma-separated CSV sampled at uniform `dt` (typically `0.01 s` = `100 Hz`) with these exact 20 header columns in **World NED**:

```text
t,s,pn,pe,pd,vn,ve,vd,an,ae,ad,jn,je,jd,sn,se,sd,psi,psi_d,psi_dd
```

| Columns | Meaning | Units |
|---|---|---|
| `t`, `s` | Time from start of `COURSE`, cumulative arc length | `s`, `m` |
| `pn, pe, pd` | Position (North, East, Down) | `m` |
| `vn, ve, vd` | Velocity | `m/s` |
| `an, ae, ad` | Acceleration | `m/s²` |
| `jn, je, jd` | Jerk (used for angular-rate feedforward) | `m/s³` |
| `sn, se, sd` | Snap (optional; `0` is valid if unused) | `m/s⁴` |
| `psi, psi_d, psi_dd` | Heading (yaw from North toward East), yaw rate, yaw accel | `rad`, `rad/s`, `rad/s²` |

To fly an externally generated CSV cleanly through `course.py`'s integrity check, place it inside `courses/<course>/`, compute its SHA-256, and add an entry under `"paced"` and `"aliases"` in `courses/<course>/tilt_tables.json` recording the course's `map_sha256` and `knots_sha256`. Then verify with `python3 tools/check_fast.py`. For the complete 20-column and 28-column full-attitude CSV contract, using `gen_traj --reatt`, a ready-to-run manifest registration script, and the full 5-gate preflight validation checklist, see [Tutorial 4: Creating, Simulating, and Validating Trajectories](custom-trajectories.md).

---

## 4. Open-Ended Simulator Experiments

Every `gazebo.launch.py` argument can be set under `sim.launch:` in a scenario YAML or passed directly to `ros2 launch aigp_nodes gazebo.launch.py`.

### Plain World vs. Venue World (`look`)

- **`look: plain`** — Bright, shadowless red gate boxes on an open 200 m × 200 m floor. Best for large custom tracks, quick visual debugging, and CPU-only runs.
- **`look: venue`** — Photometrically calibrated PBR gate meshes, directional ceiling + fill lighting, black rubber floor, and a 45 m venue panorama sphere. Best for sim-to-real vision evaluation.

### Testing Imperfect Maps & SLAM Drift (`world_map`)

Want to test how well your controller and ESKF survive a noisy or shifted gate map? Set `world_map:` to the **true** gate map (used by Gazebo rendering and strike checks) while `--course` holds the **believed** map (used by the estimator and trajectory):

```yaml
sim:
  world_map: courses/my_oval/course_map_shifted.json
```

### Changing Spawn Offset, Noise Seeds, Exposure, and Disturbances

Add any of these under `sim.launch:` in your scenario YAML:

| Key | Example | Effect |
|---|---|---|
| `start_ned` | `"0.2,-0.15,0.0"` | Offset the drone's initial spawn position on the pad (NED meters) |
| `start_yaw_deg` | `"8.0"` | Offset initial spawn heading in degrees |
| `seed` | `"42"` | Deterministic RNG seed for IMU noise, gyro bias walk, and disturbances |
| `disturbance` | `"pq1_0185_fit"` | Apply a named wind/gust disturbance set from `tools/ros2/plant/gollum.yaml` (`fc: model`) |
| `stage_exposure_ms` | `"12.0"` | Increase motion-blur exposure time when `stage: true` (GPU camera stage) |
| `stage_readout_ms` | `"9.8"` | Adjust rolling-shutter readout duration when `stage: true` |
| `stage_seed` | `"7"` | RNG seed for sensor shot/read noise when `stage: true` |
| `rtf` *(under `sim:`)* | `"0.25"` or `"1.0"` | Slow down or speed up lockstep simulation clock relative to wall time |
| `gui` | `"true"` | Open the interactive Gazebo Harmonic 3D window |

### Recording Labeled Synthetic Vision Datasets from Gazebo

Use Gazebo as a synthetic data generator for training your own gate detector! Set `record_dir:` (and optionally `record_tap: "true"` for post-resize detector frames) under `sim.launch:`:

```yaml
sim:
  launch:
    record_dir: /tmp/my_oval_frames
    record_tap: "false"
```

Every relayed camera frame is written as a timestamped PNG alongside `truth_0001_auto.csv` (exact 6-DoF ground-truth pose at 50–250 Hz), giving you exact gate corner projections for supervised training.

### Fast Non-Gazebo Hover, Fault Injection, and Batch Sweeps

When you don't need camera rendering—for example, testing a new Betaflight PID tune, hover throttle, or safety failsafe—use `sim.world: none` (see `sim/scenarios/hover_sim_rate.yaml`):

```bash
# Dry-run: print exact commands without launching anything
python3 tools/scenario.py sim/scenarios/hover_sim_rate.yaml --dry-run

# Run a 10-trial Monte Carlo batch into a custom output directory
python3 tools/scenario.py sim/scenarios/course_gazebo_v3_cpu.yaml --repeat 10 --out /tmp/my_sweep
```

For link-loss or stall failsafe testing with `sim.launch.py` (`fc:=model`), pass `fault:=link_loss:HOVER:2.0:3.0` (injects a 3 s link dropout 2 s into `HOVER`).

---

## 5. Plugging In Your Own ROS 2 Detector, Estimator, or Controller

Because Sulimo runs as a standard ROS 2 Humble node graph, you can swap out individual subsystems for your own C++ or Python research nodes without modifying the simulator:

| Topic | Message Type (`aigp_msgs`) | Producer → Consumer | What You Can Swap |
|---|---|---|---|
| `/sim/camera/image_raw` | `sensor_msgs/msg/Image` *(with `image:=bridge`)* | Gazebo → Detector | Plug in a custom vision/DL detector publishing `/vision/sightings` |
| `/vision/sightings` | `aigp_msgs/msg/SightingFrame` | Detector → `estimator_node` | Feed detections from your own camera pipeline or synthetic generator |
| `/fc/imu` | `aigp_msgs/msg/ImuSample` | `sim_node` / `fc_link_node` → `estimator_node` | Feed IMU into your own VIO / factor-graph estimator |
| `/est/state` | `aigp_msgs/msg/EstState` | `estimator_node` → `guidance_node` | Test your own state estimator (or pass `override:=estimator.state_source=truth` to isolate the controller with ground-truth state!) |
| `/cmd/sticks` | `aigp_msgs/msg/StickCmd` | `guidance_node` → `sim_node` / `fc_link_node` | Swap in your own MPC, RL policy, or trajectory tracker driving Betaflight RATE sticks |
| `/sim/truth` | `aigp_msgs/msg/TruthState` | `sim_node` → Scorers & `gz_pose.py` | Ground-truth 6-DoF pose, velocity, and attitude for online evaluation |

!!! tip "Isolating a custom controller with ground-truth state"
    To test a new trajectory or controller without estimator noise, add `override:=estimator.state_source=truth` (allowed only on simulator/fake bundles). `estimator_node` will forward `/sim/truth` straight onto `/est/state`.

---

## Next Steps

- Model your own custom quadcopter frame (5", 7", 10", etc.) in [Tutorial 2: Adding a New Drone](add-and-tune-drone.md).
- Inspect every parameter layer and safe override pattern in [Tutorial 3: Changing Parameters](changing-parameters.md).
- Plot your custom run's 3D tracking error and gate clearances in [Tutorial 7: Reading and Analyzing Flight Logs](analyzing-flight-logs.md).
