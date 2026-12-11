# What to turn

The knobs that change how the full stack flies, grouped by what they do, with the value the
simulator flies (`runs/gazebo_se3.yaml` over `autonomy.yaml`; `--print-config` shows any run's).
The complete lists are generated: [`autonomy.yaml`](autonomy-reference.md),
[`params.yaml`](params-reference.md) (160 keys), and every option in `onboard/seqlib/args.py`
(`--help`). Every limit on se3 and its basis is in [se3 limits](se3-limits.md).

How to set one: a key in a profile (`runs/<profile>.yaml`), a `params:` entry for a `params.yaml`
key, or the option on the command line (a scenario's `args: [--course-se3-k-yaw, "2"]`). The layers are
[here](layers.md).

## The reference: how fast the course is

Offline, in `native/control/traj/gen_traj` (see [se3 limits §1](se3-limits.md)). The table flown is
`course_se3_table` (`courses/pq1/traj_loop21_yaw.csv`: 61 s for both laps, peak 8 m/s). Speed
comes from the planner's tilt limit (45 deg, binding) and its 15 % margin, not from anything in
flight.

### The heading table's gaps

The run file's table (`camera_tilt_planned_deg` picks one of `courses/pq1/traj_loop21_yaw_tiltNN.csv`) decides where the
camera looks, and so how long the drone goes with no gate it can find: the score is the worst gap between valid (accepted and
correct) updates of any gate, up to the last gate pass, bar 0.25 s. `tools/traj/vis_gaps.py TABLE --tilt-deg T` predicts it
offline in seconds: at every frame, the attitude se3 flies there (the table's acceleration and heading), the camera at the planned
tilt, and a gate counts when the detector's own geometric rule finds it (`onboard/seqlib/geometry.py`: `gsc_findable` for ml_gsc,
one bar of the ring 4 deg inside the picture; `v2_fittable` for V3). On the Gazebo runs of 2026-11-20 (V3) it put the worst gap at
the same place and length as measured: 2.20 s predicted, 2.12-2.21 s measured at 25 deg; 1.77 / 1.70-1.82 s at 15 deg
(`sim/tools/valid_gaps.py` scores a run: accepted rows within 5 deg and 15 % of the truth). It models no detector failure, no
tracking error and no occlusion.

What the tables are since 2026-11-22 (`tools/traj/make_tilt_tables.py`'s KF_ARGS and YAW_ARGS):

- **The heading is planned for what the detector can find** (`yaw_se3.py --objective find`): a dynamic program over heading and
  the time since the last findable frame, so one long gap costs more than several short ones, each heading robust to 6 deg of
  nose lag. The old objective (`view`) wanted whole rings inside wide margins and penalised cut rings, so it turned the nose
  away from a gate it could still find (gate 1 after 10, 9t in the climb).
- **The run-in to 9t is straight and level for its last 3.5 m** (`keyframes.py --approach-m 9t=3.5`). It climbed 2.7 m in a
  hook in its last 4 m, under the gate: no heading at all kept a gate in the picture there (1.9 s at 25 deg).
- **The half loop's knot is 4 m past 9t** (`--half-loop-m 4.0`, 2026-12-07). It was 3 m from 2026-11-22:
  PQ1's drawn track boundary is at N -21.3 and the planner kept 1 m inside it (N -20.3); the final's wall is 20 ft (6.10 m) back, which 4 m clears by 1.83 m after a 0.27 m prop
  radius. Worth 2.2 s a lap at lap60 and 1.7 s at lap45 (the unpaced tables lose 0.35 s a lap), not by flying the loop faster (it gets slower) but because a tight
  loop makes min-snap crawl at 1.25 m/s and `scale_to_limits` scales the whole table by one factor off the peak. Coverage at
  tilt 0 is unchanged, tilt 10 costs 0.33 s, tilt 20 improves ([decision log](../history/decisions.md#2026-12-07)).

Predicted worst gap (ml_gsc's rule) before and after the 2026-11-22 change (the half loop at 3 m, not today's tables), by planned tilt: 0 deg 1.30 -> 0.47 s, 10 deg 1.80 -> 0.93, 15 deg 1.77 ->
1.20, 20 deg 2.87 -> 1.33, 25 deg 2.40 -> 1.27 (gaps over 0.25 s 11 -> 7), 30 deg 4.50 -> 2.00, 45 deg 26.2 -> 3.6; the last
gate 0.15 s later (63.55 s), peak 7.4 m/s (7.1). The rest is geometry the heading cannot fix: within ~3 m of the stack nothing
fits in the picture, and at 25 deg up a level camera sees nothing below its own height. Gazebo, ml_gsc on TensorRT, camera
stage at 10 ms, 25 deg, 3 runs each (2026-11-22): worst gap 2.13-2.23 s -> 1.38-1.40 s, gaps over 0.25 s 7 -> 2 (both the 9t
pass, one a lap), every run 23/23 inside, least margin +0.36..+0.40 -> +0.37..+0.42 m, near-gate estimate p95 0.10-0.12 ->
0.09-0.10 m, wrong accepted rows 198-205 -> 191-200 (over 10 deg 57-68 -> 63-70, most of them 9t's out-of-frame views after its
pass, as before). Simulator only and provisional: its dynamics are extrapolated at speed. The manifest
(`traj_loop21_yaw_tilts.json`) carries each table's prediction. The 2026-11-21 tables: `make_tilt_tables.py --kf-args ""
--via-edit --yaw-args "--objective view"`, byte for byte.

**A paced table** (2026-12-05, `make_tilt_tables.py --paced NAME --gen-args "--v-max V"`): the same keyframes timed by gen_traj under
a speed ceiling instead of the tilt limit, so the whole table is the fast one slowed alike, and its heading planned again for its
tilt at that pace (at 3.8 m/s the drone pitches 11 deg at most, not 38, so a level camera points where the fast plan did not).
It is written beside the per-tilt tables as `traj_loop21_yaw_tiltNN_NAME.csv` and added to the manifest only (`aliases`: the
loader pairs it with its tilt; `paced`: its sha256, `made_with` command, coverage and gaps); a full regeneration keeps it. There are
`lap45` and `lap60` at tilts 0-25. The slower `lap75`, `lap90`, `lap105` and `lap210` (`--v-max 3.5`, `3.0`, `2.5`, `1.27`) were pruned on 2026-12-08, 230 MB: they are at the tag `archive/pq2-full-research`, and `--paced NAME --gen-args "--v-max V"` makes one again. `traj_loop21_yaw_tilt00_lap60.csv` is day one's first autonomous run (`runs/planned/ml_gsc_course_tilt00_lap60.yaml`, Neel
2026-12-05: camera 0 deg, about a minute a lap): `--v-max 4.5`, 57.0 s a lap, 120.7 s in all, peak 3.8 m/s, mean 2.4 m/s, predicted
worst gap 0.13 s with none over 0.25 s (the fast tilt-0 table: 0.63 s, 4 over). In Gazebo (`sim/scenarios/course_gazebo_tilt00_lap60.yaml`,
ml_gsc, camera stage at 10 ms, 4 clean runs, 2026-12-05, the 3 m half loop) the measured worst gap is 0.42-0.62 s, two a run over 0.25 s, both in the
turn from gate 10 back to gate 1: the prediction models no detector miss there. On the 4 m half loop (one run, 2 ms exposure,
2026-12-07) it is 0.59 s, again two over 0.25 s in the same turn, one a lap.

## The tracker: how closely se3 follows it

| Knob | Sim value | What it does |
|---|---|---|
| `--course-se3-kp`, `-kv`, `-ki` | 10/10/12, 6/6/7, 0.5/0.5/1 | position, velocity and integral gains (N, E, D). Tuned 2026-11-11 (4/4/6, 3/3/4 before) |
| `--course-se3-kr`, `--course-se3-k-yaw` | 12, 1 | attitude error to body rate (6 before); heading error to yaw rate |
| `att_source` | `eskf` | whose roll and pitch se3 flies on. Betaflight's (`fc`) run 2-4 deg off on the course |
| `--course-se3-throttle` | `fc` | thrust to stick through Betaflight's own throttle path, read from the dump (`square`: the plain square map) |
| `--course-se3-ff-lead-s` | 0.05 (RATE) | how far ahead of the errors the feedforward is taken: Betaflight's attitude lag |
| `--course-se3-ff-lead-yaw-s`, `-thrust-s` | 0.15, 0.10 | the same for the heading and the collective |
| `--course-se3-drag` | 0.243, 0.243, 0 /s | the rotor drag fed forward (Neel's fit) |
| `--course-se3-predict-s` | 0.03 | compensates the command's delay: the state carried that far forward, tracked against the reference that far ahead. It is what keeps the gains above stable: without it kR 14 oscillates |
| `--course-se3-tilt-max-deg` | 50 | caps the commanded tilt |

## The FC: how commands become motion

| Knob | Sim value | What it does |
|---|---|---|
| `fc_mode` | `acro` | RATE: sticks are body rates through Gollum's rate curve (55/75, 55/75, 57/70) |
| `max_throttle`, `idle_throttle` | 0.55, 0.06 | the throttle range sent |
| `thr_slew` | 0.3 /s | the throttle's rate limit (binds 0.3 % of the time on se3) |
| `hover_throttle` | 0.215 (Gollum, measured) | the throttle map's anchor: thrust g at this throttle |
| Betaflight's own PIDs and rates | `/root/bf_sitl/gollum_dshot_rate` | Gollum's FC dump with ANGLE removed (`sitl_setup.py --rate`) |

## Vision and the estimate

| Knob | Sim value | What it does |
|---|---|---|
| `gate_detector` | `V3` | the detector preset (`flight_client/detector_presets.py`) |
| `gate_upright` | `level` | the upright check on the attitude at capture (`body` drops gates past ~27 deg of tilt) |
| `DET_CAMERA_TILT_DEG` (`params:`) | null: the file's, -2.2 deg | the camera mount's tilt; Gazebo's camera follows it (`world_check.py`) |
| `camera_pitch` | `file` | `pad`: measured on the pad at every start |
| `gate_tap_width` | 960 | the detector's picture width |
| `DET_V2_BEARING_NO_NORMAL` (`params:`) | false (code default); **true in `runs/course.yaml`** (Neel 2026-12-06) | a v2 / main-net fit whose range is refused publishes its bearing without a normal (Fix 1, [decision log](../history/decisions.md) 2026-12-06) |
| `gate_map_bearing_range_ratio` | 0 = off (code default); **1.5 in `runs/course.yaml`** (Neel 2026-12-06) | a bearing is not matched to a gate whose distance along the ray its PnP length disagrees with by more than this factor (Fix 1) |
| `DET_NET_BORDER_PX` (`params:`) | 0 = off, everywhere | a main-net corner within this many tap px of the border is not admitted into the fit (Fix 2: kept off, decision log 2026-12-06) |
| `params.yaml` `LOC_*`, `MAP_*`, `ESKF_*` | defaults | the fusion's gates and the filter's noise: [params reference](params-reference.md). `LOC_MAX_RANGE_M` never above 18 m (owner's rule) |

## The sequence: the time before the course

| Knob | Sim value | What it does |
|---|---|---|
| `hover_alt` | 1.39 m | the hover height; the table starts there |
| `hover_s` | 4.0 s | the hold at hover before COURSE (about 4 of the 11 s from liftoff to COURSE) |
| `takeoff_timeout_s` | 4.0 s | the climb's limit |
| `max_tilt_deg` | 60 | the tilt kill |
| `course_corridor_m` | 4.0 m | lands when this far off the path |

## The simulator only

| Knob | Default | What it does |
|---|---|---|
| a scenario's `sim.lockstep` (`lockstep:=`) | true | the SITL's lockstep build: `sim_node` is the graph's clock and the FC link ([Timing](../architecture/timing.md)); false: the real-time SITL |
| a scenario's `sim.rtf` (`--sim-rtf`) | 0.5 | the most the lockstep clock runs, x real time (slower when the host is busy) |
| detector `hold_s` | 0.10 under lockstep | sightings held to capture + this in sim time: the board's latency, not the laptop's |
| `sim_node` `stick_delay_s` | 0.010 under lockstep | the radio link's delay the SITL lacks: sticks reach the FC 37 ms after the stack (0185: 40) |
| a scenario's `sim.stage` | true | the camera stage (rolling shutter, exposure, sensor) on the GPU |
| `stage_queue:=` (a scenario's `sim.launch`) | 1 | pictures the stage holds while busy; 1 = the newest only ([Timing](../architecture/timing.md)) |
| `look:=` | `venue` | Neel's venue visuals (`plain`: red boxes) |
| `plant_file:=` | `tools/ros2/plant/gollum_plant.yaml` | Brian's first-principles plant |
| `sim.real_time_factor` | 1 | must be 1 with `fc:=betaflight` (the launch refuses less) |
