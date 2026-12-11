# Course mapping (SLAM)

The course map can be built without a survey. `tools/slam/gate_slam.py` solves every gate's position and the way through it from
what a run logs: the FC's raw IMU, its attitude and baro, and the detector's gate sightings. It is a batch solve on the laptop after
the run, not a live filter. A front end dead-reckons on the IMU and matches each sighting to a landmark by where it lands; a sparse
least squares then solves the whole path and every gate together, three times, re-matching the sightings between passes. No course
map is read until the result is scored, unless one is given as a prior ([below](#a-course-map-as-a-prior-off-by-default)). It runs
on a hand-carried walk ([Walk the course](../runbooks/walk-the-course.md)), on a
flight's log (0185), on a synthetic walk and on a simulator flight. The commands are in
[How to run the course mapping](../runbooks/slam-how-to-run.md); this page is what the solve does, and why.

!!! note "What has been checked, and what has not"
    - **Flight 0185's real sightings** (2026-09-22): 11 of 11 gates, 0.099 m plan rms against the PQ1 survey, rigid fit, since
      2026-12-06, when a stack became one frame by default ([below](#worked-example-flight-0185)); 0.111 m with 9t and 9b solved
      apart (`--free-stacks`), as measured from 2026-11-18 (stand heights no longer assumed) to 2026-12-05.
    - **Synthetic walks**: 1.5-2.4 cm on PQ1, 0.6-2.4 cm on ten other courses (2026-11-28, `diagnostics/2026-11-28_slam_tracks/`).
      Rendered corners have no glare, blur or detector error.
    - **A fast flight does not map**: a simulated se3 flight at up to 8 m/s gave 22 landmarks for 11 gates and 3.4 m (2026-11-11).
    - **No real walk has been solved** (as of 2026-12-05).

## Where it lives

| File | Role |
|---|---|
| `tools/slam/gate_slam.py` | the solver: the loaders, `usable`, `Imu`, `frontend`, `Problem`, `run`, `to_map`, `score` |
| `tools/slam/camera_measure.py` | a walk's sightings re-solved from their corner pixels through the drone's own camera file |
| `tools/slam/slam_run.py` | the same solve with everything it did logged into one folder (the one to use for analysis) |
| `tools/slam/trace_solve.py` | the same solve stepped through stage by stage, printing what each stage kept and dropped |
| `tools/slam/score_plots.py` | a logged folder's map drawn against its reference course map: the plan error and the heading error per gate |
| `tools/slam/show_map.py`, `map_view.html` | the map page |
| `tools/slam/synthetic_walk.py`, `tracks.py`, `track_study.py` | synthetic walks, test courses that are not PQ1, the study of both |
| `onboard/start_sequence.py` (`start_walk`, `_poll_walk`, `WALK_SIGHT_FIELDS`) | a walk's recording on the board, as it was until 2026-12-08. Nothing launches it now: [Recording a walk](../runbooks/walk-the-course.md#recording-a-walk) |
| `onboard/seqlib/sources.py`, `onboard/vision_proc.py`, `flight_client/gate_detector.py` | the detections ([Vision](vision.md)) |
| `onboard/topic_log.py`, `onboard/export_aigplog.py` | the log and its CSVs ([Logging and reading a run](logging.md)) |

## How it works

```mermaid
flowchart TB
    subgraph board["Board: the run"]
        TAP["camera tap, 960 px"] --> DET["detector process<br/>observe_all (V1pV2)"]
        DET --> PUB["log.pub: walk_sight + walk_frame<br/>(a flight: mapgate)"]
        IMU["FC: raw IMU, attitude, baro"] --> PUB
        PUB --> AIG["flight.aigplog"]
    end
    subgraph laptop["Laptop: gate_slam.run"]
        CSV["export_aigplog.py<br/>csv/&lt;topic&gt;.csv"] --> LOAD["load<br/>(a walk: each fix re-solved<br/>from its pixels)"]
        LOAD --> US["usable: the screen"]
        US --> FE["frontend: dead reckoning,<br/>match by where it lands"]
        FE --> P1["Problem: least squares<br/>pass 1"]
        P1 --> RA["re-match, merge, drop"]
        RA --> P2["passes 2 and 3"]
        P2 --> MAP["to_map: map.json"]
        MAP --> SC["score: against a course map,<br/>read only now"]
    end
    AIG --> CSV
```

### 1. A detection

On the board, `CameraGateSource` (`onboard/seqlib/sources.py`) taps the camera 960 px wide and hands the newest frame, with its
capture time `t_cap` and the FC's roll and pitch at that time, to the detector's own process (`onboard/vision_proc.py`) whenever it
is free; frames that queue meanwhile are dropped. The worker runs `GateDetector.observe_all` in the run's `--gate-detector` mode.
The walk's profile (`runs/walk.yaml`) and flight 0185 both use `V1pV2` ([Vision](vision.md#the-gate-detector-modes)):

- every **classical** fit (a red mask, contours, a quad, `solvePnP` against the known gate size, then the edge refiner, the inner
  opening, the near-field constructions and a bearing-only fallback),
- **plus** the v2 corner pipeline (segment, eight corners with a visibility each, a verdict, the localize filter) on the blobs the
  classical stage did not fit;
- the publish gate drops v2's rejects, and past 18 m (`LOC_MAX_RANGE_M`) a fix is demoted to bearing-only.

Each result becomes a `map_fusion.Sighting`: `pos_body` (the gate's centre in the body frame, forward-right-down, m),
`normal_body` (the way it faces), `range_trusted`, `method`, `reproj_px`, `area_px`. The range comes from the gate's known size
(the outer frame 2.699 m, the opening 1.499 m; `camera_measure.GATE_OUTER_HALF_M`, `GATE_INNER_HALF_M`) through the camera's focal
length, so every distance in a map comes through the camera file.

### 2. How it is stored

`log.pub` hands each record to `AsyncTopicLogger`, which writes `flight.aigplog`: one schema per topic and every record on the
monotonic clock. On the laptop `onboard/export_aigplog.py` writes one `csv/<topic>.csv` per topic. A walk
(`start_sequence.py --walk`, which `./run DRONE walk` started until 2026-12-08) writes three topics of its own:

| Topic | When | What |
|---|---|---|
| `walk_camera` | once | the drone, the calibration file's path, its sha256 and **its whole JSON**, the image and tap widths, the detector |
| `walk_frame` | each frame | `t_cap`, the number of sightings, the detector's time, the roll and pitch it was given |
| `walk_sight` | each sighting | `t_cap`, `frame`, `det`, `method`, `trusted`, the board's own fix (`px py pz`, `nx ny nz`), `reproj_px`, `area_px`, `opening_center`, **and the corner pixels**: `u0..v7` (v2's eight slots: 0-3 the opening TL, TR, BR, BL, 4-7 the outer border), `vis0..vis7` (each slot's confidence), `c0u..c3v` (the classical 4-corner square). All in the 960 px tap, distorted |

The pixels are the point: the laptop re-solves every fix from them, so a better calibration later needs no new walk.

A flight logs no pixels. Its sightings are the `mapgate` topic (`t_cap`, `range_m`, `az_deg`, `el_deg`, `nx ny nz`, `method`,
`reproj_px`, `bearing`, and `gate` and `status`, the onboard fusion's match against the map it flew, which the solve reads only under
`--oracle`). A regression baseline (`regression/baseline/gollum_0185/`) holds the same as `mapgate.csv.gz` and the raw FC stream as
`step_fc_reply.csv.gz`. Every source also carries `fc_imu` (polled at 200 Hz), `fc_attitude` and `fc_altitude` (the baro).

### 3. Loading

| | A walk (`load_walk`, `walk_cfg()`) | A flight (`load_run_csv`, `load_replay_baseline`, `Cfg()`) |
|---|---|---|
| A fix | re-solved from its corner pixels (`camera_measure.solve`): `solvePnPGeneric` from IPPE's and SQPnP's starts, each polished by Levenberg-Marquardt, the best fit kept (the board's normal breaks a tie between the two poses a flat gate allows); moved 5 cm to the gate's mid-plane, so both faces land in one place. A fix with no corners, or one the board did not trust, is left out | the logged range and angles: `x = r / sqrt(1 + tan^2 az + tan^2 el)`, `y = x tan az`, `z = x tan el` |
| Its noise | its own 3 x 3 covariance: 1 px of pixel noise (or the fit's own residual, if worse) through the projection's Jacobian, plus `Cfg.cam_*` for what pixels cannot know | a fixed model: along the ray 6 cm + 1 cm per metre, across 2 cm + 0.6 cm/m; `hsv+solvepnp` x 2, `hsv+partial` x 1.5 |
| Roll and pitch | the raw IMU's, filtered forward and backward over 3 s (`own_attitude`): a disarmed Betaflight leans its attitude on every footstep | the FC's |
| Standing still | windows where the gyro is under 3 deg/s and the accelerometer within 0.35 m/s^2 of rest for at least 0.8 s (`stillness`): zero velocity | the pad only |
| Checks printed | the camera file and its sha256 against the one the drone ran on; the re-solved fixes against the board's own (range well under 1 %) | none |

The first motion (`t_motion`) is where the gyro or accelerometer first leaves the pad's readings; before it the drone is at rest, and
the gyro's bias is its mean over the pad. A walk finds it finely (`first_motion`), because a slow first turn otherwise reads as bias.

### 4. The screen (`usable`)

Only what the detector itself reported decides it. Dropped: bearing-only fixes (the solve has no bearing residual), ranges over
`r_max` (20 m) or under 0.3 m, and a fix whose normal is tilted more than 20 deg from level (`max_nz`; gates stand upright).

### 5. The IMU (`Imu`)

The whole run is integrated once: the yaw rate (from the bias-corrected gyro, through roll and pitch) to a yaw, and the specific force
levelled, turned by that yaw and less gravity, to cumulative velocity and position integrals. The change between any two moments is
then a difference of two integrals, which is what both the front end and the back end's IMU residuals use.

### 6. The front end (`frontend`)

Good enough to match sightings and to start the back end, no more. For each frame that has a sighting (a walk also steps 0.1 s at a
time across gaps in the sightings, and starts on the pad even when no gate is in view):

1. Carry position and velocity forward on the IMU. At rest or standing still, velocity is zero; a walk is capped at 2.5 m/s; the
   baro pulls the height (a fifth of the difference per frame).
2. Put each sighting in the world: `q = p + Rz(yaw) R_level z_body`.
3. Match it to the nearest landmark within 1 m + 10 % of its range; otherwise it starts a new landmark where it lands. One sighting
   per landmark per frame.
4. Move the landmark: a running mean weighted by each sighting's sigma.
5. Once a landmark has more than 10 sightings, pull the drone toward where its landmarks say it is (an alpha-beta correction, 0.25
   on position and 0.05 on velocity; not the height when there is a baro).

Then the landmarks are cleaned: one sighting per landmark per frame (the lowest reprojection error wins, `dedupe`); a landmark seen for
under 1 s and fewer than 20 times is dropped; two closer than 1.2 m in plan and 1.3 m in height are one gate seen twice
(`merge_landmarks`). The height rule keeps a stack (PQ1's 9b and 9t, 2.7 m apart) as two gates. Gates are identical, so place is the
only way to tell them apart.

### 7. The back end (`Problem`)

A sparse least squares over keyframes (frames at least `kf_dt` apart: 0.1 s for a flight, 0.2 s for a walk, with empty ones across
any gap over 0.5 s). Only the sightings in a keyframe's frame enter it.

| Unknown | Per | Notes |
|---|---|---|
| position, velocity, yaw | keyframe | roll and pitch are held at the FC's (or the walk's own): they are anchored to gravity, and the gates say little about them |
| position, yaw | gate | the yaw is an axis with no sign until the path crosses the gate |
| accelerometer offset | 2 s knot | a random walk (3 cm/s^2 per knot), in the level frame: where the FC's tilt error goes |
| yaw-rate bias | 10 s knot | a random walk |
| baro offset | 10 s knot | a random walk |
| the camera's pitch error | run | a prior of 2 deg (a walk: 8 deg, folded into the sightings between passes) |
| the camera's yaw, a range-bias curve | run | held at 0 and off by default (`sig_cam_yaw`, `range_knots`) |

| Residual | What it compares |
|---|---|
| IMU | each keyframe-to-keyframe change in velocity, position and yaw against the integrated IMU, less the offsets |
| gauge | the first keyframe at the origin, yaw 0, velocity 0: the map's frame is the start, north along the nose |
| baro | the keyframe's height against the baro less its slow offset, twice a second |
| sightings | the predicted body-frame vector to the gate, `R_level^T Rz(yaw)^T (gate - p)`, against the measured one (tilt-corrected), whitened along and across the ray or by the fix's own covariance; a Huber cap at 2.5 sigma |
| normals | the gate's yaw against the keyframe's yaw plus the measured normal's yaw, as axes (mod 180 deg), within 14 m |
| standing still | zero velocity at the keyframes in a still window (0.02 m/s) |
| gate heights | only when the stand heights are given (`--gate-heights`): 3 cm, to each gate within 0.6 m of one |

**Correlated sightings.** Consecutive fixes of one gate share most of their error (lag-1 correlation 0.8-0.98 on run 0019,
[Mapping and guidance](mapping-guidance.md)). So each sighting's sigma is multiplied by the square root of how many sightings of the
same gate lie within 0.5 s of it or within 0.3 m of where it was taken. Without this the map's covariance is far too small.

**Solver.** Levenberg-Marquardt on the sparse normal equations (`scipy.sparse.linalg.splu`, COLAMD ordering), up to 40
iterations, stopping when the cost falls by less than 1e-4 of itself, or when no step at any damping up to 1e6 lowers it (the
point it has is then the minimum, and is kept).

### 8. The passes (`run`)

Three solves. The first leaves every height free, so a height that has drifted cannot pick the wrong stand. Between solves:
a walk folds the solved camera tilt into its sightings exactly; every usable sighting is matched again against the solved gates
(0.8 m + 10 % of range); landmarks are merged; a landmark is kept only if seen for at least 1 s **and** at least 10 times. Each pass
starts from the last one's path and gates.

**A stack is one frame** (`Cfg.rigid_stacks`, the default since 2026-12-06; `--free-stacks` turns it off). Two landmarks closer than
1.2 m in plan and at least 1.3 m apart in height, the pair `merge_landmarks` keeps apart (`stacked_pairs`), are two openings of one
frame, as PQ1's 9t stands over 9b. From the second pass, as the stand heights, they share one plan position and one axis: a tie at
1 mm and 0.05 deg, started on their sighting-weighted mean. Each keeps its own height, and its own way through, since an axis takes
its sign from the crossings (9t is flown the other way from 9b). `map.json` lists each tied landmark's partners (`stack_with`). It
assumes gates, not a course: every stack in `tools/slam/tracks.py` stands on its lower gate on the same axis, as PQ1's does.

| Solved apart, then tied (2026-12-06) | plan rms | heading rms |
|---|---|---|
| 0185, V1pV2 (the flown sightings) | 0.111 → **0.099 m** (9b 8.6 → 4.1 cm, 9t 15.2 → 4.1 cm) | 2.50 → **1.67 deg** (9b 6.2 → 1.7) |
| 0185 re-detected by V3 | 0.121 → 0.114 m (9t 13.6 → 2.2 cm) | 1.53 → 1.31 deg |
| 0185 re-detected by the ML main net | 0.125 → 0.112 m (9b 16.4 → 3.1 cm) | 1.67 → 1.57 deg |
| synthetic full walk, PQ1 | 1.4 → 1.3 cm | 0.07 → 0.06 deg |
| synthetic full walk, `stacks` (two stacks, a tall gate, a side-by-side pair) | 1.1 → 1.0 cm; both stacks tied, nothing else | 0.15 → 0.11 deg |

### 9. The map (`to_map`)

`map.json`, in the frame of the first keyframe: the pad, north along the nose (not compass north), heights above the start unless
stand heights were given. Per gate: `opening_centre_ned`, `through_axis_yaw_deg`, `sigma_ned_m` and `sigma_yaw_deg` (the solve's
own, from its normal equations: formal, measured from the pad, so they grow with distance from it), `crossings` and `sightings`. A
gate's axis gets its sign from the way the path crossed it (within 1.5 m of its centre); one never crossed keeps its axis's sign
and reports 0 crossings. `map.json` does not name the gates, so it is not yet a `--gate-map-file`: on day one
`tools/course/walked_course.py` (`./walk-course DRONE course`) names them as a reference course's openings and makes the course the
drone flies ([Walk the course](../runbooks/walk-the-course.md#from-the-map-to-the-course-day-one)).

### A course map as a prior (off by default)

`--prior-map MAP` (`Cfg.prior_map`; a scenario's `slam: prior_map:`) gives the solve a course map, such as the PQ1 survey, to lean on.
It is read only when given, and changes nothing otherwise: with it absent, 0185's solve is bit-identical.

- **What it holds.** From the second pass, as the stand heights are, each gate within 1.5 m in plan of one of the map's openings
  (after `align_plan`, `score`'s own fit, takes the map onto the gates) is held to that opening: its position at `--prior-sigma`
  (0.5 m each axis) and its axis at `--prior-yaw-sigma` (5 deg), robust like the sightings. The map is in its own frame, turned and
  shifted onto the solve's by four unknowns solved with the rest (`Problem.prior_tie`). So it holds the course's **shape** and never
  its tie to the start. The first pass places the gates from the data alone, so a gate that drifted cannot be held to the wrong
  opening.
- **`--prior-seed`** also starts the front end with a landmark at each opening, the map's frame taken as the start's (a course map's
  origin is the start box). A seed weighs one sighting of 1 m sigma, so the first real one moves it. One never seen is dropped like
  any briefly seen landmark. `--prior-sigma 0` is the seed alone.
- **What `map.json` adds.** Per gate, `prior_opening` (the opening it was held to, or none) and `prior_offset_ned_m` (how far it
  sits from where the map, turned and shifted, has that opening: the move the data won against the prior). A `prior` block holds
  the settings and the solved turn and shift.
- **Why it is off.** The course being mapped may have been rebuilt: a prior pulls each gate back toward where the map has it, and a
  map scored against the map it was given measures nothing. `gate_slam.py` and `slam_run.py` warn when `--prior-map` is the
  `--reference`.

Tested 2026-12-06 on a full synthetic walk (`synthetic:full@60`) of PQ1 rebuilt with gates 2, 4, 6 (also turned 8 deg), 8 and the
9 stack moved 0.15-0.50 m, the original map as the prior, scored against the rebuilt truth:

| | no prior | seed only | prior 0.5 m | seed + prior 0.5 m | prior 0.2 m |
|---|---|---|---|---|---|
| plan rms (11 gates) | 1.3 cm | 1.3 cm | 1.2 cm | 1.2 cm | 1.0 cm |
| share of each move kept (6 moved gates) | 96-104 % | 96-104 % | 96-103 % | 96-103 % | 95-102 % |

No moved gate was dragged back, even at 0.2 m, and gate 6's turn was found to 0.1 deg in every run. Nor did the prior help much:
this walk's own data is already 1.3 cm. What it is for, a gate the data sees weakly (the ML net's 9t on 0185: 6 sightings), has not
been measured. `test_gate_slam.py` holds the Jacobian, a right map in another frame, and a gate moved 0.4 m (found 1.9 cm from
where it stands, against 2.7 cm with no prior).

### 10. The score (`score`), and what its error means

Only now is a course map read (`--reference`, default `flight_client/course_map_pq1.json`; `none` for a real walk), unless one was
given as a prior:

1. The two maps are in different frames, so they are lined up first. The solved gates are unnamed, so from 36 starting turns 10 deg
   apart each landmark is matched one to one to a reference gate (the Hungarian assignment, by distance), the best rotation and
   shift in plan fitted (least squares, no scale), the pairs matched again and the fit made again.
2. The best fit is kept; among fits within 2 cm + 10 % of it, the one that turns the map least, so a course that looks the same
   turned round is not scored with its names swapped.
3. Each gate's error is its fitted position minus its reference position: `e_plan` is the horizontal part, and the plan rms is
   over every matched gate. Heights are not fitted. The heading error is the difference of the axes after the same turn.
4. The same is repeated with a scale allowed (`plan_rms_scaled_m`, `scale`).

What that error is:

- **The map's shape, not its tie to the start.** The fit removes any turn or shift of the whole map.
- **Against another map, not the truth.** The PQ1 file gives its own one-sigma per gate, 3.1-10.8 cm per axis (gate 8 the worst;
  `_survey.formal_sigma_cm`), and no sigma for a gate's yaw.
- **With no reference there is no error**: the solve's own sigmas, its cost per degree of freedom and its down-weighted sightings
  are what remain. A synthetic walk or a simulator flight has the truth, and `slam_run.py` scores against it with nothing fitted
  (`gates_vs_truth`).

## Worked example: flight 0185

Run on 2026-12-06 with a stack as one frame (the default from that day), Windows with Python 3.12.14, numpy 2.5.2, scipy 1.18.1,
pandas 3.0.5. Up to pass 1 every number is as it was on 2026-12-05 at `97a11778` (Python 3.14.2, numpy 2.4.6), when 9t and 9b were
solved apart:

```
python tools/slam/trace_solve.py baseline:regression/baseline/gollum_0185        # 24-80 s, prints everything below
python tools/slam/slam_run.py baseline:regression/baseline/gollum_0185 --out OUT --no-map-page
python tools/slam/score_plots.py OUT                                              # OUT/plots/plan_error.png, heading_error.png
```

| Stage | 0185 |
|---|---|
| Loaded | 10,506 sightings over 105.5-255.9 s (`hsv+edges+solvepnp` 3,738, `hsv+solvepnp` 1,804, `v2+pnp+trusted+outer` 1,645, ...); 34,440 IMU samples (191 Hz), 8,992 attitude, 360 baro; first motion 107.16 s |
| The screen | 5,028 bearing-only and 30 tilted normals dropped: **5,448 usable** in 4,044 frames; noise medians 0.141 m along the ray and 0.068 m across at the median range, 7.9 m |
| The IMU | gyro bias (-0.006, -0.007, +0.017) deg/s from the pad; 892 deg of yaw over the flight |
| The front end | **23 landmarks**. 12 are the 11 real gates: 152-935 sightings each, and 9t twice (46 and 107), 1.11 m apart at one height, so merged. 9b and 9t are 0.17 m apart in plan but 2.5 m in height: kept apart. 9 brief ones (1-7 sightings in under 1 s) and gate 1 seen 1.5 m below the start (18 sightings in 0.57 s) dropped. One of 2 sightings 94 s apart passes "seen for 1 s" and reaches pass 1: **12** |
| The problem | 1,168 keyframes; 1,445 of the 5,095 matched sightings in the solve; 8,486 unknowns, 14,280 residual rows, 112,573 Jacobian non-zeros; a sighting shares its error with a median 9 others (75 at most); 1,206 normals |
| Pass 1 | 12 landmarks, cost 1689, 6 iterations, camera tilt -0.77 deg |
| Re-match 1 | the 2-sighting landmark fails "1 s **and** 10 sightings": **11** |
| Passes 2, 3 | 9t and 9b found to be a stack and tied as one frame; cost 1623, then 1616 (3 and 4 iterations); tilt -0.77 deg. No stand heights were given, so no pass has a height prior |
| The cost | normals 45 % (the Huber cap cut them from 1743 to 734), baro 22 %, sightings 21 %, IMU velocity 7 %, the stack's tie nothing (0.06); **0.28 per degree of freedom**, 10 sightings down-weighted |
| The map | 11 gates; crossed twice: 1-5, once: 6, 7, 8, 9b, 9t, 10; 9t and 9b at one plan position and on one axis, flown opposite ways, 2.58 m apart in height (the survey: 2.70); formal sigmas 0.10-0.69 m in plan, 1.3-1.8 deg |
| The score | **plan rms 0.099 m** rigid (the fit turned the map -2.07 deg), 0.084 m with a scale of 1.0035; **heading rms 1.67 deg**; 11 of 11 gates. Every gate but 9t 9-22 cm higher than the survey: the heights are above the pad, as no stand heights were given. Solved apart (`--free-stacks`): 0.111 m, 2.50 deg |

![Flight 0185's map against the PQ1 survey, plan](img/course-mapping-0185-plan.png)

The plan error per gate is 1.3 cm (gate 5) to 14.6 cm (gate 7); the stack is 4.1 cm (solved apart, 9b was 8.6 and 9t 15.2). The
arrows (each 20 times its length) show what the table does not: the northern gates (2, 3, 4) sit south of the survey and the
southern ones (7, 8, 10) north of it, so the solved course is short along its long axis, the stack the exception. That is the
fitted scale: 1.0035, about 8 cm at each end of a 45 m course.

![Flight 0185's map against the PQ1 survey, heading](img/course-mapping-0185-heading.png)

Gates 1-6 are within 1.0 deg of the survey, each inside the solve's own one sigma (103-269 sightings). The larger errors are on the
gates seen least (40-98 sightings): 7 -3.5 deg, 8 -2.8, the stack +1.7 and 10 +1.6. The stack is one axis: solved apart, 9b and 9t
came out 8.4 deg apart (9b +6.2 deg off the survey, about 3.3 sigma, 9t -2.1), which knowing that two gates share a frame, and no
map, was enough to put right. The whiskers are generous: the solve's sigma includes the whole map's heading, which the fit removes.

!!! note "Not done (2026-12-05)"
    - Bearing-only sightings carry no residual: on 0185 they are 5,028 of 10,506.
    - A range scale is not solved; only the IMU could observe it.
    - A fast flight does not map (above). The solver is built for slow passes: a walk, or 0185's 1.5 m/s course law.
    - No real walk has been solved; the walk's settings (`walk_cfg`) have been exercised only on synthetic walks and a fake board.
