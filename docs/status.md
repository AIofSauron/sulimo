# Where the repository stands

!!! danger "2026-12-07, at the final: the fleet below no longer exists"
    **Gollum, Frodo and Bilbo are gone. There are four new airframes, three of them flyable** (Neel, 2026-12-07), of the
    **same hardware and the same mass**: the same Jetson, the same camera and sensor, identical frames. The landing gear is
    swappable and which one flies is not settled yet, so `pad_camera_height_m` is open. Every page on this wiki that names a
    drone, this one included, still reads as though Gollum were here; **every per-drone number below is void** (accelerometer
    scale, `sigma_wb0`, hover throttle, camera intrinsics, mount tilt, the FC dump) and must be measured again per drone
    ([Calibrate a drone](runbooks/calibrate-a-drone.md), whose toolchain came back on 2026-12-07 at the revision the
    qualifier used: [decisions](history/decisions.md#2026-12-07)). What is **not** void, because the hardware and the mass
    are the same: `tools/ros2/plant/gollum_plant.yaml` and the se3 tables derived from it (still extrapolated above about
    4 m/s, so still owed a refit from a fast flight here), and PQ1's surveyed course map -- **the course is the same layout,
    the same number of gates in the same locations and orientations, indoors.** The plan is unchanged: se3 in Betaflight
    RATE with `ml_gsc`, ANGLE as the fallback if RATE fails us; the first flights slow, to conserve airframes, with the
    camera tilt and the pace stepped up from there. **Gimli** is in this tree since 2026-12-07
    (calibration, FC dump, `drones.gimli`); its hover throttle is its own since 2026-12-08 (0.207 at 23.2 V, fitted on its cage hovers 0043 and 0046: `onboard/autonomy.yaml`; Gollum's 0.215 until then) and its camera tilt is by eye. **Since 2026-12-09** Gimli's camera is remounted ~25 deg up
    (the lens 3 9/16 in above the pad) and its Betaflight rates are 1000 deg/s on every axis, with `acc_lpf_hz` 25 (10 on every other drone; Gimli flew 50 for one test, runs 0057-0058) (`calibration/gimli/README.md`).
    It was recalibrated the same day (`./cal`): a new accelerometer zero on the FC and `accel_scale`, `sigma_wb0` 0.001 from a
    10-minute static log, new camera intrinsics (0.51 px), the tape values re-checked unchanged; its dump is `2026-12-09_7_acc_recal`, now in `archive/fc_config/gimli/`: `2026-12-09_8_race_setup` (the same, with runaway takeoff prevention OFF) followed it there.
    **Recalibrated again 2026-12-10**: accelerometer zero and `accel_scale`, camera intrinsics (0.52 px) and `camera_tilt_deg` 26.2, measured from a gate (`calibration/gimli/README.md`); AIRMODE is off and profile 2's yaw changed the same day; the dump, `2026-12-10_1_race_am_off`, is the one under `onboard/fc_config/gimli/`.
    The pad refuses a run file that plans 0, 5 or 15 deg; `runs/planned/venue_25deg_*.yaml` and the two `cage_*hover_25deg.yaml` files plan 25. Since 2026-12-08 a run file flies
    on another drone with `drone:=NAME` ([One run file](runbooks/run-file.md)), so `runs/planned/*.yaml` needs no copy per drone.

A snapshot on **2026-12-06**, with the flight audit's batches (1 to 3 on 2026-12-07 and 2026-12-08, Batch 4's stages 4A and 4B on 2026-12-08 and 2026-12-09), the first runs on a board (Gimli, 2026-12-08, props off) and **the first flights of the ROS 2 graph (Gimli and Legolas, 2026-12-08)** added below: `main` at `755f61d4` plus the docs refresh and the course map's solve changes of that day. Day one is now the camera 0 deg up on the paced
table (`runs/planned/ml_gsc_course_tilt00_lap60.yaml`) on the course map walked with the SLAM tool; the 25 deg file is the later
competition file. Since the snapshot of **2026-11-24** (`7297799b` and its housekeeping commit): on **2026-11-28** the course map tried
on courses that are not PQ1, on **2026-12-05** the course map's solve explained, stepped through and drawn, and on **2026-12-06** Fix 1
the course's default, the day-one test matrix, the map fusion's view correlation in the ml_gsc course run files, the estimator's lags
and near-field rule back to what 0185 flew, the simulator's camera (the 2 ms pin plus match flight sharpness, fitted on 0135, for every drone since 2026-12-07) and se3's heading key, the detector modes `ml` and
`v1pv2_gsc`, and the course map's solve: its stopping rule fixed, a course map as an opt-in prior, and a stack (9t over 9b) one frame
by default, 0185 now 0.099 m (below: the last rows of the changes and their own checks). It replaces the snapshot of 2026-11-24. Newer work makes this page
stale: replace it, keep the date in the title line above, and keep the evidence beside each claim. Why each thing is as it is:
[the decision log](history/decisions.md), newest first.

!!! note "In one paragraph"
    **The ROS 2 C++ graph has flown since 2026-12-08**: se3 in Betaflight RATE with the `ml_gsc` detector, on the venue course
    `pq1_walked_frodo_0212` (Frodo's walk 0212). **Gimli** flew it five times, both laps to the stop and landed (runs 0047-0051:
    the tilt-0 `lap60` run file once, `lap45` four times; tag `flown-2026-12-08-gimli-course-x5`). **Legolas** flew it four times with the camera
    15 deg up (runs 0012-0015: `venue_15deg_lap35`, `_lap30`, `_lap25` twice, COURSE 78.2 s down to 56.1 s; tag `flown-2026-12-08-legolas-course-15deg-x4`,
    the numbers in `calibration/legolas/README.md`). Both flew commits that hold the audit's Batches 1 to 3; no recorded flight
    holds Batch 4, which changes no flight behaviour (no setting, gain, threshold or model hash in any run file's bundle differs: 4B's bundles are byte for byte what they were, 4A's differ only in the paths and hashes of the files it moved). On 2026-12-09
    Gimli's camera went to 25 deg up and its rates to 1000 deg/s, and it is flying the `runs/planned/venue_25deg_*.yaml` files
    (Jack, 2026-12-09); those runs are not recorded in this repository yet. The Python sequence last flew **0185 (2026-09-22)**.
    The default flight is **se3 in Betaflight RATE** on a timed min-snap table with the
    **`ml_gsc` detector** (the ML main net plus GSC), launched by the ROS 2 C++ graph from one run file. **Day one's first autonomous
    flight** (Neel, 2026-12-05 / 2026-12-06) is `run:=runs/planned/ml_gsc_course_tilt00_lap60.yaml`: the camera **0 deg up**, 57.0 s a
    lap, on the course rebuilt from PQ1 and **mapped by walking it** with the SLAM tool (the walk writes its own run file); it is
    that run on the walked map that Gimli flew. The 25 deg `runs/planned/ml_gsc_course.yaml` is the PQ1 survey's competition file
    and has not flown. The two blockers of the 2026-12-06 snapshot are met on the new drones: Gimli's and Legolas's FCs are RATE
    only, and the C++ graph flies on their Jetsons. The estimator's open item is the measured map term (the view correlation
    flew on 2026-12-08: every flown run file sets `gate_map_view_corr: true`); the near-field rule and both IMU lags are
    back to what 0185 flew. The day-one tools are built (`tools/preflight_day_one.py`, `--all-modes`, the look, `./walk-course`). **The Python fallback is no longer launched**: what 0185 flew was `./run gollum course_0185` (the course law
    in ANGLE, the Python sequence), and `./run` was removed on 2026-12-08 (the audit's Batch 4B; `onboard/start_sequence.py` is kept as a test
    reference). The run files built on `runs/course_0185.yaml` (`runs/planned/ml_gsc.yaml`, `v3.yaml`, `v3_gsc.yaml`, `ml.yaml`,
    `v1pv2_gsc.yaml`) resolve its course law in ANGLE for the ROS 2 graph; none is recorded as flown, and ANGLE needs the FC's ANGLE range: Gollum's dump
    has it, a RATE-only FC such as Gimli's does not. After a failed or crashed flight, start at [If a flight fails or crashes, check this first](runbooks/deploy-and-fly.md#if-a-flight-fails-or-crashes-check-this-first).

## What flies

| | |
|---|---|
| **The ROS 2 graph, flown since 2026-12-08** | se3 in RATE in the ROS 2 C++ graph: `ros2 launch aigp_nodes drone.launch.py run:=runs/planned/ml_gsc_pq1_walked_frodo_0212_tilt00_lap60.yaml drone:=<drone> fly:=true` on the board (the venue's as-measured course from Frodo walk `0212`, rebuilt on the 4 m half-loop; `ml_gsc_course_tilt00_lap60.yaml` for the PQ1 survey; without `fly:=true`: a dry run) ([How to fly a flight test](runbooks/flight-test.md), [One run file](runbooks/run-file.md)). Flown on 2026-12-08: by Gimli, this run file once and its `lap45` twin four times (runs 0047-0051); by Legolas with the camera 15 deg up, `venue_15deg_lap35.yaml`, `_lap30` and `_lap25` twice (runs 0012-0015). The run file builds on the profile `runs/course.yaml` (owner, 2026-11-11) and fixes every launch argument and node parameter. Its fusion fallback is `ml_gsc_course_tilt00_lap60_asflown_fusion.yaml` (the fusion as 0185 flew it). `start_sequence.py` (the Python sequence, a test reference) refuses se3: it has no se3 tracker |
| The competition file, later | `runs/planned/ml_gsc_course.yaml`: the same profile with the camera 25 deg up and its table (below); the tilt steps up from 0 deg with speed |
| The se3 tables | day one: `courses/pq1/traj_loop21_yaw_tilt00_lap60.csv`, 57.0 s a lap, 120.7 s in all, peak 3.8 m/s, the heading planned for a camera 0 deg up (`course_se3_heading: table`; `face_gate`, its face-gate twin, 2026-12-06). The competition file: `traj_loop21_yaw_tilt25.csv`, both laps, 65.6 s, peak 7.0 m/s, planned for 25 deg up (owner, 2026-11-21). Every table was made again on 2026-12-07 with the 9t/9b half loop at 4 m (Jack; 3 m before), at `lap45` to `lap210`, each with its face-gate twin (`lap75` to `lap210` were pruned on 2026-12-08, Batch 4A; `tools/traj/make_tilt_tables.py` makes a pace again); **none of PQ1's tables has flown (the flights of 2026-12-08 flew the walked course's, `courses/pq1_walked_frodo_0212/`), and only the tilt-0 lap60 table (its planned heading) has been simulated: one Gazebo run, 2026-12-07, 23/23 inside, 57.0 s a lap, worst valid gap 0.59 s** ([decision log](history/decisions.md#2026-12-07)) |
| The camera | day one 0 deg up (`camera_tilt_planned_deg: 0`, `DET_CAMERA_TILT_DEG: 0` in the day-one run file); the profile and the competition file plan 25. The pad measures the real tilt at every start and refuses the takeoff more than 4 deg from the planned tilt, or more than 10 deg from the mount (the mount defaults to the planned tilt since `bcfc7c22`). Gollum's calibration file still says -2.2 deg (the old mount); the pad read +3.47 on 2026-09-22 |
| The detector | `ml_gsc` (Neel, 2026-11-12, and again since 2026-11-23): the main net `sim90_exposure_wide_epoch_1_head_only.l0.top64.dcccpu` (the deployed weights rewritten exactly, its DCC on the CPU, 2026-11-23) and GSC `gsc_e2l_640x384.qb_int8` (**`g04`** venue weights, `models-2026-12-08`, sha256 `0768637d87a1...`, `gsc_e2g_bg_max: 0.50`; Jack 2026-12-08: always default to Neel's newest pushed weights, superseding `cdcd38f`), one process (`ml_gsc_node`). `v3_gsc` (`runs/planned/v3_gsc_course.yaml`) and `v3` stay selectable, and since 2026-12-06 (Neel) `ml` (the main net alone, no GSC: the backup if GSC misbehaves on the Orin; `runs/planned/ml_course_tilt00_lap60.yaml`) and `v1pv2_gsc` (V1pV2, what 0185 flew, with GSC; `runs/planned/v1pv2_gsc_course_tilt00_lap60.yaml`); nothing switches modes by itself. GSC's partial updates are on in every GSC mode (`ml_gsc`, `v3_gsc`, `v1pv2_gsc`, `--gate-map-preset gpn`) and are the recommended configuration: on 0185 they take the worst valid gap from 7.37 s (`ml`) to 3.70 s (`ml_gsc`) with no wrong row added ([Use GSC](runbooks/use-gsc.md)). The README's Models table has the files and hashes. Since 2026-12-06 (Neel) the course profile `runs/course.yaml` sets Fix 1: `params: DET_V2_BEARING_NO_NORMAL: true` (a fit whose range is refused publishes no normal) and `gate_map_bearing_range_ratio: 1.5`; `DET_NET_BORDER_PX` stays 0 (off); `course_0185` unchanged ([decision log](history/decisions.md) 2026-12-06) |
| **The Python sequence, no longer launched** | `onboard/start_sequence.py` on the Jetson flew 0185 (the course law in Betaflight ANGLE with the `V1pV2` detector, `runs/course_0185.yaml`). Its launcher `./run` was removed on 2026-12-08; the file is kept as the reference `onboard/test_seq_native.py` flies the C++ sequencer against |
| The FC | Betaflight 4.4.3 on Gollum, configured as its only saved dump `onboard/fc_config/gollum/2026-09-22_1_acclpf10/`, with ANGLE on AUX5 at every value (`aux 5 1 4 900 2100`) |
| The last flights | **2026-12-08**: Gimli 0047-0051 and Legolas 0012-0015 on the venue course, each to the stop and landed (tag `flown-2026-12-08-gimli-course-x5`, tag `flown-2026-12-08-legolas-course-15deg-x4`; `calibration/legolas/README.md` has Legolas's numbers). Gimli's flights of 2026-12-09 are not recorded in this repository. The Python sequence's last: **0185, 2026-09-22**: 17 gates handed through, 195.6 m of path in 137.5 s, the pilot's disarm in COURSE 17.7 s after the last handoff ([Provenance](history/provenance.md)) |

## Before the first se3 flight

!!! note "The first se3 flights were on 2026-12-08"
    This is the list as it stood before them. Items 1, 2 and 8 are marked with what the flights answered (Batch 4's Close,
    2026-12-09); the other items were not looked at again, and whether checks S1-S13 were made on Gimli and Legolas before they
    flew is not recorded in this repository.

| # | What | State on 2026-12-06 |
|---|---|---|
| 1 | **Gollum's FC in RATE**: remove `aux 5 1 4 900 2100`, save, take a new `dump all` into `onboard/fc_config/gollum/` (`msp/fc_override_mask.py` on the board writes one, props off: [Deploy and fly](runbooks/deploy-and-fly.md), section 2) and commit it; point `fc_dump:` in `runs/planned/*.yaml` at it (they name `2026-09-22_1_acclpf10`); then `scenarios/setup_sim.yaml`, so the simulator's FC is configured from it | **met on the new drones**: Gimli's and Legolas's FCs are RATE only and their dumps are committed (`onboard/fc_config/gimli/2026-12-09_7_acc_recal/`, `onboard/fc_config/legolas/2026-12-08_2_mask15_acc_six_side/`). For Gollum, which is gone, it stayed open: work on the drone, the owner's sign-off. No tool in this repository writes FC settings. Until it is done PREFLIGHT's "ACRO (no ANGLE/HORIZON)" and the day-one preflight's "identity: FC in RATE" FAIL |
| 2 | **The C++ graph on the Jetson**: a props-off rehearsal of `drone.launch.py`, the RC stream at 200 Hz, se3's feedforward leads against the real link delay ([The full stack in the simulator](runbooks/sim-full-stack.md#next)) | **flown on 2026-12-08** (Gimli 0047-0051, Legolas 0012-0015: [What flies](#what-flies)). Earlier that day, on Gimli, props off and the FC never armed ([On a board](#on-a-board-gimli-2026-12-08)): the graph timed at 50 / 100 and at 100 / 200 (the tick holds 100 Hz, the RC stream 200 frames a second), RATE's start-up fixed and checked, a 60 s `watch` run logged with `camera.mkv`. Not measured as far as this repository records: se3's leads against the real link delay, the sticks -> FC channel delay at 200 Hz. Before 2026-12-08 it had never run on a board. Every Orin figure since 2026-11-09 is a prediction ("There is no board until the final", [Perception at 60 fps](architecture/perception-60fps-25w.md)). The tools for day one exist: [Day-one preflight](runbooks/day-one-preflight.md) (ten read-only checks and a replay through the real graph), `--all-modes` (every detector mode timed at 30 fps on the Orin at 25 W) and the look (below) |
| 3 | **The camera mount** | Day one: 0 deg up (the day-one run file, above); the mount itself on Gollum, checked by the pad. For the 25 deg competition file, open: the mount itself; whether the real lens solves gate 1 from the pad under the start pose's 1.0 px (Gazebo's needed `--pad-max-reproj-px 2.5` at 15 deg); and whether the hover keeps gate 1 in view (in the simulator 2 of 6 tilt-25 course runs lost it at HOVER for more than 3 s once the IMU was made as noisy as the real one, 0 of 6 after the estimator's pad fix of 2026-11-22, `7117bbe3`) |
| 4 | **The estimator's simulator settings** in `runs/course.yaml`: `gate_map_main_sigma_hv measured`, `ESKF15_ACC_LAG_S` (0.013 until 2026-12-06, now 0) | 2026-12-06 (diagnostics/2026-12-06_fusion_ab): replayed on 0135 / 0200 and 0185 through the full graph. `gate_map_near_field_m` is 0 again since 2026-12-06, as 0185 flew: it held 0-1 rows a flight under ml_gsc, sim and real ([decisions 2026-12-06](history/decisions.md#2026-12-06)). The measured map term with the measured floors: the most accurate honest arm (the flown 0.30 / 0.20 + 0.5 m with the count rule: 0135 p90 0.375 m vs 0.235). The accelerometer lead: **back to 0, as 0185 flew** (Neel 2026-12-06: an open-loop replay cannot show a closed-loop runaway, and the simulator cannot measure the real age); a non-zero lead stays refused unless the FC dump sets acc_lpf_hz 10 (on 0135, flown at 100, 0.013 lost the estimate). **Open: measure the accelerometer's age on a real log before any non-zero lead** (below, "Open, and whose call"). The gyro's age `ESKF15_IMU_LAG_S` (0.005 in the simulator) is **0 too, as flown** (Neel 2026-12-06), likewise open |
| 5 | **se3's command delay**, `--course-se3-predict-s 0.03` | open: the SITL's measured delay; the drone's is unmeasured |
| 6 | **The detector mode on the Orin at 25 W** | open: `ml_gsc` is predicted to fit 30 fps with the main net and GSC overlapping (GPU about 18 / 24 ms central / pessimistic, [decisions 2026-11-23](history/decisions.md#2026-11-23)); `--all-modes` and the look measure every mode (`v3_gsc`, `ml_gsc`, `v3`, `ml`, `v1pv2_gsc`) on day one; the run file or `detector_mode:=` picks it |
| 7 | **The RATE safeguards of 2026-12-07 on a bench, props off** ([decisions](history/decisions.md#2026-12-07)) | open: tested against a fake FC and the simulator's Betaflight only. Checks S1-S9 of the [day-one test matrix](runbooks/day-one-test-matrix.md#the-rate-safeguards-of-2026-12-07-on-the-jetson-and-the-fc), S2-S6 on every airframe; a wrong stick direction in S4 means no RATE flight |
| 8 | **A new Jetson, set up and recording** ([decisions](history/decisions.md#2026-12-08)) | partly answered: each of Legolas's four venue flights wrote `camera.mkv` (2026-12-08, `calibration/legolas/README.md`). Not recorded in this repository: which bringup scripts set the new boards up, and whether a flight's video begins with its log. Before the flights, Gimli wrote one in a 60 s `watch` run on 2026-12-08 (`0037_watch`: H.264 1920 x 1080, 30 fps, every frame decoded), on `alex_dev`'s code before Batch 2's video pre-roll, so its video began 1 s before the run opened and its log 9.6 s before. Open one flight's file and check that the video begins with the log |
| 9 | **The camera and GSC changes of 2026-12-08 on each board** ([decisions](history/decisions.md#2026-12-08)) | open: the camera's restart, its row length and clock, and GSC's thread pool have run on a laptop only. Rebuild on the board, then checks S10-S13 of the [day-one test matrix](runbooks/day-one-test-matrix.md#the-rate-safeguards-of-2026-12-07-on-the-jetson-and-the-fc) |

### Day one, in order

From [Deploy and fly](runbooks/deploy-and-fly.md#day-one-on-the-drone), where each step has its commands. Steps 1-6 run with the drone
**outside the cage, pointed at the course** (Neel, 2026-11-23: no flight time is spent on prep); only the dry run and the flight need
the pad. Every test in these steps that has never run on hardware, whether it needs the flight cage, and what passes:
[Day-one test matrix](runbooks/day-one-test-matrix.md).

1. The FC change in Betaflight (item 1 above) and a new `dump all`.
2. On the laptop, `tools/fetch_models.sh` (checks every file against `tools/models_manifests/models-2026-12-08.txt` and installs it
   under `models/`).
3. On a board without them, its packages first: `onboard/provision.sh` (a new Jetson), then `install_deps.sh --jetson`
   ([Deploy and fly](runbooks/deploy-and-fly.md#day-one-on-the-drone), step 3). Then `./sync-drone.sh DRONE push` (`DRONE` in a command is the airframe's name, `gimli` or `legolas`, which is also the laptop's ssh alias for its board; the code, the se3 tables, `models/`, never an engine), then on the board `native/build.sh`,
   `ros2_ws/build.sh` and the two `onboard/net_engine.py build` lines (engines are always built on the board).
4. `python3 tools/preflight_day_one.py --drone DRONE --run runs/planned/ml_gsc_course_tilt00_lap60.yaml` (profile `course` from the
   run file, mode `ml_gsc`; check 10 judges the first flight's 0 deg plan and paced table): every check PASS but "identity: FC in
   RATE" until step 1 is done. Its replay runs with the bench stand-ins of `tools/replay/preflight_standins.yaml`, listed on every row.
5. The same with `--all-modes`: `v3_gsc`, `ml_gsc` and `v3` timed, one advisory table. Then `python3 tools/time_detector.py`
   (2026-12-06): every mode timed on real 0122 / 0185 / 0200 clips (timing only) with the headroom to 28.3 / 33.3 ms, refused unless
   the board is at 25 W ([Day-one preflight](runbooks/day-one-preflight.md), "Time a detector"; on the laptop GSC on the 9t/9b stack
   clip was the tightest row: read it first on the Orin). A new model is timed the same way (`--net-onnx`, built on the board).
6. The look: `ros2 launch aigp_nodes look.launch.py run:=runs/planned/ml_gsc_course_tilt00_lap60.yaml` (the camera 0 deg up), the drone outside the cage, the FC link
   read-only (nothing can command it), then `tools/look_eval.py` judges every mode on the venue's frames.
7. The pilot's manual flights, `python3 ~/target/manual_flight.py` (camera 0 deg up, `runs/planned/manual.yaml`).
8. **The walk of the rebuilt course** (Neel 2026-12-06: "we're going to be using Slam to find the new course, and then we'll use
   that as the map"), camera 0 deg up, props off: the walk recorded and its sightings made ([Recording a walk](runbooks/walk-the-course.md#recording-a-walk);
   `./walk-course` no longer records, 2026-12-08), `./walk-course DRONE map RUN`, then `./walk-course DRONE course` (names each landmark as
   PQ1's opening, reports each gate's shift, writes `courses/pq1_walked_NNNN/`, its paced 0 deg table and
   `runs/planned/ml_gsc_pq1_walked_NNNN_tilt00_lap60.yaml`; refuses an unclear walk), then `./sync-drone.sh DRONE push`. One real walk
   so far, Frodo's 0212, recorded and detected outside this repository ([Walk the course](runbooks/walk-the-course.md#from-the-map-to-the-course-day-one)).
9. In the cage, on the pad, **the first autonomous flight (Neel 2026-12-05): `ros2 launch aigp_nodes drone.launch.py
   run:=runs/planned/ml_gsc_course_tilt00_lap60.yaml`** (on the rebuilt course: step 8's walked run file, the same run on the walked map), the camera 0 deg up, 57.0 s a lap (peak 3.8 m/s; the default run file's
   table is 31.0 s a lap at 7.0 m/s for a 25 deg camera): props off first (that command: the drone launch is a dry run unless
   `fly:=true` is typed), then props on with `fly:=true` ([Deploy and fly](runbooks/deploy-and-fly.md#day-one-on-the-drone), step 9).

After each fast flight: `tools/sysid/plant_compare.py` ([After each fast flight](runbooks/after-each-fast-flight.md)); the se3
tables are provisional until the plant is refitted from real flights.
A pro pilot's fast flight, recorded by one command, `python3 ~/target/manual_flight.py` (every stream, the flight's camera, one
folder per flight with 10 s before the arm; 2026-11-25), gets its velocity from
`tools/sysid/piloted_velocity.py` (the flight's graph replaying its camera, pose from the pad): [Piloted plant flight](runbooks/piloted-plant-flight.md).

## Changed since 2026-11-12

Each is in [the decision log](history/decisions.md) under its date, with the evidence and where it lives.

| Date | Decision or work | Commits |
|---|---|---|
| 2026-11-17 | No environment variable, restated; a drone is always named (no Bilbo default); the FC dump named or the only one. GSC qb INT8 in every form, FP16 obsolete, Q2bA refused. V3's fast path on the GPU by default; a 33.3 ms frame deadline for every detector stage | `2dd8b2a9`, `5378402d`, `64a23259`, `5f9ea47f`, `271aec16`, `9ff97aea` |
| 2026-11-18 | Nothing stops a flight but the pilot and the off-path rules (owner): no land on lost fixes, the last frame repeated over a command gap, MSP and serial errors survived, no battery floor in flight. Stale FC telemetry in the air is a level hold, never a land or a kill (Neel) | `13d37266`, `8c9cba1f` |
| 2026-11-20 | se3 flies off the simulator (owner). One run file determines a run (`runs/planned/`). The drone launch refuses a missing engine. se3's heading planned per camera tilt (0-45 deg). The day-one preflight | `7d9d7f44`, `234c43ce`, `639554ad`, `e307dc00`, `f2397d73` |
| 2026-11-21 | The camera 25 deg up (owner) | `87565297` |
| 2026-11-22 | The detectors told the 25 deg mount; the pad's flop check about the planned tilt; the map fusion's way out of LOST (default on); the estimator's pad fix; the simulator's IMU as noisy as the real one; the heading tables made again (straight run-in to 9t). `sync-drone.sh push` sends the se3 tables | `4e5eeb67`, `bcfc7c22`, `3ab537f4`, `7117bbe3`, `c7bedf2b`, `5fa2832a`, `ce7b5e9e`, `f507ead8` |
| 2026-11-23 | The ML main net rewritten exactly with its DCC on the CPU (4.18 -> 2.80 ms at 8 SMs), one recommended file per role. `ml_gsc` the default again after a few hours of `v3_gsc`. Every mode timed before the first flight (`--all-modes`); the look; the preflight defaults to `course` with bench stand-ins. No environment variables and no allow list (Neel). The launch record names the code, binaries, engines and graph that ran; `push` stamps the board with the code revision | `c27baf52`, `a7e7bf34`, `386b7e96`, `b2672c7a`, `56cce619`, `7297799b`, `03caaca2`, `e9d70632`, `5777ba03`, `7d4db20d`, `94ec2d50`, `130c6a60` |
| 2026-11-24 | The regression replay's 17 fake cases name `--drone bilbo` and their baseline is rewritten; two stale harness records under `--native-fc` fixed. The wiki builds `--strict` again | `6f0d1443`, `e573fbd2`, `16184d60` |
| 2026-11-28 | The course map (the walk's SLAM) on courses that are not PQ1, against their truth: test tracks (`tools/slam/tracks.py`), synthetic walks on any course, the study (`tools/slam/track_study.py`). The walk's solve fixed three ways: a slow first turn no longer taken for the gyro's bias, a start that sees no gate keeps the map's origin on the pad, a course that looks the same turned round no longer scored turned round | `99a37070`, `97a11778` |
| 2026-12-05 | The course map's solve explained and drawn: [Course mapping (SLAM)](architecture/course-mapping.md), every stage with flight 0185 worked through; `tools/slam/trace_solve.py` steps through a solve and checks itself against `gate_slam.run`; `tools/slam/score_plots.py` draws a map's plan and heading error against its course map. No number of the solve changed | `23eef14a` |
| 2026-12-06 | Fix 1 the course's default (Neel): `DET_V2_BEARING_NO_NORMAL: true` + `gate_map_bearing_range_ratio: 1.5` in `runs/course.yaml`; sim wrong-gate main-net rows 7 -> 0, 0185 unchanged where it matters. `DET_NET_BORDER_PX` (Fix 2, off) and `valid_gaps.py --alias-stack --rows` in the same push, nothing changed by default | `7c2ae4d8`, `4b658425`, `10f9f5cd`, `10aa0a04` |
| 2026-12-06 | The day-one test matrix: the 23 tests the day-one path needs that have never run on hardware, in the day's order, each marked inside the flight cage or not, with what passes and the evidence so far ([Day-one test matrix](runbooks/day-one-test-matrix.md)). It found that the FC change to RATE stops the fallback `course_0185` (its PREFLIGHT needs ANGLE) until ANGLE is back, a team decision. No code changed | `79c7a914` |
| 2026-12-06 | The map fusion's view correlation ON beside GSC's rows in `ml_gsc_course.yaml` and `ml_gsc_course_tilt00_lap60.yaml` (the main net's fixes count by view with the model measured on 0135 / 0200, a GSC row as the count rule counts it); the accelerometer lead refused on an FC dump without acc_lpf_hz 10. 0135 / 0200 / 0185 / the simulator no worse than the count rule ([decisions](history/decisions.md#2026-12-06)) | `290cc6aa`..`10118676` |
| 2026-12-06 | The simulator's default exposure is 3.5 ms, the stage exposure whose frames carry 0185's blur (one instrument on both: 0185 3.92, the stage at 3.5 ms 4.20; brightness unchanged, 19.5 against 20.1; the camera stays pinned at 2 ms), `scenarios/course_gazebo_tilt00_lap60.yaml` at the stage default, the old margin the named `..._worst_blur.yaml` (15 ms). se3's heading one run-file key, `course_se3_heading: table` (day one, unchanged) or `face_gate` (the table's face-gate twin, facing the gate flown through as 0185 did), checked by the startup, the launch and check 10. All three complete in Gazebo ([decisions](history/decisions.md#2026-12-06)) | `8c730b19`, `7e9d822b`, `62c35fb6`, `6893c32a` |
| 2026-12-06 | **view_corr has never flown**: the single largest change from 0185's fusion. Its fallback, the fusion exactly as 0185 flew it and everything else identical, is `runs/planned/ml_gsc_course_tilt00_lap60_asflown_fusion.yaml`; after a failed or crashed flight read [Deploy and fly, "If a flight fails or crashes, check this first"](runbooks/deploy-and-fly.md#if-a-flight-fails-or-crashes-check-this-first) first. `ESKF15_ACC_LAG_S` and `ESKF15_IMU_LAG_S` back to 0 in `runs/course.yaml`, as flown (both ages are open items, below) | after `ac528180` |
| 2026-12-06 | Detector modes `ml` (the main net exactly as `ml_gsc` runs it, no GSC node, `--gate-map-preset gpn` so the fusion treats its rows as under `ml_gsc`; Neel: "yes add the ML-only mode") and `v1pv2_gsc` (V1pV2 in `vision_node` beside `gsc_node`, as `v3_gsc` runs V3; Neel: "can we add a v1pv2 + GSC mode then, no reason not to"), wired through the launch, `bundle.py --run`, the preflight (`--all-modes`, and the replay now takes the mode from `--run`'s file), `mode_probe`, `time_detector.py` and the look; run files `ml.yaml`, `ml_course_tilt00_lap60.yaml`, `v1pv2_gsc.yaml`, `v1pv2_gsc_course_tilt00_lap60.yaml`. The default stays `ml_gsc`; the as-flown fallback stayed `./run gollum course_0185` (the launcher was removed on 2026-12-08). 0185 / 0135 / 0200 through the full graph: `diagnostics/2026-12-06_ml_only_mode/README.md` | `c342c19b`, `755f61d4` |
| 2026-12-06 | The out-of-date docs corrected (Neel: "are there any other out-of-date docs? We should probably correct those as well"): day one (`ml_gsc_course_tilt00_lap60.yaml` on the walked map) in the front pages, this page, the README and the launch docstrings; acc_lpf_hz 10 in `calibration/README.md`; push to `main` only ([Branches](BRANCHES.md)); `course_0185` where `./run DRONE course` stops on se3; the architecture overview rewritten for the ROS 2 graph; banners on superseded design notes (60 fps, MAXN, the Python learned path, DLA); comments only in the run yamls. No setting changed | `0dee7e10` and the commit after it |
| 2026-12-06 | The course map's solve ([Course mapping](architecture/course-mapping.md)). Its stopping rule: a pass at its minimum no longer runs on to 40 iterations (V3's and the ML net's 0185 sightings; the same maps, an ML solve two minutes instead of ten). A course map as a prior on the gates, **off** unless `--prior-map` is given (it holds the shape, never the tie to the start; on a rebuilt synthetic PQ1 no move undone). A stack, PQ1's 9t over 9b, is **one frame by default** (`--free-stacks` turns it off): one plan position and one axis from the second pass. 0185: 0.111 → **0.099 m** plan rms, 2.50 → **1.67 deg** heading (9b 6.2 → 1.7 deg). 0185 re-detected by V3 and by the ML net (onnxruntime, CPU) through `tools/replay/run.py`: 11 of 11 each, 0.114 and 0.112 m with the stack tied | `e71bf3c9` and the commit after it |
| 2026-12-06 | The simulator's camera: the 2 ms pin plus match flight sharpness (so named, and one setting for every drone, since 2026-12-07: [decisions](history/decisions.md#2026-12-07)) (Neel: "So does the sim need more motion blur? You should add that."). On the pad the real camera is not softer than the stage and hover shows no vibration, but Gollum's flight frames carry +1.3-3.9 px^2 of edge-spread variance more than any sim exposure, with no rotation too, so no exposure reproduces it; its mechanism is not pinned. The stage now draws it per frame (x and y apart, scaled by speed) from 0135's measured distribution (`tools/ros2/plant/flight_sharpness_fit.json`, every drone; `stage_match_flight_sharpness:=false` without; on with the file missing, the launch refuses). Held out on 0185: x goes from far sharper to bracketing it (medians within 0.1-0.3 px^2 at 0.5-1.8 m/s); y overshoots (0185 has almost no y excess, 0135 does): reported, not tuned. The 3.5 ms stand-in is withdrawn; 15 ms stays the named worst case. Gazebo smoke with and without the term PASS, 23/23, 0 strikes; the term costs ~1 % of accepted rays ([decisions](history/decisions.md#2026-12-06), `diagnostics/2026-12-06_sim_vibration_blur/`) | this branch |
| 2026-12-07 | The fixes the flight audit called blocking for RATE (Jack): a level hold on the FC's attitude in place of centred sticks, se3 started from the hover point with its errors and rates limited, the pad's camera tilt in every node and in a partial's covariance, the FC link's start (armed FC, retries, rates, receiver map, a dry run at idle), `accel_scale` the right way up, a drone's own hover throttle, the pad settings. Debrief: `archive/batch1/BATCH1_DEBRIEF.md` | tag `batch-1`, `75236d7` |
| 2026-12-08 | Bringing up new drones and Jetsons (Jack): RATE only the standard FC set-up, `drone:=NAME`, run files that resolve from any folder, `./cal` on a new drone, the Jetson's set-up scripts, `camera.mkv` in every flight, PREFLIGHT asking again when the estimator does not answer and waiting for a separate GSC, the venue tools taking the drone from the run. Debrief: `archive/batch2/BATCH2_DEBRIEF.md` | `530051e` |
| 2026-12-08 | The flight audit's Tier 3 (Jack): the upright test on the attitude at the capture time, LOST left without a refusal after it, a camera that starts again in flight, the MSP decoder going on behind junk, GSC's threads started once, a `gsc_node` that has ended seen before the arm and in the air, typed arguments on a relaunch, the two camera tilts checked against each other, three fallback run files for the venue course. Debrief: `archive/batch3/BATCH3_DEBRIEF.md` | tag `batch-3` |
| 2026-12-08 | Venue perception & measured course updates: GSC `g04` weights (`models-2026-12-08`, default everywhere per Jack, superseding `cdcd38f`), `fetch_models.sh` default from in-repo `ml_detector_models/`, stale-engine WARNING at launch, `gsc_e2g_bg_max` raised `0.25 -> 0.50`, Gimli's page, and Frodo's as-measured venue map (`courses/pq1_walked_frodo_0212`) rebuilt on the 4 m half-loop for the core 44 tables (unpaced `0–45°`, `lap45`/`lap60` at `0–25°`, plus `face_gate` twins; slower paces `lap75`/`lap90`/`lap105`/`lap210` intentionally deferred and can be added later via `make_tilt_tables.py`) with `runs/planned/ml_gsc_pq1_walked_frodo_0212_tilt00_lap60.yaml` | `ddb8721`..`cdcd38f`, `2d88d25`, `8156498`, `c213cfc`, `68c4719` |
| 2026-12-08 | The C++ graph on Gimli for the first time (Alexander), props off and unarmed: bench replay and live, bag on and off, every finding in [Timing](architecture/timing.md) | `b1da638`, `22ac122` |
| 2026-12-08 | `alex_dev`, on Gimli (Alexander), props off, the FC never armed ([On a board](#on-a-board-gimli-2026-12-08)). `runs/course.yaml` sets `loop_hz` 100 and `rc_hz` 200, timed on Gimli. Guidance no longer refuses BEGIN_FLIGHT in RATE before its own `/fc/link` carries the FC's rate curves: it waits, and the first link that has them builds the hover law (ENTER_TAKEOFF still refuses without them). A 60 s `watch` run logged with `camera.mkv`, and every file it saved. Scripts that log the graph while the drone is carried. The ROS 2 graph page checked against the code. Gimli's USB tether drops traced to the Windows laptop's setup, with the fix. At the merge with `main`, `drone.launch.py` kept Batch 2's `record_video` (default on) | `c613327`, `b46bf29`, `d851c5d`, `909aad7`, `530eb25`, `15c536b` and the merge |
| 2026-12-08 | **The first flights of the ROS 2 graph**: se3 in RATE with `ml_gsc` on the venue course `pq1_walked_frodo_0212`. Gimli, five flights, both laps to the stop and landed (0047-0051: `ml_gsc_pq1_walked_frodo_0212_tilt00_lap60.yaml`, then its `lap45` twin four times). Legolas, the same day: a RATE cage hover (0010), an se3 stationary hover (0011), then four course flights with the camera 15 deg up (0012-0015: `venue_15deg_lap35`, `_lap30`, `_lap25` twice; COURSE 78.2 s down to 56.1 s; the run report's numbers are in `calibration/legolas/README.md`). Every flown run file sets `gate_map_view_corr: true` | `e8d9029` (tag `flown-2026-12-08-gimli-course-x5`), `f6abbd0` (tag `flown-2026-12-08-legolas-course-15deg-x4`) |
| 2026-12-08 | The flight audit's Batch 4A (Jack). The research and study folders are removed (every file is at the tag `archive/pq2-full-research`); the GSC calibration is `native/gsc/calib/gsc_e2l_calib.json`, the main net's detector config `runs/detector/ml_main_net.yaml`, PQ1's se3 tables `courses/pq1/` (43 pruned, 45 stay); the simulator's scenarios and scorers are under `sim/`. No flight behaviour changed; a board needs a push and `ros2_ws/build.sh` before its next launch. Debrief: `archive/batch4/BATCH4A_DEBRIEF.md` | `5517b1a` |
| 2026-12-09 | The flight audit's Batch 4B (Jack: option K). The Python launcher `./run` is deleted: a flight is the ROS 2 launch typed on the board, and nothing launches `onboard/start_sequence.py`, which is kept as the reference the C++ sequencer's tests fly against (`onboard/test_seq_native.py` and the three tests that import it) until a C++ test of `sequencer_core.cpp` replaces them. `tools/ros2/bundle.py` and the kept tools no longer import the Python program (the bundle of every planned run file is byte for byte what it was). `./walk-course` no longer records a walk and `onboard/test_walk.py` is gone ([Recording a walk](runbooks/walk-the-course.md#recording-a-walk)). The day-one matrix loses checks 18 and 19 (the fallback's). The generated API pages are replaced by [The flight graph's nodes](reference/nodes.md). Nothing of it has run on a board. Debrief: `archive/batch4/BATCH4B_DEBRIEF.md` | `6ef071a` |
| 2026-12-09 | Batch 4's Close (Jack). The audit's boxes are ticked for 4A and 4B; `C3.3` and `C3.4` stay open until a C++ test of the sequencer replaces the tests that fly `start_sequence.py`. This page and the front pages no longer say the graph has not flown. The batch's plan and decisions are in `archive/batch4/`. Open in Batch 4: Stage 4C (the filter, fusion, tracker and controller twins), `DX6`, `DX7` | Batch 4 Close |
| 2026-12-09 | After the Close (Jack). `tools/check_fast.py` is the fast check before a commit (`DX6`): every course file and se3 table against its recorded sha256, the installed models against the manifest, the no-environment test, the generated pages ([Contributing](contributing.md#before-a-commit)); `environment.yml` gains `pytest` and loses `pymavlink`. `README.md`'s directory list is one tagged line for each top-level entry (`DX7`). The commands on this page, in `README.md` and in [Deploy and fly](runbooks/deploy-and-fly.md) write `DRONE` for the airframe's name (`DOC4`). `calibration/gimli/README.md` gives Gimli's own hover throttle. Held until after the final (Jack, 2026-12-09: "we want zero unnecessary churn on the core code while we focus on sub-10 s flight prep"): Stage 4C with `C3.3` and `C3.4`, the rest of `DX3` and of `DX8`, 4A's open review findings, a combined debrief | Batch 4, after the Close |

## On a board: Gimli, 2026-12-08

Props off, the FC never armed (`bench: true` or `watch`), `detector_mode` ml_gsc, the Orin at 25 W, `640295b` plus `alex_dev`.

| Check | Result |
|---|---|
| The tick and the RC stream at `loop_hz` 100 / `rc_hz` 200, live and on the bench replay (`diagnostics/2026-12-08_gimli_loop100_rc200`) | the tick 10.0 ms p50, p99 10.9-11.4, none reached 2 ticks; 200 RC frames a second; the MSP round trip and the 200 Hz IMU barely moved; CPU unchanged. Live, the main net cut more frames (267-353 of ~1400, the morning's 59-177), not isolated |
| RATE's start-up, bag off, live (`diagnostics/2026-12-08_begin_flight_rate_curves`) | the old guidance refused BEGIN_FLIGHT in 7 of 7 start-ups; the fix built the hover law from the FC's curves in 6 of 6 and refused in none |
| `tools/ros2/test_fc_link_node.py` on Gimli, old guidance and the fix | the two new checks FAIL with the old, PASS with the fix; the other 35 PASS with both. "The estimate old" fails with both (throttle 1400, want 1310): not investigated |
| RATE's start-up, bag on (`sink:=rosbag2 bag_on_drone:=true`) | **BEGIN_FLIGHT not received** in 2 of 2 (finding 2, open: below) |
| A 60 s `watch` run with video (`diagnostics/2026-12-08_gimli_video_logging`) | `0037_watch`, 66 MB in 8 files: `camera.mkv` 62.6 MB (H.264 1920 x 1080, 30 fps, 1879 frames, every one decoded), `flight.aigplog` 30,330 records, none dropped, the trailer present. The video began 1 s before the run opened and the log 9.6 s before (the code before Batch 2's video pre-roll) |
| A 300 s `watch` run, no video (`diagnostics/2026-12-08_gimli_carry_logging`) | `0036_watch`: 129,012 records, none dropped, closed by itself |

## What was checked without hardware

### 2026-12-08, the audit's Tier 3

On a laptop (WSL, RTX 2060), on top of `a085be1`; the old code's results are from a clean copy of that commit. The last row is the merge with `e57cdc7`.

| Check | Result |
|---|---|
| The workspace | builds; `test_guidance_se3` 11/11 |
| `scenarios/unit_tests.yaml`, 42 items | 0 failed; `test_look_rehearsal` and `test_camera_tilt_survey` skipped as before, and the two node tests, which need the workspace sourced and were run by name |
| `tools/ros2/test_fc_link_node.py`, `test_vision_rows.py` (new), `test_run_file.py` | 39/39; all pass, two of its checks fail on the old build; 85 passed and 3 skipped |
| **Failing on the old code too, the same tests** | `test_map_fusion_native` 15, `test_eskf15_full` 2, `test_fusion_native` 1, `test_map_fusion_oosm` 1; `test_camera_native` stops where there is no `jpegenc` |
| GSC's output, 65 s of flight 0185 at quarter speed, old build against new, its time limit off | 1,950 frames, 3,175 instances and 200 published rows, all identical bit for bit |
| `drone.launch.py`, dry, a fake FC and a test camera whose stream ends every 20 s | three restarts, pictures again after 0.2 s; frame numbers and times only rise, in the log and in what the video's muxer is given. **A stand-in plugin wrote the video** |
| The same, `gsc_node` killed after READY, and ended in the air | back to PREFLIGHT after 19.8 s; in the air one ERROR within 0.3 s and the flight goes on |
| Gazebo, `course_gazebo_tilt00_lap60`, n = 3 before and 3 after | 23/23 gates and no strike in all six. Tracking rms 0.128 / 0.127 / 0.122 m before, 0.121 / 0.130 / 0.134 after; least margin 0.16 / 0.21 / 0.23 and 0.25 / 0.21 / 0.22 m; accepted rays' median 0.72-0.84 and 0.76-0.86 deg (the 0.5 bar is missed as before) |
| The same course with `v1pv2_gsc`, n = 1 before and 1 after | 23/23 and no strike in both; tracking rms 0.143 and 0.155 m |
| **Merged with `e57cdc7`** (`loop_hz` 100, `rc_hz` 200): `unit_tests.yaml`; `test_fc_link_node`; Gazebo, the first course, n = 3 | 42 items, 0 failed; 41/41; 23/23 and no strike in all three, tracking rms 0.128 / 0.125 / 0.134 m, least margin 0.21 / 0.19 / 0.18 m |

### 2026-12-08, new drones and Jetsons

On a laptop (WSL, RTX 2060), on top of `537207f`.

| Check | Result |
|---|---|
| The workspace | builds |
| `scenarios/unit_tests.yaml`, 41 items, on the tree merged with `c96bc1b` | 0 failed; `test_look_rehearsal` (no built workspace in the copy tested) and `test_camera_tilt_survey` (old OpenCV) skipped |
| `tools/ros2/test_fc_link_node.py`, `test_run_file.py` | 39/39, its frozen estimator in PREFLIGHT fails on the old build; 53 passed and 3 skipped |
| `drone.launch.py`, dry, a fake FC and a test camera, GSC in one process and in two | the video begins within 0.07 s of the log's first frame, with 301 frames before the arm, and is complete after a Ctrl-C. **A stand-in plugin wrote it**: this laptop has no H.264 or Matroska plugin |
| `gsc_node` frozen 20 s at the start | PREFLIGHT is not ready on "GSC ready", then READY once it is released |
| `tools/preflight_day_one.py --laptop`, the day-one run file | 16 PASS, 3 SKIP, 1 FAIL: Gollum's ANGLE range (item 1 above). With `v3_gsc` the replay fails too: V3's GPU code is not built for this card |

### 2026-12-07, the audit's blocking fixes for RATE

On a laptop (WSL, RTX 2060), the commits tagged `batch-1` on top of `a85c5f2`; the old code's results are from a clean copy of that commit.

| Check | Result |
|---|---|
| The workspace | builds; `test_rate_level` 4/4, `test_guidance_se3` 10/10. `test_v3_lane`, `test_net_refine` and `test_v3_gpu_comps` cannot run on this card: check S1 |
| `tools/ros2/test_fc_link_node.py`, `test_run_file.py`, `test_traj`, `onboard/test_telemetry_stall.py` | 32/32; 39 passed and 3 skipped; 87/87; 5/5 (its attitude-only case fails on the old code) |
| `scenarios/unit_tests.yaml` | what can run here passes; `test_look_rehearsal` (no GStreamer) and `test_camera_tilt_survey` (old OpenCV) skipped |
| **Failing on the old code too, not fixed** | `test_map_fusion_native` the same 15, `test_fusion_native` 1, `test_eskf15_full` 2, `test_start_sequence` in real time (18 and 18 before, 16 and 17 now, not the same ones each run) |
| The replay's 17 fake flights | as the old code byte for byte with the removed 1.5 s wait put back, but for one message. **The committed baseline is out of date** ([Replay](testing/replay.md)) |
| Gazebo, `course_gazebo_tilt00_lap60`, n = 1 | 23/23 gates, no strike, least margin 0.24 m (0.27 in the recorded 4 m run), tracking 0.122 m rms (0.125), takeoff and hover 6.5 s (10.4). Accepted rays' median 0.85 deg misses its 0.5 bar, as the recorded run's 0.78 did. The bridge was not used: the hover was within 5 cm; only `rung0` flies it |
| `guidance_node` frozen 1.5 s in COURSE, SITL in RATE, no Gazebo, n = 1 | levelled: 14 deg at most, under 6 within about 0.5 s, height within 7 cm. Then 3.4 m off the path, 38 deg of bank for a moment, and the course finished |
| `estimator_node` frozen 1.0 s, the same, n = 1 | levelled after 0.2 s (29 deg at most), **but the estimate did not recover**: 2.3 m off when it came back, 11 m 4 s later, no accepted fix, and the flight landed on the corridor rule (open, below) |

### 2026-12-06, the course map's solve: its stopping rule, a course map as a prior, a stack as one frame

Windows, Python 3.12.14 (numpy 2.5.2, scipy 1.18.1, pandas 3.0.5); the replays in WSL Ubuntu 22.04 (Python 3.10.12, numpy 1.21.5,
the worktree's native modules), the ML net through onnxruntime 1.16.3 on the CPU.

| Check | Result |
|---|---|
| `tools/replay/run.py one replay gollum_0185` (V1pV2, as flown) against `regression/baseline/gollum_0185` | the same 10,506 sightings, methods and bearing flags; measurements within 3e-12 m in range, 1e-8 in a normal; the FC stream byte-identical |
| The same with `--gate-detector V3`, and with the ML net's rows (`tools/replay/v1pv2_frames.py --gate-detector learned`, `runs/candidates/offline_best_2026-11-05.yaml`; then `run.py --sightings`) | 10,841 and 6,442 sightings; solved: 11 of 11 each. Stacks apart: 0.121 m / 1.53 deg (V3), 0.125 m / 1.67 deg (ML); tied: 0.114 m / 1.31 deg, 0.112 m / 1.57 deg |
| `tools/slam/trace_solve.py` and `slam_run.py` + `score_plots.py` on flight 0185, a stack tied (the default) | 23 front-end landmarks, `stacks_tied 1` on passes 2 and 3, 11 of 11, **0.099 m** plan rms, 1.67 deg heading; the two figures in [Course mapping](architecture/course-mapping.md#worked-example-flight-0185) redrawn. `--free-stacks`: 0.111 m, 2.50 deg, as before; with no prior and stacks apart, gates and keyframes bit-identical to before the day's changes |
| Synthetic full walks (`synthetic:full@60`), against their truth | PQ1: 1.4 → 1.3 cm with the stack tied. `stacks` (two stacks, a tall gate, a side-by-side pair): both stacks tied and nothing else, 1.1 → 1.0 cm. PQ1 rebuilt (gates 2, 4, 6, 8 and the 9 stack moved 0.15-0.50 m) with the original map as a prior: 95-104 % of each move kept at 0.5 m and at 0.2 m |
| pytest `tools/slam`, `tools/test_no_environment.py`, `tools/test_scenario.py`; `tools/gen_docs.py --check` | all pass (the commit's message has the count); 65 generated files match |

### 2026-12-06, the docs refresh (no setting changed)

WSL Ubuntu 22.04 (Python 3.10.12), the worktree's native modules built (`native/build.sh`, CPU only; no TensorRT).

| Check | Result |
|---|---|
| The quick suites, `python3 tools/scenario.py scenarios/unit_tests.yaml` | 1/1 passed, every file (22 min) |
| `flight_client/test_docs_generated.py`; `tools/gen_docs.py --check` | pass; 65 generated files match |
| Every edited run yaml (`runs/course.yaml`, `gazebo*.yaml`, `walk.yaml`, `candidates/offline_best_2026-11-05.yaml`, `planned/manual.yaml`, `scenarios/course_gazebo_default.yaml`) | comments only: each loads to the same data as before |

### 2026-12-06, Fix 1 the course's default

In WSL Ubuntu 22.04 (Python 3.10.12), a fresh clone of the commit, native and `ros2_ws` built (`-DAIGP_TRT_ROOT=/opt/trt103`).

| Check | Result |
|---|---|
| `tools/ros2/bundle.py --run` on every `runs/planned/*.yaml`, before and after | the four files on `runs/course.yaml` (`ml_gsc_course`, `ml_gsc_course_tilt00_lap60`, `v3_gsc_course`, `manual`) differ only by `DET_V2_BEARING_NO_NORMAL` true (params, the detector's `publish.bearing_no_normal`, its worker params) and the fusion's `bearing_range_ratio` 1.5, with their sources, and the profile layer's text and sha256; `ml_gsc`, `v3_gsc`, `v3` (on `course_0185`) identical |
| 0185 through `drone.launch.py bench_replay:= fly:=true`, `ml_gsc_course_tilt00_lap60.yaml` with the day-one audit's bench stand-ins, scored at the flown tilt +1.31 | 5489 accepted ranged, 4440 valid / 13 wrong, worst valid gap 3.70 s, fused 0.117 / 0.186 m, 0 main rows beyond 99 %, 0 wrong-gate bearings, 0 of 390 bearings with a normal: the A/B's F1 arm (4434 / 14, 3.70 s); bundle equal to that arm's but for paths, domain and commit |
| pytest `tools/ros2/test_run_file.py`, `onboard/test_run_profiles.py`, `onboard/test_run_config.py`, `flight_client/test_bearing_range_ratio.py`, `test_bearing_no_normal.py`, `test_net_border.py`, `test_docs_generated.py`, `tools/test_no_environment.py`, `tools/test_preflight_engines.py`, `test_preflight_modes.py` | 61 passed, 3 skipped (`test_run_file`'s node-binary checks look for the nodes in the default build) |
| scripts `tools/test_preflight_standins.py`, `test_preflight_tilt_table.py`, `onboard/test_manual_flight.py`, `onboard/test_gate_detector_modes.py`; `tools/gen_docs.py --check` | all pass; 65 generated files match |

### 2026-12-05, the course map's step-through and figures

On the owner's laptop: Windows 11 with the `aigp` env (Python 3.14.2, numpy 2.4.6, scipy 1.17.1, pandas 3.0.3), and WSL Ubuntu 22.04
(Python 3.10.12, numpy 1.21.5, scipy 1.8.0, pandas 1.5.3, matplotlib 3.5.1, OpenCV 4.5.4). No file of the solver changed, so the rest of
`tools/slam` was not run again.

| Check | Result |
|---|---|
| `tools/slam/trace_solve.py` on flight 0185 (Windows) | every stage printed; its front end agrees with `gate_slam.run`'s; 11 of 11 gates, 0.111 m plan rms; 24 s |
| `tools/slam/trace_solve.py synthetic` (Windows) | agrees with `run()` under the walk's settings; 11 of 11 gates, 2.4 cm; 35 s |
| `tools/slam/score_plots.py` on 0185's `slam_run.py` folder | plan rms 11.1 cm and heading rms 2.50 deg, `score.json`'s own; the two figures in [Course mapping](architecture/course-mapping.md#worked-example-flight-0185) |
| `tools/slam/test_slam_run.py`, `tools/test_no_environment.py`, `flight_client/test_docs_generated.py` (WSL) | 13 passed (`test_slam_run` 8, three of them new) |
| `tools/gen_docs.py --check` (WSL) | all 65 generated pages match their source |
| `mkdocs build --strict` (the `aigp-pq2` env, mkdocs 1.6.1) | passes; every anchor the new pages link to exists in the built site |

### 2026-11-28, the course map on other courses

Synthetic walks only, on the same laptop. `diagnostics/2026-11-28_slam_tracks/README.md` has everything.

| Check | Result |
|---|---|
| 119 synthetic walks of 11 courses: PQ1 and ten test tracks (loops, a slalom, two lanes, a figure of eight, stacks with a gate out of reach and a double-wide pair, a 100 m course, a tight one, three random). Three walks, two detectors, five seeds; every frame hides what is behind it | **the full walk:** on 10 of 11 courses every gate found, no extra landmark, the map's shape 0.6-2.4 cm (2.9 cm worst over five seeds). **The way through:** 732 crossings scored, none wrong, no false ones. **Against the start box:** 1-6 cm with a gate 6-8 m away in view, 6-58 cm when the first gate comes 13-20 s into the walk. **Does not map:** gates 40 m apart (2-3 of 6). **Facing ahead only:** a figure of eight's halves 28-37 cm out |
| The faults the study found, fixed | the gyro's bias read through a slow first turn (0.43 deg/s against 0.30: the figure of eight fell apart, now 1.6 cm); a start that sees no gate put the map's origin 21 cm off the pad (now on it); the oval scored with every gate named after the one opposite (0185 unchanged at 0.111 m); the synthetic PQ1 walk went back through gate 6 |
| PQ1's synthetic walks made again | through each gate 2.4 cm (1.9 before the walk stopped crossing gate 6 backwards); round them 1.5-1.9 cm, unchanged ([Walking round the gates](runbooks/walk-the-course.md#walking-round-the-gates)) |
| `tools/slam` tests (WSL, Python 3.10) | 89 passed, `test_tracks.py` included |

### 2026-11-24, on `7297799b` plus `6f0d1443`, `e573fbd2` and `16184d60`

Run on the owner's laptop: Windows 11, WSL Ubuntu 22.04 (Python 3.10.12, numpy 1.21.5, the board's line), no `nvcc` and no TensorRT in
WSL.

| Check | Result |
|---|---|
| The regression replay's 17 fake cases (`tools/replay/run.py check`), against the baseline rewritten that day | all `SAME` on the Python stack and with every C++ switch alone and together (`--native-fc`, `-est`, `-ctl`, `-log`, `-seq`, `--native-all`), first on `ce7b5e9e` and again after the fast-forward to `7297799b` (40 commits: the lost exit, the estimator's pad, the flight record changed none of them); `onboard/test_replay_baseline.py` passes |
| The regression replay's `gollum_0185` | not run: the recording is not on this laptop (`local.yaml` names no `flightlogs:`). Its baseline is unchanged from before 2026-11-17, so expect at least the drone line (2026-11-17) and the battery wording (2026-11-18) to differ; read every difference before rewriting it ([Replay](testing/replay.md)) |
| The quick suites (`scenarios/unit_tests.yaml`, 35 files; `python3 tools/scenario.py`) | all pass, with WSL's Python 3.10 and no ROS sourced: `tools/slam` 38, `test_scenario` 48 (1 skipped), `test_no_environment` 4, the preflight's three (engines 3, stand-ins, modes 11), `test_look` 22, `test_mode_probe` 40, `test_cuda_required` 2 (1 skipped), the models' three, GSC's three, `test_map_fusion`, `test_lost_exit` 6, `test_walk` 9, `test_run_config`, `test_tilt_tables`, `test_vis_gaps`, `test_run_profiles`, `test_determinism` 11 and the rest. `tools/ros2/test_fc_link_node.py` and `test_look_rehearsal.py` skip, saying why: they need ROS 2 and the built workspace. (until 2026-12-08 `test_determinism` and `test_run_config` drove `./run`, which listed the drones from the tracked `jetson-mirror/target/<drone>/`: a copy of the tree without that folder fails them) |
| `mkdocs build --strict` | passes (mkdocs 1.6.1, mkdocs-material 9.7.7, mkdocstrings 1.0.6, pymdown-extensions 12.1). It failed until eight pages missing from the nav went in (`V3_EXPOSURE.md`, five design notes under `architecture/`, `runbooks/dla-engines.md`, and `architecture/light-mainnet-design.md` of 2026-11-23), links into `diagnostics/` (outside the site) became paths, and `#every-mode-timed---all-modes` in four pages became the heading's real id, `#every-mode-timed-all-modes`. The 2026-11-12 note that `pymdown-extensions` must be below 10.17 does not hold for these versions |
| `tools/gen_docs.py --check` | all 64 generated pages match their source |
| `tools/test_no_environment.py` | 4 passed (in the quick suites above) |

How the fake cases were brought back (2026-11-23/24): every case stopped at startup on "no drone is named" (since 2026-11-17), so
`fake_common` names `--drone bilbo`, what the baseline was made with. Every remaining difference was read and traced to the owner's
2026-11-18 decisions (the battery and lost-track wording everywhere; `link_loss`, `link_silent` and `stall_guard` now hold instead of
landing, killing or descending); three cases added on 2026-11-18 had no baseline; and under `--native-fc` the harness recorded no RC
setpoints and the stall guard's old 0.35 throttle (the C++ flew the same; only the record was stale). Then the baseline was rewritten.

### 2026-11-11 (kept for its evidence)

| Check | Result |
|---|---|
| The course map | the synthetic walk: 11 of 11 gates, 1.9 cm plan rms. Walking round the gates instead of through them: 11 of 11, 1.5-1.9 cm, but no direction of travel ([Walking round the gates](runbooks/walk-the-course.md#walking-round-the-gates)). Flight 0185's own sightings: 0.111 m with nothing known of the course (2026-11-18), 0.109 m given PQ1's stand heights. A full-course Gazebo flight (the course law in RATE, V3): 11 of 11, 0.093 m. Gazebo's Betaflight has no barometer, so a simulated flight's map has no height datum |
| The whole no-hardware suite on a fresh build | no new failures from the merge of `main`. Failing before and after: `test_detector_names`, `test_v3_partial_range_conditioning`, `test_plant_realism` (2); `onboard/test_start_sequence.py`'s six "hovered near 0.6 m" checks, all passing since 2026-11-22 (`ebe84138`) |

## Where things live

| What | Where |
|---|---|
| The rules for agents and contributors | `CLAUDE.md` (no environment variables, no allow list; the two non-violations), [Contributing](contributing.md) (how to edit this wiki, which pages are generated) |
| The profiles | `runs/course.yaml` (the se3 default), `runs/course_0185.yaml` (the fallback, what 0185 flew), `runs/gazebo_se3.yaml` (the simulator's se3); the layers in [Configuration layers](configuration/layers.md) |
| The drone launch's run files | `runs/planned/ml_gsc_course.yaml` (the default), `ml_gsc_course_tilt00_lap60.yaml` (day one's first autonomous run: camera 0 deg, 57.0 s a lap), its as-flown-fusion fallback `ml_gsc_course_tilt00_lap60_asflown_fusion.yaml`, the same two on the venue course (`ml_gsc_pq1_walked_frodo_0212_tilt00_lap60*.yaml`), `manual.yaml`, `ml_gsc.yaml`. Every planned file flies ML + GSC, those still named after another detector too (2026-12-10; [Flying another detector](runbooks/use-gsc.md#flying-another-detector)); resolved by `onboard/seqlib/run_file.py` and `tools/ros2/bundle.py` (`--run FILE --print` shows what a file resolves to) |
| The ROS 2 graph | `ros2_ws/src/aigp_nodes/launch/` (`drone`, `look`, `replay`, `gazebo`, `sim`, `racing`; shared: `aigp_launch_common.py`). `ros2_ws/src/aigp_nodes/src/` holds four groups. The flight stack: `fc_link_node`, `estimator_node`, `guidance_node`, `sequencer_node`, `logger_node`. The gate path: `ml_gsc_node` by default; `ml_vision_node`, `vision_node` and `gsc_node` in the other modes; they are built from `image_source_node`, `gate_detector_node` and `ml_detector_node`. The stand-ins: `sim_node`, `log_replay_node`, `look_node`. The launch's self-check: `mode_probe`. Each one's topics, and which launch starts what: [The ROS 2 graph](architecture/ros2.md#the-nodes) (checked against the code 2026-12-08) |
| The C++ | `native/`: `eskf` (the ESKF and the map fusion's host), `control` (the course law, se3 in `control/traj`), `fc_link` (MSP, the RC stream, the stall guard), `detector_v2` (V3, CUDA), `gate_net` (the main net's decode, the CPU DCC), `gsc`, `sequencer`, `sim` (the plant and sensors); built by `native/build.sh` |
| The Python sequence (a test reference since 2026-12-08: nothing launches it) | `onboard/start_sequence.py`, `onboard/seqlib/` (options and defaults in `args.py`), `flight_client/` |
| se3's tables | `courses/pq1/traj_loop21_yaw_tilt*.csv` and their manifest `traj_loop21_yaw_tilts.json` (the venue course's: `courses/pq1_walked_frodo_0212/`); made by `tools/traj/make_tilt_tables.py` from `tools/ros2/plant/gollum_plant.yaml` |
| Day one | `tools/preflight_day_one.py` and `tools/replay/preflight_standins.yaml`; `look.launch.py` and `tools/look_eval.py`; `mode_probe` ([Mode probe](runbooks/mode-probe.md)) |
| A new Jetson | `onboard/provision.sh`, `ros2_ws/install_deps.sh --jetson`, `onboard/msp/setup_jetson_uart.sh`; when something does not answer, `onboard/camera-bind-check.sh` and `onboard/msp/msp_bench.py` ([Deploy and fly](runbooks/deploy-and-fly.md#day-one-on-the-drone), step 3) |
| The models | the README's Models table; `tools/models_manifests/models-2026-12-08.txt` (GSC g04 since 2026-12-08: rebuild its engine); `tools/fetch_models.sh`; engines by `onboard/net_engine.py` on each machine ([Get the models](runbooks/get-the-models.md)) |
| The FC and the drones | `onboard/fc_config/gollum/` (the saved dumps), `calibration/gollum/` (only `camera_intrinsics.json` is read at run time), [Gollum](drones/gollum.md) |
| The simulator | `tools/scenario.py` and `sim/scenarios/*.yaml`, with its scorers in `sim/tools/` (`scenarios/*.yaml` are the unit suites, the fake and replay checks and the SLAM cases; [Run anything from a yaml](runbooks/scenarios.md)), `tools/ros2/plant/gollum_plant.yaml`, `tools/betaflight/`; [The simulator](architecture/simulator.md) |
| The regression replay | `tools/replay/` (`run.py`, `cases.yaml`, `harness.py`), `regression/baseline/` ([Replay](testing/replay.md)) |
| The tests | `scenarios/unit_tests.yaml` (the quick suites), [Running the tests](testing/running-tests.md), [Test inventory](testing/test-inventory.md) (generated) |
| What belongs to one machine | `local.yaml` (gitignored; `local.example.yaml` lists the keys: the flight logs' root, ROS, the WSL distribution, the results) |
| Flight logs | never in the repository: under `local.yaml`'s `flightlogs:` on a machine that has them; the board keeps every run (`./sync-drone.sh DRONE pull`) |

How work reaches `main`: push to `main` only, fast-forward, never a force push (Neel, 2026-12-06; [Branches](BRANCHES.md)); no other
branch is pushed (the `new_slam` mirror stopped).

## The simulator

What it is: the real Betaflight 4.4.3 firmware built for the PC (`tools/betaflight/build_sitl.sh`; its patches change only the PC
plumbing, and add DShot with RPM telemetry and a lockstep mode), configured from Gollum's 2026-09-22 dump
(`tools/betaflight/sitl_setup.py`; three hardware settings refused; for RATE, `--rate` leaves out the ANGLE aux range); Brian's
first-principles plant, with the MSP gyro and the armed pad as noisy as Gollum's since 2026-11-22; Gazebo Harmonic headless with the
venue look; and the ROS 2 C++ graph. The stack's MSP link to the SITL is the same C++ `fc_link` code as on the drone.
[The simulator: specification](architecture/simulator.md) has the detail.

What it does not cover:

- **`start_sequence.py`.** The simulator flies the C++ graph, whose course law is the port of the Python one (the replay regression
  holds the port to it). The Python stack that flew 0185 has never run against the SITL; its C++ MSP link takes
  `tcp:HOST:PORT`, so it could be, but nothing wires it up.
- **An FC change after 2026-09-22.** The SITL is configured from that dump.
- **The camera stage** (rolling shutter, exposure, sensor noise) and **the learned detector** need `nvcc`, the models and TensorRT. The
  2026-11-22 runs had them (`ce7b5e9e`); this laptop's WSL has no `nvcc` and no TensorRT (2026-11-24), so its runs are the lens alone
  (`stage: false`) with V3.

### The camera 25 deg up (2026-11-20 to 2026-11-22)

`sim/scenarios/course_gazebo_tilt25.yaml` (`6e3ef0a8`): the default profile with the 25 deg table and Gazebo's camera mounted 25 deg up.
The tables of 2026-11-22 (`ce7b5e9e`) against those of 2026-11-21, in Gazebo with `ml_gsc` on TensorRT and the camera stage at 10 ms,
25 deg, 3 runs each:

| | 2026-11-21 tables | 2026-11-22 tables |
|---|---|---|
| gates | 23/23 every run | 23/23 every run |
| worst gap with no fix | 2.13-2.23 s | 1.38-1.40 s |
| gaps over 0.25 s | 7 | 2 (the 9t pass, each lap) |
| least gate margin | +0.36..+0.40 m | +0.37..+0.42 m |
| near-gate estimate p95 | 0.10-0.12 m | 0.09-0.10 m |
| wrong rows accepted (over 10 deg) | 198-205 (57-68) | 191-200 (63-70) |

`tools/traj/vis_gaps.py` predicts the worst gap from the table alone: against the 2026-11-20 Gazebo V3 runs, 2.20 s predicted and
2.12-2.21 measured at 25 deg, 1.77 and 1.70-1.82 at 15. With the simulator's IMU made as noisy as the real one (2026-11-22), 2 of 6
tilt-25 course runs lost gate 1 at HOVER (0 of 5 without the gyro model); with the estimator's pad fix as well, 0 of 6 V3 runs
(`5fa2832a`, `7117bbe3`). Simulator only and provisional: the plant is extrapolated at speed.

The rows below are `python tools/scenario.py scenarios/<file> --repeat N` (plus the first single run, where there was one) on the
owner's laptop (WSL Ubuntu 22.04, no CUDA). Lockstep makes a Gazebo run nearly the same each time, so a failure that repeats is one
cause, not chance.

### The camera tilted up for a faster lap (2026-11-12)

Branch `camera_tilt`. The camera 15 deg up (the heading planned for it), se3's table timed at a 65 deg tilt limit and the near-field
rule at 5 m: **laps 24.8 s against 30.5 s, 5/5 flights both laps, 23/23 gates, least margin +0.26..+0.38 m**, est - truth 0.082 m rms
(0.077 that day), truth - plan 0.106 (0.087). 15 deg beat -2.2, 10 and 20 at every speed flown. It took a simulator-only pad bar
(`--pad-max-reproj-px`: tilted up, Gazebo's whole gate 1 solves at ~2 px, over the start pose's 1.0) and the near-field rule further out
(the faster tables struck 9b after bearings of 9t/9b from 2-4.5 m threw the estimate). `scenarios/course_gazebo_se3_cam15.yaml`;
`diagnostics/2026-11-12_camera_tilt/README.md`. Simulator only. `runs/course.yaml` flies neither this table nor 15 deg: the owner chose
25 deg on 2026-11-21.

### se3 tuned and the estimator fixed (2026-11-12)

Two pieces of work on se3 in the simulator, each with its own write-up. Both are *simulator only*: nothing here has flown.

1. **The controller.** It flies on the ESKF's attitude (`att_source: eskf`), with tuned gains, Betaflight's own throttle path and 30 ms
   of delay compensation (`diagnostics/2026-11-11_se3_tracking_error/README.md`).
2. **The estimator.** It no longer fuses near-field bearings, weights the map term at the survey's measured error, uses the simulator's
   own camera delay and corrects the accelerometer's age (`diagnostics/2026-11-11_estimator_error/README.md`).

Confirmed on 10 flights of the unmodified scenarios (`course_gazebo_se3.yaml` 5, `course_gazebo_default.yaml` 3,
`course_gazebo_se3_v3_level.yaml` 2). All 10 flew both laps, 23/23 gates, with no strike, and every scorer passed: `gates`, `track`,
`freeze`, `seq_check`, `link`, `fixes`, `esterr`, `clocks`, `timing`.

| Horizontal, m | 2026-11-11 | se3 tuned | and the estimator fixed |
|---|---|---|---|
| est - truth, rms | 0.22-0.26 | 0.18-0.23 | **0.075-0.081** |
| est - truth within 2 m of a gate, p95 (`esterr`'s bar 0.30) | 0.37-0.54 | 0.36-0.46 | **0.14-0.16** |
| est - reference (the controller's own error), rms | 0.19-0.22 | 0.10-0.12 | **0.06** |
| truth - reference, rms | 0.26-0.33 | 0.20-0.27 | **0.082-0.092** |
| least gate margin | +0.04..+0.26 | +0.07..+0.29 | **+0.26..+0.38** |

Of the estimator's four settings, `runs/course.yaml` keeps the measured map term (and has the view correlation); the near-field rule
and the accelerometer's age are back to 0, as 0185 flew (2026-12-06; [Before the first se3 flight](#before-the-first-se3-flight), item 4).

### In RATE (2026-11-11)

| Scenario | Passed | What happened |
|---|---|---|
| **`course_gazebo_default.yaml`: `runs/course.yaml` itself, the default, with only the simulator's differences** | **5/5** | Both laps, 23/23 gates, least margin 0.04-0.22 m, 65 s on the course, no strike. With the board's detector budget (`DET_V2_BUDGET_MS 30`, `DET_V2_PIPELINE`), which the 11 runs below did not have |
| **`course_gazebo_se3.yaml`: se3 in RATE, camera and V3 (`--gate-upright level`) on Gazebo, lockstep Betaflight** | **6/6** | Both laps, 23/23 gates, least margin 0.05-0.18 m, 65 s on the course, no strike |
| **`course_gazebo_se3_v3_level.yaml`: the same with V3_LEVEL** | **5/5** | Both laps, 23/23 gates, least margin 0.04-0.26 m, 65 s on the course, no strike |
| `course_gazebo_rate_v3.yaml`: the course law in ACRO, camera and V3, the same setup | 1/5 | One flew both laps (23/23, about 198 s on the course). Three struck the stacked gate (9t once, 9b twice, one of them on lap 2); one left the 4 m corridor at the end of lap 1 |
| `course_gazebo_rate_v3_level.yaml`: the course law in ACRO with V3_LEVEL | 0/5 | All five struck the stacked gate: 9t four times on lap 1 (0.3-1.4 m/s), 9b once on lap 2 (3.2 m/s) |
| `hover_sim_rate.yaml`: a 20 s hover, Betaflight's real-time SITL in RATE, no Gazebo | 5/5 | "hover complete" every time, height within 2 cm, true drift 0.19-0.24 m |

On 2026-11-11 se3's own bars still failed on every run, with either detector. The estimate's horizontal p95 within 2 m of a gate was
0.37-0.54 m (bar 0.30; V3_LEVEL 0.37-0.49, V3 0.41-0.54). Rays more than 10 deg off were 3.5-4.0 % (bar 3), and the capture-time shift
was 10-15 ms (bar 10). All three pass since the estimator's fixes of 2026-11-12 (above).

### In ANGLE (2026-11-11; no longer flown)

| Scenario | Passed | What happened |
|---|---|---|
| `course_gazebo_angle.yaml`: the course law in ANGLE, camera and V1pV2 (the flown detector), lockstep Betaflight | 0/6 | Five struck gate 9t about 76 s into the course and landed a second later on the estimated-speed cap. One cleared 9t, then left the 4 m corridor at the end of lap 1 |
| `course_gazebo_angle_v3.yaml`: the same with `--gate-detector V3` ([Fly the V3 detector](runbooks/fly-v3.md)'s command) | 0/5 | All five struck the stacked gate on lap 1 (up to 3.4 m/s); one was also 4.1 m off the path |
| `course_gazebo_angle_v3_level.yaml`: the same with V3_LEVEL | 0/5 | All five struck 9t or 9b; one cleared lap 1 and struck gate 9 on lap 2 |
| `course_sim_fake_gates.yaml`: the course law in ANGLE, gates seen from the true pose, no camera, no Gazebo | 4/6 | 23/23 gates when it finished. Two struck in the 9b-to-10 stretch on lap 2 |
| `hover_sim.yaml`: the hover in ANGLE | 9/10, then 3/3 | One landed "above the ceiling" (finding 4); 3/3 after the scenario's ceiling was raised to 2.0 m |
| `fake_hover.yaml`, `fake_course.yaml`: the fake FC and toy plant | 10/10 each, on the order of the phases | The fake has no sideways physics: it checks the sequence, not the hold or the course |

### What the runs found

1. **se3 flies the full course in RATE with either new detector; the course law does not.** se3: 16/16 (the default profile 5/5, V3
   6/6, V3_LEVEL 5/5), then 10/10 with the tuning and 10/10 with the estimator's fixes as well (2026-11-12). The course law: 1/10 in
   ACRO (V3 1/5, V3_LEVEL 0/5), 0/16 in ANGLE over three detectors.
2. **The course law's failures are the stacked gate 9t/9b, in either FC mode.** In V1pV2's five ANGLE strikes the estimate was
   1.1-2.6 m from the truth in the seconds before. `diagnostics/2026-10-16_sim_against_0185_at_pq1_settings/` found the same: on the
   estimate, every simulated flight ended at gate 9, while the same law on the true map flew the whole course. se3 passes the same gate
   on the same estimator and detector, through a different reference and controller.
3. **The course law can oscillate at its 10 deg tilt cap.** In ANGLE and in ACRO, one run each left the 4 m corridor at the end of
   lap 1. In the ANGLE one the roll command sat at about +-9.5 deg and the cross-track swung 2.6, 2.9, then 3.6 m; the estimate was
   within 0.06 m of the truth. (The 0185 replay in `regression/baseline/gollum_0185` also ends on the corridor rule, 4.0 m off the path
   at s 206 m; the real flight ended with the pilot's disarm before any such landing.)
4. **The hover law's ceiling is close to its hover.** The climb overshoots by 8-11 cm (the estimate peaked at 1.47-1.50 m over a
   1.39 m hover), and `onboard/autonomy.yaml`'s `fence_up` is 1.5 m: one ANGLE hover in ten landed on it. A hover at the course's
   1.35 m has 15 cm. (`hover_sim_rate.yaml` flies with the ceiling at 2.0 m.)

## Running things

- **Anything, from a yaml, on any machine:** `python tools/scenario.py scenarios/<file>.yaml [--repeat N] [--dry-run]` (a simulator scenario: `sim/scenarios/<file>.yaml`)
  ([Run anything from a yaml](runbooks/scenarios.md)). Kinds: slam, fake, sim, replay, tests, setup. Each file holds every option of
  its run and its pass mark; the results and a `summary.json` go to `~/aigp_results/<name>/<time>/`. The ANGLE scenarios say so in
  their description.
- **The simulator on a new machine:** `python tools/scenario.py scenarios/setup_sim.yaml` builds both SITLs (and installs Betaflight's
  own ARM compiler inside its clone, which Betaflight's Makefile wants even for the PC build), Gollum's four configurations (two of them
  RATE: `gollum_lockstep_rate`, `gollum_dshot_rate`), the ROS workspace and the native modules. Parallel simulator runs take their ROS
  domain, gz partition and Fast DDS ports from a committed slot (`tools/ros2/sim_isolation.yaml`, `--slot NAME`).
- **The regression replay** runs under Linux with the board's Python line (3.10, numpy 1.21.5) as `python3 -s`, after
  `native/build.sh`: `python3 -s tools/replay/run.py check [CASE ...]`, `--native-fc` / `-est` / `-ctl` / `-log` / `-seq` /
  `--native-all` for the C++ stages ([Replay](testing/replay.md)).
- **What belongs to the machine** is in `local.yaml` (`local.example.yaml` lists the keys): where the flight logs, ROS, the workspace,
  Betaflight and the results are, and on Windows which WSL distribution has ROS.
- **No environment variable is read or set anywhere in the tree, and there is no allow list** (Neel, 2026-11-11, 2026-11-17 and
  2026-11-23). `tools/test_no_environment.py` scans every file, docs and usage lines included. The two things that are not violations
  are in `CLAUDE.md`: sourcing ROS 2's own setup scripts, and a third-party child handed a value from a committed file. GSC's switches
  are node parameters ([Use GSC](runbooks/use-gsc.md)).

## Open, and whose call

The eight items [before the first se3 flight](#before-the-first-se3-flight) come first. Besides them:

| Item | Decision or work |
|---|---|
| **The estimator after a gap of about 1 s in COURSE** (2026-12-07) | found by freezing `estimator_node` in the simulator (above). The drone holds level, but the estimate comes back 2.3 m off and drifts. The cause is not investigated and the old code was not tried. Whether a Jetson can ever stall it that long is unknown: check S6 shows stalls over 0.2 s |
| **BEGIN_FLIGHT lost with the bag on** (2026-12-08, finding 2 of [Timing](architecture/timing.md)) | with `sink:=rosbag2 bag_on_drone:=true` the session starts 21-25 ms after the link opens and BEGIN_FLIGHT goes out before guidance listens (`/seq/guidance_cmd` is reliable but volatile), so guidance logs neither outcome. ENTER_TAKEOFF builds the law then, as before. Not fixed; the flight form logs to `flight.aigplog` without the bag |
| **`test_fc_link_node.py`'s "the estimate old" on the Jetson** (2026-12-08) | fails on Gimli with the old and the new guidance alike: throttle 1400 (the transmitter's stall guard) where 1310 is wanted, so guidance's frames did not reach the link in that part of the test. Not investigated |
| **Four FC settings no check stops a flight on** (2026-12-08) | `serial_update_rate_hz` 2000, `acc_lpf_hz` 10, `small_angle` 180 and `dshot_bidir` ON. PREFLIGHT takes an IMU from 40 Hz up, so an FC left at 100 may pass. The day-one preflight could read all four in the saved dump: not decided |
| **The gyro's age: measure it on a real log before any non-zero `ESKF15_IMU_LAG_S`** | flown 0 (0185) and 0 now (Neel 2026-12-06). The simulator's 0.005 s (`runs/gazebo_se3.yaml`) is the lockstep SITL's (5.5 ms against the plant's rates); the analytic gyro filter chain on Gollum's dump is 2.4-5.9 ms at 0-3 Hz depending on where the notches sit ([decisions](history/decisions.md#2026-12-06)), a reference only. Method: the same kind of real log as the accelerometer's, e.g. the gyro against the camera's own rotation (the frames' feature flow or the gate bearings in a yaw sweep on the pad), then a replay A/B before it flies |
| **The accelerometer's age: measure it on a real log before any non-zero `ESKF15_ACC_LAG_S`** | flown 0 (0185) and 0 now. Unmeasured on the drone: the simulator's 13 ms is the lockstep SITL's, and the analytic filter delay (Betaflight 4.4.3's acc_lpf_hz 10 PT2 minus the gyro's filters, about 14-18.5 ms at 0-3 Hz, [decisions](history/decisions.md#2026-12-06)) is a reference number only. Method: a real log that makes it observable, e.g. a deliberate throttle step in the pad hover (the body-z specific force against the gyro-quiet step, with the motor's own lag taken from the sim plant or the RPM telemetry), then a replay A/B on that log before it flies |
| The regression replay's `gollum_0185` | check it where the recording is (`run.py check gollum_0185 --flightlogs DIR`, or `flightlogs:` in `local.yaml`); read every difference; if each traces to a known change, `run.py baseline gollum_0185` there and commit it |
| The tables of 2026-11-22 (`ce7b5e9e`) and the detectors' tilt line (`4e5eeb67`) | the owner's: each moves what flies and is its own commit to drop (the 2026-11-21 tables come back byte for byte with `make_tilt_tables.py --kf-args "" --via-edit --yaw-args "--objective view"`) |
| The Gazebo scenarios after the `ml_gsc` launch default | `course_gazebo_default`, `course_gazebo_se3`, `course_gazebo_se3_v3_level` and `course_gazebo_tilt25` give no `detector_mode`, so they launch `ml_gsc`, which needs TensorRT and the models (this laptop's WSL has neither). `course_gazebo_se3_cam15` gives `v3`; `detector_mode:=none` names the empty mode (`9bc8bce0`). `course_gazebo_se3_v3_level` needs another answer (`v3` types `--gate-detector V3`) |
| The stacked gate 9t/9b under the course law (finding 2) | estimator, detector or reference work; it matters for the fallback, `course_0185`. The 2026-10-16 diagnostic has the mechanism |
| The hover ceiling (finding 4): raise `fence_up` or lower the hover | the owner's; it changes a flight default |
| Fly `start_sequence.py` against the SITL | wiring: sim_node and the SITL without the C++ stack, the Python stack on the SITL's MSP port |
| The camera stage and the learned detector on this laptop | the CUDA toolkit in WSL (the RTX 5070 Ti needs CUDA 12.8 or later), TensorRT, and the models (`tools/fetch_models.sh`, the team Drive) |
| The course map on a real walk | the first real walk ([Walk the course to map it](runbooks/walk-the-course.md)) |
| The course map with the camera 25 deg up | the walk's synthetic numbers are through gollum's file at -2.2 deg. With the flight mount, a gate at chest height 3.5 m out sits near or below the bottom of the picture if the drone is carried level; carried nose-down or not is untested (`diagnostics/2026-11-28_slam_tracks/`, section 7) |
| The course map's front-end association near a stacked gate | PQ1's 9t, seen only from 14-18 m (the `open` walk, frames hiding), joins 9b's landmark: the match radius is 1 m + 10 % of range in 3D. A fix changes every solve, 0185's included |

Closed since 2026-11-12: how work reaches `main` (push to `main` only, Neel 2026-12-06); the parser's simulator-only guard on se3 (owner, 2026-11-20); the environment read outside the checked scope
and then the allow list itself (2026-11-17, 2026-11-23); `new_slam`, `camera_tilt` and `slam-no-course-knowledge` merged into `main`;
the pad refusing a 25 deg camera (2026-11-22, `bcfc7c22`); `mkdocs build --strict` and the regression baseline of the 17 fake cases
(2026-11-24); the decision log's gap from 2026-11-12 to 2026-11-23 (2026-11-24).
