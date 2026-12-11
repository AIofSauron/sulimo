# Decision log

Every decision that shaped the stack as it stands, newest first. Each entry gives **the date,
the decision, the evidence** (a run ID, a commit, a measurement) and **where it lives now**, so
the reasoning can be found in the source. Commits with a hash are in this repository; the
`(old repo)` ones are in `AIGP-Physical-Qualifier`.

The log was seeded on 2026-09-25 from the comments in `onboard/autonomy.yaml`,
`runs/course.yaml`, `flight_client/params.yaml`, `onboard/seqlib/args.py`, `run`,
`calibration/README.md`, [Provenance](provenance.md) and the git log. Add to the top: see
[Contributing](../contributing.md).

## 2026-12-10

**ML + GSC is the default of every trajectory, and the drone launch's console is quiet** (Alexander: "Make ML+GSC the DEFAULT on ALL
configurations going forward and current configurations for trajectories"; "when running trajectories, we only want it to print the following",
"make a flag that can turn on the old output").

- **The detector.** `ml_gsc` was already the launch's default (2026-11-23), but nine files in `runs/planned/` flew another detector. They now
  hold their `ml_gsc` twin's run, under their old names (Alexander: "switch them to ML+GSC and ensure that that is the default for all
  trajectories moving forward"): `v3`, `v3_gsc`, `v3_gsc_course`, `ml`, `v1pv2_gsc`, and the `ml_` and `v1pv2_gsc_` files of the day-one and venue
  courses. **So they are no longer fallbacks**: the main net alone is `detector_mode:=ml` typed on any planned file, and V3 or V1pV2 need a run
  file of their own ([Flying another detector](../runbooks/use-gsc.md#flying-another-detector)). `hybrid12_25`, `hybrid15_25`, `splits12_25` and
  `splits15_25`, which left the detector to the launch's default, state it. The profiles `runs/course.yaml` and `runs/gazebo_se3.yaml` say
  `learned` and `gpn` instead of `V3`, which changes no launch (the mode's options outrank a profile); `runs/course_0185.yaml` stays what 0185
  flew. `tools/ros2/test_run_file.py` fails on a planned file in any other mode.
- **The console** (`ros2_ws/src/aigp_nodes/launch/quiet_console.py`, `drone.launch.py` only): the target lap (from the se3 table, gate 1 to
  gate 1), the drone and whether the props are on, the camera angle, the detector; then a line when something is done (preflight, armed,
  engaged, takeoff, each lap, course, landed, the log saved), and one line for each warning and error (Alexander: "Show warnings").
  **`verbose:=true` is the console as it was**, and so is `log_level:=info`. Nothing that flies reads any of it, and `events.txt`,
  `resolved_run.json` and the flight log are the same either way.
- **The lap time** is new: nothing measured it. `logger_node` times the estimated position from one crossing of gate 1's plane to the next
  (`native/control/lap_timer.hpp`) and logs a `lap` event. Worked out the same way from the logs of 13 recorded flights (Gimli 0047-0051,
  0065-0067 and 0081, Legolas 0012-0015), every lap is within 0.03 s of its table's.

## 2026-12-09

**The audit's Batch 4: the research code leaves the tree, the Python launcher goes, the Python program stays as a test reference** (Jack,
2026-12-08 and 2026-12-09; items `C1.1`-`C1.7`, `C2.1`-`C2.4`, `DX5` and `DOC5` in stage 4A, `C3.1`, `C3.2`, `C3.5`, `DOC4` and `DOC6` in stage 4B, of
`COMPETITION_FLIGHT_AUDIT.md`).

- **4A (`5517b1a`).** The research and study folders are removed from the tree, and every file is at the tag `archive/pq2-full-research`
  (`git show archive/pq2-full-research:PATH`), not in a second repository. Three things a flight reads were moved out of them first, the same
  bytes: the GSC calibration to `native/gsc/calib/gsc_e2l_calib.json`, the main net's detector config to `runs/detector/ml_main_net.yaml`, PQ1's
  se3 tables to `courses/pq1/` (43 pruned: the slow paces and the 3 m loop; 45 stay). The simulator's scenarios and scorers are under `sim/`;
  its launch files, `tools/ros2/plant/` and `tools/sysid/` stay where they were (decision 10).
- **4B (`6ef071a`), option K** (Jack, 2026-12-08: "keep start_sequence.py strictly as the test reference for test_seq_native.py (and the three
  tests that import it) until standalone C++ tests (Option G) replace them after the final"). The launcher `./run` is deleted; the program stays
  and nothing starts it. Deleting it (`C3.3`, `C3.4`) waits for a C++ test of `sequencer_core.cpp`. The configurations the C++ modules are handed
  moved out of the program into `onboard/seqlib/core_cfg.py`, so `tools/ros2/bundle.py` and the kept tools no longer import it.
- **`./walk-course` no longer records a walk** (decision 3). A walk is recorded with `python3 ~/target/sysid_logger.py --name walk` and its
  sightings are made on the laptop; `manual_flight.py` cannot, it logs only from an arm to a disarm (Jack, 2026-12-09: "good catch, keep it as
  written").
- **Left as they are** (Jack, 2026-12-09): `start_sequence.py` is still pushed to boards until G and D; the ten comment lines in the run yamls
  that name `./run` ("leave them alone so bundle hashes don't churn"); `cal` not executable in git.
- **The evidence.** No setting, gain, threshold or model hash in any run file's bundle differs: 4B's bundle set is byte for byte `main`'s without
  it (215 of 215 files at `37a7bee`), 4A's differs only in the paths and hashes of the files it moved. Both stages were checked on a laptop and
  independently reviewed, and neither has a recorded flight. `archive/batch4/`: the two debriefs, the two reviews, the plan, the 17 decisions.
- **After the Close, the same day:** `DX6`, `DX7` and the rest of `DOC4`. `tools/check_fast.py` verifies every course's files and
  tables against their recorded sha256 itself and runs `tools/fetch_models.sh --verify-only`, which decision 15 did not list: the test
  it named for the manifests (`tools/test_model_manifest.py`) notices no edited hash, and no test noticed one edited in the venue
  course's `course.json`.
- **Held until after the final** (Jack, 2026-12-09: "we want zero unnecessary churn on the core code while we focus on sub-10 s flight prep"):
  Stage 4C (the filter, fusion, tracker and controller twins) with `C3.3` and `C3.4`, the other half of `DX3`, the rest of `DX8`
  ("log_level:=warn is enough for now"), 4A's open review findings, a combined debrief. All further cleanup is paused until then
  (Jack, 2026-12-09).

## 2026-12-08

**The drone launch's console is quiet by default: `log_level:=warn`** (Alexander, 2026-12-08: on Gimli's cage hover the nodes' INFO lines hid when to
arm). A new launch argument, `log_level` (`debug | info | warn | error | fatal`, default `warn`), is handed to every aigp node as ROS's own `--ros-args
--log-level`, so the console keeps the banner, the phases (`phase WAIT_ARM ready: the pilot arms on the transmitter` is the cue to arm), the verdicts and
every FAIL / WARN. The settings table is printed only at `info` / `debug`; resolved_run.json always has it. `log_level:=info` (typed, or in a run file's
`launch:`) is the console as before. events.txt and flight.aigplog are the same at every level; `~/.ros/log` and `/rosout` lose the INFO lines at `warn`.
Lives in `aigp_launch_common.py` (`log_level_args`), `seqlib/run_file.py` `LAUNCH_DEFAULTS`, `seqlib/launch_keys.py`.

**The audit's Tier 3: the estimator's inputs, the camera, GSC's threads and the launch** (Jack, 2026-12-08; items 3.1-3.10, 4.8, M3-M6, P9 and P10 of
`COMPETITION_FLIGHT_AUDIT.md`; debrief `archive/batch3/BATCH3_DEBRIEF.md`). The control law's gains, the weights, the courses and the tables did not change.
- **V1pV2's and V3's upright test uses the ESKF's attitude at the picture's capture time**, not the newest one, and the detector sends no attitude with its
  sightings unless it is the FC's. The fusion levels with its own attitude at the capture time. Only runs with `att_source: eskf` change (`course`);
  `course_0185` uses the FC's. That includes `ml_gsc`, the day-one default: each of its frames used to give the fusion the newest attitude.
- **The frame that ends LOST is scored on the heading tolerance that let it out** (`map_fusion.cpp` / `.py` `lost_exit`). On the narrower one a row could leave LOST
  and be refused as `no_match`, frame after frame. 180 made-up cases, before and after: 80 and 85 recover, 5 and 0 loop, 95 and 95 never leave LOST, none
  takes the wrong gate. `gate_map_reloc` stays `land`. Every frame that is not an exit is as before to the last bit.
- **se3's prediction uses the throttle that was sent.** It used the one asked for, also where the slew or the range cut it: 28 of 6037 and 19 of 6088
  COURSE ticks in two simulator flights. The throttle itself is not changed.
- **The camera starts again in flight** (Jack). A pipeline that ended, or no picture for 3 s (10 s for the first one after a start), is `camera_failed`; the node stops and starts
  it about once a second until it works, then `camera_restarted`. Before, the flight went on without a camera to the end. Frame numbers and times go on:
  the video's and the log's times never step back.
- **The camera runs on the system's monotonic clock, or not at all.** `gst_pipeline_use_clock`, and any other clock at the start is an error. Nothing
  in the flight could tell a picture stamped on another clock.
- **The sensor mode is not pinned in code** (Jack): read it on each board ([Calibrate a drone](../runbooks/calibrate-a-drone.md), step 7).
- **The MSP decoder goes on behind a false header.** One byte is dropped, not the window, and a v2 length over 512 is not a header. A stray `$` could hold back good replies,
  and a false long v2 header up to 64 kB of them. Closing the port empties the decoder.
- **GSC's CPU threads are started once**, not for every loop of every frame, and a texture copy waits on its own stream. The output is the same. What it saves on the Orin is unmeasured.
- **The timing check (`mode_probe`) sets up its two nets one after the other.** The nets' set-up could overlap the other's graph capture. It waits for the decoded clip before it takes the lock.
- **What is typed at a relaunch applies.** A recorded run (`run:=bundle.json`) took its recorded value over a typed launch argument, without a word. `bench_replay` is typed
  every time, like `fly:=true`: never from a yaml or a record. `gsc_engine:=` alone on the default GSC pair gives the node no ONNX, not the default one.
- **The planned camera tilt and the one the detectors are told must agree** within `pad_tilt_tol_deg` (4 deg), or the launch is refused: `camera_tilt_planned_deg` against `DET_CAMERA_TILT_DEG`.
- **`gsc_node` that has ended is seen.** PREFLIGHT is not ready, a drone that was READY goes back to PREFLIGHT, in the air it is one ERROR event and the flight goes on, and the launch prints it at once. ROS notices a
  clean exit after 0.1 s and a kill after about 20 s.
- **A `fastdds_profile: local` run on another ROS middleware is refused.** The profile that keeps the graph on the drone applies to Fast DDS only.
- **Three fallbacks on the venue course** (`runs/planned/`): `ml_...`, `v1pv2_gsc_...` and `ml_gsc_..._asflown_fusion` of `pq1_walked_frodo_0212_tilt00_lap60`.
- **`native/CMakeLists.txt` and `native/cmake_equiv.sh` are gone** (Jack). They did not build; `native/build.sh` and the ROS workspace are the two builds.
- **One flight per launch stays.** `--service` starts its second flight without the first one's reports.
- **Left as they are, checked:** `3.5` (the pad's range and the `gpn` noise), `M4`, `M5`, `M6(a)`-`(c)`. The reasons are in `archive/batch3/BATCH3_DECISIONS.md`.
- **Evidence, on a laptop only**: `unit_tests.yaml`, 42 items, 0 failed; the suites run by name fail on the same tests as before and no others; GSC's rows on 1,950 frames of flight 0185 are the same bit for bit with its time limit off. Gazebo, `course_gazebo_tilt00_lap60`, three flights before and three after: 23 of 23 gates and no strike in all six, tracking 0.122-0.128 m rms before and 0.121-0.134 after, least margin 0.16-0.23 and 0.21-0.25 m. An independent review of the whole diff (`archive/batch3/BATCH3_REVIEW.md`) found no defect in the code.
- **Not yet on hardware.** Checks S10-S13 of the [day-one test matrix](../runbooks/day-one-test-matrix.md#the-rate-safeguards-of-2026-12-07-on-the-jetson-and-the-fc).

**`drone.launch.py` records `camera.mkv` by default, as `main` has it** (Alexander, 2026-12-08, at the merge of `main` into
`alex_dev`). `alex_dev` had added its own `record_video` argument that afternoon, default off. Batch 2's (below) defaults it on, starts
the file at the log's `preroll_s` and closes it on a joined thread, so the merge took `main`'s whole. `record_video:=false` leaves the
video out. A logging run on Gimli with the earlier code (`diagnostics/2026-12-08_gimli_video_logging`) found the video's pre-roll
was 1 s against the log's 9.6 s, which Batch 2's change addresses. That change has not been run on a Jetson.

**In RATE, guidance waits for the FC's rate curves at BEGIN_FLIGHT instead of refusing it** (`guidance_node.cpp`: `on_link`,
`curves_missing`). Alexander, 2026-12-08: "Make the fix for it and double check that it would fix the fc link error". This replaces
the morning's "document them, no change" for finding 1 of [Timing](../architecture/timing.md) ("Found at session start").

- **Why.** A refusal at BEGIN_FLIGHT comes in WAIT_ARM, where `request_land` does nothing, and it switched off the sequencer's
  landing on a guidance error for the rest of the flight.
- **Why in guidance, not in the sequencer.** The first attempt held the session until the sequencer's own `/fc/link` had the
  curves. Guidance still refused in 2 of 2 runs, because its own subscription lagged the sequencer's.
- **Evidence.** `diagnostics/2026-12-08_begin_flight_rate_curves`, Gimli, unarmed, bag off:
  - HEAD refused in 7 of 7 start-ups;
  - the fix refused in 0 of 6 and built the law from the FC's curves in all 6;
  - `tools/ros2/test_fc_link_node.py` has two checks for it.
- **Unchanged.** If the curves never come, ENTER_TAKEOFF refuses and the sequencer lands from TAKEOFF. ANGLE still flies the default
  curves. With the bag on, BEGIN_FLIGHT can still be lost (finding 2, not fixed).

**Model weights policy: default to Neel's newest pushed weights (`g04`, `models-2026-12-08`)** (Jack, 2026-12-08).
- Supersedes Alexander's `cdcd38f` note that kept Gimli on `models-2026-12-06` (`c1117ab4e256...`). Whenever weights disagree across
  branches or drones, default to whatever newest weights Neel has pushed (`tools/fetch_models.sh` from in-repo `ml_detector_models/`).
- Active GSC ONNX: `gsc_e2l_640x384.qb_int8.onnx` (`g04`, sha256 `0768637d87a1...`) with `gsc_e2g_bg_max: 0.50`. Any Jetson holding an
  older `12-06` `gsc_e2l_640x384.qb_int8.int8.engine` must delete and rebuild it (or activate its pre-built `g04` engine on Gimli) after
  pushing; since `c3ae0db`, `gsc_node` and `mode_probe` print a launch WARNING whenever an engine sidecar's `onnx_sha256` disagrees with the
  ONNX on disk.

**Measured venue course (`courses/pq1_walked_frodo_0212`) rebuilt on the 4 m half-loop across all tilts and paces** (Jack, 2026-12-08).
- `courses/pq1_walked_frodo_0212` (pulled from Frodo's walk `0212` in `c96bc1b`: 11/11 gates, 0.08 m RMS vs walk `0202`, Gate 7–8 8.08 m
  vs 8.06 m tape) originally shipped with `--half-loop-m 3.0` and only unpaced `0..45°` plus `tilt00_lap60` + twin.
- Updated `courses/pq1_walked_frodo_0212/course.json` to `--half-loop-m 4.0` (matching Jack's 2026-12-07 4 m decision in `courses/pq1`)
  and regenerated the core 44 tables (22 `table` + 22 `face_gate` twins: unpaced `0..45°`, plus `lap45` and `lap60` at tilts `0..25°`)
  so every camera tilt and primary flight pace travels through the as-measured gate centers. The slower debug paces (`lap75` `--v-max 3.5`,
  `lap90` `--v-max 3.0`, `lap105` `--v-max 2.5` at `0:25:5`, and `lap210` `--v-max 1.27` at `0:5:5`, plus their `--heading face_gate` twins)
  were intentionally left unbuilt for now to avoid delaying push/testing; fill any of them in later with
  `python3 tools/traj/make_tilt_tables.py --course pq1_walked_frodo_0212 --drag 0.243 0.243 0.0 --tilts <range> --paced <name> --gen-args "--v-max <v>"` (and again with `--heading face_gate`).
- Added `runs/planned/ml_gsc_pq1_walked_frodo_0212_tilt00_lap60.yaml` (day-one 0° `lap60` run file on `pq1_walked_frodo_0212`, `drone: gimli`,
  overrideable for any other airframe via `drone:=NAME`).

**Bringing up new drones and new Jetsons** (Jack, 2026-12-08; items 2.1-2.12, S1, S2, S4 and D1-D5 of `COMPETITION_FLIGHT_AUDIT.md`;
debrief `archive/batch2/BATCH2_DEBRIEF.md`). Nothing in the control law, the estimator, the fusion or the detectors changed.
- **RATE only is the standard FC set-up: no ANGLE range** (Jack). The transmitter has two switches, ARM (AUX1) and MSP OVERRIDE (AUX5), so
  the audit's separate ANGLE switch is not available. `course_0185` needs `aux 5 1 4 900 2100` added in the CLI and a new dump, and `course`
  needs it removed again. Every FC setting and what checks it: [Calibrate a drone](../runbooks/calibrate-a-drone.md), step 2. Four have no
  check that stops an autonomous flight: `serial_update_rate_hz`, `acc_lpf_hz`, `small_angle` and `dshot_bidir`.
- **A run file flies on another drone with `drone:=NAME`, typed** (Jack), not with a copy per drone and not from `~/.drone_name`. The file's
  `fc_dump:` is another drone's then, so it is dropped unless `fc_dump:=` is typed too (`run_file.build_argv`). A piloted flight has a file per drone
  (`runs/planned/manual_gimli.yaml`), and a walked course's run file names the drone that walked it.
- **A drone keeps one live FC dump.** `./cal` puts the dump from before a calibration in `calibration/<drone>/archive/`, because two dumps and
  none named is refused. The day-one preflight reads the dump the flight reads, never the newest.
- **A relative path in a run file is tried in the current folder, then `runs/`, then the repository.** The order before is kept, so no record changes.
- **A flight of `drone.launch.py` records `camera.mkv`, from the log's `preroll_s` (10 s) before the arm** (Jack). It is closed on a thread that is
  joined, never detached, so the process cannot end in the middle of the file. The look still records from its start (`video_preroll_s` 0).
- **`vision_node` and `ml_vision_node` end their nodes before ROS shuts down.** A Ctrl-C during a run lost the video's last 2 s and its
  `camera_video.json` in the two-process graph. Found in the rehearsal below, not in the audit.
- **PREFLIGHT asks again when the estimator does not answer.** That was a `HostError` outside any check, and it ended the session. The test freezes
  the real `estimator_node` during PREFLIGHT; the old build fails it.
- **PREFLIGHT waits for GSC when GSC is its own process** (`/vision/gsc_status`, "GSC ready"). `ml_gsc_node`, the day-one default, captures GSC's graphs
  before a camera frame can arrive, so the camera check already covered it.
- **A real launch's bundle has no simulator plant.** Building it read about 20 simulator-only settings from the FC's dump, and a missing one would have
  refused the flight on the pad.
- **The Jetson is set up by `onboard/provision.sh`, then `ros2_ws/install_deps.sh --jetson`, before the first push.** No Gazebo, and NVIDIA's OpenCV
  is left alone. The scripts came back from the PQ1 repository ([Provenance](provenance.md)).
- **Gimli starts on Gollum's hover throttle, 0.215 at 23.2 V** (Jack: the same hardware). Frodo's 30 s hold, 0.2113 at 23.6 V, scales to the same. It is
  for the short landing gear; Gollum needed 0.236 on the taller one. Gimli's own replaces it after its first steady hover. PREFLIGHT's rule stays: a value is
  set per drone, never taken from `defaults:`.
- **No tool guesses Gollum.** `plant_compare`, `piloted_velocity`, `time_detector` and `look_eval` take the drone and the camera tilt from the run, or refuse.
- **Evidence, on a laptop only**: the real `drone.launch.py` against a fake FC and a test camera, in both GSC layouts. The video began within 0.07 s of the log's
  first frame, and it was complete after a Ctrl-C. The laptop has no H.264 or Matroska plugin, so a stand-in wrote the file.
- **Not yet on hardware.** No Jetson has run the set-up scripts or written a `camera.mkv` with this code.

**GSC's E2g ring-bg bar is 0.50, up from 0.25** (`gsc_node` parameter `gsc_e2g_bg_max`). Neel, 2026-12-08: a GSC threshold may go
to main with the new value as the default once it is optimised and verified. The bar was:

- 0 new wrong used rows on 0020-0024, for both the flown GSC and g04;
- no correct rows lost;
- better fills and gaps;
- 0019 scored once as the final confirmation.

The ring-bg check rejects a hypothesis when more than this share of its face ring (cells at least 0.1 m inside its edges, at least 20
of them) is background in the net's segmentation.

- **Why ring-bg.** The study took the venue's dev runs, 0020-0024, and looked at the labelled frames where the primary had no correct
  fix. It sorted the groups GSC's base decision rejected by their reason. ring-bg rejected 66 groups that sat on a label, 60 of them
  on a gate GSC covered with no other row. The other reasons barely touched uncovered gates:
  - `print:open` 4;
  - `rule-no-edge` 4;
  - `single` 5;
  - `abstain:n<100` 5.

  On a contact sheet the ring-bg rejections are real gates at about the labelled range. Many are on the strongly rolled 0023 frames.
  The venue's dark floor reads as background inside the ring.
- **Evidence.** Each value is scored against the CoTracker venue labels, 0.25 -> 0.50, summed over 0020-0024, with
  `tools/venue/gsc_venue_eval.py sweep` (branch venue-labels):

  | model | correct partials (all rows) | used full | used partial | wrong used | fills (any) | labels lost / new (used) |
  |---|---|---|---|---|---|---|
  | flown | 217 -> 267 | 353 -> 356 | 172 -> 221 | 0 -> 0 | 480 -> 531 | 0 / 52 |
  | g04 | 535 -> 569 | 367 -> 369 | 462 -> 496 | 0 -> 0 | 716 -> 744 | 0 / 35 |

  The longest labelled run without a fix (primary + GSC) shortens on 0022 for the flown GSC (65 -> 46 frames). No run's longest
  run gets longer. Correct full rows are 2228 -> 2231 (flown) and 2258 -> 2260 (g04).

  0.35 also passed, with about a third of the gain. 0.75 adds only 4 partials over 0.50 (flown).
- **Held-out 0019, scored once at 0.50.**
  - Flown: used partial 285 -> 355, fills 534 -> 599, longest run 164 -> 105 frames, 0 labels lost, 0 -> 0 wrong used.
  - g04: correct partials 924 -> 1004, fills 802 -> 842, longest run 57 -> 40 frames, 0 labels lost. Wrong used stays 1 -> 1 (frame
    982, above); the 20 unused wrong partials stay 20.
- **Not checked.** The relaxed bar adds instances where no label exists: about 460 on 0020-0024, which the labels cannot score. A
  sample sheet shows mostly real gates and a few doubtful partials.
- **Where it lives.**
  - `gsc_decide.cpp` `G_BG_MAX`: 0.25 stays as the reference value, `gsc_report_e2c.E2G bg_max` and the parity tests.
  - `set_e2g_bg_max`.
  - `gsc_node`'s `gsc_e2g_bg_max`, with `run_file.NODE_PARAMS` defaulting to 0.50. The bundle's `node_params.gsc` records it.
  - The offline benches (`mode_probe`, `ml_gsc_bench`) keep 0.25. They are timing only.

**GSC's weights are g04, the venue head edit** (Neel, 2026-12-08: upload once objectively better; the bar was the engine-build
control, 0 new wrong used rows on 0020-0024, and the one 0019 used wrong row shown harmless).

- **What changed.** In `gsc_e2l_640x384.qb_int8.onnx`, 24 values of the float head `net.head.weight` changed: the face and side rows
  of channels 4/36/65/83/95/97/120 (-1.2) and 9/12/26/28/38 (-0.6). These channels fire on the venue's dark, red-grained floor and sit
  at the SiLU floor on the gate ring.
- **What did not change.** The file name, the graph, the INT8 weights, the Q/DQ scales, the bias and the cell cut 0.3.
- **Hashes.** sha256 `0768637d87a1` replaces `c1117ab4e256`. The previous files are in Drive
  `OBSOLETE_DO_NOT_USE/2026-12-08_gsc/`. The manifest is `models-2026-12-08`.
- **Evidence.** `tools/venue/gsc_venue_eval.py` (branch venue-labels `5767b7e`): the deployed decode, print check, pose and gsc_node's
  used policy, scored against the CoTracker venue labels. On 0020-0024, summed used rows:
  - flown engine: full 353/0, partial 172/0, fills (any) 480;
  - the unedited ONNX rebuilt the same way (engine-build control): 347/0, 183/0, 483;
  - g04: 367/0, 462/0, 716.
  - The longest labelled run without a fix (primary + GSC, per run, frames) goes from 112/64/65/58/259 to 62/27/46/39/258.
- **Held-out 0019, scored once.** Used partial 285/0 -> 621/1; fills 534 -> 802; longest run 164 -> 57 frames.
  - The one wrong used row is frame 982: a clipped gate labelled at 26 m that GSC solved at 14.8 m. The fusion path rejects it at
    association (NIS 22.3 against 9.21).
  - Across all rows, the unused wrong partials rise from 1 to 20. Most are the known fake-nested mode at about 1.7x range (frames
    3037-3169), which the flown net shows too.
- **Where it lives.** Branch venue-wsp, `tools/learned/venue_wsp/README_g04.md` and `EDITS.md` (`2064312`). The QAT checkpoint for the
  fine-tune is in WSL `~/wsp_ready/gsc_g04/best.pt`.
- **Engines.** `gsc_node` does not re-check an existing engine against its ONNX, so every machine must delete
  `models/learned/gsc_e2l_640x384.qb_int8.int8.engine` and rebuild it ([Get the models](../runbooks/get-the-models.md) step 4).

## 2026-12-07

**The fixes the flight audit called blocking, before se3 flies a real drone in RATE** (Jack, 2026-12-07; items T1, 1.1-1.9 and P1-P8
of `COMPETITION_FLIGHT_AUDIT.md`; tag `batch-1`, debrief `archive/batch1/BATCH1_DEBRIEF.md`). In RATE a centred stick holds the bank it has, so what was a safe fallback in ANGLE is not one here.
- **Nothing in the software drops MSP override or disarms; it levels and holds, and the pilot owns AUX5** (Jack). In RATE a stalled
  control loop, an estimate older than `rate_stall_s` (0.2 s, its own setting; `stall_s` stays 0.5 s) and stale telemetry all give the
  same command: level on the FC's own attitude at the hover throttle, or zero rates when the attitude is stale too
  (`rate_level.hpp`, used by `fc_link_node`, `sim_node` and `guidance_node`). In LAND a stalled loop and an old estimate keep the
  throttle the landing had reached, since the drone may be on the ground; stale telemetry still holds at the hover throttle (2026-11-18). ANGLE and the Python sequence are unchanged.
- **Each limit is judged while its own source is fresh.** Tilt needs the FC's attitude; the fences, the speed cap and the corridor need
  the IMU. All of them were skipped when either was stale. So the loss of the attitude alone can now end in a landing for a real
  corridor breach, which the rule of 2026-11-18 (stale telemetry is a hold) did not allow. `attitude_gap_6s` in `tools/replay/cases.yaml`
  is that case: the old code was 5.6 m off the path before it landed.
- **se3 starts from where the hover is.** A quintic bridge joins the hover point to the table's first row (`RefTable::bridge_from`; 0.5 to
  2.5 s, longer for a larger offset, none within 5 cm and 2 deg), and the altitude integral carries over. The feedback sees at most 0.5 m
  and 1.0 m/s of error and asks at most 200 deg/s; the corridor check still reads the true error. The recorded 4 m lap60 run peaked at
  0.36 m, 0.46 m/s and 164 deg/s, inside all three. From a hover 1 m away, `rung0`'s plant is asked for about 102 deg/s at most, against
  487 without the bridge and the limits. `thr_slew` stays 0.30, to be looked at again for fast tables.
- **The pad's camera tilt reaches every consumer.** The C++ `retilt_sighting` turns a partial's directions and a row's covariance as the
  Python does, and the estimator publishes the measured tilt (`/est/camera_tilt`) to the detector and GSC nodes. GSC's own mount matrix
  stays the file's: the estimator turns its sightings, and turning the matrix as well would do it twice (Jack).
- **The FC link asks until it is answered, and sends nothing to an armed FC at its start.** It asks for the mode names, the rates and the
  receiver map every 0.2 s until each reply. PREFLIGHT fails without BETAFLIGHT rates and `map AETR1234`, and guidance will not fly
  RATE on assumed curves. A dry run's transmitter never goes above idle, whoever commands it.
- **`accel_scale` is now the gain, 1 / the fit's scale.** The calibration wrote the scale itself, which doubled the error it was measured to
  remove. Bilbo, Frodo and Gollum are corrected in `onboard/autonomy.yaml` (up to 0.9 %), so a replay of 0185 from that file shifts.
- **A drone's hover throttle belongs to the drone.** `runs/course.yaml` and `runs/course_0185.yaml` no longer set it, and PREFLIGHT refuses
  the `defaults:` value on a real FC. `defaults:` gets the battery scaling (`hover_v_ref` 23.2, `hover_v_exp` 1.0); Frodo keeps a constant
  hover (`hover_v_ref: 0`), as it flew.
- **The pad**: `pad_tilt_tol_deg` 2.5 -> 4.0, `hover_s` 4 -> 2 s, `climb_mps` 0.2 -> 0.3, all in `runs/course.yaml`; the pad's 12 m range is
  `--pad-max-range-m`. PREFLIGHT lost its 1.5 s second rest check and the vision cross-check nobody wrote, and no banner suggests
  `--no-start-pose-check` any more. A flight with no gate source still records its camera.
- **Unchanged on purpose** (Jack): `ESKF15_LEVEL_FC_IN_FLIGHT: 0.0`, `course_lost_land_s: 0` and `sigma_p_max: 0`. Software does not force a
  landing on a vision gap.
- **Evidence, in the simulator only.** One Gazebo run of `course_gazebo_tilt00_lap60` (2026-12-07): 23/23 gates, tracking 0.122 m rms against
  0.125 in the recorded 4 m run, no safeguard fired; its hover ended within 5 cm of the start, so it never used the bridge. Then two nodes
  frozen in COURSE on Betaflight's SITL in RATE, one run each. `guidance_node` for 1.5 s: tilt 14 deg at most and under 6 within about
  0.5 s, height within 7 cm, the course finished. `estimator_node` for 1.0 s: 29 deg, then levelled to about 6, but the estimate came back
  2.3 m off and drifted, and the flight landed on the 4 m corridor about 5 s later. That recovery is open ([status](../status.md#open-and-whose-call)).
- **Not yet on hardware.** The level command's stick directions, the wait at an armed start, the receiver map check and 0.2 s against a real
  Jetson's jitter need a props-off bench check before the first flight.

**The 9t/9b half loop's via knot moves from 3 m past 9t to 4 m, and every table is made again on it**
(Jack, 2026-12-07: "Let's make the decision to go to 4m. We should recreate all our tilt/timing tables we've made so far.").
PQ1's drawn track boundary is at N -21.3 and the planner kept 1 m inside it (N -20.3), so the knot sat at 3 m (`--half-loop-m 3.0`, N -19.98; the entry of
2026-11-22, below). The final's wall is **20 ft (6.10 m)** behind the gate (Jack, 2026-12-07, from the venue), which 4 m clears
by 1.83 m after a 0.27 m prop radius.
- **It is worth 2.2 s a lap at lap60 and 1.7 s at lap45**, and the gain is NOT in the loop, which gets slower (4.63 -> 4.70 s).
  A tight loop makes min-snap crawl at 1.25 m/s, the slowest point on the course, and `scale_to_limits` sets ONE global time
  factor from the peak speed, so a peakier profile slows the WHOLE course. Opening the loop lifts the mean from 2.31 to
  2.51 m/s with the peak pinned at 3.82. Measured over `--half-loop-m` 2.0 to 8.0 at `--v-max` 4.5 and 6.0:

  | loop  | lap @ lap60 | lap @ lap45 | peak bank | min thrust | apex to wall |
  |-------|-------------|-------------|-----------|------------|--------------|
  | 3.0 m | 59.17 s     | 44.37 s     | 19.0 deg  | 0.86 g     | 2.83 m       |
  | 3.5 m | 58.64 s     | 43.98 s     | 19.5 deg  | 0.87 g     | 2.33 m       |
  | 4.0 m | 56.95 s     | 42.71 s     | 20.7 deg  | 0.88 g     | 1.83 m       |
  | 4.5 m | 56.64 s     | 42.49 s     | 22.0 deg  | 0.89 g     | 1.33 m       |
  | 5.0 m | 55.84 s     | 41.88 s     | 23.8 deg  | 0.89 g     | 0.83 m       |

- **4.0 m and not 5.0 m.** The curve is not smooth (min-snap's time allocation is non-convex): 3.5 -> 4.0 m is the best half
  metre in the sweep, 1.69 s a lap, and 4.0 -> 4.5 m is the worst, 0.31 s for half the remaining wall margin. 5.0 m leaves
  0.83 m, and the apex is the worst place on the course to be near a wall: the slowest point (1.2 m/s) at the lowest thrust,
  so there is least authority to recover from recirculation. For scale, a full two-lap Gazebo run of the lap60 table held
  0.047 m cross-track rms, but the worst recorded across runs is 0.31 m, and 1.92 m in the run whose estimate drifted at
  172 s (`docs/architecture/ros2.md`).
- **It does not cost sightings where we fly.** At tilt 0 the prediction is unchanged: worst gap 0.13 s, 0 over 0.25 s, a gate
  findable on 100 % of frames, at 3.0, 4.0 and 4.5 m alike. Tilt 10 costs 0.33 s (1.60 -> 1.93 s); tilt 20 IMPROVES, its gaps
  over 0.25 s falling from 4 to 2. Initial flights are at or near 0 deg (Jack, 2026-12-07), so the cost is not paid.
- **The unpaced tables do not gain.** The 25 deg competition table goes from 30.6 to 31.0 s a lap (peak 7.4 -> 7.0 m/s), and the
  unpaced tilt-0 table's worst gap from 0.47 to 0.63 s (3 -> 4 over 0.25 s).
- **The geofence did not move.** `course_fence_box` is built from the course's spline, not the table: its south edge is N -21.98
  (spline -18.98, `fence_margin_m` 3), 1.1 m short of the wall (N -23.08). The 4 m path reaches N -20.98, so it has 1.0 m to the
  fence where the 3 m path had 2.0 m.
- **Simulated once, not flown.** Only the tilt-0 lap60 table, with its planned heading (`course_se3_heading: table`), one run on
  2026-12-07: `scenarios/course_gazebo_tilt00_lap60.yaml` with the detector's pictures recorded, on an RTX 2060 laptop. No other
  4 m table and no face-gate twin has been simulated; every Gazebo result before this entry is on the 3 m half loop. PASS: 23/23
  inside, 0 strikes, laps 56.96 and 57.03 s, tracking 0.125 m rms (max 0.275), the true path's south end N -20.97 (1.0 m to the
  fence). Against the 3 m runs at the same 2 ms exposure with match flight sharpness on (P1 and G2, the 2026-12-06 smoke table below):

  | run | COURSE | gates | least margin | near-gate p95 | accepted rays | median ray | > 10 deg | worst valid gap | wrong rows |
  |---|---|---|---|---|---|---|---|---|---|
  | 3 m, two runs | 125.4-126.7 s | 23/23 | +0.25..+0.27 m | 0.108-0.119 m | 12990-13267 | 0.77-0.80 deg | 89-93 | 0.526-0.547 s | 82-89 |
  | 4 m, one run | 121.8 s | 23/23 | +0.27 m (9t) | 0.143 m | 12550 | 0.78 deg | 67 | 0.588 s | 113 |

  Two valid gaps over 0.25 s, one a lap, both from gate 10 to gate 1 (0.30 s, then 0.59 s), where the 3 m runs had theirs; the
  prediction (0.13 s) models no detector miss there. One run does not say whether the higher near-gate error and wrong rows are
  the loop, the laptop or the run-to-run spread.
- Where it lives: `courses/pq1/course.json`'s `keyframes_args` (`make_tilt_tables.py`'s `KF_ARGS` is only its help text), and every table in `tools/sim_runs/` made again on it (the 10
  per-tilt tables, lap45/60/75/90/105 at tilts 0-25, lap210 at 0 and 5, and a face-gate twin of each). The old tilt-0 lap60
  table is kept at `tools/sim_runs/variants/traj_tilt00_lap60_loop3m.csv`, outside the manifest so no run can resolve it, only
  so `tools/sim_runs/se3_tables.html` can show what moved. A stale table is caught by its manifest sha256, NOT by
  `course.check_table`'s map and knots hashes: `--half-loop-m` is a keyframes option and leaves both unchanged.

**The second heading policy stays `face_gate`; it is not replaced by a look-at-the-next-gate-when-close variant**
(Jack, 2026-12-07, asked for "a simpler policy that simply has the drone look at the next gate in the sequence (if we get too
close to a gate then swap to looking at the next gate in the sequence)", then "Keep face_gate" once the difference was laid
out). `yaw_se3.py --objective face` already points at the bearing to the next crossing's opening centre. It differs only
inside `CROSS_BLIND_M` (1.5 m): instead of swapping to the gate AFTER, it aligns with the gate's own through axis, "so the
nose does not swing round the post it passes". Swapping early would swing the crossing gate's posts across the frame edge at
1.5 m, which is where a partial ring is most likely to be read as a whole one -- sim run 0026 is the recorded case, 9b's
centre at -53 deg in a +-45 deg field read 14 deg off, pulling the estimate 0.5 m sideways. The twins are made across the
whole tilt x pace grid, so a run names a pace with `course_se3_table` and a policy with `course_se3_heading` independently.

**The simulator's extra per-frame edge-spread term is one setting for every drone, named `match_flight_sharpness`, and a run
refuses to start rather than run without it** (Neel, 2026-12-07: "don't make it tied to the drone name. That's ridiculous.
The sim should just have a setting that shouldn't silently turn off or turn on." and "you can't call it blur because that
confuses it with motion blur. Think about a human reading all of this for the first time."; the name `match_flight_sharpness`
is his, 2026-12-07). Real flight frames lose sharpness beyond what motion blur explains, cause unknown; this setting makes the sim's
frames as sharp as real flight frames (fitted on flight 0135). It is separate from motion blur, which the stage models from
the camera's motion during the exposure. The term of 2026-12-06 (below) was loaded by the bundle's drone name, so only a
`gollum` bundle got it; with Gollum, Frodo and Bilbo replaced by four identical airframes, no sim drone would have.
- The setting: `gazebo.launch.py stage_match_flight_sharpness` (default true, whatever the drone; a scenario's
  `launch: {stage_match_flight_sharpness: false}`), `gazebo_world.py --stage-match-flight-sharpness`, the
  `image_source_node` parameter of the same name. Off only by that `false`. On with the fit file missing or unreadable,
  the stage file is not written and the launch stops; on with `stage_sensor:=false` (no sensor model to apply it in), or a
  stage file without the fit, the launch or the node refuses. The effective setting is printed at start and recorded in the
  bundle's `launch_settings.stage_match_flight_sharpness` (on: the fit's path and sha256). `stage.csv`'s columns
  `fb_var_x` / `fb_var_y` are now `sharpness_var_x` / `sharpness_var_y`.
- One fit for every drone: `tools/ros2/plant/gollum_flight_blur.json` moved (`git mv`; knots and fit numbers unchanged,
  its text reworded) to `tools/ros2/plant/flight_sharpness_fit.json`, with a `provenance` field: fitted on gollum's 0135
  before the airframes were replaced (sha256 `b9e2d183...`).
- Evidence, the output unchanged: in WSL, 7,500 draws (Python and C++), their u, four CPU stage frames and four GPU sensor
  frames at 0.2-3.1 m/s are byte-identical between the gollum path at `4aa11ef` and the new path; the stage file of a
  `frodo` or `airframe_1` bundle now equals the old `gollum` one but for the key's name and its records.
  `tools/ros2/test_camera_stage.py` pins the draws' sha256 to the old path's and adds a stage file for any drone and the
  refusal on a missing fit.
- Where it lives: `native/sim_camera/camera_stage.{hpp,cpp}` (`FlightSharpness`, `flight_sharpness_draw`), the CUDA
  stage, the binding, `tools/ros2/camera_stage.py` (`flight_sharpness_load`), `tools/ros2/gazebo_world.py`,
  `ros2_ws/src/aigp_nodes/src/image_source_node.cpp`, `gazebo.launch.py`; [ROS 2](../architecture/ros2.md), "The camera
  stage". The entry of 2026-12-06 below keeps the names it used then.
- Noted: merge `63883d4` brought back the ~1,200 files `cc76855` pruned (`CHECKPOINT.md`, the `diagnostics/` write-ups,
  `docs/BRANCHES.md`, `docs/V3_*.md`, `tools/learned` plans and reports); left as is intentionally for the team to decide.
  This change only changes the sim camera setting, so the old names inside those files stay.

**The per-drone calibration toolchain comes back, at the revision the physical qualifier used** (Neel, 2026-12-07: four
new airframes, "we should ensure that we still have that procedure organized" and "make sure you're pulling the exact
calibration tools we used at the physical qualifiers"). Gollum, Frodo and Bilbo are gone; every new drone needs
`calibration/README.md`'s rows measured from scratch, and nothing in this tree could measure them: the walk-through and
its tools were left behind when the repository was cut ([Provenance](provenance.md), "Left behind"). Thirteen files are
restored from `AIGP-Physical-Qualifier` `918bc2466351080286de69ec68e838ca13125299` -- the tree Gollum 0185 flew -- so what
runs on the new drones is what produced the numbers we trust.

- What came back: `cal`, `tools/calibrate_drone.py`, `tools/imu_calibrate.py`, `tools/survey/calibrate_camera.py`,
  `camera_tilt_survey.py`, `camera_mount_imu.py` and their two tests, `onboard/accel_calibrate.py`,
  `show-camera.py` (row 11), `frame-timestamps.py` (row 12), `override_check.py` and `all-streams.yaml` (row 13).
  `calibration/cal.yaml` was already here and is byte-identical to that commit.
- **Byte-identical to 918bc24 except three environment reads, which this repository does not allow** (`CLAUDE.md`):
  `./cal` resolves its Python from `--python` then `local.yaml` (`python_windows:` / `python:`), as `./walk-course`
  does, instead of `PYTHON` and `LOCALAPPDATA`; `calibrate_drone.py` takes the recorded runs' root from
  `--flightlogs` or `local.yaml`'s `flightlogs:` through `tools/localcfg.py` instead of `AIGP_FLIGHTLOGS`, and no
  longer falls back to a guessed `~/Documents/AI Grand Prix/flightlogs` (it says what to set and stops);
  `camera_mount_imu.py` requires `--drone` instead of defaulting to `AIGP_DRONE` (a drone is always named,
  2026-11-17). Two doc links to pages left behind (`COMMANDS.md`, `DEPLOY.md`) now point at this wiki.
- **`tools/replay/map_adjust.py` is deliberately NOT brought**: row 9's alternative, the mount tilt fitted from a
  logged walk past gates, needs the offline replay chain `replay_vision` + `replay_imu` + `camera_stamps`, none of
  which is in this tree. Row 9's primary tool, `camera_tilt_survey.py`, needs nothing extra, and the pad measures the
  tilt at every start. The course-survey tools beside it (`survey.py`, `survey_tap.py`, `orbit_path.py`,
  `gate_detector_tester.py`) are not brought either: PQ1's survey map is in `flight_client/` and the course is mapped
  by walking it.
- Evidence: each of the thirteen checked by sha256 against `918bc24` before the three fixes; all eleven Python files
  compile on the board's 3.10 line; `tools/survey/test_camera_mount_imu.py` 11 of 11 PASS on both Pythons;
  `test_camera_tilt_survey.py` 10 of 10 PASS on the Windows `aigp` Python and SKIPs in WSL, saying why (its
  `cv2.aruco.CharucoBoard` arrived in OpenCV 4.7; WSL has 4.5.4, and `calibrate_camera.py` needs 4.7 too);
  `./cal gollum --list` and `calibrate_drone.py --list` print the seven steps; with no `local.yaml` the flight-logs
  root is refused with the message naming both ways to set it. `tools/test_no_environment.py` 4 passed,
  `tools/test_scenario.py` 53 passed 1 skipped, `tools/test_push_ships.py` all passed (`push` sends the whole
  `onboard/`, so the four new board tools reach `~/target` with no change), `tools/gen_docs.py --check` 65 files match.
- **Also fixed, a violation the test does not catch:** `calibration/README.md` said `ESKF15_ACCEL_SCALE` and
  `ESKF15_SIGMA_WB0` are "read from the environment at run time" and that `VIS_CAM_OFFSET_M=x,y,z` "overrides at run
  time", and `docs/runbooks/calibrate-a-drone.md` repeated the last one. All three are `flight_client/params.yaml`
  keys, set per drone in `onboard/autonomy.yaml` under `drones.<name>:` and passed by `start_sequence.py`; the pages
  now say so. `tools/test_no_environment.py` passes either way, so its scan does not reach a usage line of this shape.
- Where it lives: the files above; [Calibrate a drone](../runbooks/calibrate-a-drone.md) (its "not in this repository"
  warning is replaced by what was brought, what was changed and what is still absent);
  `scenarios/unit_tests.yaml` (the two tests in the quick suites).

## 2026-12-06

**In the course map's solve a stack is one frame, by default** (Alexander, 2026-12-06: "gate 9 top and bottom should have the same
fixed planar position and heading, the only difference is their height in the map"; then "make it the default"). Two landmarks
within 1.2 m in plan and at least 1.3 m apart in height, the pair `merge_landmarks` keeps apart, share one plan position and one
axis from the second pass (a tie at 1 mm and 0.05 deg); each keeps its height and its way through, since an axis takes its sign from
the crossings and 9t is flown the other way from 9b. It assumes gates, not a course: every stack in `tools/slam/tracks.py` stands on
its lower gate on the same axis, as PQ1's. `--free-stacks` (a scenario's `rigid_stacks: false`) solves them apart, as before.
- Evidence: flight 0185, 0.111 → 0.099 m plan rms and 2.50 → 1.67 deg heading rms (9b 8.6 → 4.1 cm and 6.2 → 1.7 deg, 9t 15.2 →
  4.1 cm); the same sightings re-detected by V3, 0.121 → 0.114 m, and by the ML net, 0.125 → 0.112 m. Synthetic full walks: PQ1
  1.4 → 1.3 cm; `stacks` 1.1 → 1.0 cm, both stacks tied and its side-by-side pair and tall gate left alone.
- Where it lives: `tools/slam/gate_slam.py` (`Cfg.rigid_stacks`, `stacked_pairs`, `Problem(tie_stacks=)`, `map.json`'s
  `stack_with`); [Course mapping](../architecture/course-mapping.md#8-the-passes-run); the runbook's
  [A stack is one frame](../runbooks/slam-how-to-run.md#a-stack-is-one-frame). 0185's numbers in the docs and `test_slam_run.py`
  are 0.099 m from now; the entries below keep the 0.111 m they measured.

**A course map can be given to the SLAM as a prior on the gates, off by default** (`--prior-map MAP`, `--prior-seed`,
`--prior-sigma`, `--prior-yaw-sigma`; a scenario's `slam: prior_map:`). From the second pass, as the stand heights are, each gate
within 1.5 m of an opening is held to it (0.5 m and 5 deg by default, robust), the map turned and shifted onto the solve by four
unknowns of its own, so it holds the course's shape and never its tie to the start; `--prior-seed` also starts the front end from
the openings. Off by default because the course mapped on day one is PQ1 rebuilt with small moves, which a prior would pull back,
and because a map scored against its own prior measures nothing (both tools warn).
- Evidence: a full synthetic walk of PQ1 with gates 2, 4, 6 (turned 8 deg), 8 and the 9 stack moved 0.15-0.50 m, the original
  map as the prior: no move undone at 0.5 m or at 0.2 m (95-104 % of each kept), plan rms 1.3 cm without, 1.2 cm with 0.5 m,
  1.0 cm with 0.2 m; the seed changed nothing. With it absent, 0185's solve is bit-identical (gates and keyframes).
  Its use, a gate the data sees weakly, is not yet measured on real data.
- Where it lives: `tools/slam/gate_slam.py` (`Cfg.prior_*`, `frontend(seeds=)`, `Problem(prior=)`, `align_plan`, `to_map`),
  `slam_run.py`, `tools/scenario.py`, `test_gate_slam.py`; [Course mapping](../architecture/course-mapping.md#a-course-map-as-a-prior-off-by-default)
  and the [runbook](../runbooks/slam-how-to-run.md#a-course-map-as-a-prior).

**The course map's solver stops when no step lowers the cost.** `gate_slam.Problem.solve` used to take a step that lowered nothing
once its damping passed 1e6. That raised the cost by a rounding error, so the relative change came out just below 0, the stopping
test (`rel < tol and rel >= 0`) never fired, and every later iteration did the same up to the 40-iteration cap. Now such a step is
refused and the solve ends at the point it has, which is the minimum.
- Evidence: flight 0185 re-detected by V3 (`--gate-detector V3`) and by the ML main net (`runs/candidates/offline_best_2026-11-05.yaml`,
  onnxruntime on the CPU) through `tools/replay/run.py`, then solved by `slam_run.py`. Before: V3's pass 1 ran 40 iterations, 37 of
  them forced; ML's passes 1 and 2 ran 40 each, 76 forced, and the ML solve took about ten minutes. After: 4 / 3 / 5 and 4 / 2 / 2
  iterations, under two minutes, and the same maps (gates within 4e-11 deg, plan and heading rms unchanged to 6 digits). V1pV2's
  sightings never reached the branch: 0185's solve is bit-identical (0.111 m).
- Where it lives: `tools/slam/gate_slam.py` (`Problem.solve`); [Course mapping](../architecture/course-mapping.md), "Solver".

**Gollum's simulated camera gets an EMPIRICAL in-flight blur on top of the 2 ms pin: the measured extra edge spread of real
flight frames, drawn per frame, mechanism not pinned. Exposure stays 2 ms; 15 ms stays the named worst case; frodo has no
term** (Neel 2026-12-06: "So does the sim need more motion blur? You should add that. That's a huge part of what makes the
simulation useful."; the follow-up: a sim sharper than reality is not acceptable; standing rule: fix the sim to measured
reality). It supersedes the entry below ("no extra camera term, recorded, not modelled") the same day.
- The model (`native/sim_camera/camera_stage.hpp` `FlightBlur`, `SensorModel::extra_var_x/_y`; CPU, CUDA, the binding,
  `image_source_node`, and the Python twin `camera_stage.flight_blur_draw`): per frame u ~ U(0, 1) from splitmix64 of
  (stage_seed, frame); extra variance level(|v|) * var_x(u) along x and level(|v|) * var_y(u) along y (px^2 at the 1920 lens,
  one u for both axes), added to the PSF's in linear light, after the exposure's smear (an anisotropic Gaussian of sigma
  sqrt(psf^2 + var) per axis). level: 0 at <= 0.3 m/s, 1 from 0.8 m/s, flat above 2.2 (no 0135 data past it). Zero draws are the
  PSF alone, bit for bit. Deterministic, no environment variable; `stage_flight_blur:=false` without it; `stage.csv` records each
  draw (`fb_var_x`, `fb_var_y`).
- The fit, on 0135 ONLY (0185 held out; 0127 too short; 0200 is frodo and shows none): airborne frames with s < 0.6 px/ms on both
  axes at 1.5-2.2 m/s, the per-frame q25 edge-LSF variance relative to the run's slow airborne level (v < 0.3 m/s; the pad's view
  differs per run). The stage's own spread (no term, H.264 at the recordings' QP 36) deconvolved, then one secant step through the
  real pipeline: the first recorded run with the term measured less than drawn at the top (H.264 and the edge selection
  saturate), so the drawn variance is larger than the excess it produces (x p90 15 px^2, y p90 34 px^2 drawn). Fit side after the
  step (0135 against the sim with the term, p10 / p25 / p50 / p75 / p90): x 0.29 / 0.50 / 1.49 / 4.39 / 7.17 against
  0.40 / 0.66 / 1.36 / 4.39 / 7.21; y -1.61 / -1.26 / 1.11 / 5.86 / 10.46 against -0.38 / 0.32 / 1.24 / 6.54 / 10.39 (the real
  lower y tail is below hover, which a blur cannot reach).
- Held out on 0185 (never fitted; same encoded instrument; PASS = all three sim quantiles inside 0185's p10-p90; no-rotation rows
  relative to the slow airborne level, moving rows relative to the pad as before):
  | row (p10 / p50 / p90, px^2) | 0185 (held out) | sim, no term | sim, term |
  |---|---|---|---|
  | x, no rotation, < 0.5 m/s | -0.44 / 0.01 / 1.04 | -0.59 / 0.00 / 0.92 | -0.49 / 0.01 / 1.12 |
  | x, no rotation, 0.5-1.2 m/s | -0.50 / 1.19 / 4.78 | -0.74 / -0.45 / 0.81 | 0.39 / 1.30 / 6.04 |
  | x, no rotation, 1.2-1.8 m/s | -0.33 / 1.20 / 4.04 | -0.54 / -0.18 / 0.16 | 0.50 / 0.94 / 5.48 |
  | x, no rotation, >= 1.8 m/s | -0.11 / 3.78 / 6.92 | -0.59 / -0.04 / 1.23 | 0.57 / 1.60 / 6.59 (PASS) |
  | x, moving, s 0.3-0.5 px/ms (vs pad) | -1.28 / 1.77 / 4.40 | -1.21 / -0.81 / -0.48 | -0.38 / 0.17 / 2.96 (PASS) |
  | x, moving, s 0.5-0.75 (vs pad) | -1.33 / 2.60 / 5.20 | -1.24 / -0.95 / -0.16 | -0.33 / 0.18 / 4.96 (PASS) |
  | x, moving, s 0.75-1.0 (vs pad) | 0.50 / 2.92 / 5.15 | -0.87 / -0.50 / 0.61 | -0.13 / 0.30 / 1.47 |
  | x, moving, s 1.0-1.4 (vs pad) | 1.20 / 2.72 / 6.79 | -0.46 / 0.01 / 0.59 | 0.01 / 0.80 / 1.59 |
  | x, moving, s 1.4-2.5 (vs pad) | 2.10 / 3.80 / 9.13 | 0.53 / 9.27 / 11.16 | 2.50 / 7.89 / 11.10 |
  | y, no rotation, < 0.5 m/s | -1.53 / 0.02 / 2.01 | -0.96 / 0.12 / 2.03 | -1.05 / 0.02 / 2.00 (PASS) |
  | y, no rotation, 0.5-1.2 m/s | -0.89 / 0.76 / 3.48 | -0.84 / 0.25 / 1.35 (PASS) | -0.69 / 0.93 / 7.66 |
  | y, no rotation, 1.2-1.8 m/s | -1.86 / -0.01 / 2.61 | -0.97 / -0.19 / 0.34 (PASS) | -0.68 / 1.09 / 9.33 |
  | y, no rotation, >= 1.8 m/s | -1.25 / 0.79 / 2.88 (n 34) | -0.63 / 0.07 / 1.63 (PASS) | 0.02 / 1.78 / 10.59 |
  | x, pad (absolute) | 2.05 / 2.60 / 3.66 | 3.64 / 3.78 / 3.93 | 3.63 / 3.73 / 3.93 |

  x: the term takes the sim from far sharper to bracketing 0185 (medians within 0.1-0.3 px^2 at 0.5-1.8 m/s, p90 1.3-1.4 over;
  above 1.8 m/s the median is 2.2 under; the moving bins at s 0.75-1.4 stay sharper). y FAILS held out: 0185 has almost no y excess
  (p90 2.6-2.9) where 0135 has p90 10.5, and the term follows 0135 (p90 7.7-10.6). The two Gollum flights disagree on y; per the
  brief this is reported, not tuned toward 0185. The pad rows are the stage's static softness (sim 3.7 against 0185 2.6 px^2),
  untouched by the term.
- Smoke (Gazebo, the day-one run file, ml_gsc tilt00 lap60), with and without the term:
  | run (day-one ml_gsc tilt00 lap60, 2 ms) | COURSE | gates | least margin | near-gate p95 | accepted rays | median ray | > 10 deg | worst valid gap | wrong rows |
  |---|---|---|---|---|---|---|---|---|---|
  | P0, no term (plain) | 126.9 s | 23/23 | +0.28 m | 0.115 m | 13416 | 0.75 deg | 100 | 0.466 s | 90 |
  | P1, the term (plain) | 125.4 s | 23/23 | +0.25 m | 0.119 m | 13267 | 0.80 deg | 93 | 0.547 s | 89 |
  | G2, the term (recorded) | 126.7 s | 23/23 | +0.27 m | 0.108 m | 12990 | 0.77 deg | 89 | 0.526 s | 82 |

  The term costs about 1 % of accepted rays and +0.02-0.05 deg of median ray error; the worst gap and the wrong rows sit inside
  the run-to-run spread (the earlier 2 ms runs: 0.545 / 0.565 s, 98 / 73 wrong rows).
- Open: the mechanism (hover-against-pass frames at one speed, or a camera on a soft mount, would pin it); y (0135 against 0185);
  the speed ramp below 0.8 m/s and the flat extrapolation above 2.2 m/s (no 0135 frames there).
- Where: `tools/ros2/plant/gollum_flight_blur.json`, `native/sim_camera/camera_stage.{hpp,cpp}`, `cuda/camera_stage_cuda.cu`,
  `camera_stage_native.cpp`, `ros2_ws/src/aigp_nodes/src/image_source_node.cpp`, `gazebo.launch.py` (`stage_flight_blur`),
  `tools/ros2/camera_stage.py`, `tools/ros2/gazebo_world.py`, `tools/ros2/test_camera_stage.py`,
  `diagnostics/2026-12-06_sim_vibration_blur/` (README "The empirical term").

**The simulator's default exposure goes back to 2 ms, the camera's pin, with no extra camera term; the 3.5 ms stand-in (its
entry is further down this day) is withdrawn; 15 ms stays the named worst case. Real flight frames on Gollum still carry more
blur than the sim, but not in an exposure's shape and of a cause not pinned, so it is recorded, not modelled** (SUPERSEDED the
same day by the empirical in-flight blur above: the measurements stand, "not modelled" does not; Neel 2026-12-06:
"So does the sim need more motion blur? You should add that. That's a huge part of what makes the simulation useful.";
standing rule: fix the sim to measured reality).
- Hypotheses, each measured on the pictures (the IMU log is 200 Hz MSP with the accelerometer at a 10 Hz filter, so it cannot
  see prop-rate vibration; the image is the only instrument; `diagnostics/2026-12-06_sim_vibration_blur/`):
  - (a) angular jitter and (b) linear vibration inside the 2 ms: row-band phase correlation (32-row bands, quadratic in row
    removed) on 0185 / 0135 / 0127 / 0200. Motors off 0.09-0.15 px, idle 0.09, ramp 0.11, hover 0.12-0.30 px at 1920 wide.
    In the course the row wiggle is 0.7-1.0 px, but it is parallax (differential across column blocks 1.1-1.5 px, lag-1
    correlation +0.53-0.60; vibration would be common-mode and negative). The common-mode jitter bound is 0.31-0.46 px in the
    course against 0.27 px from the vibration-free sim's own motion; 0.08 px at hover against a motors-off floor of 0.07. On the
    pad the same edges give Delta-variance +0.28/+0.42 px^2 in x and -0.07/-0.22 in y: no sign of a term.
  - (c) translation: the motion the gyro does not explain is about 0.11 px/ms rms in the course, 0.2 px over 2 ms; the frames
    where it is largest show near pipes and posts (scene depth). The stage already blurs translation with the scene's depth.
  - (d) rolling shutter: modelled already (9.8 ms readout), and the row fits above remove it.
- Matched, encoded both sides (follow-up; README "Follow-up"). The first pass compared 0185's recording (P-frames QP 35-37) with
  sim frames encoded at QP 17 and called the gap noise; it is not. Per-frame x-profile edge-spread variance over each run's pad
  level, drone < 1.8 m/s, by gyro image speed s 0.4 / 0.6 / 0.86 / 1.2 / 1.56 px/ms:
  - 0185 1.83 / 2.71 / 2.93 / 2.81 / 3.87 px^2;
  - sim 2 ms -0.65 / -0.69 / -0.31 / -0.21 / 9.79;
  - sim 3.5 ms -0.45 / -0.51 / -0.12 / 0.78 / 10.97 (at QP 36: -0.81 / -0.95 / -0.50 / 0.01 / 9.27);
  - and with no rotation in flight, 0185 +1.28 (+3.86 above 1.8 m/s), 0135 +1.75 (+2.99), 0200 (frodo) +0.23, every sim
    about -0.6.

  So Gollum's flight frames carry 1.3-3.9 px^2 more than any sim exposure. It is there without rotation and nearly flat in s,
  where an exposure grows as s^2 (3.5 ms closes at most 1 px^2; 15 ms reads 3.2 / 4.8 / 9.6 / - / 16.5, the wrong shape).
- Not a static PSF: on the pad the real camera is sharper than the stage (sharpest edges 0.8-1.7 against 2.8 px^2). Not
  vibration: hover at flight throttle (0.21) is within +0.1-0.2 of the disarmed pad. Not the encoder: at the recordings' QP 36
  the sim grows no in-flight excess. Not the camera chain at 2 ms: the hand-carried pinned ladder's 2 ms rung shows none even at
  s 2 px/ms. It is a scene-dependent tail (in flight p10 at the pad's level, p90 4-7 px^2). Nor is it near clutter the world lacks: the
  real rotation frames look into an open hall (`rotsheet_0185_vs_sim_360p.png`). Left open: vibration or airflow only forward
  flight excites (the row-band test is blind above about 1 kHz). Not modelled: no fit on 0185, and 0200 disagrees.
- The rotation-dominated mismatch (sim 4.4-5.4 against 0185 2.8, flat with exposure): not pose lag (the stage's pose_dt is
  0) and not gyro timing (stage omega against the sim FC gyro: ratio p50 1.001, p10-p90 0.987-1.013). The sim flies faster
  (2.15 m/s on those frames against 1.35), and on its fast frames the stage's own travel is about twice the rotation's
  (10.4-10.6 px at s 1.58 px/ms over 3.5 ms against 5.5 from rotation): a near gate's translation blur sits in the subset at
  every exposure (its s 1.56 bin reads 9-12 px^2 at 2, 3.5 and QP 36 alike).
- So the camera model is the pin: `camera_stage.EXPOSURE_MS` 3.5 -> 2.0 (= `FLOWN_EXPOSURE_MS`), the C++ fallback
  `exposure_s` 3.5e-3 -> 2e-3. No new parameter, seed or term. Brightness is unchanged (the exposure moves blur only):
  median luma sim 19.5 against 0185 20.1.
- Smoke (Gazebo, the day-one run file, ml_gsc, every picture recorded): 2 ms PASS, COURSE 126.5 s, 23/23 (least margin
  +0.24 m), 0 strikes, near-gate p95 0.129 m, 13165 accepted rays (median 0.90 deg, 0.7 % over 10 deg), worst valid gap
  0.545 s; the 3.5 ms stand-in's recorded run: PASS, 125.4 s, 23/23 (+0.30 m), 0 strikes, p95 0.103 m, 13145 rays, worst
  gap 0.443 s. Plain repeats: 2 ms PASS, p95 0.165 m, worst gap 0.565 s;
  3.5 ms PASS, 0.148 m, 0.544 s. So the detector does not resolve 2 against 3.5 ms in this world (two runs at one exposure
  differ as much). 15 ms (`_worst_blur`) PASS, COURSE 125.4 s, 23/23 (+0.28 m), 0 strikes, p95 0.123 m, worst gap 0.363 s; the
  instrument reads it 7.84 (rotation-dominated 7.60, 7.00-8.00), well clear of 0185, so it stays a real worst case.
- Open: the in-flight excess above (cause not pinned; now the empirical term, fitted on 0135, above); replaying a recorded log feeds the detector encoded frames, the live tap does not; the sim flies about 1.6x
  0185's speed; 0135's instrument reading is unresolved (190 moving observations).
- Where: `tools/ros2/camera_stage.py`, `native/sim_camera/camera_stage.hpp`, `tools/ros2/test_camera_stage.py`, the
  day-one Gazebo scenarios and launch help, `diagnostics/2026-12-06_sim_vibration_blur/`.

**Two more detector modes: `ml` (the main net alone) and `v1pv2_gsc` (V1pV2 with GSC); the default stays `ml_gsc` and nothing
switches modes by itself** (Neel 2026-12-06: "yes add the ML-only mode"; then "can we add a v1pv2 + GSC mode then, no reason not to").
- `ml` is the backup if GSC misbehaves on the Orin. The main net beat V3 on 0185 (`ml_gsc` worst valid gap 3.70 s, 24 wrong rows;
  `v3_gsc` 4.60 s, 70 wrong), and `ml` keeps that net without GSC: the same run config, engine and decode, with `ml_vision_node` alone.
- Its fusion preset is `gpn`, as `ml_gsc`'s. Most of gpn acts on full rows: the measured main-net sigmas and floors, row covariance,
  alias and stack association, the mid point, capture epochs and OOSM. Its partial switches have nothing to act on without GSC. So
  the fusion treats the main net's rows exactly as it does under `ml_gsc`. `none`, the fusion 0185 flew, would change how every
  main-net row is weighed.
- `v1pv2_gsc` is `v3_gsc` with `--gate-detector V1pV2`: the C++ classical driver without V3's arms (they come only from the V3
  preset), beside the same `gsc_node`, gpn and policy. It runs on V3's GPU stages (`v3_cuda`), because CPU-only is refused at arming.
  So its rows are not bit-exact to the CPU V1pV2 that flew: on 0185, 3556 of 4789 frames are identical, 1225 are within 0.9 mm and
  8 have a different row count.
- Evidence: 0185 / 0135 / 0200 through `drone.launch.py bench_replay:= fly:=true` with the day-one run file and its twins, scored at
  the flown tilt (`diagnostics/2026-12-06_ml_only_mode`). On 0185:
  - `ml_gsc`: 4434 valid / 13 wrong, worst valid gap 3.70 s, fused p90 0.171 m;
  - `ml`: 4088 / 13, 7.37 s, 0.185 m;
  - `v1pv2_gsc`: 4262 / 102, 5.17 s, 0.186 m;
  - `v3_gsc` on the same file: 4323 / 81, 5.17 s, 0.184 m.

  The main net's rows under `ml` are `ml_gsc`'s: identical on 4490 of 4501 frames of 0185, 1776 / 1776 of 0135 and 1816 / 1817 of
  0200. The rest differ because the detector reads `/est/state`, which GSC's rows change. GSC's partial updates are what close the
  gap: 7.37 -> 3.70 s on 0185 and 2.10 -> 1.47 s on 0200, with no wrong row added. They stay on in every GSC mode, the recommended
  configuration.
- Reasons not to fly `v1pv2_gsc`, recorded rather than acted on:
  - It is behind `v3_gsc` on 0185 (102 wrong rows against 81).
  - V1pV2 last measured about 49 ms a frame on the Orin's CPU at 25 W, below 30 fps on its own, and GSC adds about 1.1 cores. Its GPU
    stages are untimed on the board; `--all-modes` times them on day one.
  - It is not the as-flown configuration (start_sequence, CPU, `gate_upright body`). That stays `./run gollum course_0185`, untouched.
- Where: `onboard/seqlib/run_file.py` `DETECTOR_MODES`, `onboard/seqlib/launch_keys.py`, `aigp_launch_common.py`, `mode_probe.cpp`
  (`ml`: the main engine only; `v1pv2_gsc`: the GSC engine only), `tools/preflight_day_one.py`, `tools/time_detector.py`,
  `tools/look_eval.py`, and `runs/planned/{ml,ml_course_tilt00_lap60,v1pv2_gsc,v1pv2_gsc_course_tilt00_lap60}.yaml`.
  The preflight's replay now takes the mode from `--run`'s file, and refuses a `--detector-mode` that contradicts it.

**(Withdrawn the same day: see the 2 ms entry at the top of this day.) The simulator's default exposure is 3.5 ms, the stage exposure whose frames carry 0185's blur; the old 5-15 ms margin is a named
worst case, 15 ms** (Neel 2026-12-06, first: "The Sim should probably use 2 milliseconds. I think it was a deliberate margin. So just to
make things like a worst case scenario with the most motion blur."; then, once the frames were measured blurrier than the pin: "do
whatever exposure is most like the real footage". Sim realism defaults need his approval: given here).
- The camera (measured, `diagnostics/2026-12-06_sim_exposure_flown/`): 0185 flew `exposuretimerange='2000000 2000000'` (ns, pinned;
  `onboard/sysid_logger.yaml` of the tree that flew it, no override in its `autonomy.yaml`; the log records no pipeline string), and
  day one flies the same (the resolved day-one bundle's `vision.camera.argus_props`, from `sysid_logger.flight_camera`; nothing under
  `runs/planned/` or `onboard/autonomy.yaml` overrides it). 0185's brightness sits at the pinned ladder's 1.5-2 ms rungs; its edge blur
  (edge-spread variance against the gyro's image speed) reads as the ladder's 5 ms rung, 4.9 ms calibrated (90 % 4.0-5.6): more blur
  than the pin, likely translation and vibration the gyro does not see. Every instrument rules out 10-15 ms.
- The stage's exposure moves blur only, never brightness (each row is the mean over the exposure's instants; the sensor's level is
  0185's fit at gain 1 whatever the exposure; `test_camera_stage.py test_exposure_blurs_without_brightening`; the recorded flights'
  median luma is 19.5 at 2, 3.5, 4 and 5 ms against 0185's 20.1). So no new setting: the default exposure alone matches the blur.
- Matched, not assumed: the same instrument on Gazebo's frames (day one's run, every picture recorded) reads 2 ms 3.37 raw, 3.5 ms
  4.20, 4 ms 4.32, 5 ms 4.73 against 0185's 3.92 (2.82-4.58). The stage reads blurrier than the real camera at the same exposure (it
  blurs the flight's translation too), so 5 ms (the ladder's reading taken literally) would over-blur; 0185 falls at 3.2-3.4 ms of
  stage exposure (a variance line through the runs), within the instrument's +-1 ms. `camera_stage.EXPOSURE_MS` 2 -> 3.5
  (`FLOWN_EXPOSURE_MS` = 2, the pin, stays the sensor fit's reference); the C++ fallback the same. Not matched: the rotation-dominated
  frames alone (0185 2.8, the sim 4.3-5.4 at every exposure; the subset does not resolve the sim's exposure).
- Scenarios: `course_gazebo_tilt00_lap60.yaml` (day one's run in Gazebo) drops its `stage_exposure_ms: 10` and flies the default, as do
  its `_face_gate` twin and `course_gazebo_angle.yaml` (2 -> 3.5 ms); `course_gazebo_tilt00_lap60_worst_blur.yaml` is the same run at
  15 ms (the most blur of the old margin). Another exposure: a scenario's `stage_exposure_ms`.
- Smoke runs (Gazebo, ml_gsc on TensorRT, the run file itself, domain 0): 3.5 ms (the default, "exposure 3.500 ms") PASS, LAND on the
  stop, COURSE 125.4 s, 23/23 inside (least margin +0.30 m), 0 strikes, near-gate estimate p95 0.103 m, 13145 accepted rays, 0.6 % over
  10 deg; the recorded 2, 4 and 5 ms runs PASS too (least margin +0.25, +0.26, +0.31 m); 15 ms PASS, COURSE 125.4 s, 23/23 (+0.30 m),
  0 strikes. All fail only the scorecard's informational median-ray bar (0.69-0.78 deg against 0.5; not an `expect`).
- Where it lives: `tools/ros2/camera_stage.py` (`EXPOSURE_MS`, `FLOWN_EXPOSURE_MS`), the scenarios,
  `diagnostics/2026-12-06_sim_exposure_flown/` (README "Sim against real", `sim_vs_real.json`, `sim_vs_0185_360p.png`).

**se3's heading is one run-file key: `course_se3_heading: table` (day one, unchanged) or `face_gate`** (Neel 2026-12-06: "keep the
heading. That's fine since it works in Sim ... the heading plan is easily switched between the two. One is just like a yaw look-ahead
type thing, and the other one is default looking at gate. I think just having them be easily flagged is perfect").
- se3 had no face-the-gate mode: it flies its table's `psi` (`guidance_node`, `se3_tracker`), and `yaw_se3.py` had `view` and `find`
  objectives only (the course law's `--course-yaw handoff`, which 0185 flew, is not wired to se3). The smallest clean option is a
  table: `yaw_se3.py --objective face` (the bearing to the next crossing's opening centre, its through axis inside 1.5 m, no bearing
  with the opening under 1 m away in plan, the same dynamic program, rate ceiling and smoother), written by `make_tilt_tables.py
  --heading face_gate` as the TWIN of a table: the same positions and timing (checked to the digit before it is added), listed in the
  manifest's `paced` entries with `heading: face_gate`, `twin_of` and its sha256. Nothing is computed at run time.
- `onboard/seqlib/tilt_tables.py` `with_heading` swaps the table for its twin in the startup's parser (`--course-se3-heading`, a
  refusal naming the command when there is no twin, or without se3), the preflight's check 10 (both rows) and the bundle
  (`guidance.course.se3.heading`, which `course.check_bundle` checks against the table at the launch); the twin is then judged like any
  table (the course's manifest, sha256, planned on its map and spline). `walked_course.py` makes the twin beside a walked course's
  table. The day-one run files write `course_se3_heading: table`: their resolved bundles differ from before only in that key's record
  (`guidance.course.se3.heading`, its provenance) and the run file's text; every other `runs/planned/` bundle only in
  `guidance.course.se3.heading: table` (se3 files) and the provenance entry.
- Day one's twin, `tools/sim_runs/traj_loop21_yaw_tilt00_lap60_face.csv`: 1 s before each of the 23 crossings it points 1.2 deg
  (median; p90 1.5) off the gate flown through, the table's own heading 70 deg; peak 85 deg/s, 97 deg/s^2 (the table: 76, 94). Its
  predicted findable-gate gaps (`vis_gaps.py`, ml_gsc's rule) are worse than the table's: worst 1.77 s at 47.4 s (between gate 8 and 9b),
  4 over 0.25 s, against 0.13 s and none: facing each gate gives up the look-ahead that kept a findable gate in view. Gazebo (the scenario
  `course_gazebo_tilt00_lap60_face_gate.yaml`, at the then stage default 2 ms): PASS, the bundle's se3 on `..._lap60_face.csv`, COURSE 125.3 s, 23/23 inside (least margin +0.37 m, 9t), 0 strikes, cross-track rms 0.047 m (table run 0.059), estimate near-gate p95 0.095 m (all 0.083), 11291 accepted rays (table 13340), 0.8 % over 10 deg; one run each, so no ranking of the two headings (worst valid gaps not scored here).
- Where it lives: `tools/traj/yaw_se3.py`, `tools/traj/make_tilt_tables.py`, `onboard/seqlib/tilt_tables.py`, `onboard/seqlib/args.py`,
  `tools/preflight_day_one.py`, `tools/ros2/bundle.py`, `onboard/seqlib/course.py`, `tools/course/walked_course.py`,
  [One run file](../runbooks/run-file.md#the-heading-course_se3_heading-table-face_gate), [Day-one preflight](../runbooks/day-one-preflight.md) row 10.

**The near-field rule is off on the course (`gate_map_near_field_m` 0, every bearing fused, as 0185 flew): under ml_gsc it has
nothing to act on, in the simulator or on real logs** (Neel 2026-12-06: change the sim when it differs from reality; change nothing
without evidence, and with none either way keep the simpler version).
- The question was why the rule fired often in Gazebo and almost never on replays. It does not fire in Gazebo either: 1 row held in
  13 rule-on lap60 runs (0 in all 5 BASE runs), 0 / 0 / 1 on 0135 / 0200 / 0185. Near a gate the main net's rows of that gate are
  ranged (always fused) or GSC partial rows (their own path, never tested); the bearing-only rows within 2 m of a gate are bearings
  on FAR gates (measured range p50 24 m, sim and real), and the rule tests the row's own gate. The 0185 row it held (1.98 m,
  `v2+net+corners+mixed`) was honest (0.38 m at 1.9 m, row NIS 0.4); fused (NF0) it changed no score (4431-4439 valid, 13-14
  wrong, worst gap 3.699 s in all three replays).
- The fusion A/B's sim "NF0 shortens the worst gap" was noise: BASE and NF0 differ only in that key, the rule held no row in any
  of them, and every run's worst gap is the same stretch, from 0.22-0.46 s after the gate-10 crossing to the next far detection (gate 6 / 8 / 9t /
  9b at 10-17 m). Five runs an arm: worst valid gap BASE 0.541 s (0.444-0.607), NF0 0.444 s
  (0.342-0.544), permutation p 0.11; valid rows 4458 / 4460, accepted-not-correct 78 / 80, est h p95 0.144 / 0.146 m.
- What does differ near the gates is the approach, and it is the flight plan, not the simulator: the day-one heading table
  (`yaw_se3.py --objective find`) points the camera 55-90 deg from the direction of travel into a gate, so the gate being flown
  through is in the picture in a third of the approaches (real 0185 / 0200 / 0135, flown with the old face-the-gate guidance: nearly all).
  The simulator was not changed. Real logs cannot show the day-one approach; the simulator is the closer picture of it. The
  simulator's exposure (10 ms, the 5-15 ms rule) makes it blurrier than 0185's ~2 ms pin, not sharper.
- Simpler: off. One rule fewer (every bearing goes through association and the NIS post-filter like any other), no decision keyed
  on the estimate's own position, what 0185 flew and the owner's 2026-10-25 decision; its target (V3's near-field constructions,
  diagnostics/2026-11-11_estimator_error) is not in the ml_gsc chain. `runs/gazebo_se3.yaml` (V3's sim profile) keeps its 2.0.
- Where it lives: `runs/course.yaml`; `diagnostics/2026-12-06_nearfield_sim_vs_real/` (census, contact sheets, approach geometry,
  the A/B), [status](../status.md) item 4.

**The map fusion's view correlation ON beside GSC's rows in the ml_gsc course run files, NOT FLOWN, with an as-flown fallback run file;
the accelerometer lead and the gyro's age back to 0, as flown** (Neel 2026-12-06: "Simulate everything and see what that view correlative version does. Tune it so that way it
works and make sure that tests well on 0185. Once it's solid, that seems like the best option and what should be default. Be more
conservative in general because we want this to work day one with tuning afterwards, but we want it to at least fly"; "the noises in
the simulation are not accurate"; he prefers down-weighting to widened floors).
- **view_corr is the single largest untested-in-flight change versus 0185.** Neel prefers it as the more principled model, but it is
  validated only in replays (0135 / 0200 / 0185) and the simulator, and the simulator is not yet faithful. So that an autopsy finds it
  first: `runs/planned/ml_gsc_course_tilt00_lap60_asflown_fusion.yaml` is the day-one file with the fusion exactly as 0185 flew it
  (`gate_map_tau_c 0`, `gate_map_floors off` = 0.30 / 0.20 m, `gate_map_main_sigma_hv off` = isotropic 0.5 m, view_corr off; GSC's
  partial rows keep their own model, the `gpn` preset, as the replays' as-flown arm). Its resolved bundle differs from the day-one file's
  only in `est/settings` (tau_c, view_corr, view_rho_*) and `est/noise` (r_floor 0.041 -> 0.30, t_floor 0.011 -> 0.20, map_hv gone, so
  map_sigma 0.5) beside the file names in the provenance. The day-one file's fusion block says NOT FLOWN and names it;
  [Deploy and fly](../runbooks/deploy-and-fly.md#if-a-flight-fails-or-crashes-check-this-first) has "If a flight fails or crashes,
  check this first" (what to read in `mapgate.csv` / `est.csv`, how to switch), linked from the day-one preflight, the logging page,
  troubleshooting and the status page. No terminal print (Neel: noise).
- The count rule (`tau_c 1.0`, view_corr off, what main has flown in the simulator since 2026-11-05 in the GSC modes) counts every
  earlier fix of a gate in the last second as fully correlated, whatever the view (a main-net fix's covariance x ~31 at 30 Hz).
  view_corr counts each by its view's measured correlation. It was refused beside GSC's partial rows because they passed a zero view
  vector into the history. Now every fix keeps its view (a 9t/9b stack row one per member) and the directions it measured; a pair is
  weighted by the share of the new row's directions the earlier one measured, `view_rho_cross` across detectors, `view_rho_pp` for
  two GSC rows, and `view_rho_partial` fixes the rho of any pair with a GSC row in it (`native/eskf/map_fusion.cpp` deweight).
- The model, measured on the non-0185 real logs 0135 / 0200 (row errors against the labelled references; `tools/fusion_ab/errcorr.py`):
  main net same view 0.95 falling to 0.62 over 5 s, 0.90 / 0.72 / 0.46 / 0.12-0.33 at 0-0.5 / 2-3 / 3-4 / beyond 4 deg, flat in range
  to 0.6 of ln r; GSC ~0.95 at every view; main/GSC ~0.1. The simulator's are lower (main 0.71 -> 0.13 within 0.35 s, GSC 0.67 ->
  0.16): its noise is not the real one, so its numbers were used for structure only. Chosen at the correlated (conservative) end:
  `gate_map_view_rho "0.9,3.0,1.0,0.3"` (peak, deg, ln r, floor); a GSC row counted as the count rule counts it (cross 1, pp 1,
  partial 1), because GSC's own row covariance is too tight (0135: gsc k3 NIS p99 78; 0185 with tau_c 0: 90 of ~350 GSC rows beyond
  chi2 99 %) and the count rule is what keeps those rows honest. Only the main net's own fixes count by view.
- Evidence (bench replays `drone.launch.py bench_replay:= fly:=true`, `tools/fusion_ab/`; 0135 / 0200 replayed with
  `ESKF15_ACC_LAG_S 0`, 0185 with the 0.013 the profile then set; every arm of a log at the same lead. Correction: 0200 is a Frodo run whose
  IMU spectrum measured acc_lpf_hz 10, not 100 (diagnostics/2026-12-06_acc_lpf_measured; 0135 measured 100), so 0200's lead 0 is its
  as-flown 0, not "its filter's age"):

  | | 0135 fused p50/p90 | z rms | 0200 fused p50/p90/max | z rms | 0185 valid / wrong / gaps>0.25 | 0185 fused p90 | 0185 GSC rows beyond 99 % |
  |---|---|---|---|---|---|---|---|
  | count rule (main) | 0.158 / 0.235 | 0.66 | 0.121 / 0.206 / 0.33 | 0.52 | 4439 / 13-14 / 12-13 | 0.185 | 8, 8 (two replays) |
  | view_corr (this) | 0.155 / 0.234 | 0.71 | 0.116 / 0.188 / 0.33 | 0.54 | 4433 / 13 / 12 | 0.178 | 8 |
  | tau_c 0 alone | 0.142 / 0.211 | 1.73 | 0.101 / 0.155 / 0.28 | 1.21 | 4439 / 19 / 13 | 0.157 | 90 |
  | as flown (tau_c 0, floors 0.30/0.20, map 0.5) | 0.163 / 0.246 | 0.94 | 0.121 / 0.169 / 0.28 | 0.66 | 4440 / 19 / 13 | 0.200 | 92 |

  The worst valid gap is the same in every arm (0135 8.33 s, 0200 1.47 s, 0185 3.70 s): detection sets it, not the fusion.
  Simulator (lap60 Gazebo, 10 ms exposure, two runs each, every crossing inside in all four): count rule worst valid gap
  0.61 / 0.59 s, est horizontal p95 0.144 / 0.154 m, z rms 0.36 / 0.39; view_corr 0.63 / 0.45 s, 0.151 / 0.137 m, 0.37 / 0.36; no row
  beyond 99 % under the used covariance in either, no wrong-gate row. The difference is inside the run-to-run spread.
  0185 was never used to choose a value: it was replayed score-only at the flown tilt +1.31. It did reject the first model (GSC rows'
  view counted by the view model too: GSC rows beyond 99 % 8 -> 14-19), which is why GSC rows are counted as the count rule counts them.
- Why not the alternatives: tau_c 0 (alone or as flown) puts ~90 overconfident GSC rows into the filter on 0185 and 9 on 0135 and its
  estimate is overconfident (z rms 1.2-1.7); the flown floors with the count rule are the least accurate (0135 p90 0.375). The near-field
  rule fired on one row of 0135 and none of 0200 and changed nothing on 0185 (it is off since, the entry above).
- **The accelerometer lead: `ESKF15_ACC_LAG_S` back to 0 in `runs/course.yaml`, as 0185 flew it** (diagnostics/2026-12-06_settings_vs_0185
  row E14; Neel 2026-12-06: prioritise what flew, don't trust a setting until it is measured; "an open-loop replay can't show a
  closed-loop runaway, and the sim can't measure the real age"). The 0.013 was measured only in the lockstep simulator
  (`runs/gazebo_se3.yaml` keeps it). The guard stays: a non-zero lead is refused unless the run's FC dump sets acc_lpf_hz 10 (`bundle.py`,
  `start_sequence`'s dump check, `preflight_day_one` check 6; `seqlib/link.py acc_lag_problem`); with 0 it never acts. 0135's replay
  with 0.013 (an FC at acc_lpf_hz 100) lost the estimate (30 m, 263 LOST rows); with 0 it held 0.16 m.
- **`ESKF15_IMU_LAG_S` back to 0 in `runs/course.yaml` too, as 0185 flew** (Neel 2026-12-06: "Yeah, you can set that to 0"). Its 0.005
  s is the lockstep simulator's gyro age (5.5 ms against the plant's rates; `runs/gazebo_se3.yaml` keeps it). **OPEN: measure the gyro's
  age on a real log before any non-zero value** (status, "Open, and whose call"); the analytic gyro chain below is a reference only.
- **OPEN: the accelerometer's age. Measure it on a real log before any non-zero lead** ([status](../status.md), "Open, and whose
  call"). Method: a flight that makes it observable, e.g. a deliberate throttle step in the pad hover: the body-z specific force
  against the step while the gyro is quiet, the motor's own lag taken out (the sim plant's, or the RPM telemetry), then a bench-replay
  A/B of 0 against the measured lead on that log before it flies.
- Reference number only (not used): the analytic filter delay, from the 4.4.3 source and Gollum's dump `2026-09-22_1_acclpf10`.
  Accelerometer: `acc_lpf_hz 10` is a **PT2** (`sensors/acceleration.c` `pt2FilterApply`; `estimation.md` said biquad, wrong), two PT1
  stages each at 10 x 1/sqrt(2^(1/2) - 1) = 15.54 Hz (`pt2FilterGain`'s order correction), RC 10.24 ms, run by the 1 kHz `TASK_ACCEL`
  with `acc.sampleRateHz` 1000 (ICM-42688-P: the `gyro_sync.c` default): group delay 20.49 ms at DC, 20.39 / 20.10 / 19.64 at 1 / 2 /
  3 Hz (18.3 at 5 Hz, 16.6 at 7), plus ~0.4 ms for being read at 1 kHz against the gyro's 4 kHz. Gyro (`MSP_RAW_IMU` reports the
  filtered `gyroADCf`): `gyro_lpf1` dynamic PT1 200-400 Hz (expo 5: ~280 Hz at 0.3 throttle, 0.57 ms), `gyro_lpf2` PT1 400 Hz (0.40 ms),
  4 dynamic notches Q 4.0 at 60-500 Hz and the RPM filter (`dshot_bidir ON`: 4 motors x 3 harmonics, Q 5.0), whose low-frequency delay
  1/(Q w0) per notch depends on where they sit: gyro 2.4-5.9 ms. Accelerometer minus gyro at 0-3 Hz: **about 14-18.5 ms**, ~17 ms with
  the motors at 150-200 Hz and the dynamic notches near 150 Hz. The chip's own anti-alias (258 Hz both) and UI filters are taken to
  cancel (±0.5 ms). Against the simulator's 13 ms (accelerometer 18-19 against the plant's thrust, gyro 5.5): the cross-correlation
  weights the thrust signal's band (~4-6 Hz, where the PT2 is 18-19 ms, not its DC 20.5), and the SITL's gyro has no RPM filter and its
  notches parked at 60 Hz (analytic 3.6 ms), 1.9 ms under the 5.5 measured (unexplained: the lockstep's own stamping is the likely
  part). No real-log cross-check: the body-z specific force against throttle carries the motors' lag, which is not separable on the
  logs we have (hence the method above).
- Where: `runs/course.yaml` (`gate_map_view_rho*`), `runs/planned/ml_gsc_course.yaml` and `ml_gsc_course_tilt00_lap60.yaml`
  (`gate_map_view_corr: true`); `manual.yaml` and `v3_gsc_course.yaml` keep it off (V3's correlation beside GSC is unmeasured);
  `run_file.py` no longer forces it off in the GSC modes; the fallback `runs/planned/ml_gsc_course_tilt00_lap60_asflown_fusion.yaml`;
  `runs/course.yaml` (`ESKF15_ACC_LAG_S 0`, `ESKF15_IMU_LAG_S 0`). diagnostics/2026-12-06_fusion_ab.

**One course per run, and day one flies the WALKED map of the rebuilt course** (Neel 2026-12-06: day one "will be largely the same
[as PQ1]... they're going to be rebuilding the course, so there's going to be some small discrepancies, which is why we're going to
be using Slam to find the new course, and then we'll use that as the map"; "Please push to main. You're allowed to do that"; walks
are always at 0 deg, steeper mounts only for fast flights).
- Safety first: a run file could name a new map alone, and `bundle.py` and preflight check 10 accepted it while the estimator flew
  the new map and guidance (hard-wired to PQ1 in `bundle.py`) and the se3 table flew PQ1's
  (`diagnostics/2026-12-06_newcourse_timing_readiness`, step 7c). Now a run names ONE course (`course:`, default `pq1`;
  `courses/NAME/course.json`, `onboard/seqlib/course.py`) and its fusion map, guidance's gates and spline and its se3 table all
  derive from it; any file that is not the course's, by sha256, or a table planned on another map or spline, is refused by the
  parser, `bundle.py` (again on the made bundle's own content), the preflight (check 10 `course`) and the drone launch. Every bundle
  records the course and the sha256 of each of its files. PQ1 unchanged: every `runs/planned/*.yaml` resolves to the same bundle as
  `10aa0a04` but for the new `course` record (name and hashes) and its provenance entry; the committed PQ1 tables regenerate byte for
  byte.
- The day-one path: `./walk-course gollum` (Alexander's walk and solve, unchanged), then `./walk-course gollum course`
  (`tools/course/walked_course.py`): the walk's landmarks named as PQ1's openings by geometry (refusing a missing, extra or
  ambiguous one with what to do), each gate's shift from the survey and its walked sigma reported, the map kept in the walk's frame
  (the start box), heights at PQ1's stands, the 9t/9b stack one frame; it writes the course, its spline, its heading table per camera tilt and the
  paced 0 deg table, planned on the walked map (`make_tilt_tables.py --course`) and `runs/planned/ml_gsc_NAME_tilt00_lap60.yaml`, and runs check 10 on it. No hand
  edit anywhere. The fusion's map term is unchanged (decided separately). Where it lives: `onboard/seqlib/course.py`, `courses/`,
  `tools/course/`, [Run file](../runbooks/run-file.md#one-course-per-run), [Walk the course](../runbooks/walk-the-course.md#from-the-map-to-the-course-day-one),
  [Deploy and fly](../runbooks/deploy-and-fly.md#day-one-on-the-drone) step 8.
- Evidence (synthetic, provisional sim): a walk of PQ1 with every gate moved 0.15-0.30 m and gate 5 turned +4 deg, solved and put
  through the command with no hand edit: all 11 named, walked within 4 cm / 0.2 deg of the truth, preflight check 10 PASS. Gazebo
  lockstep on the MOVED world (day-one file, camera stage 10 ms, one run an arm): the walked course 23/23 inside, least margin +0.19 m
  (9t), worst valid gap 0.59 s (10 to 1, as the PQ1 day-one baseline); the same world flown on PQ1's unmoved map: 19/23, a strike at
  9t (-0.12 m), the run ended in WAIT_CLOSE. 0185 replayed through the graph with the day-one file: 4441 valid / 14 wrong, worst
  3.70 s; 10aa0a04 the same session 4439 / 14, the same 14 wrong rows, 3.70 s.

**Fix 1 is the default on the course: a main-net / v2 fit whose range is refused publishes its bearing without a normal, and a
bearing is not matched to a gate its PnP length disagrees with by more than 1.5x** (Neel 2026-12-06: "Yes go ahead"). Two literal
values in the profile `runs/course.yaml`, so `runs/planned/ml_gsc_course.yaml`, `ml_gsc_course_tilt00_lap60.yaml` (day one's first
autonomous run), `v3_gsc_course.yaml` and `manual.yaml` inherit them and every bundle names them: `params: DET_V2_BEARING_NO_NORMAL:
true` and `gate_map_bearing_range_ratio: 1.5`. The code defaults stay as flown (`flight_client/params.yaml` false, the fusion's ratio
0), so `runs/course_0185.yaml` (the PQ1 fallback) and the planned files built on it (`ml_gsc.yaml`, `v3_gsc.yaml`, `v3.yaml`) are
unchanged. The cause: a ranged fit the detector refuses still sent its normal, and a wrong normal is what put those main-net bearings
on the wrong gate (`diagnostics/2026-12-05_mainnet_overconfident`, groups G1-G2). Evidence (`diagnostics/2026-12-05_mainnet_fix_ab`,
`out/tables.md`, `out/tables185.md`; nothing fitted or tuned on 0185):
- Sim (Gazebo lockstep, the day-one file, camera stage at 10 ms, 2 runs an arm, provisional): wrong-gate main-net rows 7 -> 0
  (9 -> 0 on a second, pre-rebase pair); main PnP worst claimed error 3.65 -> 1.00 m; rows beyond their 99 % ellipse 8 -> 2 (both
  G3, below); 23/23 gates in every run; worst claimed gap 0.30 / 0.30 s (baseline 0.32 / 0.30).
- 0185 replayed through `drone.launch.py bench_replay:= fly:=true`, scored at the flown tilt +1.31: 4434 valid / 14 wrong ranged
  (baseline 4439 / 13; the 13 main-net rows are the same 9 gate-3 and 4 gate-5 rows at 15+ m, 2 % short, in every arm), worst valid
  gap 3.70 s in every arm, fused error p50 / p90 0.117 / 0.185 m (0.117 / 0.186), 0 main rows beyond 99 %, 0 wrong-gate bearings, and
  no bearing carries a normal (0 of 390; 113 of 310 before).
  Re-run on the committed default (the day-one file unmodified, inheriting the two values from the profile; 2026-12-06): 5489
  accepted ranged, 4440 valid / 13 wrong (all main, the same rows), worst valid gap 3.70 s (12 over 0.25 s), fused error 0.117 / 0.186 m,
  4492 main rows judged, 0 beyond 99 %, 0 wrong-gate bearings, 0 of 390 bearings with a normal; its bundle equals the arm's but for
  paths, the ROS domain and the commit.
- Latency: one boolean test per published row; none measurable.

Also in this push, changing nothing by default: **`DET_NET_BORDER_PX` (Fix 2, default 0 = off)**, a main-net corner within N tap px
of the picture's border is not admitted into the fit, and the scorer flags `valid_gaps.py --alias-stack --rows` (an offline tool).
F2 stays off: at 6 px it removes 78 % of the net's guesses for corners outside the picture and 0.65 % of real corners, but alone it
left 4 wrong-gate rows in 2 sim runs (guessed corners inside the picture, the case F1 handles), and on 0185 it adds 2 gate-6 ranged
rows 0.35-0.37 m off at 14-15 m (honest inner-ring fits replacing an outer fit refused at the border). With F1 its only gain was a
smaller worst row (0.68 against 1.00 m), inside the noise of 2 runs. What neither fix touches, the G3 rows (gate 8 / 9t inner fits at
9-10 m, 0.45-0.66 m off, occluded or guessed inside the picture), needs the real fix: **a per-corner visibility output** on the main
net (seen / in the picture but hidden / outside the picture, targets free from the renderer's depth and the labels' `v`), a head-only
retrain, admission on `p_seen`, tau chosen on held-out sim and real logs other than 0185 (the design note in the A/B's README).
Lives in `runs/course.yaml`, `native/detector_v2/publish_v2.cpp` (`bearing_no_normal`), `flight_client/gate_detector.py`,
`native/eskf/map_fusion.cpp` and `flight_client/map_fusion*.py` (`bearing_range_ratio`), `native/detector_v2/net_stage.cpp` (`border_px`).

## 2026-12-05

**The drone launch is a dry run unless `fly:=true` is typed** (Neel: "we need to do dry runs potentially with no props running"; the
day-one audit's finding 4). The ROS path had broken the `./run` rule (props-on typed every time): `run:=` always resolved
`seq.dry_run false`, and a typed `dry_run:=true` was ignored silently. Now `drone.launch.py` adds start_sequence's `--dry-run` unless
`fly:=true` is on its command line; `fly` / `dry_run` are refused in every yaml; a recorded run relaunches dry; an argument the drone or
look launch does not declare is refused, and so is `bundle.py --set` of one no launch has. The banner, `bundle.json` / `resolved_run.json`
(`flight`, `seq.dry_run`) and the sequencer's session line say DRY RUN or FLY. Day one's step 8 is the dry run, then `fly:=true`.
Bench replays follow the same rule (dry by default; `fly:=true` replays the sequence as flown, for scoring). Lives in
`onboard/seqlib/run_file.py` (`ARMING_LAUNCHES`, `flight_form`), `drone.launch.py`, `aigp_launch_common.refuse_unknown_arguments`.

**The drone's graph stays on the drone** (Neel; the day-one audit's finding 6): every process `drone.launch.py` and `look.launch.py`
start runs in `config/fastdds_local/` (shared memory + UDPv4 on 127.0.0.1 only, discovery by unicast to 127.0.0.1, no multicast,
builtin transports off), `ros: fastdds_profile local` in the bundle with the profile's sha256; a node of a local run started anywhere else
refuses. Before, every flight graph ran Fast DDS's defaults on domain 0, so a laptop running a simulator or a replay on the same Wi-Fi
would have reached it (the audit saw a simulator feed a replay on one machine). One drone: no per-drone domain table, the domain stays 0.
Simulators keep their own isolation (`tools/ros2/sim_isolation.yaml`). Evidence: the 0185 bench replay through `drone.launch.py`, every
node's sockets on 127.0.0.1 only and a listener in a second network namespace on domain 0 hearing nothing (it hears the old graph).
Lives in `onboard/seqlib/run_file.py` (`LOCAL_LAUNCHES`, `resolve_ros`), `aigp_launch_common.dds_cwd`, `aigp_nodes/bundle_params.hpp`.
Given up: `ros2 topic` / Foxglove from the laptop over the Wi-Fi ([One run file](../runbooks/run-file.md#the-drones-graph-stays-on-the-drone)).

**Day one's first autonomous run is the course with the camera 0 deg up at about a minute a lap** (Neel: "or something close to
what we did with 0185"): `runs/planned/ml_gsc_course_tilt00_lap60.yaml`, the default run file (`ml_gsc_course.yaml`, se3 in RATE,
ml_gsc) with three differences: `camera_tilt_planned_deg` 0, `DET_CAMERA_TILT_DEG` 0, and a paced table. The pace numbers:
- the committed se3 tables (every tilt): 30.6 s a lap (gate 1 to gate 1), 64.8 s in all, peak 7.4 m/s, mean 4.5 m/s, peak tilt 38 deg;
- 0185 (the course law in ANGLE, cruise 1.5 m/s; read from its `events.txt` and `est.csv`, nothing fitted): about 93 s a lap
  (gate 1 handed off at 124.1 s and again at 217.5 s), 1.45 m/s mean over COURSE, p95 1.8 m/s;
- chosen, the "1 minute": `tools/sim_runs/traj_loop21_yaw_tilt00_lap60.csv`, 59.2 s a lap, 125.3 s in all, peak 3.8 m/s, mean
  2.3 m/s (about 1.6 x 0185's), peak tilt 11 deg.

se3 has no runtime pace setting: the guidance node flies the table's own timing. So the pace is the table: gen_traj times the same
keyframes under `--v-max 4.5` (the tilt limit set the fast tables' timing; scaling to a speed ceiling slows every segment alike), and
yaw_se3 plans the heading for 0 deg on the slow table (the pitch at speed moves where the camera points: predicted worst gap 0.13 s,
none over 0.25 s, against 0.47 s and 3 on the fast tilt-0 table). `make_tilt_tables.py --paced NAME` makes such a variant and adds it
to the manifest only (`aliases`, so the loader pairs it with its tilt unchanged; `paced`, its sha256 and `made_with` command); the
committed command reproduces the table byte for byte (sha256 `4941c07c...`). `tools/preflight_day_one.py --run FILE` judges a run
file's own tilt and table (check 10). In Gazebo (`scenarios/course_gazebo_tilt00_lap60.yaml`, the run file itself by `--run-file`,
ml_gsc on TensorRT, camera stage at 10 ms exposure, the pad's tilt measurement on), 4 clean runs: each completed (LAND on the
stop), 23/23 crossings inside, least margin +0.17..+0.19 m (9t), laps 59.1-59.3 s, COURSE 125.3-128.7 s, the pad read -0.7..-0.8 deg
(OK), near-gate estimate p95 0.13-0.18 m; worst gap between valid updates to the last gate 0.42-0.62 s, two over 0.25 s a run, both
the turn from gate 10 back to gate 1 (one a lap); 106-127 accepted rows not correct (62-80 over 10 deg, mostly GSC amodal rows). Two
earlier runs were spoiled, most likely by another graph on ROS domain 0 (their logs hold wall-clock-stamped events and a session
with the calibration's -2.2 deg tilt that are not the run's): one all-zero state at the guidance (26.2 m "off the path", a landing
after 15 clean passes; the estimator's own record has no such row), and one whose records stopped with a disarm in TAKEOFF. The run
file pins ROS domain 0, so a simulator run of it shares the machine's default domain (no isolation slot). The pad refused a 25 deg camera against the 0 deg plan (measured
+24.2 deg, `NOT TAKING OFF`). Evidence: this commit. Lives in:
`runs/planned/ml_gsc_course_tilt00_lap60.yaml`, `tools/sim_runs/traj_loop21_yaw_tilt00_lap60.csv`, `tools/traj/make_tilt_tables.py`,
[Deploy and fly](../runbooks/deploy-and-fly.md) (day one, step 8).

**The course map's solve gets a page that explains it, a step-through and two figures; no number of the solve changes.**
[Course mapping (SLAM)](../architecture/course-mapping.md) says what each stage of `gate_slam.run` does, from the detection on the
board to the score, with flight 0185 worked through on `97a11778`. The 0185 run gives:
- 10,506 sightings, 5,448 usable;
- 23 front-end landmarks, 11 gates;
- against the PQ1 survey, 0.111 m plan rms and 2.50 deg heading rms.

`tools/slam/trace_solve.py` prints every stage. Its front end must count what `run()`'s own trace counts, or it exits 1, so it
cannot drift from the solver unseen. `tools/slam/score_plots.py` draws a `slam_run.py` folder's plan and heading error per gate,
after `gate_slam.score`'s own fit, and draws nothing if its plan rms differs from `score.json`'s. The figures show two things the
score table does not:
- 0185's solved course is short along its long axis (the fitted scale, 1.0045);
- 9b and 9t, one stand in the survey, are 8.4 deg apart in the solve.

Where it lives: `tools/slam/`; the runbook's [Step through a solve](../runbooks/slam-how-to-run.md#step-through-a-solve) and
[Flight 0185, start to finish](../runbooks/slam-how-to-run.md#flight-0185-start-to-finish); a pointer in `CLAUDE.md` for an agent new
to the repository.

## 2026-11-28

**The course map (the walk's SLAM) is tried on courses that are not PQ1, against their truth, and the walk's solve is fixed three ways.**
`tools/slam/tracks.py` holds test courses as course maps:
- an oval;
- a slalom;
- two mirrored lanes of identical gates;
- a figure of eight;
- double stacks with a gate out of reach and a double-wide pair;
- a 100 m course;
- a tight course;
- seeded random courses.

`synthetic_walk.py --track` walks any of them, or any course map, with a new `full` walk (the runbook's whole walk) and frames that
hide what is behind them (`--occlusion`). `slam_run.py` scores a walk against its track. With a truth, it matches each gate to the
true gate nearest it, with nothing fitted. `tools/slam/track_study.py` runs the lot.

The result over 119 walks: with the full walk, every gate on 10 of 11 courses, the map's shape 0.6-2.4 cm, and no gate's way through
scored wrong. A course with gates 40 m apart does not map.

Three faults in the solve came out of it, each one that would hit a real walk:
1. **A slow first turn was read as the gyro's bias.** The bias is the mean before the first motion, and a turn under 5 deg/s did not
   count as motion. The figure of eight read 0.43 deg/s against 0.30, and its map fell apart: 57 cm fitted, 4 extra landmarks.
   `gate_slam.first_motion` now finds a walk's first motion within a second, and the figure of eight is 1.6 cm.
2. **A walk whose start sees no gate began its map at the first sighting.** There the gauge pinned the drone still while it was being
   carried, and the map sat 21 cm off the pad. A walk's front end now starts at its first standing window, so the map's origin is the
   pad, as `to_map` says.
3. **A course that looks the same turned round was scored turned round.** The oval's gates were named after the ones opposite.
   `gate_slam.score` now takes, of the fits within 2 cm + 10 % of the best, the one that turns the map least.

Flight 0185 scores 0.111 m as before; flights use none of the three. The synthetic PQ1 walk through the gates stopped going back
through gate 6 on its way to it, and its numbers were made again: 2.4 cm, was 1.9.

Where it lives: `tools/slam/gate_slam.py` (`first_motion`, `frontend`, `score`, `load_reference` reading a gate's `name`),
`tools/slam/synthetic_walk.py`, `tools/slam/tracks.py`, `tools/slam/track_study.py`, `tools/slam/slam_run.py` (`--track`,
`--occlusion`, `gates_vs_truth`), `tools/slam/test_tracks.py`, `scenarios/slam_track_stacks.yaml`,
`diagnostics/2026-11-28_slam_tracks/`, [How to run the course mapping](../runbooks/slam-how-to-run.md#courses-that-are-not-pq1),
[Walk the course](../runbooks/walk-the-course.md#the-walk).

## 2026-11-24

**The regression replay's fake cases name their drone, Bilbo, and their baseline is rewritten.** Since 2026-11-17 (`5378402d`) no
drone is guessed, and all 17 fake cases stopped at startup on "no drone is named". `tools/replay/cases.yaml`'s `fake_common` now
passes `--drone bilbo`: the calibration the baseline was made with (a laptop with no `~/.drone_name` loaded Bilbo's until
`camera_model.DEFAULT_DRONE` was removed), so the comparison stays like for like; Gollum's numbers would have moved every case.
Every remaining difference was read before the rewrite and traced to the drone line or to the owner's 2026-11-18 decisions below:
the battery check's and the lost-track line's wording everywhere, `link_loss` and `link_silent` holding level instead of landing or
killing, `stall_guard` streaming the last throttle instead of descending; `set_control_error`, `telemetry_stall_1s` and
`telemetry_gap_6s` (added 2026-11-18) had no baseline at all. Two harness records had gone stale with `13d37266` and showed only under
`--native-fc`: the C++ transmitter's `set_control_sane` calls were not recorded, and the C++ stall guard's throttle was recorded as its
configured 0.35 rather than the last throttle it applied; the frames sent and every flight record matched throughout. All 17 fake
cases are `SAME` on the Python stack and with every C++ switch, alone and together. **`gollum_0185`'s baseline is not rewritten**:
its recording is not on the machine that did this; it is checked where the flight logs are. Where it lives:
`tools/replay/cases.yaml`, `tools/replay/harness.py` (`VirtualNativeTransmitter`, `COPIED`), `tools/replay/run.py` (a case with no
baseline is a named failure, not a crash), `regression/baseline/`, [Replay](../testing/replay.md).

## 2026-11-23

**No environment variables, and no allow list** (Neel: "There should be no environment variables whatsoever"; an allow list "goes
against the entire ethos of this repo"). `tools/test_no_environment.py` lost its `ALLOWED` table (`5777ba03`); two fixed rules
remain: ROS 2's own setup scripts may be sourced, and a third-party child process that can only read a variable is handed it by the
code from a committed file (`tools/ros2/gz_child.yaml`, `tools/ros2/sim_isolation.yaml`, `f8aa96fb`), printed and recorded. Where it
lives: `CLAUDE.md` (`7d4db20d`, `164db3ad`), `tools/test_no_environment.py`, [Contributing](../contributing.md).

**The ML main net is the deployed net rewritten exactly with its DCC on the CPU** (Neel: "If it's the same but faster, then do that"; "put
whatever stage you want on CPU if it's faster"). `sim90_exposure_wide_epoch_1_head_only.l0.top64.dcccpu.onnx` (+ `.onnx.json`, `.onnx.dcc`):
the weights unchanged, the graph rewritten (L0), the RTMO head's DCC run in the C++ decode for the at most 6 NMS survivors on 3 threads
(decode `rtmo_dcc_cpu`, chosen by the engine's sidecar). FP32 parity 7.3e-4 px; bar 13 / 15 / 304 against 12 / 14 / 301 (inside the FP16
rebuild spread 297-304); 0185 read-only 1370 / 209 against 1368 / 207; the main net at 8 SMs 4.18 -> 2.80 ms. `v3_gsc` stays the drone
default; only `ml_gsc`'s main net changed. **Only the recommended models sit at `models/learned/` top level** (Neel: "It should only be the
one that we recommend at the top level and everything else should be in an obsolete folder"): the previous top-64 main net and its full graph
moved to Drive `OBSOLETE_DO_NOT_USE/2026-11-23_main_net/` and local `models/learned/obsolete/`; `net_topk:=0` / `128` (which needed the full
graph) are refused. Manifest `models-2026-11-23`; the README's Models table names both models, their dates, hashes and Drive paths.
Where it lives: [Get the models](../runbooks/get-the-models.md), `ml_setup.hpp engine_path`, [the design note](../architecture/light-mainnet-design.md).

**The preflight's default is the flight profile `course`, and its replay runs with bench stand-ins** (Neel: "Yes of course use the settings
that the replay used."). The bundled excerpt (`models/probe/day_one_0200`) was flown in ANGLE with a near-level camera, so with the RATE profile
`course` (camera planned 25 deg, detectors told 25) the sequencer was never READY ("ACRO, no ANGLE") and the pad would refuse the plan; the old default
`course_0185` sidestepped that, so the flight path was never exercised. `tools/preflight_day_one.py` now defaults to `--profile course`, and its
replay applies the stand-ins a 0185 bench replay used: the FC mode flags read RATE (box 1 named by an unused id), `camera_tilt_planned_deg` and
`course_se3_table` set to the recording's camera tilt and its table, `DET_CAMERA_TILT_DEG` the same; every `replay:` row says so and lists them.
"identity: FC in RATE" against the saved dump is unchanged and still FAILs while the dump has ANGLE always on: the team's real action. No detector,
estimator, fusion or sequencer behaviour changed. Where it lives: [Day-one preflight](../runbooks/day-one-preflight.md),
[Deploy and fly](../runbooks/deploy-and-fly.md), `standins()` in `tools/preflight_day_one.py`.

**Every detector mode is timed on the board before the first flight** (Neel: "We'll be able to test all of these models before we actually fly them on the first day"). `mode_probe --mode v3_gsc | v3` times V3 (`vision_node`'s FrameDriver) beside GSC as two processes, or alone, with the same checks as `ml_gsc`; `tools/preflight_day_one.py --drone gollum --all-modes` times `v3_gsc`, `ml_gsc` (the installed main net) and `v3` one after the other at 30 fps, the primary and GSC concurrently, never a serial sum, and prints one comparison table (`report.json` `mode_table`). Advisory: a mode that does not keep up is a WARN; nothing switches the mode, which the run file or `detector_mode:=` sets. The launch still probes `ml_gsc` only. Where it lives: [Day-one preflight](../runbooks/day-one-preflight.md#every-mode-timed-all-modes), [Mode probe](../runbooks/mode-probe.md#every-mode-mode-2026-11-23).

**ML GSC is the default detector again** (Neel, later on 2026-11-23: "why don't we make that the default then at 30 fps?" ... "ML GSC not v3").
The main net and GSC run concurrently on every frame (GSC's rows are used only on frames where the main net has no range-trusted fix), so the
chain must be judged under overlap, never as a serial sum. The predicted 25 W chain under overlap is GPU about 18 / 24 ms (central /
pessimistic) with the solver on the CPU at 9.5 / 13.2 ms, inside the 33.3 ms of 30 fps; the earlier `v3_gsc` default below came from a
serial-sum estimate. What changed: `DEFAULT_MODE` and `run_file.LAUNCH_DEFAULTS` are back to `ml_gsc`, so is every launch file's
`detector_mode` default, the preflight's default `--detector-mode` is `ml_gsc` (its probe row runs again, `probe_strict:=true`, and it checks
both engines), and the default run file is `runs/planned/ml_gsc_course.yaml`. `v3_gsc` stays fully selectable (`detector_mode:=v3_gsc`,
`runs/planned/v3_gsc_course.yaml`). The self-check stays advisory and nothing switches modes. Where it lives: [Use GSC](../runbooks/use-gsc.md),
[Mode probe](../runbooks/mode-probe.md), [Run file](../runbooks/run-file.md).

**V3GSC is the default detector** (Neel: "Make V3GSC the default."). The Orin flies at 25 W (no MAXN, ever: 408 MHz GPU), where
`ml_gsc` is predicted to miss the 30 fps floor (32-41 ms central, 53 ms pessimistic) and `v3_gsc` to fit (about 22-30 ms); both are
predictions, not board runs. So `detector_mode` defaults to `v3_gsc` in every launch file (`DEFAULT_MODE` in `aigp_launch_common.py`,
`run_file.LAUNCH_DEFAULTS`), the drone's run file is `runs/planned/v3_gsc_course.yaml` (profile `course`, the keys of `v3_gsc.yaml`), and
`ml_gsc` stays fully selectable (`detector_mode:=ml_gsc`, `runs/planned/ml_gsc_course.yaml`; it supersedes only the 2026-11-12 default
below). What the switch changes beyond the name: `ml_gsc` layers `runs/candidates/offline_best_2026-11-05.yaml` and has a self-check
(`mode_probe`, probe default true on the drone launch); `v3_gsc` layers no run config (its fusion is `--gate-map-preset gpn` alone) and is
never probed, so `probe_strict` does nothing under it. `tools/preflight_day_one.py` replays the default mode (`--detector-mode`), skips its
probe check for it, and no longer warns "not MAXN" for the 25 W flight mode (any other power mode is the warning now).
Where it lives: [Use GSC](../runbooks/use-gsc.md), [Mode probe](../runbooks/mode-probe.md), [Run file](../runbooks/run-file.md). Reverted the same day: see the entry above.

## 2026-11-22

**The detectors are told the planned 25 deg mount** (day-one audit, `4e5eeb67`). The gate detector's upright test and GSC's camera
take the mount tilt from the calibration file (`calibration/gollum/camera_intrinsics.json`: -2.2 deg, the old mount), never from the
pad; with the camera 25 deg up that is 27 deg off. On 0185 through the drone launch's bench replay, told -25.8 deg against the camera's
+1.2, the pad got 0 of 15 gate-1 frames in 40 s ("NO CAMERA PITCH FROM GATE 1 -- NOT TAKING OFF") in `ml_gsc` and `v3_gsc`; told the
truth, READY to COURSE. Unflown on a 25 deg camera. Where it lives: `runs/course.yaml` `params: DET_CAMERA_TILT_DEG: 25` (its own
commit: drop it to fly the file's tilt again).

**The pad's "mount has flopped" bar is measured about the planned tilt** (`bcfc7c22`). `--pad-pitch-mount-deg` defaulted to 0, so
the bar (\|tilt - mount\| <= 10 deg) refused a camera really mounted 25 deg up at every start. It now defaults to
`camera_tilt_planned_deg` when the run names one (provenance "derived"), else 0 as flown; a typed mount still wins; the planned-tilt
check (+-2.5 deg) is unchanged. Where it lives: `onboard/seqlib/args.py`, `onboard/test_tilt_tables.py`,
[Calibrate a drone](../runbooks/calibrate-a-drone.md), section 9.

**The map fusion has a way out of LOST without a snap** (`3ab537f4`). Under `--gate-map-reloc land` LOST was absorbing: a blind spell
past about 8 s ended the flight on dead reckoning. The exit scores ranged rows with a normal against every opening under the filter's
own covariance, assigns a frame's rows jointly, and acts only when one assignment wins by `--gate-map-lost-exit-margin` (13.8, a
likelihood ratio of 1000) for `--gate-map-lost-exit-frames` (3) frames implying the same correction; the rows then go through the
normal gated update, with no reset. Nothing changes before the filter is first lost (0185's replay and the 17 fake cases bit for bit).
On Gazebo flights with a 9-12 s blind spell injected: 35 exits, all onto the truth. Default on for flight. Where it lives:
`flight_client/map_fusion.py` `MapFusion._lost_exit` and its C++ twin, `flight_client/test_lost_exit.py`.

**The estimator's pad: the at-rest test reads the raw sample, and the accelerometer lead starts at liftoff** (`7117bbe3`).
`ESKF15_ACC_LAG_S` on the pad multiplied the armed pad's vibration and stamp jitter, which the pad's zero-velocity update turned into up
to 1.9 deg of roll and pitch against the FC by liftoff (an estimator replay of Gollum 0122-0135); without it 0.03-0.37 deg. With the
simulator's IMU made as noisy as the real one (gyro scale, bias and vibration, `c7bedf2b`; the armed pad, `5fa2832a`), V3 tilt-25
course runs lost gate 1 at HOVER 0 of 6 times. Where it lives: the ESKF's `predict(..., a_rest)` (C++ and Python, in parity),
`EstimatorCore`, `tools/ros2/plant/gollum_plant.yaml` (`imu_msp_*`), [The simulator](../architecture/simulator.md) 5.1b.

**se3's heading tables made again: a straight run-in to 9t and the heading planned for what `ml_gsc` can find** (`ce7b5e9e`).
`keyframes.py --approach-m 9t=3.5` makes the last 3.5 m before 9t straight and level (it climbed 2.7 m in a hook under the gate,
where no heading kept a gate in the picture); the half loop's knot moves 3 m past 9t; `yaw_se3.py --objective find` plans the heading
for the time since the last frame with a gate `ml_gsc` can find. Predicted worst gap at 25 deg 2.40 -> 1.27 s; in Gazebo (`ml_gsc` on
TensorRT, the camera stage, 3 runs each) 2.13-2.23 -> 1.38-1.40 s, 23/23 gates. It moves the flown positions of every table.
Simulator only and provisional (drop the commit to undo). Where it lives: `tools/traj/make_tilt_tables.py`,
`tools/sim_runs/traj_loop21_yaw_tilt*.csv`, `tools/traj/vis_gaps.py`.

## 2026-11-21

**The camera 25 deg up** (owner: "Let's do 25 degrees"; `87565297`). `runs/course.yaml` names `camera_tilt_planned_deg: 25` and the
25 deg table (`tools/sim_runs/traj_loop21_yaw_tilt25.csv`), replacing the heading planned for 15 deg: it changes the flown heading,
not the positions or speeds. The camera must be mounted 25 deg up: the pad measures the tilt at every start and refuses the takeoff
beyond 2.5 deg of it, naming the table that fits. Its own commit, so it can be dropped. Where it lives: `runs/course.yaml`,
[Calibrate a drone](../runbooks/calibrate-a-drone.md), section 9.

## 2026-11-20

**se3 flies off the simulator** (owner: se3 is tested at the competition; `7d9d7f44`). The parser's simulator-only guard on
`--course-law se3` is gone. se3 still runs only in the ROS 2 graph; `./run` and `start_sequence.py` refuse it and `course_0185` stays
the fallback. Where it lives: `onboard/seqlib/args.py`.

**One run file determines a run** (`234c43ce`): `run:=runs/planned/<name>.yaml` lists every launch argument and node parameter it
runs with; the bundle records the file's content, and a node missing a parameter refuses to start. The drone launch refuses to start
with a TensorRT engine missing and prints the build command (`639554ad`). Where it lives: `onboard/seqlib/run_file.py`,
`tools/ros2/bundle.py`, `runs/planned/`, [One run file](../runbooks/run-file.md).

**se3's heading is planned per camera tilt** (`e307dc00`): a table per tilt, 0 to 45 deg in 5s, same positions and speeds;
`camera_tilt_planned_deg` picks one, startup refuses a tilt with no table or a table planned for another, and the pad refuses a measured
tilt more than `--pad-tilt-tol-deg` (2.5) from it. Where it lives: `tools/traj/make_tilt_tables.py`, `onboard/seqlib/tilt_tables.py`,
the day-one preflight's check 10.

## 2026-11-18

**Nothing stops a flight but the pilot and the off-path rules** (owner; Neel: "nothing should cause the drone to stop flying, a low
battery included"; `13d37266`). Lost gate fixes no longer land (`--course-lost-land-s` defaults to 0; 10 is what 0185 flew); a command
gap in the air repeats the last valid frame and the stall guard streams level at the last commanded throttle, not a descent; a NaN
stick is replaced by its last valid value; MSP errors are counted and polling goes on, serial errors reopen the port; the battery check
has no floor in flight. Untouched: the fence box and the 4 m corridor landings, the pilot's arm and override, the operator's stop and
the FC's own failsafe. Where it lives: `TxCore` (`native/fc_link`), `onboard/msp/msp_rc.py`, `onboard/start_sequence.py`,
`onboard/seqlib/args.py`.

**Stale FC telemetry in the air is a level hold, never a land or a kill** (Neel approved option A; `8c9cba1f`). When the FC attitude or
IMU is older than `--stall-s` while flying: level sticks at the battery-compensated hover throttle, a rate-limited ERROR, the laws and
the phase machine waiting; when the telemetry is back the law resumes. Until then: LAND at `--stall-s`, KILL at 4x it. Where it lives:
the sequencer core and its Python twin, `onboard/test_telemetry_stall.py`.

## 2026-11-17

**No environment variable, restated without exception, and a drone is always named** (Neel: "Environment variables should be
explicitly stated to not be allowed anywhere in this repository whatsoever"; `2dd8b2a9`). The drone comes from `--drone` (the
`AIGP_DRONE` parameter) or the board's `~/.drone_name`, else an error naming both; the laptop's Bilbo default and the silent sim pinhole
are gone (`5378402d`); the FC dump is named or the only one (`64a23259`, `c3aaab43`). Superseded in part by 2026-11-23 (no allow list).
Where it lives: `flight_client/drone_identity.py`, `CLAUDE.md`.

**GSC is qb INT8 in every form; FP16 obsolete; the Q2bA main net refused** (Neel: "the cut down ones supersede"; `5f9ea47f`). On
`v3_gsc` over 0127 / 0135 / 0200: valid ranged fixes 3088 -> 3083, wrong rows unchanged. Where it lives: `gsc_net_files`, the launch
record's `REJECTED_MODELS`, `tools/test_rejected_models.py`.

**V3's fast path runs on the GPU by default, and a CUDA build fails loudly** (`271aec16`): 3158 of 3158 fixes on 0127 / 0135 / 0200,
none gained or lost; predicted on the Orin at 25 W beside GSC 26.1-33.3 ms p90 against the CPU path's 37.9-53.4 (`e433c13f`: under
33.3 ms). **Every detector stage finishes a frame within `frame_deadline_ms` (33.3) of its pick-up** (`9ff97aea`). Predictions: no
board has run either. Where it lives: `v3_cuda` (node parameter, default true), `native/common/frame_deadline.hpp`.

## 2026-11-12

**The camera tilted up 15 deg, in the simulator: laps 30.5 -> 24.8 s at about the same errors** (asked: "optimize camera
tilt so that we can get the faster lap possible with the least tracking error and drift"). A faster se3 table
needs more forward tilt, and the near-level mount (-2.2 deg) then looks at the floor. Swept on the full simulator: the
table's tilt limit (`gen_traj --tilt-deg` 45-65 on the committed keyframes), the camera (-2.2 to 30 deg up, the heading
re-planned for each by `yaw_se3.py`) and the near-field rule. **15 deg beat -2.2, 10 and 20 on drift and tracking at every
speed flown.** With se3's table timed at 65 deg (`tools/sim_runs/traj_t65_cam15.csv`, flown tilt to 55 deg under the 60
deg kill) and the near-field rule at 5 m: 5/5 flights both laps, 23/23 gates, least margin +0.26..+0.38 m (as today),
est - truth 0.082 m rms (0.077), truth - plan 0.106 (0.087), laps 24.8 s (30.5). Two things it took:
- **A start**: tilted up, gate 1 is wholly in the picture and Gazebo's solve of it is 1.9-2.2 px, over the pad rule's 1.0,
  so no start pose came. `--pad-max-reproj-px` (new; refused above 1.0 without `--fake`) raises the simulator's bar.
- **The near-field rule further out**: every faster table that struck, struck 9b's post on lap 1, the estimate 0.4-0.9 m
  off; bearing-only fixes of 9t/9b from 2-4.5 m in the half loop (`hsv+centroid` 21-38 deg off) threw it. 4 m let 55 deg
  fly (8/8), 5 m 65 deg (8/8); at 45 deg 4 m did no harm (0.072 / 0.080 against 0.082 / 0.089).

The committed table's heading was already yaw_se3's plan for 15 deg, flown on a -2.2 deg camera since 2026-10-27.
Where it lives: `scenarios/course_gazebo_se3_cam15.yaml` (`course_gazebo_se3` plus the table, `DET_CAMERA_TILT_DEG` 15,
near field 5 m, pad bar 2.5); `runs/gazebo_se3.yaml` and `runs/course.yaml` are unchanged. Evidence:
`diagnostics/2026-11-12_camera_tilt/README.md`. **Simulator only.** On the drone
the near-field rule is the owner's call (below and 2026-10-25), the pad check needs `--pad-pitch-mount-deg 15`, and whether
the real lens solves a whole gate 1 under 1.0 px is not known.

**The default detector is ml_gsc: the main net plus GSC, as one process, GSC on qb INT8** (Neel): "Make the default detector
whatever works under the 30 FPS envelope, which sounds like the ML plus GSC... whichever one is more suitable for the default,
make it the default". Where it lives: `aigp_launch_common.py` `DEFAULT_MODE = "ml_gsc"` and `DEFAULT_COMBINED = "true"`, the
defaults of `mode_arguments()` in every launch file with a mode (`drone.launch.py`, `gazebo.launch.py`, `replay.launch.py`);
GSC's net (every form since 2026-11-17: Neel made qb the GSC default everywhere and marked E2 L FP16 OBSOLETE) is `gsc_e2l_640x384.qb_int8.onnx` (`gsc_net_files`, Neel the same day: INT8 GSC accepted as
nearly equivalent). **This supersedes ONLY the 2026-11-11 detector default** (`detector_mode:=v3` on the drone, e3b94ce7). The
other 2026-11-11 owner decisions stand unchanged: se3 is the default configuration and `runs/course.yaml` stays the se3 profile,
`runs/course_0185.yaml` is as it was, the parser's guard that refuses se3 outside the simulator is unchanged, and the drone
flies Betaflight RATE. Callers that hand a launch a bundle made for another graph (`tools/ros2/fly.py replay`,
`tools/sim_racing/fly_milestone.sh`, `tools/sim_vs_0185/fly_rung4.sh`) type `detector_mode:=` (empty: the graph as before).

**One file controls a flight: a run yaml's `launch:`** (Neel, the same day: "no environment variables, have like a JSON or
something that controls how to launch flights"). A profile or run config may carry `launch:`, the launch arguments that pick how
the ROS graph runs (`onboard/seqlib/launch_keys.py`); a typed launch argument beats the run config, which beats the profile,
which beats the launch file's default, and the bundle records each resolved value and its source (`launch_settings`). No
profile carries one yet, so every profile resolves as before. [Use GSC](../runbooks/use-gsc.md#one-file-controls-a-flight).

**The estimator's simulator error is cut from 0.205 to 0.077 m rms by four settings. Three of them are in the default
profile, unchecked on a real flight.** The 0.2 m was mostly a bias: the estimate ran +0.14 m ahead along the track.
Its causes, largest first:

- **Near-field bearings.** Within 2 m of a gate the detector's bearing is 18-63 deg off the opening's centre (median,
  by method). Fused as a centre bearing, each one pushed the estimate towards the gate. Setting:
  `gate_map_near_field_m: 2.0`.
- **The simulator's camera.** A non-stage Gazebo picture shows a pose 11-12 ms older than its stamp, so the sim's
  `cam_dt_ms` is -11, not the drone's -22.
- **The map term.** `map_sigma` was an isotropic 0.5 m. Setting: `gate_map_main_sigma_hv: measured` (0.060 / 0.027 m).
- **The accelerometer's age.** It is 13 ms older than the gyro, from Betaflight's `acc_lpf_hz 10`. The new
  `ESKF15_ACC_LAG_S` (C++ estimator only, 0 by default) leads it out of the predict's specific force.

Evidence: 10 flights on the unmodified scenarios (se3 5, the default profile 3, V3_LEVEL 2), every scorer passing
10/10. Before, `esterr` and `fixes` failed on every flight.

| | before | after |
|---|---|---|
| est - truth, rms | 0.205 m | 0.077 m |
| near-gate p95 | 0.42 m | 0.15 m |
| truth - reference, rms | 0.232 m | 0.087 m |
| least gate margin | +0.07..+0.29 m | +0.26..+0.38 m |

The write-up is `diagnostics/2026-11-11_estimator_error/README.md`.

Where it lives:

- All four in `runs/gazebo_se3.yaml`.
- `cam_dt_ms -11` also in `scenarios/course_gazebo_default.yaml`'s simulator differences.
- The other three in `runs/course.yaml`, as that profile mirrors `gazebo_se3`.

**Open, and the owner's call:** `gate_map_near_field_m` in `runs/course.yaml` reverses the 2026-10-25 decision (every
sighting fused). On 0185's replay a similar switch lengthened the gaps through the gates (2026-11-05). The profile
cannot fly while the parser refuses se3 off the simulator. Before it does:

- replay 0185 with the near-field rule and the measured map term;
- measure the accelerometer's age on a real log.

If the replay repeats 2026-11-05, the near-field line comes out of `runs/course.yaml` and the fix is the detector's.
The 10 flights ran before the `ml_gsc` default above, on the profile's own detector (V3, or V3_LEVEL); the Gazebo
launch's `detector_mode` was empty then.

## 2026-11-11

**se3 is tuned on the full simulator, and flies on the ESKF's attitude** (after the default decision below). Analysis
of 11 runs found that no limit binds. About half of truth - reference was the estimator. The controller flew on
Betaflight's roll and pitch, which run 2-4 deg off on the course; the ESKF's are within 0.1 +-0.15 deg. Changed:

- `att_source: eskf` in `runs/gazebo_se3.yaml` and `runs/course.yaml`. The option's own default stays `fc`.
- The gains became options and were tuned: `--course-se3-kp/-kv/-ki/-kr` 10/10/12, 6/6/7, 0.5/0.5/1, kR 12 (from
  4/4/6, 3/3/4, kR 6).
- `--course-se3-throttle fc` is the default: the thrust goes through Betaflight's throttle path, read from the dump.
- `--course-se3-predict-s` is 0.03 (from 0): the SITL's measured 28-31 ms command delay. Two faults in it were fixed.
  It ran to whole ticks, and it tracked the predicted state against the reference at the clock's time.

Evidence: 10/10 flights, the controller's own error 0.19-0.22 -> 0.10-0.12 m rms
(`diagnostics/2026-11-11_se3_tracking_error/README.md`). The drag
model was left alone (owner). **Not measured on the drone:** its command delay, so 0.03 is the SITL's. Where it lives:
`onboard/seqlib/args.py`, `native/control/traj/se3_tracker.cpp`, `native/control/guidance.cpp`,
[se3 limits](../configuration/se3-limits.md).

**The default configuration is se3 with the V3 detector** (owner), after the RATE decision below. Where it lives:
`runs/course.yaml` (se3 on `tools/sim_runs/traj_loop21_yaw.csv` in RATE, V3 with `--gate-upright level`, hover at the table's
1.39 m, the map fusion's `tau_c 1.0` with view correlation, `ESKF15_IMU_LAG_S 0.005`, `ESKF15_LEVEL_FC_IN_FLIGHT 0`: each
as `runs/gazebo_se3.yaml` flew it), and `drone.launch.py`'s default `detector_mode:=v3` (`ml_gsc` until then). What 0185
flew moved to `runs/course_0185.yaml`, which the 0185 replay, the preset and frame-detector tests and `sim_run.py` name;
the board's option defaults and `autonomy.yaml` are unchanged, so start_sequence's tests and the replay keep their meaning.
Evidence: se3 11/11 in the simulator with V3 and V3_LEVEL, and `scenarios/course_gazebo_default.yaml` (the profile itself)
5/5 ([Where the repository stands](../status.md#in-rate-2026-11-11)). **Not changed:** the parser's guard that
refuses se3 outside the simulator (`seqlib/args.py`), which is the go-ahead for a first real se3 flight and stays the owner's
call; and the ROS 2 graph has not yet run on the Jetson. `./run gollum course` stops before the run and gives the
`drone.launch.py` command.

**The drone flies Betaflight RATE from now on, not ANGLE** (owner). Evidence: the simulator batches of the day
([Where the repository stands](../status.md#the-simulator)). In RATE, se3 flew the full course 11/11 (V3 6/6, V3_LEVEL
5/5) and the course law in ACRO 1/10 (V3 1/5, V3_LEVEL 0/5). In ANGLE, the course law flew 0/16 over V1pV2, V3 and V3_LEVEL, every
failure at the stacked gate 9t/9b or the 4 m corridor. Where it lives: the RATE scenarios (`scenarios/*rate*`,
`scenarios/course_gazebo_se3*.yaml`) and the SITL configurations `gollum_lockstep_rate` and `gollum_dshot_rate`. **Not yet
in `runs/course.yaml`** (`fc_mode: angle`) **nor on Gollum's FC** (its dump's `aux 5 1 4 900 2100` holds ANGLE on AUX5
at every value): which RATE controller flies, the course law in ACRO or se3 on the C++ graph, is still to be decided.

## 2026-11-05

**Gate 3's strike is a lap-1 problem, not run-to-run estimator scatter.** At every crossing,
`tools/sim_runs/g3split.py` splits the true lateral offset into estimation and tracking error.
Over 0062-0078:
- Lap 2 crosses gates 2-3 within ±0.09 m in every run.
- Lap 1 crosses gate 2 at -0.22..-0.29 m in all 16 runs, under every estimator variant (0072,
  0074, 0075, 0076).
- Lap 1 crosses gate 3 in two modes: -0.42..-0.57 m (every strike) or about 0.
- The reference is the same on both laps from gate 1 on. Lap 1 alone starts with the 0 to 4.8 m/s
  launch 2.4 s before gate 1.

At gate 2 on lap 1, the estimate is +0.14 m right of truth and 0.16-0.21 m/s slow along the track
(lap 2: 0.0). At COURSE entry the ESKF holds ab_x -0.036..-0.048 m/s² against the sim's true ~0,
with pitch +0.17 deg off in hover (where tilt and bias trade freely); the estimate walks back to
-0.007 over 70 s. Its origin (0066) is RAMP into TAKEOFF, not the pad: ab is 0 and attitude exact
until the motors spin up. Pitch error then reaches +0.25 deg on the pad under RAMP and +0.91 deg
at liftoff, and the filter trades it into ab_x -0.036 by 15 s. Through gate 3's 1 s blind stretch the estimate then drifts a further +0.25 m right.

Ruled out: se3's integral (0077, 0078: -0.01..-0.02 m/s² at gate 2, now logged in
`course.csv a_int_*`, `71e4c17`). Also ruled out: **the pad state as the cause**. Stopping map fixes
from moving roll/pitch on the pad left gate 2 at -0.27 m (0079; reverted). With `--gate-map-tau-c
1.0` (0086, 0087) the pad goes just as wrong (pitch +0.9 deg at liftoff, ab -0.04), yet gate 2 is
centred.

**The cause is correlated fixes fused as independent.** Through the gate 1 to 2 turn, V3's run of
fixes on gate 2 pulls the estimate 0.15-0.20 m right while only ordinary (not outlier) fixes are
accepted. With the repeated fixes deweighted (`tau_c 1.0`, k x V, 0086 and 0087):
- gate 2 lap 1 is -0.03 and -0.02 m;
- gate 3's estimate is within 0.05-0.14 m of truth;
- both runs fly both laps with all 23 crossings inside.

**Ten runs (0086-0095) against the baseline's ten (0062-0071):**

| | baseline | `tau_c 1.0` |
|---|---|---|
| both laps | 6/10 | 8/10 |
| failures | 4 at gate 3 | 1 at gate 3 (0093), 1 at 9t (0088) |
| gate 2, lap 1 | -0.22..-0.29 m | -0.08..+0.00 m |
| 9t lateral | -0.16..-0.41 m | +0.08..+0.51 m |
| 9b vertical | +0.04..+0.07 m | +0.09..+0.28 m |
| near-gate est p95 | 0.68-0.73 m | 0.56-0.87 m |

The mechanism is confirmed, but `tau_c` is **not adopted**. It moves the stacked gate's error rather
than removing it: a time window throws away fast, close passes as repeats when the view is changing.
It also leaves the static pad's fixes piling up, because the window resets every second.

**Gate 3 on lap 1 is still the estimate, corrected too late.** Under `tau_c` (0089, 0093) the
estimate is +0.21 m right of truth 2 s before gate 3 and drifts to +0.50 m through the 1 s with no
fix. The fixes return 0.4-0.6 s out and snap it back 0.4 m, too late to steer: 0093 crossed 0.57 m
left and struck.

The drift is the lap-1 velocity error: at gate 2 the estimate is 0.2 m/s slow along the track, and
gate 2's axis is gate 3's lateral. That error comes from the start state, a pitch/accel-bias split
built on the pad, which a 1 s window does not stop.

An estimate that is right only *at* the crossing hides this, so gate-split figures must be read
over the approach, not at the plane.

**The view-based deweighting: 10/10 both laps** (`--gate-map-tau-c 1.0 --gate-map-view-corr`,
`214bf85`, 0096-0105). It counts an earlier fix by its view's correlation instead of as one whole
fix. The correlation is measured, not tuned: 17,667 V3 fixes against the truth correlate 0.65-0.81
from the same view at any time apart, falling over 3.5 deg of direction and 0.5 of ln(range).

| | baseline | `tau_c 1.0` | `view_corr` |
|---|---|---|---|
| both laps | 6/10 | 8/10 | 10/10 |
| least margin | +0.01..+0.14 m | +0.01..+0.15 m | +0.12..+0.29 m |
| near-gate est p95 | 0.68-0.73 m | 0.56-0.87 m | 0.46-0.69 m |
| 9t lateral | -0.16..-0.41 m | +0.08..+0.51 m | -0.19..+0.22 m |
| 9b vertical | +0.04..+0.07 m | +0.09..+0.28 m | +0.04..+0.16 m |

- **The start state is clean.** At COURSE, ab_x is +0.005 against -0.036, and the pitch error
  through hover is about 0.05 deg against up to 0.9 deg.
- **Gate 3's approach error remains:** 0.31-0.66 m in every run, either sign.
- **What remains is the COURSE launch itself** (0096), two mechanisms:
  - The IMU is stamped 5 ms late: +0.31 deg at -60 deg/s.
  - Betaflight's level is fused while it's 6 deg off under the launch's acceleration, pulling the
    ESKF to +0.64 deg and its speed 0.15-0.19 m/s slow.
- Next: `estfix.yaml`, now an explicit `ESKF15_LEVEL_FC_IN_FLIGHT 0` instead of the sigma hack.

**`view_corr` with `estfix.yaml`: 10/10 both laps** (0106-0115):
- least margin +0.21..+0.32 m;
- near-gate est p95 0.40-0.61 m;
- gate 3's approach error 0.16-0.22 m in 8 runs, 0.31/0.37 m in 2;
- 9t/9b vertical within 0.09 m.

Through the launch the pitch error holds at -0.12..-0.16 deg and the speed error near 0 (0106).

**All three are now `runs/gazebo_se3.yaml`'s defaults** (the simulator's): `gate_map_tau_c 1.0`,
`gate_map_view_corr`, `ESKF15_IMU_LAG_S 0.005`, `ESKF15_LEVEL_FC_IN_FLIGHT 0`. **`runs/course.yaml`
(the drone) is unchanged.** Putting them there is the owner's decision, because they change what
0185 flew.

Leads not acted on:
- the detector's near-range range bias (+1.4..+2.7 % at 3-6 m; a post-launch burst on gate 1
  +4-8 % and +0.7-1.0 deg, about a quarter of which is rolling shutter);
- near-field bearings fused as opening centres though 16-37 deg off;
- `map_sigma`.

Lives in: `runs/gazebo_se3.yaml`, [The full stack in the simulator](../runbooks/sim-full-stack.md).

**Real data (0185) says: the IMU lag, yes; the FC level off, harmless at 0185's speed; `view_corr`,
not as built.**

How it was replayed: `tools/replay/run.py one replay gollum_0185 --native-est`, with
`--extra-args` for each change. The replay follows the flown estimate within 0.01-0.2 m (mostly
under 0.1) from takeoff to 256 s, and loses vision after that, so the comparison window is
108-256 s. There is no truth, so the scores are:
- the gate position each accepted fix implies through the estimate, minus the map;
- the same for the first fix after each gap of 0.5 s or more;
- how far each change moves the estimate.

| replay | estimate vs fixes median / p95 | after gaps median / max | moved from as-flown rms / max |
|---|---|---|---|
| as flown | 0.148 / 0.383 m | 0.40 / 0.50 m | - |
| `ESKF15_IMU_LAG_S 0.005` | 0.144 / 0.378 m | 0.38 / 0.43 m | 0.011 / 0.05 m |
| `ESKF15_LEVEL_FC_IN_FLIGHT 0` | 0.148 / 0.387 m | 0.43 / 0.49 m | 0.015 / 0.12 m |
| `view_corr` | 0.232 / 0.488 m | 0.53 / 1.10 m | 0.20 / 0.92 m |

- **The IMU lag improves every score a little.** The lag now lives in `EstimatorCore`, so the ROS
  node and `--native-est` both apply it. Before, `--native-est` ignored it.
- **The FC level off is neutral here.** 0185 cruised at 1.5 m/s with little sustained acceleration
  and had only 4 gaps, so this is a weak test of its gap risk.
- **`view_corr` starves a slow flight.** At 1.5 m/s the view barely changes within 1 s, so nearly
  every fix is deweighted about 20x (about one effective fix per second). The filter's `sigma_p`
  triples (0.5-0.9 m against 0.2-0.3) and the estimate moves 0.2 m rms. Its benefit depends on
  speed, so it stays a simulator setting.
- **Real fix errors from different laps** correlate 0.56 from the same view, falling to 0.34 by 4
  deg as in the sim. A broad 0.11-0.36 per-gate part remains out to large angles: the as-built map
  offset, which the sim (world matched to 1 mm) cannot show.
- The robust model keeps the information and estimates the shared error. That means a per-gate
  error state in the filter (view-fixed plus map offset), instead of throwing fixes away.
- **The pad.** The real flight enters COURSE with ab ~0 (as-flown replay), so the simulator's pad
  corruption (ab -0.036) does not appear on 0185.

Lives in: `tools/replay/estimator_*.yaml`, `native/eskf/estimator.cpp`.

**se3's robustness sweep: 17 of 17 flew both laps.** One factor at a time, on `runs/gazebo_se3.yaml`
(0116-0130):

| condition | runs | both laps | least margin |
|---|---|---|---|
| +20 ms on the sticks (`disturbance:=delay_plus20`) | 3 | 3 | +0.22..+0.31 m |
| +44 ms (`delay_plus44`; `link.py` 82 ms, the real drone's 70-89) | 3 | 3 | +0.25..+0.32 m |
| `pq1_0185_fit`, every measured real-drone difference | 3 | 3 | +0.06, +0.21, +0.30 m |
| thrust ct0 x0.9 / x1.1 | 2 + 2 | 4 | +0.19..+0.26 m |
| inertia x0.6 | 2 | 2 | +0.18, +0.20 m |

- **se3 has latency margin to the real drone's measured dead time.**
- **The tightest gate is 9t, an estimation error:**
  - It is systematic. Est - truth is -0.16..-0.30 m at gate 8 and +0.07..+0.45 m at 9t, every
    run, both laps, in the nominal runs as well.
  - se3 follows the estimate to within centimetres.
  - The real-drone set worsens it (0123: 9t margin +0.06 m).
- **Not run:** inertia x1.4, drag x0.75 / x1.25, camera tilt, vision latency. The sweep was stopped
  with Windows at 1.6 GB free. `tools/sim_runs/plant_variant.py` makes the plant points.

Lives in: `tools/ros2/plant/gollum.yaml` (`delay_plus20/44`), `tools/sim_runs/full.sh`
(`key:=value` to the launch).

**9t's bias starts with the near-field bearings, and fixing it is detector work.** In the sim
(0110), about 0.3 s before gate 8 a burst of accepted bearings at 0.7-2.2 m, all 7-58 deg off to
one side, pulls the estimate 0.19 m. Then the climb to 9t has no 9t fix at all, so the error carries
to the tightest gate. The same methods are biased on the real flight (0185, accepted, under 3 m,
median disagreement with the flown estimate):

| method | median | label | what it is |
|---|---|---|---|
| `hsv+centroid` | 27.7 deg | `opening_center` false | the visible red's centre, which the detector says is not the opening's |
| `hsv+nf-edge-beam` | 24.6 deg | true | a near-field construction |
| `hsv+nf-corner-inner` | 20.1 deg | true | a near-field construction |
| `v2+corners+mixed` | 19.0 deg (11.0 at 3-6 m) | true | the mean of an incomplete corner set |

The reliable methods are 1.0-1.8 deg. These are biases, not noise, so no noise model fixes them.

A fusion switch was tried and reverted. Skipping bearings the detector marks as not a centre left
the estimate's agreement with the ranged fixes unchanged on the 0185 replay (median 0.148, p95
0.383 m). It also lengthened the gaps through the gates (0.93 -> 1.13 s, 1.40 -> 1.57 s, a new one
at 184 s), because while the drone passes through a gate those bearings are often the only
sightings: the after-gap error rose to 1.07 m.

The fix belongs in the detector: near-field bearings that are right, not ones that are dropped.
`DET_V3_SUBSET_CENTRE` (on in V3) addresses the corner-mean case for clipped gates, yet the sim
still shows `v2+corners+mixed` 56 deg off at 0.8 m.

**V1pV2 is not a way out** (0081-0085, `--gate-detector V1pV2`). Gate 2 lap 1 is -0.01..-0.05 m,
but the estimate is 0.29-0.40 m off at gate 3 and all 5 runs struck gate 7's right post. Each
detector's systematic errors bias the estimate its own way, so the fusion is where to fix this.

**The map term `map_sigma` 0.5 m** (`Noise.V`, every fix, isotropic and white) dates from the
course-PDF map (METHOD §4.3). The survey's 1 sigma is 5-7 cm. As white noise it averages away and
never protects against a real per-gate offset. Not changed yet.

The sim is not repeatable at fixed seeds: the IMU rows differ from the first sample, because the
nodes run in wall time against the lockstep clock. A single run says nothing, and A/Bs need N runs.

## 2026-11-04

**The ROS 2 graph is the flight stack, and new work is C++ only** (owner). No new Python twins
of C++ code; the Python stays as the reference where it exists. This supersedes "a change to the
live path must be made in both". Lives in: `CLAUDE.md`.

**`controller-se3` takes everyone's work** (owner): Brian's `sim-rework` and Neel's checkpoint
merged (`d4f9ec0`), non-runtime data pruned (`f5d672c`); Neel's three side branches left out.
V3 is the detector now, the ML detector when Neel sends the model. No height sensor on the Ohio
drone.

**The full stack in the simulator is `tools/sim_runs/full.sh`**: se3 in RATE on Betaflight
4.4.3's SITL, Brian's plant, Gazebo with Neel's venue look, the camera stage on CUDA, V3
(`runs/gazebo_se3.yaml`). Every run is scored by eight component checks, each with a pass bar
and each shown to fail on a deliberate break (`b8ef192`). See [The full stack in the
simulator](../runbooks/sim-full-stack.md).

**The simulator runs Betaflight in lockstep** (owner). In real time on this laptop the SITL froze
7-96 times a run and 3 of 7 runs crashed on it (0051, 0056, 0057); in lockstep `sim_node` steps
the plant and the SITL one 8 kHz tick at a time and is the graph's clock, 0 freezes since
(0059-0076). The latencies are set to the board's: capture to fused 112 ms (0185: 113), sticks to
the FC 37 ms (0185: 40). Lives in: `sim_node.cpp`, `gazebo.launch.py lockstep:=` (`89f54a5`); the
budget in [Timing](../architecture/timing.md).

**The FC-attitude and IMU-age corrections are measured, not adopted.** `ESKF15_IMU_LAG_S`
(the FC's gyro is 5 ms old at its reply) and the FC level unfused take the ESKF's pitch error
before gate 3 from 0.35 to 0.27 deg (0076); neither is a default until a 5-10 run comparison.
Lives in: `tools/sim_runs/estfix.yaml` (`25fd735`).

## 2026-10-27

**se3 targets Betaflight RATE mode, flown on Brian's first-principles simulator** (owner).
`--fc-mode acro` sends rate sticks through Betaflight's own rate curves; `sitl_setup.py --rate`
builds a SITL config without Gollum's always-on ANGLE (`aux 5 1 4 900 2100`). Evidence: run
0038 flew both laps in Gazebo with the real detector; fake-sighting runs 0041/0043 flew the
course in 65-66 s at 0.23 m rms, 0.44 m max. NOT flown; the real drone needs that aux line
removed first. Lives in: `tools/betaflight/sitl_setup.py`, `onboard/seqlib/args.py`
(`7bd38f9`).

**se3's feedforward leads split by channel.** Attitude 0.25 s in ANGLE, 0.05 s in RATE;
heading 0.15 s; thrust 0.10 s. Evidence: the measured lags (ANGLE: roll/pitch 0.25 s, yaw
0.15 s, thrust 0.10 s); old-plant runs 0032-0034 at 0.25-0.27 m rms against 0.31 m (0030); in
RATE, 0.05/0.15/0.10 beat the measured lags 0.10/0.05/0.05 (0.23 against 0.24 m rms, and 0044 on
the latter struck 9t). State prediction stays 0 (0.10 s doubled the error, 0035). Lives in:
`native/control/traj/se3_tracker`, `args.py` (`1d929c1`, `7bd38f9`).

**se3's heading is planned for the camera** (`tools/traj/yaw_se3.py`): a dynamic program over
headings that keeps the next gate in Gollum's field of view from 7 m to 1.5 m, at most 80 deg/s
and 100 deg/s^2. Evidence: gate-axis headings let the detector see 9b only partly out of frame,
which pulled the estimate 0.5 m sideways. The loop after 9t is widened (`keyframes.py
--half-loop-m 4`; the venue is assumed to have the room) because the tight turn put the motors
at idle and Betaflight's airmode lifted the drone over 9b. Lives in: `tools/traj/` (`888932d`).

**No battery floor in flight** (owner): "fly at whatever speed we want and if the battery dies
mid flight then so be it". The 3.4 V/cell check stays on the pad (PREFLIGHT, engage). Lives
in: `start_sequence.py`, `native/sequencer/sequencer_core.cpp` (`cf4284c`).

## 2026-10-25

**The map fusion fuses every sighting again, as 0185 flew** (owner). Alex's rules of 2026-10-02
and 2026-10-03 (`8a3c5cf`, `8a54272`: refuse the near-field sightings, then any bearing on a gate
the estimate puts within 2 m) are taken out, `--gate-map-near-field` and
`--gate-map-near-field-m` with them. Evidence: they were chosen on Gazebo flights alone, the
whole course completed once in two, and neither was run on a real flight's log; nothing
reaches the drone that has not been checked on recorded flights. The whole-course profile
stays. Lives in: `map_fusion.py`, `native/eskf/map_fusion.cpp`, [The ROS 2 graph](../architecture/ros2.md)
("The whole course in Gazebo").

## 2026-10-03

**The simulator flies a quadcopter, and the Gazebo course flies as Gollum** (owner). The toy
plant (attitude a lag on the stick, thrust along body up) gives way, for a run naming a drone
with a plant file, to a rigid body with four rotors under an emulation of Betaflight 4.4.3's
ANGLE mode with the drone's own FC gains, its motors on the stack's thrust map with the measured
lag and a ceiling, the V5 drag, a battery that sags, and gates whose frames can be struck.
Chosen over Gazebo's own physics: it keeps the simulator at the topic level, deterministic in
its 1 ms steps, off Gazebo's clock (`use_sim_time` is untested) and testable on its own. The
regression cases name no drone and keep the toy. The Gazebo launch names Gollum
(`drone:=gollum`), so `runs/gazebo.yaml` no longer pins the toy's hover throttle 0.38 and a 4S
pack. Evidence: `test_quad_plant` 8 of 8; two Gazebo flights as Gollum to s 20.3 m, no strike,
the pack at 23.15-23.20 V and 18.7-19.3 A; the 14 fake cases with no DIFF in the graph on the
toy. Not fitted: mass, inertia, arm, the rotors' yaw torque, the thrust ceiling (`twr` 4) and
the prop circle are estimates, for Gollum's logs to fit. Lives in: `native/sim/`,
`tools/ros2/plant/gollum.yaml`, `sim_node`, `tools/ros2/bundle.py` (`sim.plant`, `sim.gate`),
[The ROS 2 graph](../architecture/ros2.md#the-simulator).

## 2026-10-02

**`runs/gazebo.yaml` is a simulator's profile** (`aigp.registry.SIM_PROFILE_NAMES`): `./run`
does not offer it and `start_sequence.py` refuses it without `--fake`, because it flies the
simulator's ideal pinhole (`DET_CALIB 0`). Until then `test_run_profiles.py` failed on it (the
registry declared `course` alone), and adding it to `PROFILE_NAMES` would have let
`./run gollum gazebo --fly` fly a drone on it. Lives in: `flight_client/aigp/registry.py`,
`onboard/seqlib/args.py`.

**The Gazebo course is rendered on the NVIDIA GPU at the drone's 30 frames a second** (owner;
10 until then, for software rendering). Under WSL Mesa's D3D12 driver renders on Windows'
default adapter, the integrated GPU on a two-GPU laptop; `gazebo.launch.py gpu:=` (default
`NVIDIA`) names the adapter. Evidence: `~/.gz/rendering/ogre2.log` (`D3D12 (NVIDIA GeForce RTX
5070 Ti)`); two flights at 30, every frame interval under 0.2 s, PREFLIGHT's camera check
passing at 30. The estimate's largest error is larger at 30 (0.65 against 0.34 m): the map
fusion takes the near-field cascade's bearings while the drone flies through a gate (25-58 deg
off), and with the deweighting off three times the frames pull three times as hard; what to
change is not decided. Lives in: `runs/gazebo.yaml`, `gazebo.launch.py`,
[The ROS 2 graph](../architecture/ros2.md#why-the-estimate-is-worse-at-30-frames-a-second).

## 2026-09-25

**The documentation becomes this wiki.** MkDocs Material, built to a gitignored `site/`, never
hosted. `docs/PARAMS.md`, `PROVENANCE.md`, `REGRESSION.md`, `TESTS.md` moved into it with their
history; the reference pages generated from the source by `tools/gen_docs.py` and guarded by
`flight_client/test_docs_generated.py` (there is no CI). Evidence: `WIKI_PLAN.md`. Lives in:
`mkdocs.yml`, `docs/`, [Contributing](../contributing.md).

## 2026-09-24

**Every drone's calibration is kept.** `calibration/` restored whole (33 files: Bilbo's,
Frodo's and Gollum's recordings, fits, intrinsics, archives, READMEs, `cal.yaml`) and
`autonomy.yaml`'s `bilbo` and `frodo` entries back, because they are measurements (owner).
Gollum's resolved configuration unchanged (zero differing keys). Evidence: `379e60a`. Lives in:
`calibration/`, `onboard/autonomy.yaml` `drones:`.

**The test suite is curated for this repository.** The old repository's tests assert the flown
defaults, each with its reason (kx 4 / kv 2.5, slew 25, corridor 4 m, session 1500 s, hover
throttle 0.215, mask 15, law course); cases about things not carried are deleted; no tolerance
loosened. Evidence: `e199de6`, `7f7570e`. Lives in: [Running the tests](../testing/running-tests.md).

**The environment variables on the flight path are replaced by `flight_client/params.yaml`**
(landed here; decided 2026-09-21, below). 148 environment reads gone; 160 keys with their old
names; `env:` refused; the shell refused; `meta.json` records every key and its source. Proven a
pure move by five layers of regression, identical to `main`. Evidence: `d03f25d`, `5bba145`,
[Regression testing](../testing/regression.md). Lives in: [Parameters](../configuration/params.md).

**The configuration Gollum 0185 flew is the default at every layer.** The board's option
defaults (`seqlib/args.py`), `MASK_WANTED`, `autonomy.yaml` and `runs/course.yaml` all say what
the 0185 console printed, including the gains typed only on that command line (course kx 4 /
kv 2.5, hover kp 4 / kd 2.5, slew 25 deg/s) and the attempt file's guards; `law: course`,
`override_mask: 15`, `min_cell_v: 3.4`, `hover_throttle: 0.215` (0.236 was the old landing gear's).
Owner: "make the exact config that flew the default". Evidence: `ae6076f`; `--print-config` with
and without `--profile course` equals the flown resolution. Lives in: every layer;
[Provenance](provenance.md).

**The repository is cut from the code that flew 0185.** Branch `project-hail-meri-gollum` at
`918bc24` (old repo), selected by the static import closure of the board's entry points plus a
traced fake flight; four edits, none on the flight path. Evidence: `1735b6f`. Lives in:
[Provenance](provenance.md).

## 2026-09-22

**Gollum run 0185 flies**: both laps entered, 17 gates handed through by the board's estimate,
195.6 m in 137.5 s; the project's longest autonomous flight. Evidence: laptop console
`run_console_20260922_122851.log`; the run folder (video, `flight.aigplog`, `events.txt`,
CSVs; no `meta.json`) is on the laptop at `flightlogs/gollum/0185_auto/`. Lives in:
[Provenance](provenance.md).

**The default flight time is 600 s** (owner; 45 s until then). Evidence: `918bc24` (old repo).
Lives in: `autonomy.yaml` `max_flight_s`, `runs/course.yaml`.

**`./run DRONE --stop` means stop**: SIGINT is the process's explicit stop handler, throttle 0 at
once whatever the phase (owner). Before this a detached child could inherit SIGINT ignored, so
the old INT was a no-op and the TERM three seconds later a landing. Lives in: `run`,
`start_sequence.py`.

**The CUDA dense stage is required on Gollum** (`--native-cuda require`; owner): CPU-only is an
error, a PREFLIGHT hard check. Lives in: `seqlib/args.py`, `start_sequence.py` (`cuda dense
stage`).

**Gollum's FC at `acc_lpf_hz` 10**, with its dump. Evidence: `562edd3` (old repo), the dump
`2026-09-22_1_acclpf10` that 0185 read. Lives in: `onboard/fc_config/gollum/`.

**Every course run byte-checks the spline and the map** against the checkout (until then only a
non-nominal spline or a plan yaw law had its knots checked, and the map never). The survey map
and its spline are saved under the default file names (`230d2a0`, old repo). Lives in: `run`
(step 3a), `flight_client/course_map_pq1.json`, `pq1_knots.json`.

## 2026-09-21

**The environment stops being a source of parameters** (a teammate's `no-env-params` branch,
`6a12c91`, `6de6ae1`, `afecd4d`, old repo). Evidence: `LOC_MAX_RANGE_M: 80` sat in a run yaml's
`env:` block and silently beat the code's 20 on every flight through 0180, recorded nowhere.
Lives in: `flight_client/params.py`, [Parameters](../configuration/params.md).

**`LOC_MAX_RANGE_M` is never above 18 m** (owner's rule): the farthest gate the estimator may
range from. Evidence: past ~22 m most accepted ranged fixes were the mask fallback, 0.6-0.9 m
noisy and 0.6-0.8 m long at 25 m. Lives in: `params.yaml`, enforced by `seqlib/args.py`.

**One set of position gains for a course run** (owner's rule): takeoff and hover fly the same
kp / kd / ki as the course law's kx / kv / ki. Evidence: 0177-0180 typed only the course pair,
and their hover error sat at 1.04-1.09 m rms on the argparse 0.6 / 0.9 against 0.10-0.35 m with
the matched pair. Lives in: `runs/course.yaml`, `seqlib/args.py`.

**The ESKF trusts the FC's roll and pitch to 10 deg, not 2** (`ESKF15_LEVEL_FC_SIGMA_DEG`).
Evidence: the FC's attitude drifts in flight (0161 roll -3.6 deg in 12 s) and at 2 deg the
filter followed it halfway, a one-signed ~0.3 m lag on every approach that ended in a strike;
in replay at 10 deg both right-post hits moved onto the post. Flown on Frodo 0192. Lives in:
`params.yaml`, `runs/course.yaml` `params:`.

**The course's shape**: `course_gates: 23`, the whole course, both laps and gate 1 three times
(23 on one pack is unflown); `course_cruise: 1.5` m/s (owner, pm; slower lengthens the blind
coast before each gate, faster overshot the stop); `course_tilt_max_deg` back to 10 (15 flew only
on 0178 and 0180, both gate strikes); `course_stop_past_m: 2`; `hover_s: 4`; `native: both`
always on the course. Flown on Frodo 0192. Lives in: `runs/course.yaml`.

**Frodo keeps its flown accelerometer scale** over the unflown `./cal` fit (owner): the fit is a
gain the filter multiplies by, so the value nearer 1 is the safer one. Lives in:
`autonomy.yaml` `drones.frodo`.

## 2026-09-20

**`./run` replaces `gate_hover.sh`**: a run is one profile, a complete and self-contained yaml,
resolved on the board in four layers with provenance in `meta.json`; the launcher builds no run
flag itself. Lives in: `run`, `runs/`, [Configuration layers](../configuration/layers.md).

**The sequence is split into `onboard/seqlib/`** (a pure move out of `start_sequence.py`: args,
link, geometry, run log, sources, fakes). Lives in: `onboard/seqlib/`.

**The v2 detector's budget is 30 ms and its frame pipeline on**, on every course run
(`DET_V2_BUDGET_MS`, `DET_V2_PIPELINE`; the code's own defaults since 2026-09-21). Lives in:
`params.yaml`, `runs/course.yaml` `params:`.

**The CUDA dense stage is built whenever the board has nvcc** (before, a push rebuilt a CUDA
board CPU-only). Lives in: `native/build.sh`.

## 2026-09-19

**`cam_dt_ms` is -22**: the frame was exposed ~22 ms before its stamp. Measured from rotation
alone (gyro against optical flow) on runs 0092/0093/0097/0100/0101: -21 to -25 ms, and the fused
replay's NIS agrees. The +20 flown until then came from PnP-bias sweeps confounded by the 5-6 deg
camera-pitch error. Fleet-wide, Gollum-measured. Lives in: `autonomy.yaml` `cam_dt_ms`.

**The detector runs in a process of its own** (`vision_proc.py`). Evidence: as a thread its
~100 ms a frame held the GIL, and Gollum 0087-0099 logged the IMU at 46 Hz with 100-160 ms gaps.
Lives in: `onboard/vision_proc.py`, [Vision](../architecture/vision.md).

**Gollum's FC serial task at 2000 Hz** (`serial_update_rate_hz`): every RC frame costs one
serial tick. Lives in: the FC dump; `autonomy.yaml` `rc_hz` comment.

## 2026-09-18

**The altitude gains are derived from physics**: `alt_kp` / `kd` / `ki` from a natural
frequency, a damping ratio and the drone's hover throttle through the thrust map, so the response
is the same on every airframe. The fixed 0.08 / 0.05 were tuned at the simulator's 0.38 and were
2.7 rad/s undamped on Frodo. `alt_omega` 1.5 is what run 0035 flew (the first 30 s hold: 1.13 ±
0.05 m for a 1.14 m reference). Evidence: runs 0023, 0035. Lives in: `autonomy.yaml`,
`hover_controller.alt_gains_from`, [Control](../architecture/control.md).

**`ceiling_margin_m` off**: `fence_up` is the ceiling and the hover throttle follows the battery
(`hover_v_ref`). At 0.40 it landed Gollum's two rockets, 0087/0088, at 0.25. Lives in:
`autonomy.yaml`.

**The map fixes are not deweighted** (`gate_map_tau_c: 0`). Evidence: replays of 0081-0085.
Lives in: `runs/course.yaml`.

**The chamfer prior buys nothing** (`gate_prior.py`, measured on eight flights), but stays on the
import path. Lives in: [Provenance](provenance.md), `DET_PRIOR`.

## 2026-09-17

**Thrust and command latency are taken to be fleet-wide**: the airframes are built alike, so
they were to be measured once. Frodo's measured 0.21-0.22 against the fleet guess of 0.25 then
made the per-drone entry win. Lives in: `autonomy.yaml`, `calibration/README.md`.

**The IMU is at the CG by decision**, not by measurement; the camera lever arm is measured from
the CG and no centripetal term is compensated. Lives in: `calibration/README.md`, `camera_model`.

**The ESKF's noise is specified as densities** (per √Hz), so Q per second no longer depends on
the IMU rate. Evidence: swept on run 0044 with the board-faithful replay. Lives in:
`params.yaml` `ESKF15_SIGMA_*`.

**Gollum boots Bilbo's SSD and re-measures everything**: none of Bilbo's numbers apply. Lives
in: `calibration/gollum/README.md`.

## 2026-09-16

**The barometer is never in the loop when the gate is**: the level law flies on the FC baro;
the hover and course laws and anything with a gate source read the ESKF for all three axes and
only log the baro (decision 2026-09-16, evening). Lives in: `start_sequence.py` docstring.

**Only verified observations are published** (`DET_VERIFIED_ONLY`, default on): an observation
must prove it is a gate (opening verified and a four-corner fit) or nothing is sent, a
deliberate cost on clipped near-field gates. Lives in: `gate_detector.py`, `params.yaml`.

**ANGLE is always on, on every drone; the CLI is never used from boot.** A CLI reboot left
Bilbo's FC silent on the UART until a power cycle, so PREFLIGHT reads the override mask from the
saved dump (`--mask-check dump`). Lives in: `autonomy.yaml`, [The FC link](../architecture/fc-link.md).

**The gates are measured**: opening 1.4986 m, outer border 2.69875 m (tape). Lives in:
`gate_detector.py`, `calibration/README.md`.

## 2026-07-21

**The gyro sign is [-1, -1, -1]** (verdict settled; the evidence is in `eskf15.py`). Lives in:
`params.yaml` `ESKF15_GYRO_SIGN_*`.
