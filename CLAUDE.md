# Rules for agents and contributors

- **Environment variables are not allowed anywhere in this repository, whatsoever: no code, script, test, tool, build file, Dockerfile, launch file or doc may read, set, export or tell you to use one. Nothing that affects a flight or a simulation ever comes from one. There is no allow list.** (Neel, 2026-11-23: "There should be no environment variables whatsoever"; an allow list "goes against the entire ethos of this repo"; "nothing that affects a run can be an environment variable whatsoever ... the ROS 2 exact version number and stuff, that seems okay".) The only two things that are not violations are in the next item. (Neel, 2026-11-11; restated Neel, 2026-11-17: "You can edit his files, that's fine. Edit anything in main if you come across something that makes it non-deterministic and potentially problematic. If any usage notes say to run scripts with an environment variable, it should be changed. Environment variables should be explicitly stated to not be allowed anywhere in this repository whatsoever.") No doc, docstring, comment or usage line tells anyone to run something as `NAME=value command` or to `export` one. A setting is a ROS node parameter or launch argument, a command-line flag, a yaml
  key (a run profile under `runs/`, a scenario under `scenarios/`, `flight_client/params.yaml`), or for what belongs to the
  machine (where a build, a Python, the flight logs live) a `local.yaml` key (`local.example.yaml`, `tools/localcfg.py`).
  The home directory is `~` / `os.path.expanduser` / `localcfg.home()`, never `$HOME`. To put directories on Python's
  import path use the script's own `sys.path` or `tools/with_pythonpath.py`, never `PYTHONPATH`.
- Exactly two things are not hits of `tools/test_no_environment.py` (in `scenarios/unit_tests.yaml`; no allow list, none may be added):
  (1) sourcing ROS 2's own setup scripts, which is ROS's install-path plumbing and sets no run setting; (2) a third-party child
  process that can only read a value from a variable (Mesa's GPU for `gz sim`; a simulator run's ROS domain, gz partition and Fast DDS
  ports) is handed it by the code, from a committed config file (`tools/ros2/gz_child.yaml`, `tools/ros2/sim_isolation.yaml`), which
  is printed when the child starts and recorded in the bundle. Nothing that affects a flight or a simulation is
  ever read from the environment, and no value comes from the caller's shell.
- Where the repository stands (dated: what flies, what blocks the first flight, what was checked, what is open, where things
  live): `docs/status.md`; read it first, and replace it when the state changes. Why things are as they are, newest first:
  `docs/history/decisions.md`.
- How GSC is run and configured: `docs/runbooks/use-gsc.md`. How to edit the wiki: `docs/contributing.md`.
- The course map built without a survey (the SLAM, `tools/slam/`): how it works, stage by stage, with flight 0185 worked through:
  `docs/architecture/course-mapping.md`; every command, including stepping through a solve (`trace_solve.py`) and drawing a map
  against a course map (`score_plots.py`): `docs/runbooks/slam-how-to-run.md`. Start with its "Flight 0185, start to finish": it
  needs only this checkout.

## Current Work

Snapshot of 2026-12-10 (overwrite it, never append). Full history is in `PROJECT_CONTEXT.md`.

- **Status:** Batch 4 of the audit is closed for its stages 4A and 4B (tag `batch-4`), with `DX6`, `DX7` and the rest of `DOC4`
  done after it. It changes no flight behaviour and was checked on a laptop only (`archive/batch4/`). Nothing is uncommitted.
- **Cleanup is paused until after the final** (Jack, 2026-12-09: "we want zero unnecessary churn on the core code while we focus
  on sub-10 s flight prep"): Stage 4C, `C3.3`, `C3.4`, the rest of `DX3` and of `DX8`, 4A's open review findings, a combined
  debrief. 35 audit boxes are open.
- **Flown:** the ROS 2 C++ graph (se3 in RATE, `ml_gsc`) since 2026-12-08 on the venue course: Gimli 0047-0051, Legolas 0012-0015
  with the camera 15 deg up (the two `flown-2026-12-08-*` tags; those commits hold Batches 1-3, no recorded flight holds Batch 4).
  Since 2026-12-09 Gimli (camera about 25 deg up, 1000 deg/s, recalibrated 2026-12-10, FC dump `2026-12-10_1_race_am_off`) is flying
  `runs/planned/venue_25deg_*.yaml` (Jack); those runs are not recorded in this repository yet.
- **Since 2026-12-10:** every `runs/planned/` file flies ML + GSC (none is a V3, V1pV2 or ML-only fallback any more: `docs/runbooks/use-gsc.md`,
  "Flying another detector"), and the drone launch prints only the run's facts, what is done, lap times, warnings and errors
  (`verbose:=true`: the console as before). A board needs `ros2_ws/build.sh` for both.
- **Next:** the sub-10 s flight prep (`diagnostics/2026-12-09_sub10_plan/`). On each Jetson before its next launch: push `main`,
  rebuild (`native/build.sh`, `ros2_ws/build.sh`), and rebuild or activate the `g04` engine. Before a commit:
  `python tools/check_fast.py` (twice this week `onboard/autonomy.yaml` reached `main` without its regenerated page).
- **Venue course and weights:** `courses/pq1_walked_frodo_0212` on the 4 m half-loop, 1.0 m to the south geofence, sightings gap
  0.3-0.6 s from gate 10 to 1; paces slower than `lap60` are deferred (`tools/traj/make_tilt_tables.py --course
  pq1_walked_frodo_0212` makes one). GSC weights: `g04` (`models-2026-12-08.txt`; Jack, 2026-12-08).
- **Before a new airframe's first RATE flight:** checks S1-S9 in `docs/runbooks/day-one-test-matrix.md`, props off.
- **Open:** the estimate does not recover from a 1 s stall of `estimator_node`; stale telemetry in LAND sends the hover throttle
  (Jack and Neel decide); the replay baseline is out of date; four FC settings have no check; with the bag on BEGIN_FLIGHT is
  lost (finding 2, `docs/architecture/timing.md`).
- **Parked by Jack:** moving the path around gate 6, the rclone setup.
