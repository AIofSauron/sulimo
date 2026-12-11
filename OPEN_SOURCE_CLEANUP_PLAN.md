# Open-Source Release Cleanup Plan (`cleanup/open-source`)

**Audit baseline:** `main` @ tag `final-2026-12-10` (`424d2844`), `2,120` tracked files (`328.4 MB`).

This checklist tracks everything required to transform the competition repository into a clean, safe, newcomer-friendly public open-source release.

---

## P0 — Must-Do Before Making Repository Public (Security, Privacy & Legal)

### 1. Scrub Live ExpressLRS Bind Phrases (**CRITICAL**)
- [x] **98 live secret lines across 49 tracked Betaflight FC dump files** (`set elrs_bind_phrase_low` / `set elrs_bind_phrase_high`, 7 distinct airframe/TX bind pairs, plus 10 prose mentions across 5 `calibration/*/README*.md` files):
  - **Active (`onboard/fc_config/`, 13 files):** `aragorn`, `frodo`, `gandalf`, `gimli`, `gollum`, and `legolas` (`diff_all.txt` / `dump_all.txt`).
  - **Archived (36 files):** `archive/fc_config/gimli/*`, `calibration/{aragorn,frodo,gandalf,gimli,legolas}/archive/*`.
- [x] Replace live bind phrases with `<REDACTED>` in any retained reference FC dumps (and remove archived dumps in P1).
- [ ] **Git history decision (team sign-off required):** Because ELRS bind phrases, SSH fingerprints, personal paths, and private Drive links exist in git history and tags (`archive/pq2-full-research`, etc.), choose one of:
  1. **Clean-history public export (Recommended):** Export the cleaned `cleanup/open-source` tree as a single initial release commit on a fresh public repository (retaining full private history in the private fork), **OR**
  2. **History rewrite + credential rotation:** Run `git filter-repo` to scrub secrets across history **and** rotate ELRS bind phrases on all physical drones/transmitters before flipping visibility to public.

### 2. Scrub SSH Fingerprints, Hardware Serials & Private Venue IPs
- [x] Redact Jetson ED25519 SSH host key fingerprints (`SHA256:...`) in `docs/drones/{gandalf,gimli,legolas}.md`, `calibration/{gandalf,gimli,legolas}/README.md`, and `calibration/gimli/archive/*/README_as_it_was.md`.
- [x] Redact private venue DHCP IPs (`192.168.7.{190,191,212,222}`) in `docs/drones/{frodo,gimli}.md` and `calibration/{gimli,gandalf,legolas}/README*.md`. *(Stock NVIDIA L4T USB-gadget `192.168.55.1` / `192.168.55.100` are generic and safe to keep.)*
- [x] Redact hardware serials (Jetson module/NVMe serials in `calibration/{gandalf,legolas}/README.md`) and `mcu_id` hex strings in retained FC dumps / `docs/drones/gandalf.md`.

### 3. Scrub Personal Wi-Fi SSIDs & Generalize Board Network Scripts
- [x] Remove personal home Wi-Fi references (`JCorbin` / `jcorbin` / `bilbo-aigp`) in `docs/getting-started/setup.md`, `calibration/gollum/README.md`, and `sync-drone.sh`.
- [x] Update `onboard/board_network.sh` so `--ssid` defaults to empty/required instead of `"AI Grand Prix"`.
- [x] Parameterize hardcoded `/home/dcl` and `aigp` Wi-Fi profile name in `onboard/wifi-keepup/wifi-keepup.service` and `onboard/wifi-keepup/wifi-keepup.sh`. *(Verified: zero Wi-Fi passwords/PSKs are committed anywhere in the repo.)*

### 4. Scrub Personal Machine Paths & Private URLs
- [x] Replace/remove hardcoded developer paths:
  - `/mnt/c/Users/nshah391/...` in `tools/ros2/{real_plate,realism_probe,sim_validity}.py`, `tools/ros2/venue/{gate_albedo,signs,venue_panorama}.json`, and `ml_detector_models/support_not_models/timing_*.pose.csv`.
  - `/mnt/c/Users/agross36/...` in `courses/pq1_walked_frodo_0212/{course,course_map}.json` *(recorded sha256s in `course.json` and `tilt_tables.json` updated)*.
  - `/mnt/c/Users/brian/...` in `measured_maps/2026-12-07_frodo_walk0212/map_solve_raw.json`.
  - `C:\Users\corbi\...` in `calibration/{frodo,gollum}/2026-09-21_recal_session.md` and `archive/batch2/BATCH2_DECISIONS.md`.
  - `/home/sweheb2/...` in `regression/baseline/*/MANIFEST.json` (17 files) and `/home/dcl` / `/home/user` in `ml_detector_models/support_not_models/day_one_0200.meta.json`, `gsc_e2l_640x384.qb_int8.onnx.json`, and `tools/ros2/venue/sensor_fit*.json`.
- [x] Remove private/internal URLs and repo slugs:
  - Team Google Drive folder & `aigp-drive:` rclone remote (`README.md`, `docs/runbooks/{get-the-models,flight-test}.md`, `ml_detector_models/README.txt`, `tools/fetch_models.sh`, `.gitignore`).
  - Private repo references: `bantno/AIGP-PQ2` (`ml_detector_models/README.txt`) and `JCorbin406/AIGP-Physical-Qualifier` (`native/detector_v2/gate_v2_core.hpp:1273`).
  - Private external artifact link (`docs/SYSID_Estimates.md` removed).
- [x] Review personal laptop notes and internal filenames (`docs/SYSID_ESTIMATES_FOR_JACK.md` and `docs/SYSID_Estimates.md` removed, `docs/drones/{gandalf,legolas}.md` Ethernet adapter notes generalized, `PROJECT_CONTEXT.md` removed).

### 5. Legal & Licensing
- [x] Finalize license choice and add root **`LICENSE`** (**`PolyForm-Noncommercial-1.0.0`** added verbatim + [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for vendored `pybind11 2.13.6` and `Eigen 3.4.0`; rationale & nuances recorded in [LICENSE_OPTIONS.md](LICENSE_OPTIONS.md)).
- [x] Set `Required Notice: Copyright (c) 2026 The Sulimo Authors` in `NOTICE`, `README.md`, and `CITATION.cff` (no external sponsors/grants; confirm team contributor sign-off before flipping visibility to public).

---

## P1 — Structural Cleanup & Bloat Reduction

### 1. Shrink `courses/` (`248.1 MB` -> `37.5 MB`, saving `210.6 MB` / `85%`)
- [x] Keep a clean curated set of reference trajectory CSVs:
  - `courses/pq1/`: base tilts `0..45°` (required by `test_tilt_tables.py` & Gazebo scenarios), `traj_loop21_yaw.csv`, `tilt00_lap60` (+ `_face`), `tilt25_face`, and `tilt25_splits` (`26.1 MB`, down from `97.1 MB`).
  - `courses/pq1_walked_frodo_0212/`: `course_map.json`, `knots.json`, `walk_map.json`, base `tilt00`/`tilt25`, and flagship flown/tested tables (`race16`, `race15`, `hyb15`, `hyb12_safe`, `splits12`, `lap60`; `11.0 MB`, down from `150.6 MB`).
  - `courses/cage_gate_7m10/`: keep (`0.37 MB`, needed for cage hover tests).
- [x] Remove 127 redundant tilt/pace sweep CSVs (`31` from `pq1/`, `96` from `pq1_walked_frodo_0212/`), update `tilt_tables.json`, `traj_loop21_yaw_tilts.json`, and `course.json` SHA-256 hashes cleanly (40/40 verified).

### 2. Prune `runs/planned/` (`84` -> `14` canonical templates)
- [x] Delete dead `runs/walk.yaml` (and update `flight_client/aigp/registry.py` `WALK_PROFILE_NAMES = ()`).
- [x] Remove 70 redundant competition-day sweep YAMLs and misleadingly named legacy files (`v3*.yaml`, `v1pv2*.yaml`, `*_asflown_fusion.yaml`, `manual_gimli.yaml`), keeping 14 canonical templates (`ml_gsc`, `ml_gsc_course`, `ml_gsc_course_tilt00_lap60`, `ml_gsc_pq1_walked_frodo_0212_tilt00_lap60`, `ml_gsc_cage_hover`, `ml_gsc_cage_se3_hover`, `cage_hover_15deg`, `cage_hover_25deg`, `cage_se3_hover_25deg`, `hybrid12_25`, `hybrid15_25`, `race15_25`, `race16_25`, `manual`) and updating `tools/ros2/test_run_file.py` in lockstep.
- [x] Strip unused legacy PQ1 spline gains from `runs/course.yaml` (audit item `DX3`).

### 3. Remove Internal Process & Competition Scratch Clutter
- [x] Remove internal process trackers and archives: `COMPETITION_FLIGHT_AUDIT.md`, `PROJECT_CONTEXT.md`, `archive/`, `diagnostics/`, `calibration/*/archive/` (preserving only the 1 KB `calibration/gollum/archive/2026-09-21_before_recal/camera_intrinsics.json` required by `tools/replay/test_v1pv2_frames.py`), all 15 `*_camera_intrinsics_candidate.json` files, and 5 obsolete manifests in `tools/models_manifests/` (keeping only `models-2026-12-08.txt`).
- [x] Remove unnavigated internal scratch docs `docs/SYSID_Estimates.md` and `docs/SYSID_ESTIMATES_FOR_JACK.md` so `mkdocs build --strict` has zero unnavigated files.
- [x] Keep active airframe profiles (`bilbo`, `frodo`, `gollum`, `gimli`, `gandalf`, `legolas`, `aragorn`) fully scrubbed of secrets/PII so `tools/gen_docs.py`, `sim/scenarios/`, and `docs/drones/*.md` snippets stay 100% intact.

### 4. Model Weights & Probe Clips Distribution
- [x] Keep the 2 ONNX models in-repo under `ml_detector_models/` (`models-2026-12-08.txt` updated for scrubbed sidecar/metadata hashes) and distribute the 5 `.mkv` probe/timing clips as public Sulimo GitHub Release assets.
- [x] Replace private `aigp-drive:` rclone logic in `tools/fetch_models.sh` with direct HTTPS `curl` download (`--url BASE_URL`, zero env vars) + SHA-256 verification, and update `tools/test_model_manifest.py`, `tools/preflight_day_one.py`, and `tools/test_preflight_warn_only.py` in lockstep.

### 5. Legacy Python Flight Twin (Stage 4C / `C3.1`–`C3.4`)
- [ ] **Preferred (post-release):** Decouple `tools/ros2/bundle.py` from `_eskf15_native`, replace `onboard/test_seq_native.py` with C++ `sequencer_core` gtests, and remove the ~20,000 lines of legacy Python twins.
- [x] **Interim option (shipped):** Keep quarantined so `tools/ros2/bundle.py` and unit tests remain green, with all personal paths in `regression/baseline/*/MANIFEST.json` (18 files) scrubbed.

---

## P2 — Public Documentation, Simulation Onboarding & OSS Polish

### 1. Rewrite `README.md` for External Users
- [x] Lead with a crisp project overview: system architecture diagram, key capabilities (ROS 2 Humble C++ flight stack, SE(3) + tilt-prioritized SO(3) control in Betaflight RATE, 15-state ESKF + view-correlated gate-map fusion + partial GSC updates, TensorRT perception, gate SLAM, 23.92 s / 5th-place AIGP Finals result).
- [x] Provide a clear **3-Track Quickstart**:
  1. **Track A — Unit tests & Gate SLAM (CPU-only, no hardware, ~5 min)**
  2. **Track B — Full-stack Gazebo Harmonic + Betaflight 4.4.3 Lockstep SITL** (both CPU-only `v3` and GPU TensorRT `ml_gsc`)
  3. **Track C — Physical Hardware Deployment** (Jetson Orin NX + Betaflight 4.4.3 quad)
- [x] Keep `## Models` compliant with `tools/test_models_readme.py` so `tools/check_fast.py` stays green.

### 2. Add a Zero-GPU / CPU-Only Gazebo Simulation Path
- [x] Add a documented CPU-friendly Gazebo scenario (`sim/scenarios/course_gazebo_v3_cpu.yaml` with `detector_mode: v3`, `v3_cuda: "false"`, `stage: false`, and `scenarios/setup_sim_cpu.yaml` using `-DAIGP_CORE_CUDA=OFF -DAIGP_GPU_NODES=OFF`) plus `cmake_args`/`native_args` support in `tools/scenario.py` so researchers without TensorRT 10.3 / NVIDIA GPUs can run end-to-end closed-loop flights out of the box.

### 3. Add Standard Open-Source Community & CI Files
- [x] `CONTRIBUTING.md` (PR workflow, no-env-var invariant, running `tools/check_fast.py` and `scenarios/unit_tests.yaml`).
- [x] `SECURITY.md` (hardware safety disclaimer: props-off dry runs, physical RC override/kill switch requirements, security reporting).
- [x] `CITATION.cff` and `CODE_OF_CONDUCT.md`.
- [x] `.github/workflows/ci.yml` running `tools/check_fast.py` (course/model hash checks, `test_no_environment.py`, `gen_docs.py --check`), `mkdocs build --strict`, and CPU C++/Python unit suites on every PR.

### 4. Polish MkDocs Wiki (`docs/` & `mkdocs.yml`)
- [x] Update `mkdocs.yml` site metadata (`site_name: Sulimo`, public `site_description`, new `Tutorials` nav section, zero omitted files).
- [x] Refresh newcomer docs & add 6 step-by-step tutorials:
  - `docs/index.md` (Sulimo public landing page).
  - `docs/getting-started/setup.md` (clean Ubuntu 22.04 native & WSL2 + ROS 2 Humble + Gazebo Harmonic + Mesa EGL + Betaflight SITL guide).
  - `docs/getting-started/first-run.md` (unit tests/SLAM + Gazebo simulation first; legacy `start_sequence.py --fake` moved to collapsible footnote).
  - `docs/runbooks/sim-full-stack.md` (removed stale "never flown on the drone" banner and `/root/aigp_ros2` specifics; added CPU `v3` and GPU `ml_gsc` workflows).
  - `docs/testing/running-tests.md` (replaced dated 2026-09-24 laptop diary with clean reproducible test commands).
  - `docs/runbooks/add-a-drone.md` (expanded end-to-end onboarding checklist with `<drone>` placeholders) and `docs/contributing.md` (aligned with root `CONTRIBUTING.md` & CI).
  - 6 step-by-step tutorials under `docs/tutorials/` (`first-simulated-race.md`, `add-and-tune-drone.md`, `changing-parameters.md`, `custom-trajectories.md`, `calibrating-quadcopter.md`, `analyzing-flight-logs.md`).
- [ ] Final release gate: `python3 tools/check_fast.py`, `mkdocs build --strict`, `scenarios/unit_tests.yaml`, C++ gtests, and Gazebo smoke tests (both CPU `v3` and GPU `ml_gsc`) all pass with zero errors.
