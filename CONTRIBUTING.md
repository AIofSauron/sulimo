# Contributing to Sulimo

Thank you for your interest in contributing to **Sulimo**! This guide covers our development workflow, repository invariants, and pre-submission checks.

---

## Development Workflow

1. **Fork & branch:** Create a topic branch from `main` (for example, `fix/eskf-bias-init` or `feat/cpu-scenario`).
2. **Keep changes focused:** One logical change per pull request, with unit tests or simulation evidence attached.
3. **Run the pre-commit gates** (below) before opening a pull request.
4. **Update documentation when behavior changes:** If you add or rename a parameter, CLI option, or test file, regenerate generated reference pages (`python3 tools/gen_docs.py`) and commit the result alongside your code change.

---

## Repository Invariants (Enforced in CI)

Pull requests must satisfy all five hard invariants checked by `tools/check_fast.py` and CI:

### 1. Zero Environment Variables

No code, shell script, launch file, CMake file, YAML file, or documentation page in this repository may read, write, or instruct users to pass shell environment variables. Every runtime setting must live in one of:

- A ROS 2 node parameter or launch argument (`key:=value`),
- A command-line flag (`--flag value`),
- A committed YAML file (`runs/`, `sim/scenarios/`, `flight_client/params.yaml`, `onboard/autonomy.yaml`), or
- Machine-local paths in gitignored `local.yaml` (see `local.example.yaml` and `tools/localcfg.py`).

`tools/test_no_environment.py` scans the entire repository tree with only two built-in exceptions: sourcing ROS 2 setup scripts, and the dedicated child-process isolation helper (`tools/ros2/gz_child.py` / `gazebo.launch.py` / `aigp_launch_common.py`) reading committed config files (`gz_child.yaml`, `sim_isolation.yaml`).

### 2. Generated Reference Docs Stay Synchronized

Never hand-edit these three generated pages:

- `docs/configuration/params-reference.md` (generated from `flight_client/params.yaml`)
- `docs/configuration/autonomy-reference.md` (generated from `onboard/autonomy.yaml` and `onboard/seqlib/args.py`)
- `docs/testing/test-inventory.md` (generated from `test_*.py` docstrings and test names)

After changing any of their sources, run:

```bash
python3 tools/gen_docs.py
python3 tools/gen_docs.py --check
```

### 3. SHA-256 Integrity for Courses and Models

- Every course file (`course_map.json`, `knots.json`, `walk_map.json`, and every SE(3) trajectory CSV) is verified by SHA-256 against `courses/<name>/course.json` and its tilt table manifest (`tilt_tables.json` / `traj_loop21_yaw_tilts.json`). Regenerate trajectories with `tools/traj/make_tilt_tables.py` rather than hand-editing CSVs.
- Model weights and sidecars in `ml_detector_models/` are verified against the newest manifest in `tools/models_manifests/`. `README.md` (`## Models`) and `docs/runbooks/get-the-models.md` must name the same manifest and ONNX filenames (`tools/test_models_readme.py`).

### 4. Strict Documentation Builds

`mkdocs.yml` sets `strict: true` and `omitted_files: warn`. Every Markdown file under `docs/` must appear in `mkdocs.yml` `nav:`, and all internal links and `--8<--` snippet includes must resolve cleanly.

### 5. Hardware & Privacy Safety

- Never weaken the props-off dry-run default (`fly:=false` in `drone.launch.py`, and never allow `fly:` or `dry_run:` inside YAML run files).
- Never commit live ExpressLRS bind phrases, SSH host key fingerprints, private Wi-Fi SSIDs/passwords, hardware serials/MCU IDs, or personal filesystem paths.

---

## Pre-Commit Verification Checklist

Run these checks from the repository root before submitting a PR:

```bash
# 1. Install models from in-repo ml_detector_models/ and run fast integrity checks
bash tools/fetch_models.sh
python3 tools/check_fast.py

# 2. Verify MkDocs builds cleanly in strict mode
mkdocs build --strict

# 3. Build CPU C++ extensions and run unit tests + synthetic SLAM
bash native/build.sh --cuda 0 all
python3 tools/scenario.py scenarios/unit_tests.yaml
python3 tools/scenario.py scenarios/slam_demo.yaml
```

If your changes touch C++ ROS 2 nodes (`ros2_ws/`), also run the CPU build and C++ unit tests:

```bash
bash ros2_ws/build.sh --base ~/aigp_ros2 -DAIGP_CORE_CUDA=OFF -DAIGP_GPU_NODES=OFF --parallel-workers 2
colcon test --packages-select aigp_core --build-base ~/aigp_ros2/build --install-base ~/aigp_ros2/install --event-handlers console_direct+
python3 -m pytest -q tools/ros2/test_cuda_required.py
```

---

## Code Style

- **Python:** Standard PEP 8, stdlib-only in lightweight config/manifest modules (`onboard/seqlib/course.py`, `flight_client/aigp/registry.py`, `tools/localcfg.py`), explicit CLI arguments via `argparse`.
- **C++17:** Match existing formatting in `native/` and `ros2_ws/src/`; keep numeric builds deterministic (`-ffp-contract=off`, no `-ffast-math`).
- **Docs:** Clear, concrete, command-driven documentation; link doc pages via relative Markdown links and reference source files in backticks.
