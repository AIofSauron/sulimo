# Running the Tests

Sulimo ships with fast repository integrity checks, Python & C++ unit test suites, synthetic Gate SLAM tests, C++ ROS 2 gtests, and closed-loop Gazebo simulation scenarios. Every test runs without environment variables.

For the full generated catalog of test files and test functions, see [Test inventory](test-inventory.md).

---

## 1. Fast Pre-Commit Checks (~10 s)

Run before every commit (enforced in CI):

```bash
bash tools/fetch_models.sh
python3 tools/check_fast.py
```

`tools/check_fast.py` verifies:

1. Every course file (`course.json`, maps, knots, walk maps, and SE(3) trajectory CSVs) matches its recorded SHA-256.
2. `tools/fetch_models.sh --verify-only` matches `tools/models_manifests/models-2026-12-08.txt`.
3. `tools/test_models_readme.py` and `tools/test_model_manifest.py` pass.
4. `tools/test_no_environment.py` confirms zero environment-variable reads/writes anywhere in the tree.
5. `tools/gen_docs.py --check` confirms generated documentation pages match their sources.

Verify the documentation site strictly alongside it:

```bash
mkdocs build --strict
```

---

## 2. Full CPU Unit Test Suite & Synthetic Gate SLAM

Build the CPU-only C++ Python extensions once, then run the curated scenario suites:

```bash
bash native/build.sh --cuda 0 all
python3 tools/scenario.py scenarios/unit_tests.yaml
python3 tools/scenario.py scenarios/slam_demo.yaml
```

To run a single test file directly without setting `PYTHONPATH`, use `tools/with_pythonpath.py`:

```bash
# Pytest-style test file
python3 tools/with_pythonpath.py "flight_client;onboard;onboard/msp" -m pytest -q tools/ros2/test_run_file.py

# Self-running script-style test file
python3 tools/with_pythonpath.py "flight_client;onboard;onboard/msp" onboard/test_tilt_tables.py
```

### Targeted Subsystem Suites

| Subsystem | Command |
|---|---|
| Course & trajectory integrity | `python3 onboard/test_course.py` and `python3 onboard/test_tilt_tables.py` |
| Run-file resolution & bundle | `python3 -m pytest -q tools/ros2/test_run_file.py tools/ros2/test_quiet_console.py` |
| Profiles & Betaflight setup | `python3 onboard/test_run_profiles.py` and `python3 onboard/msp/test_fc_race_setup.py` |
| Scenario runner schema | `python3 -m pytest -q tools/test_scenario.py` |
| Gate SLAM solver | `python3 -m pytest -q tools/slam` |
| C++ ESKF & map fusion parity | `python3 -m pytest -q flight_client/test_eskf15_native.py flight_client/test_eskf15_full.py flight_client/test_map_fusion_native.py` |
| C++ control & logging parity | `python3 onboard/test_control_native.py` and `python3 -s onboard/test_log_native.py` |
| Regression replay (virtual clock) | `python3 onboard/test_replay_baseline.py` ([Regression testing](regression.md)) |

---

## 3. ROS 2 Humble C++ GTests & Node Tests

Build the ROS 2 workspace (CPU-only works in CI and on laptops without NVIDIA GPUs):

```bash
bash ros2_ws/build.sh --base ~/aigp_ros2 -DAIGP_CORE_CUDA=OFF -DAIGP_GPU_NODES=OFF --parallel-workers 4
source /opt/ros/humble/setup.bash
```

Run the C++ gtests (`test_quad_plant`, `test_guidance_se3`, etc.) and CMake CUDA-guard tests:

```bash
colcon test --packages-select aigp_core --build-base ~/aigp_ros2/build --install-base ~/aigp_ros2/install --event-handlers console_direct+
colcon test-result --test-result-base ~/aigp_ros2/build --verbose
python3 -m pytest -q tools/ros2/test_cuda_required.py
```

Run live ROS 2 node integration checks (needs the built workspace sourced):

```bash
source ~/aigp_ros2/install/setup.bash
python3 -s tools/ros2/test_fc_link_node.py
python3 -s tools/ros2/test_vision_rows.py
python3 -s tools/ros2/fly.py all --out ~/aigp_ros2/cases
```

---

## 4. End-to-End Gazebo Harmonic + Betaflight SITL Smoke Tests

```bash
# Zero-GPU / CPU-only closed-loop race (classical V3)
python3 tools/scenario.py sim/scenarios/course_gazebo_v3_cpu.yaml

# GPU TensorRT closed-loop race (ml_gsc + camera realism stage)
python3 tools/scenario.py sim/scenarios/course_gazebo_tilt00_lap60.yaml
```

See [The full stack in the simulator](../runbooks/sim-full-stack.md) and [Tutorial 1: Running Your First Simulated Race](../tutorials/first-simulated-race.md) for scorer bars and batch testing (`--repeat N`).
