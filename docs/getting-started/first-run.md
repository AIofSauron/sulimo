---
description: Run Sulimo step by step: CPU unit tests and Gate SLAM, closed-loop Gazebo Harmonic + Betaflight SITL autonomous races, and props-off Jetson dry runs.
---

# First Run

Walk through Sulimo in three progressive steps—from offline bundle resolution and unit tests, to a closed-loop Gazebo simulated race, to a props-off dry run on physical hardware.

---

## 1. Verify Tests, Gate SLAM, and Bundle Resolution (CPU-Only)

Run the fast repository checks and inspect how a planned flight YAML resolves before launching anything:

```bash
# Install in-repo ONNX models and run integrity checks
bash tools/fetch_models.sh
python3 tools/check_fast.py

# Build CPU native C++ extensions and run unit tests + synthetic Gate SLAM
bash native/build.sh --cuda 0 all
python3 tools/scenario.py scenarios/unit_tests.yaml
python3 tools/scenario.py scenarios/slam_demo.yaml

# Resolve a planned run file and print every launch arg, node param, and provenance source
python3 -s tools/ros2/bundle.py --run runs/planned/ml_gsc_course_tilt00_lap60.yaml --print
```

`bundle.py --print` resolves all four configuration layers ([Configuration layers](../configuration/layers.md)) without launching any nodes or touching hardware.

---

## 2. Fly a Closed-Loop Simulated Race in Gazebo Harmonic

Once you have built the simulator dependencies ([Setup](setup.md#3-ros-2-humble-gazebo-harmonic-simulation)), fly a complete 2-lap autonomous race against Betaflight 4.4.3 Lockstep SITL:

=== "CPU-Only (No GPU / CUDA)"

    ```bash
    # Zero-GPU / CPU-only (classical V3 detector, no CUDA or TensorRT needed)
    python3 tools/scenario.py sim/scenarios/course_gazebo_v3_cpu.yaml
    ```

=== "GPU TensorRT (`ml_gsc`)"

    ```bash
    # Learned ml_gsc detector + camera realism stage
    python3 tools/scenario.py sim/scenarios/course_gazebo_tilt00_lap60.yaml
    ```

The runner automatically launches Gazebo, Betaflight Lockstep SITL, and the ROS 2 C++ flight graph, flies `TAKEOFF -> HOVER -> COURSE -> LAND`, runs 9 automated scorers (`gates`, `track`, `freeze`, `seq_check`, `link`, `fixes`, `esterr`, `clocks`, `timing`), and writes `summary.json` under `scenario_runs/`.

See [Tutorial 1: Running Your First Simulated Race](../tutorials/first-simulated-race.md) for a walkthrough of the output metrics and how to launch with a live Gazebo 3D viewer.

---

## 3. Props-Off Dry Run on a Physical Jetson

With your aircraft named and reachable over Wi-Fi or USB ([Setup](setup.md#reaching-a-board)):

```bash
# On your laptop: sync code, configs, courses, and models to the drone
./sync-drone.sh <drone> push --wifi

# On the Jetson: run preflight checks, then start a PROPS-OFF dry run
python3 tools/preflight_day_one.py --drone <drone> --run runs/planned/ml_gsc_course_tilt00_lap60.yaml
ros2 launch aigp_nodes drone.launch.py run:=runs/planned/ml_gsc_course_tilt00_lap60.yaml drone:=<drone>
```

Without `fly:=true` typed explicitly on the command line, `drone.launch.py` enforces a **dry run** where throttle stays at idle even if armed. See [How to fly a flight test](../runbooks/flight-test.md) before flying props-on.

---

??? note "Optional: Legacy Python Fake-Flight Reference (`start_sequence.py --fake`)"
    The legacy Python sequencer (`onboard/start_sequence.py`) is retained strictly as a test-reference twin for C++ parity verification, not for flying real drones. To run a standalone toy-plant fake flight without ROS 2 or Gazebo:

    ```bash
    python3 onboard/start_sequence.py --fake --drone gollum --runs-dir fake_runs --config "" \
        --native off --native-cuda allow --camera off --gate-source fake --cells 4 \
        --hover-throttle 0.38 --hover-v-ref 16.0 --console all --mask-check dump \
        --hover-alt 0.6 --climb-mps 0.3 --descent-mps 0.3 --hover-s 1 --preflight-every-s 0.2 \
        --fake-pilot normal --course-stop-after-gate gate_1 --course-timeout-s 15 --max-flight-s 120
    ```

    See [Fake flight](../runbooks/fake-flight.md) for details.
