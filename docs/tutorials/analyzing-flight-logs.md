---
description: Export and analyze autonomous drone flight logs (flight.aigplog): plot 3D tracking error, render gate detection overlay videos, run Gazebo scorers, and debug ESKF/control CSVs.
---

# Tutorial 7: Reading and Analyzing Flight Logs

!!! abstract "Tutorial Overview"
    - **Goal:** Pull and export `flight.aigplog` runs, plot 3D tracking error, render gate-detection overlays, and diagnose estimation or control anomalies from CSV topics.
    - **Tutorial level:** Beginner
    - **Estimated time:** ~10 minutes

Every real flight and Gazebo simulation writes a self-contained, binary-logged run folder. This tutorial shows how to pull and export logs, generate instant post-flight reports, plot planned vs. estimated 3D trajectories, render annotated detection overlay videos, and debug estimator/controller issues from raw CSV topics.

---

## Anatomy of a Flight Run Folder

Whether pulled from a Jetson (`~/flightlogs/NNNN_auto/`) or produced by Gazebo (`~/aigp_results/<scenario>/<timestamp>/attempt_01/runs/NNNN_auto/`), every run has the same layout:

```text
0015_auto/
├── flight.aigplog         # High-rate binary flight log (all topics, lossless)
├── events.txt             # Human-readable timeline of phases, warnings, pad checks, laps
├── meta.json              # CLI argv, timestamps, run summary
├── bundle.json            # Full resolved runtime configuration bundle
├── resolved_run.json      # Cryptographic provenance record (replayable with run:=...)
├── camera.mkv             # 1920x1080 H.264 onboard camera recording (real flights)
└── csv/                   # Exported per-topic CSVs (written by export_aigplog.py)
    ├── est.csv            # 15-state ESKF pose, velocity, attitude, biases, covariances
    ├── cmd.csv            # Controller outputs (throttle, roll/pitch/yaw rate commands, v_bat)
    ├── course.csv         # SE(3) progress s, cross-track error, reference vs. estimate
    ├── mapgate.csv        # Every gate sighting offered to fusion + accept/reject verdict
    ├── assoc.csv          # Gate-to-map association distances, Mahalanobis NIS, view_rho
    ├── imu.csv            # Raw MSP gyro & accelerometer samples
    ├── event.csv          # Structured phase transitions and diagnostic events
    └── camera_frame.csv   # Frame capture timestamps and sequence numbers
```

---

## Step 1: Pull and Export Logs

From your laptop after a flight:

```bash
# Quick pull of the newest run WITHOUT camera.mkv (seconds over Wi-Fi)
./sync-drone.sh <drone> quick --wifi

# Full pull of all new runs INCLUDING camera.mkv + automatic CSV export
./sync-drone.sh <drone> pull --wifi
```

To manually export `csv/` from any standalone `flight.aigplog` (for example, a Gazebo run):

```bash
python3 onboard/export_aigplog.py path/to/0015_auto/flight.aigplog
```

---

## Step 2: Instant Post-Flight Summary (`pad_run_report.py`)

Always run `pad_run_report.py` first—it prints phase timings, pad camera pitch measurement, hover throttle fit normalized to `23.2 V`, sighting acceptance rates by detector method, altitude/tracking errors, and any warnings:

```bash
python3 onboard/pad_run_report.py <flightlogs>/<drone>/0015_auto
```

What to check first:
- **Pad pitch (`camera_pitch`):** Measured tilt vs. run file's `camera_tilt_planned_deg` (should be well within `±4.0°`, tight IQR `<= 0.2°`).
- **Hover throttle (`u_hover @ 23.2 V`):** Compare against `drones.<drone>.hover_throttle` in `onboard/autonomy.yaml`—large drift indicates battery sag, prop damage, or payload change.
- **Control loop health:** Zero `control loop stalled` events; `LAND` reason should be `stop reached`.
- **Estimator uncertainty (`sigma_h`):** Should stay bounded (`~0.15–0.35 m`) throughout `COURSE`.

---

## Step 3: Plot Plan vs. Estimate (`tools/traj/plot_flight.py`)

Generate top-down course plots and time-series diagnostics (progress `s(t)`, altitude, cross-track error, and speed against the SE(3) table):

```bash
# Plot the 4 newest runs for <drone> (uses local.yaml's flightlogs:)
python3 tools/traj/plot_flight.py <drone>/latest:4 --out-dir /tmp/flight_plots

# Or plot specific run directories directly
python3 tools/traj/plot_flight.py path/to/0015_auto --out-dir /tmp/flight_plots
```

This writes `<drone>_<NNNN>_plan_vs_estimate.png` per run and a side-by-side `overview_plan_vs_estimate.png`.

!!! note "Plan vs. Estimate checks control, not truth"
    `est.csv` is the drone's *own belief*. Good agreement between `est.csv` and the trajectory table proves the SE(3) controller is tracking cleanly; to check whether the **estimate itself** agrees with reality, inspect the reprojected map overlay video in Step 4 (real flights) or `sim/tools/esterr.py` + `gates.py` (Gazebo).

---

## Step 4: Render Annotated Detection Overlays (`tools/video/flight_detections.py`)

Overlay every live detection from `csv/mapgate.csv` and the reprojected course map onto `camera.mkv` (requires `ffmpeg` on `PATH`):

```bash
python3 tools/video/flight_detections.py <drone>/0015 --out-dir /tmp/flight_videos --stills auto
```

Color key on the rendered 640×360 MP4 and keyframe stills:
- **GREEN:** Main-net detection accepted with range (opening + outer ring oriented by PnP normal).
- **VIOLET:** Main-net detection accepted as bearing-only (range untrusted or past `LOC_MAX_RANGE_M`).
- **ORANGE:** GSC out-of-frame partial detection (`amodal+gsc+kN`) accepted.
- **RED:** Detection rejected by map fusion (status label printed beside it, e.g., high NIS or wrong-gate filter).
- **GREY:** Course map gates projected from the **ESKF estimate**—when GREY boxes sit tightly on top of the real red gate rings in the video, your state estimate is accurate!

---

## Step 5: Running Simulation Scorers by Hand

On any Gazebo run directory (under `~/aigp_results/<scenario>/<timestamp>/attempt_01/`), you can re-run individual scorers from `sim/tools/`:

```bash
# Gate clearance margins (every crossing, inside/outside, least margin in meters)
python3 sim/tools/gates.py ~/aigp_results/<scenario>/<timestamp>/attempt_01/truth_0001_auto.csv \
    --root ~/aigp_results/<scenario>/<timestamp>/attempt_01

# Near-gate estimation error against Gazebo ground truth
python3 sim/tools/esterr.py 0001_auto --root ~/aigp_results/<scenario>/<timestamp>/attempt_01

# Longest blind gap between valid gate updates
python3 sim/tools/valid_gaps.py 0001_auto --root ~/aigp_results/<scenario>/<timestamp>/attempt_01

# End-to-end latency breakdown (camera -> detector -> estimator -> guidance -> FC)
python3 sim/tools/timing.py 0001_auto --root ~/aigp_results/<scenario>/<timestamp>/attempt_01
```

---

## Step 6: Quick Debugging Guide with Raw CSVs

When diagnosing an anomaly in Python (`pandas`), start with these four tables:

| Symptom | CSVs to Inspect | What to Look For |
|---|---|---|
| Drone misses gate laterally or vertically | `mapgate.csv`, `assoc.csv`, `est.csv` | Long stretches with zero `accepted` rows; high `nis` rejections; mismatch between GREY map projection and real gate in `flight_detections.py` |
| Slow takeoff or altitude sag | `cmd.csv`, `est.csv` | `u_hover` vs. actual throttle during `HOVER`; `v_bat` sagging below `hover_v_ref`; `alt_int` hitting clamp |
| Oscillation or overshoot in fast turns | `course.csv`, `cmd.csv`, `imu.csv` | Cross-track spike coinciding with throttle hitting `max_throttle` or tilt hitting `se3_tilt_max_deg`; compare gyro rate vs. commanded rate (`tools/sysid/plant_compare.py`) |
| Frame drops or delayed sightings | `camera_frame.csv`, `mapgate.csv`, `event.csv` | `deadline` warnings or capture-to-fusion age spikes (`> 60 ms`); time detectors with `tools/time_detector.py` |

See [Logging and reading a run](../architecture/logging.md) and [After each fast flight](../runbooks/after-each-fast-flight.md) for deeper analysis workflows.

## Next Steps

- Adjust controller or estimator parameters based on your log findings in [Tutorial 3: Changing Parameters](changing-parameters.md).
- Review common failure modes and fixes in [Troubleshooting](../runbooks/troubleshooting.md).
