---
name: detections-video-and-plan-plot
description: For a drone's recorded flights (pulled runs such as "legolas 0015", "the latest logs from legolas", "runs 12-15 of gimli"), make the camera video with the flight's own ML + GSC detections drawn on it (where the detector saw gates, which the fusion accepted or rejected, and where the estimate thought the gates were) and the trajectory plot of the planned se3 path against the estimated position. Use it whenever the user asks for a detection video, an overlay of detections on the flight video, "where detections were being made", a plan vs estimate / trajectory / path plot, or "do the same for run N" after either, even when they name only the drone or the run number.
---

# The detection video and the plan-vs-estimate plot

Two repository tools do the work; this skill picks the runs, runs them, checks the result and reports it. Both read only the
pulled run (nothing is detected or estimated again) and resolve a run the same way (`tools/flight_run.py`):

| | Tool | Writes |
|---|---|---|
| detection video | `tools/video/flight_detections.py RUN... --out-dir DIR` | `<drone>_<NNNN>_<lapNN>_detections_360p.mp4` per run, three check stills (`--stills auto`) |
| plan vs estimate | `tools/traj/plot_flight.py RUN... --out-dir DIR` | `<drone>_<NNNN>_<lapNN>_plan_vs_estimate.png` per run, `overview_plan_vs_estimate.png` |

Each tool's docstring is the reference: what is drawn, the colours, the geometry and its sources. Read it before explaining a
picture to the user.

## 1. Which runs

`RUN` is a run directory, `DRONE/NNNN` (the `_auto` folder first), `DRONE/latest` (the newest `NNNN_auto` with a `csv/`) or
`DRONE/latest:N` (the N newest, oldest first), under the pulled runs' root: `--flightlogs DIR`, else `local.yaml`'s `flightlogs:`,
else `~/Documents/AI Grand Prix/flightlogs` (where `./sync-drone.sh DRONE pull` puts them without the key).

- "The latest logs" means the newest session's course runs. List `<root>/<drone>/` and read each newest run's `meta.json`
  (`argv` `--run-file`, `engaged`, `end_reason`): take the run of that session that flew a COURSE, and say which you took
  and why. A run that never engaged (armed, the override never flipped) has nothing to show.
- Not on the laptop yet: [the runbook](../../../docs/runbooks/flight-test.md) section 8 (`./sync-drone.sh DRONE pull`). The
  video needs `camera.mkv`, which `quick` skips. No `csv/`: `./sync-drone.sh DRONE export`.

## 2. Run them

The laptop's Python is `local.yaml`'s `python_windows` (Windows) or `python`: the env with OpenCV, pandas and matplotlib.
`ffmpeg` must be on the PATH. Put the output outside `flightlogs/` (the pull and the Drive upload walk that tree), one folder per
session: `~/Documents/AI Grand Prix/analysis/<drone>_<YYYY-MM-DD>/`, the date the runs were flown (the board has no clock: use
the date the user gives or the day of the pull).

From the repository root, `<python>` being that interpreter's full path and `<out>` the folder:

```bash
<python> tools/traj/plot_flight.py legolas/latest:4 --out-dir "<out>"            # seconds
<python> tools/video/flight_detections.py legolas/latest:4 --out-dir "<out>"     # about a minute a run: run it in the background
```

`plot_flight.py` refuses a run with no COURSE on an se3 table (a cage hover): there is no plan to plot. Make the video alone then.

## 3. Check before reporting

- **Look at the stills** (`*_fNNNNN.png`, COURSE at 25, 50 and 75 %): a green opening and ring sit on a real gate's opening and
  frame; the grey squares (the map seen from the estimate) sit on the gates. Boxes beside the gates mean the tilt, the lens or the
  estimate is off: say so, with the still.
- **The self-check line** of each video: accepted ranged gates against their map gate seen from the estimate, median 3.9-4.6 px at
  640 px on Legolas 0012-0015 (2026-12-08). Tens of pixels is a finding, not noise.
- **Every row found its picture** ("0 rows with no picture within 2 ms") and the capture offset is steady (22 ms on Legolas).
- **The plot's WARNING** that a table changed since the flight: the plan drawn is then not the plan flown.

## 4. Report

Give the full path of every file (the folder and each video and PNG), then one table: per run, the table flown, COURSE seconds
against the table's, cross-track median / p95 / max, peak speed against the plan's, accepted / offered rows of the main net and
of GSC, and how it ended (`LAND` reason). Say plainly:

- the estimate is the drone's own belief, not ground truth; the law tracks it, so plan and estimate agreeing is control error
  only. The video's grey squares against the real gates are the check on the estimate;
- the log keeps no pixel corners: each box is the gate as the fusion took it, reprojected through the lens at the pad-measured
  tilt, not the net's own corners; GSC rows have no normal, so they are circles;
- the videos are 360p by the repository's rule for flight videos (Neel, 2026-10-22/24: "HARD 360p cap",
  `tools/video/render_published.py`'s drawing rules).

Name anything odd the logs show while you read them (an `ERROR`, a land reason that is not "stop reached", a gap in the
sightings), apart from what the pictures show.
