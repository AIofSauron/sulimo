# Course map measured on Frodo: walk 0212 (2026-12-07)

**What this is:** gate positions of the final venue's course (the PQ1 layout), measured from one hand-carried walk **on Frodo**
the night of 2026-12-07, after its camera was replaced and recalibrated. The solver was given no course map. Brought into this
repository on 2026-12-08 as a record, from the PQ1 repository (`AIGP-Physical-Qualifier`, branch `frodo-ml`, commit `ea6e079`,
`measured_maps/2026-12-07_walk0212_gate_slam/`). It was the latest measured map there.

**Since 2026-12-08 it is the course** (Alexander, 2026-12-08: "Make the frodo map the current map for the course moving forward").
`tools/course/walked_course.py` made `courses/pq1_walked_frodo_0212/` from `map_solve_raw.json`: PQ1's openings named on it, each at
its walked centre and axis, PQ1's stand heights, PQ1's spline carried onto it, its own tilt tables, and the run file
`runs/planned/ml_gsc_pq1_walked_frodo_0212_tilt00_lap60.yaml`. The files here are not read by anything; the course is. PQ1's own
files (`flight_client/course_map_pq1.json`, `courses/pq1/`) are unchanged, and `pq1` is still the `--course` default.

**The flight starts where this walk started.** The course keeps the walk's frame: the spot Frodo stood on at the start of the walk,
nose along north. The owner put that spot about one drone width left of the start box. From there gate 1's opening centre is 7.32 m
ahead and 0.15 m right. The walk sits 1.58 m and 1.6 deg from PQ1's survey as a whole, but the survey's frame was pinned so that its
gate 1 sat where the PDF puts it, so that offset does not say where the start box is.

Every number below is Frodo's, taken with Frodo's camera and calibration. Gollum's and Gimli's are different (see [Frodo's configuration](#frodos-configuration-for-this-walk)).

## Files

| File | What | Source |
|---|---|---|
| `gates_pad_frame.json` | The 11 openings (1-8, 9b, 9t, 10): centre N/E/D, height, through-axis and yaw, 1-sigma, sightings | PQ1 `ea6e079`, unchanged |
| `map_solve_raw.json` | The solver's own output, unedited: landmarks, the solved walk path, stops, the camera block it logged | PQ1 `ea6e079`, unchanged |
| `score_vs_nominal_pdf.json` | The solver's score against the nominal (PDF) map after one rigid plan fit | PQ1 `ea6e079`, unchanged |
| `map_vs_nominal.png` | This walk (red), Frodo's walk 0202 (green) and the PDF map (grey), each in its own frame, nothing fitted | PQ1 `ea6e079`, unchanged |
| `frodo_camera_intrinsics_c345274.json` | The camera file this solve used: Frodo's `calibration/frodo/camera_intrinsics.json` at PQ1 commit `c345274` | PQ1 `c345274`, unchanged; sha256 `53cb235ccf0ab4ce...`, the hash the solve logged |
| `README_from_pq1.md` | The PQ1 repository's own README for this map, as written there (its link to walk 0202's folder points into that repository) | PQ1 `ea6e079`, unchanged |
| `walk_map_vs_pdf.png` | This walk from above in its own frame: each opening, the way through (its sense from the PDF gate: the solver gives a line), its height above the pad frame's origin and its sightings; the PDF map's gates fitted onto it, rigid in plan (30.0 cm rms); the solved path | drawn 2026-12-08 from `gates_pad_frame.json`, `map_solve_raw.json` and PQ1 `main`'s `flight_client/course_map_pq1.json` (`3f7f878`: the PDF map, the one that reproduces `score_vs_nominal_pdf.json`'s 0.300 m) |

## Frodo's configuration for this walk

| | Walk 0212 on Frodo | Source |
|---|---|---|
| Drone | **Frodo** | `map_solve_raw.json`: `walk.camera.drone` "frodo" |
| Recording | `0212_manual_1`: `onboard/sysid_logger.py`, 544 s, never armed. Two loops of the course from the pad, standing on the pad before, between and after | `README_from_pq1.md` |
| Camera | The replacement camera and lens mount fitted after run 0204. Lens focused on a gate at about 13 m and locked before the ChArUco recording `0207_charuco` | PQ1 `calibration/frodo/2026-12-07_recal_session.md` (18:50) |
| Intrinsics | fx 1268.9, fy 1263.5, cx 961.1, cy 549.9 px at 1920 x 1080; reprojection 0.715 px; distortion k1 0.0514, k2 -0.1958, p1 -0.0016, p2 -0.0015, k3 0.1847 | `frodo_camera_intrinsics_c345274.json` |
| Mount | `camera_tilt_deg` 0.0 (the file's), `pad_camera_height_m` 0.0952, `camera_offset_body_m` [0.13, 0.0254, 0.013] (taped 2026-12-07 18:36) | the same file; the recal session notes |
| Not this repository's Frodo camera | `calibration/frodo/camera_intrinsics.json` here is the earlier camera (2026-09-17, fx 1276.9). The walk did not use it | this repository |
| Detector | The ML main net, run offline on a laptop: TensorRT engine `sim90_exposure_wide_epoch_1_head_only.l0.top64.dcccpu`, run config `runs/candidates/offline_best_2026-11-05.yaml`. Corners at the 960 px tap; cam_dt -22 ms; 16334 frames, 14070 with a sighting | `README_from_pq1.md`; walk 0202's README in PQ1 |
| **Not the shipped detector setting** | Sightings with a trusted 3-D fit were kept as range-trusted even where the colour check (`gate_verdict_v2`, "uncertain / weak_evidence") or another localize rule had withheld their range. With the shipped setting, Frodo's walk 0202 got no ranged sightings for 10-20 s stretches and its east half broke (4.85 m rms) | the same |
| Solver | `tools/slam/gate_slam.py --walk` at this repository's `3b2a02dd`, the walk settings unchanged. Roll and pitch from the IMU (the FC minus the IMU: 1.30 / 1.33 deg rms). Trimmed to recording time 132.30-537.00 s, pad to pad | `gates_pad_frame.json` `solver`; `map_solve_raw.json` `walk` |
| Solve input | 21134 sightings logged, 20926 used; 8 still windows (63.6 s); 404.6 s; path 230.8 m. The solve took 26 min on the laptop | `map_solve_raw.json`; `README_from_pq1.md` |
| Camera tilt | The solver's estimate is **+2.54 deg** (camera up) against the file's 0.0. Not checked on a pad start. Frodo's earlier camera read +1.13 on walk 0202 and +1.01 on run 0204's pad | `camera_tilt_error_deg`; `README_from_pq1.md` |
| Exposure | Not recorded with this map. Walk 0202's capture line was 2 ms pinned, gain 1-16 | PQ1 `calibration/frodo/README.md` |

## Frame

The pad frame. Its origin is the drone standing where this walk began; the owner's account puts that about one drone width left of
the start box. N is along the drone's nose there, E right, D down. Nothing is shifted or rotated onto a course map or onto walk 0202.
The 1-sigma values are formal, from a free gauge at the pad, so they grow with distance from it.

## The gates

From `gates_pad_frame.json`. Heights are the opening centre's height above the pad frame's origin, which is the camera as Frodo sat
on the pad, not the floor (below).

| Gate | N m | E m | height m | through-axis yaw deg | 1-sigma N / E m | sightings |
|---|---|---|---|---|---|---|
| 1 | +7.32 | +0.15 | 1.32 | +0.6 | 0.12 / 0.14 | 552 |
| 2 | +17.09 | +1.63 | 1.31 | -0.1 | 0.12 / 0.35 | 350 |
| 3 | +23.62 | +9.01 | 1.27 | +90.8 | 0.28 / 0.54 | 375 |
| 4 | +16.40 | +18.54 | 1.25 | -179.7 | 0.55 / 0.34 | 175 |
| 5 | +7.79 | +16.83 | 1.25 | +19.0 | 0.50 / 0.15 | 254 |
| 6 | +2.60 | +8.50 | 1.27 | -88.5 | 0.27 / 0.16 | 293 |
| 7 | -3.92 | +17.72 | 1.28 | -177.3 | 0.52 / 0.31 | 120 |
| 8 | -11.33 | +14.48 | 1.29 | +38.0 | 0.43 / 0.51 | 118 |
| 9b | -16.17 | +8.20 | 1.28 | -1.1 | 0.26 / 0.65 | 189 |
| 9t | -16.17 | +8.20 | 3.98 | -1.1 | 0.26 / 0.65 | 127 |
| 10 | -4.47 | +0.41 | 1.28 | +1.0 | 0.12 / 0.32 | 73 |

The solver gives each gate an axis line, not a direction: on gates 5, 6 and 8 its sign differs from walk 0202's.

## How good it is (checks the solver did not use)

- **Tape, one distance (owner, 2026-12-07 night): gate 7 to gate 8, opening centre to opening centre, 8.06 m.** This walk gives
  8.08 m, Frodo's walk 0202 8.08 m, the PDF map 7.54 m.
- **Against Frodo's walk 0202** (the old camera, the same day): 0.08 m rms after one rigid plan fit, worst 0.13 m (gates 3 and
  10); size ratio 1.005; through-axes within 0.6 deg on all 11.
- **Against the PDF map:** 0.30 m rms after one rigid plan fit (0.29 m with scale 0.996), 11 of 11 openings matched. The largest
  after the fit are gate 8 (0.69 m), gate 5 (0.53 m and 17 deg of yaw) and gate 6 (0.41 m).

- **Heights, above the floor** (corrected 2026-12-08). The table's heights are above the camera as Frodo sat on the pad. With the
  walk's own `pad_camera_height_m` (0.0952 m) the bottom openings are 1.34-1.41 m above the floor and 9t 4.07 m, against the owner's
  tape that day (1.403 m) and PQ1's stands (1.394 / 4.093 m). The PQ1 README compared the table's heights with the tape directly and
  called them not established. `walked_course.py` takes the pad height from this repository's `calibration/frodo/camera_intrinsics.json`
  (0.085 m, the earlier camera's mount), so the walked heights in the course's report read 1.0 cm lower than these. The course flies
  PQ1's stand heights, not the walked ones.

## Not established

- **The camera tilt** (+2.54 deg) has not been checked on a pad start.
- Only one tape distance has been checked (gate 7 to gate 8).
- **Where the walk started against the start box** is the owner's account only (about one drone width left of it). The walk's last
  stand on the pad is 0.30 m west of its first.
