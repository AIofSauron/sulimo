# Measured course map: walk 0212 (2026-12-07 night, the replacement camera)

**What this is:** a second measurement of the final venue's gate positions, from one hand-carried walk made after Frodo's
camera was replaced and recalibrated. Solved with no course map given to the solver, by the pipeline of
`../2026-12-07_walk0202_gate_slam/` unchanged except for the camera file. **It is not a flight map**: nothing in
`flight_client/` reads it, and Frodo's flight map is still the walk-0202 one.

## Files

| File | What |
|---|---|
| `gates_pad_frame.json` | The 11 openings (1-8, 9b, 9t, 10): centre (N, E, D m), height, through-axis and yaw, 1-sigma, sightings |
| `map_solve_raw.json` | The solver's own output, unedited (landmark numbers, solved walk path, stops) |
| `score_vs_nominal_pdf.json` | The solver's score against the nominal (PDF) map after one rigid plan fit |
| `map_vs_nominal.png` | This walk (red), walk 0202 (green) and the PDF map (grey), each in its own frame, nothing fitted |

## Frame

Origin: the drone standing where this walk began. The owner's account: about one drone width left of the start box. N along
the drone's nose there, E right, D down. Nothing is shifted or rotated onto the course map or onto walk 0202.

## How it was made

1. Log: frodo `0212_manual_1` (sysid_logger, 544 s, never armed): two loops of the course from the pad, standing on the pad
   before, between and after.
2. Every camera frame through the ML main net offline, as for walk 0202 (same run config, same laptop engine), on
   **the new camera's intrinsics** (`calibration/frodo/camera_intrinsics.json` of commit c345274: fx 1268.9, cy 549.9).
   16334 frames, 14070 with a sighting. cam_dt -22 ms.
3. Trimmed to recording time 132.30-537.00 s (73-478 s of the video): pad to pad.
4. Pose-trusted sightings restored to range-trusted, as for walk 0202 (not the shipped detector setting).
5. Solved with AIGP-PQ2 `tools/slam/gate_slam.py --walk` at 3b2a02dd, walk settings, unchanged. 20926 sightings used,
   8 still windows (64 s), 404.6 s, path 230.8 m. The solve took 26 min on the laptop.

## Against walk 0202 (old camera, the same morning)

| | plan difference, 0212 minus 0202 |
|---|---|
| each in its own pad frame | 0.11 m rms; mean N -0.03, E +0.06 m |
| after one rigid fit (rotate +0.11 deg, shift N +0.04 E -0.07 m) | **0.08 m rms, worst 0.13 m** (gates 3 and 10) |
| size ratio 0202 / 0212 | 1.005 |
| through-axis yaw | within 0.6 deg on all 11 (the solver's axis sign differs on gates 5, 6 and 8: it is a line, not a direction) |

The fit's shift is the two start poses' difference as the gates see it: 7 cm, good to roughly +-0.2 m (gate 1's own sigma
is 0.13 m in each walk). It does not resolve the drone-width offset the owner reports from the start box.

## Against a tape, and against the PDF

- **Gate 7 to gate 8, opening centre to opening centre: tape 8.06 m (owner, that night); this walk 8.08 m; walk 0202 8.08 m;
  the PDF map 7.54 m.** Gate 8 stands about 0.5 m further from gate 7 toward gate 9 than the PDF draws it. Gates 7 to 9:
  15.51 m here, 15.65 m in the PDF.
- One rigid plan fit onto the PDF map: 0.30 m rms (0.29 m with scale 0.996), 11 of 11 openings matched. Largest after the
  fit: gate 8 0.69 m, gate 5 0.53 m and 17 deg of yaw, gate 6 0.41 m.
- The walk's last stand on the pad is 0.30 m west of its first and the middle one 0.13 m west; the solver is not told they
  are one place, and the drone was not necessarily put down on one spot.

## Not established

- **Heights.** Every bottom opening reads 1.25-1.32 m here; the owner's tape that day gives 1.403 m. Walk 0202 read gates 8
  and 9b at 1.09 and 0.99 m. Neither walk's heights should replace the map's.
- **`camera_tilt_error_deg` +2.54** is the solver's estimate of the new camera's pitch against the file's 0.0 (camera up).
  On walk 0202 it read +1.13 for the old camera, which the pad measured as +1.01 on run 0204. Not yet checked on a pad start.
- Only one distance is taped.
