#!/usr/bin/env python3
"""A timed line's speed along OUR path, for --course-speed-table.

    python3 -s tools/quad/line_speed_table.py --knots tools/quad/line50.json \
        --flight ~/simgeom/alex_line50/flight.npz --out tools/quad/line50_speed.json

`--flight` is tools/quad/fly.py fit's flight.npz: its reference trajectory (p_ref, speed_ref, the
time-optimal speed tools/quad/timing.py put on the line for the generic quadcopter). Each reference
sample is projected onto the stack's CoursePath of the same knots (windowed, from the hover point
the knots name) and the speed is resampled every --step metres of the race path's arc length. The
stations are written from the race path's start (CoursePath.s less s_race0; the approach from the
hover point is negative), which is how GeometricTracker.set_speed_table reads them whatever hover
point a run engages from. The file also says how far the reference ran from our path (it should be
centimetres: the same knots through the same spline)."""
import argparse
import json
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "flight_client"))


def table(knots, flight, step=0.25):
    import course_path
    race = course_path.race_path(knots)
    allk = json.load(open(knots))["knots"] if os.path.isfile(knots) else []
    hover = next((k["pos_ned"] for k in allk if k.get("name") == "hover"), [0.0, 0.0, -1.394])
    path = course_path.CoursePath(np.asarray(hover, float), race)
    f = np.load(flight, allow_pickle=True)
    return table_of(path, np.asarray(f["p_ref"], float), np.asarray(f["speed_ref"], float), step)


def table_of(path, p, v, step=0.25):
    """The table of a reference given as arrays: positions p (N, 3) and speeds v (N,) along `path` (a
    course_path.CoursePath of the same knots), in time order."""
    s, S, D = 0.0, [], []
    for q in p:
        s = path.project(q, hint=s, back=1.0, fwd=3.0)
        S.append(s)
        D.append(float(np.linalg.norm(path.at(s)[0] - q)))
    S, D = np.array(S), np.array(D)
    keep = np.concatenate([[True], np.diff(S) > 1e-6])          # the hover's dwell and any stall
    S, v = S[keep], v[keep]
    grid = np.arange(S[0], S[-1], step)
    vg = np.maximum(np.interp(grid, S, v), 0.3)               # never zero: the governor would stop on it
    return dict(s_race=[round(float(x - path.s_race0), 3) for x in grid], v=[round(float(x), 3) for x in vg],
                ref_to_path_m=dict(median=round(float(np.median(D)), 3), max=round(float(D.max()), 3)),
                s_race0=round(float(path.s_race0), 3))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--knots", required=True)
    ap.add_argument("--flight", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--step", type=float, default=0.25)
    a = ap.parse_args()
    t = table(a.knots, a.flight, a.step)
    t = dict(_README=f"tools/sim_racing/line_speed_table.py: the speed of {os.path.basename(a.flight)}'s reference "
                     f"along the stack's path of {a.knots}, every {a.step:g} m from the race path's start (negative: the "
                     "approach from the hover point). For --course-speed-table; simulator only.",
             knots=a.knots, **t)
    with open(a.out, "w") as f:
        json.dump(t, f, indent=0)
    print(f"line_speed_table: {len(t['v'])} stations, v {min(t['v']):.2f} .. {max(t['v']):.2f} m/s, the reference "
          f"{t['ref_to_path_m']['median']:.3f} m from our path (max {t['ref_to_path_m']['max']:.3f}) -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
