#!/usr/bin/env python3
"""Course flights side by side: the estimated path against the law's reference, from runs' CSVs.

    python3 tools/traj/plot_runs.py OUT.png LABEL=RUN_DIR [LABEL=RUN_DIR ...]

Top: each run's estimated path (est.csv) over the COURSE phase, its reference (course.csv x_d) dashed,
the gates' openings from the map. Below: cross-track (the law's |position error|) and speed over time
from COURSE entry. The estimate is the drone's own belief, not the simulator's truth (not logged).
"""
import csv
import json
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def main():
    out, runs = sys.argv[1], [a.split("=", 1) for a in sys.argv[2:]]
    gates = json.load(open(os.path.join(HERE, "..", "..", "flight_client", "course_map_pq1.json")))["gates"]
    fig = plt.figure(figsize=(15, 9))
    top = fig.add_subplot(1, 2, 1)
    for g in gates:
        (cn, ce, _), (an, ae, _) = g["opening_centre_ned"], g["through_axis_ned"]
        h = 1.4986 / 2
        top.plot([ce - h * an, ce + h * an], [cn + h * ae, cn - h * ae], "r-", lw=3)
    ax_ct, ax_v = fig.add_subplot(2, 2, 2), fig.add_subplot(2, 2, 4)
    for label, r in runs:
        course = read(os.path.join(r, "csv", "course.csv"))
        est = read(os.path.join(r, "csv", "est.csv"))
        t0, t1 = float(course[0]["t_mono_s"]), float(course[-1]["t_mono_s"])
        e = [x for x in est if t0 <= float(x["t_mono_s"]) <= t1]
        line, = top.plot([float(x["py"]) for x in e], [float(x["px"]) for x in e], lw=1.2, label=f"{label} estimate")
        top.plot([float(x["x_d_e"]) for x in course], [float(x["x_d_n"]) for x in course], "--", lw=0.8,
                 color=line.get_color(), label=f"{label} reference")
        ax_ct.plot([float(x["t_mono_s"]) - t0 for x in course], [float(x["cross_track"]) for x in course],
                   color=line.get_color(), label=label)
        ax_v.plot([float(x["t_mono_s"]) - t0 for x in e],
                  [math.sqrt(float(x["vx"]) ** 2 + float(x["vy"]) ** 2 + float(x["vz"]) ** 2) for x in e],
                  color=line.get_color(), label=label)
    top.set_xlabel("east (m)")
    top.set_ylabel("north (m)")
    top.set_aspect("equal")
    top.legend(fontsize=8)
    ax_ct.set_ylabel("cross-track (m)")
    ax_ct.axhline(0.479, color="r", ls=":", lw=0.8)
    ax_ct.text(0, 0.49, "gate margin 0.48 m", color="r", fontsize=8)
    ax_v.set_ylabel("speed (m/s)")
    ax_v.set_xlabel("t from COURSE entry (s)")
    for a in (ax_ct, ax_v):
        a.grid(True)
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    print(out)


if __name__ == "__main__":
    main()
