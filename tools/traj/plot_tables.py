#!/usr/bin/env python3
"""Every se3 table in one interactive 3D page: the paths, each cell's speed and heading.

    python3 tools/traj/plot_tables.py OUT.html [--manifest courses/pq1/traj_loop21_yaw_tilts.json]
                                               [--timelines DIR] [--points 800]
                                               [--extra FILE,TILT,PACE,SHAPE ...]

Within one COURSE SHAPE the position table is the same for every camera tilt and every pace
(gen_traj scales the times by one factor; only psi, psi_d and psi_dd differ between tilts), so the
page draws each shape's path ONCE and, per (tilt, pace, shape) cell, what actually differs: the
speed and the heading, both resampled onto that shape's arc-length grid.

--extra adds a table that is NOT in the manifest, under its own shape, so a change to the course
can be toggled against the committed one: e.g. the 9t/9b half loop at 3 m, as it was until 2026-12-07
(that table is at the tag archive/pq2-full-research, tools/sim_runs/variants/traj_tilt00_lap60_loop3m.csv),

    --extra traj_tilt00_lap60_loop3m.csv,0,lap60,"3.0 m loop"

--timelines DIR reads vis_gaps.py --timeline output (`<table stem>.tl.csv`, columns t and gsc) and
marks, on the 3-D paths and on the speed traces, every selected cell's stretches with no findable
gate, each in that cell's own colour, so blind spots are shown WHERE they happen rather than as one
worst-case number. Without it the page still draws, with no blind marking.

The gates are drawn as the concentric squares they are (geometry.gate_corners_in_frame: corners at
centre + half * (+-right +- up), right across the through axis and up the world's): the 1.50 m
opening inside the 2.70 m ring.
"""
import argparse
import csv
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
BASE_SHAPE = "4.0 m loop"                 # what the manifest's tables fly (keyframes --half-loop-m 4.0)


def read_table(path, ngrid):
    """(s grid, t, speed, psi deg, n, e, up) resampled onto ngrid points of arc length"""
    import numpy as np
    d = np.genfromtxt(path, delimiter=",", names=True)
    s = d["s"]
    v = np.sqrt(d["vn"] ** 2 + d["ve"] ** 2 + d["vd"] ** 2)
    g = np.linspace(s[0], s[-1], ngrid)
    f = lambda y: np.interp(g, s, y)                                        # noqa: E731
    psi = np.degrees(np.unwrap(d["psi"]))
    return g, f(d["t"]), f(v), f(psi), f(d["pn"]), f(d["pe"]), f(-d["pd"])


def read_timeline(path, t_of_s):
    """(blind flag per grid point, worst gap s, gaps over 0.25 s) from vis_gaps.py --timeline"""
    import numpy as np
    ts, found = [], []
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            ts.append(float(row["t"]))
            found.append(bool((row.get("gsc") or "").strip()))
    if not ts:
        return None, None, None
    ts = np.asarray(ts)
    seen = ts[np.asarray(found)]
    # a gap is the time between frames on which some gate is findable; the window's ends count
    edges = np.concatenate(([ts[0]], seen, [ts[-1]])) if len(seen) else ts[[0, -1]]
    gaps = np.diff(edges)
    blind = np.interp(t_of_s, ts, np.where(found, 0.0, 1.0)) > 0.5
    return blind, round(float(gaps.max()), 2), int((gaps > 0.25).sum())


def add_cell(cells, paths, shape, tilt, pace, table, tdir, args, extra=None):
    import numpy as np
    g, t, v, psi, n, e, up = read_table(table, args.points)
    if shape not in paths:
        track = np.degrees(np.arctan2(np.gradient(e), np.gradient(n)))      # the direction of travel
        paths[shape] = dict(s=g.round(2).tolist(), n=n.round(3).tolist(), e=e.round(3).tolist(),
                            up=up.round(3).tolist(), track=track.round(1).tolist())
    blind = worst = over = None
    if args.timelines:
        tl = os.path.join(args.timelines, os.path.basename(table)[:-4] + ".tl.csv")
        if os.path.isfile(tl):
            b, worst, over = read_timeline(tl, t)
            blind = [int(x) for x in b] if b is not None else None
    c = dict(tilt=tilt, pace=pace, shape=shape, t=t.round(2).tolist(), v=v.round(3).tolist(),
             psi=psi.round(1).tolist(), blind=blind, table_s=round(float(t[-1]), 1),
             worst=worst if worst is not None else 0.0, over=over or 0)
    c.update(extra or {})
    cells[f"{tilt}|{pace}|{shape}"] = c


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out")
    ap.add_argument("--manifest", default=os.path.join(ROOT, "courses", "pq1", "traj_loop21_yaw_tilts.json"))
    ap.add_argument("--timelines", default=None, help="directory of <stem>.tl.csv from vis_gaps.py --timeline")
    ap.add_argument("--points", type=int, default=800)
    ap.add_argument("--extra", action="append", default=[], metavar="FILE,TILT,PACE,SHAPE")
    a = ap.parse_args()

    man = json.load(open(a.manifest, encoding="utf-8"))
    tdir = os.path.join(ROOT, os.path.dirname(man["pattern"]))

    cells, paths = {}, {}
    for fname, e in sorted(man.get("paced", {}).items()):
        if e.get("heading") == "face_gate":            # the twin flies the same positions; not a pace
            continue
        m = re.match(r".*_tilt(\d+)_(lap\d+)\.csv$", fname)
        p = os.path.join(tdir, fname)
        if not m or not os.path.isfile(p):
            continue
        gaps = e["coverage"]["gaps"]
        add_cell(cells, paths, BASE_SHAPE, int(m.group(1)), m.group(2), p, tdir, a,
                 extra=dict(last_pass_s=round(float(gaps["last_pass_s"]), 1),
                            v_max=e["trajectory"]["gen_traj_args"][-1]))
    for spec in a.extra:
        f, tilt, pace, shape = [x.strip() for x in spec.split(",", 3)]
        add_cell(cells, paths, shape, int(tilt), pace, os.path.join(ROOT, f), tdir, a)
    if not cells:
        raise SystemExit("plot_tables: no tables found")

    crs = man.get("trajectory", {}).get("course", {})
    gmap = os.path.join(ROOT, crs.get("map", "flight_client/course_map_pq1.json"))
    gates, seen = [], set()
    for gt in json.load(open(gmap, encoding="utf-8"))["gates"]:
        lab = str(gt.get("lap_gate", gt.get("gate_id")))
        if lab in seen:
            continue
        seen.add(lab)
        c = gt["opening_centre_ned"]
        gates.append(dict(label=lab, n=round(c[0], 3), e=round(c[1], 3), up=round(-c[2], 3),
                          ax=[round(x, 4) for x in gt["through_axis_ned"]]))

    shapes = [BASE_SHAPE] + sorted({c["shape"] for c in cells.values()} - {BASE_SHAPE})
    data = dict(paths=paths, cells=cells, gates=gates, opening_half_m=0.749, ring_half_m=1.349,
                shapes=shapes,
                paces=sorted({c["pace"] for c in cells.values()}, key=lambda p: int(p[3:])),
                tilts=sorted({c["tilt"] for c in cells.values()}))
    html = open(os.path.join(HERE, "plot_tables.html"), encoding="utf-8").read()
    out = os.path.abspath(a.out)
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(html.replace("/*DATA*/", json.dumps(data, separators=(",", ":"))))
    print(f"{len(cells)} cells, {len(paths)} shape(s), {len(gates)} openings -> {out} "
          f"({os.path.getsize(out)/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
