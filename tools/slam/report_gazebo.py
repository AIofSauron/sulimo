#!/usr/bin/env python3
"""report_gazebo.py -- gate_slam against exact truth: Gazebo's gates are course_map_pq1.json's by
construction (the bundle's est.gates), so here no survey error is mixed into the score. Then the
flights' maps are averaged, to separate noise that more flying removes from a floor it does not.

    python3 -s tools/ros2/bag_to_csv.py RUN/bag --out DIR --all     # per flight, ROS sourced
    python tools/slam/report_gazebo.py DIR [DIR ...] [--out results.json]

The solve reads the exported CSVs. It does not read mapgate's gate or status, /sim/truth or the bundle.
Those are read here, after it, to score.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gate_slam as gs                                # noqa: E402

REF = "flight_client/course_map_pq1.json"


def rms(a):
    return float(np.sqrt(np.mean(np.asarray(a) ** 2)))


def fit_to_ref(p, ref_names, R):
    sc = gs.score(p, REF)
    table = sc["table"].set_index("gate")
    g = np.full((len(ref_names), 2), np.nan)
    y = np.full(len(ref_names), np.nan)
    th = math.radians(sc["rot_deg"])
    for i, n in enumerate(ref_names):
        if n in table.index:
            lm = int(table.loc[n, "lm"])
            e = table.loc[n]
            g[i] = R[i, :2] + np.array([e.e_n, e.e_e])
            y[i] = float(p.gate_yaws[lm] + th)
    return sc, g, y


def mean_map(gs_, ref_xy):
    """Average maps by aligning each to the first's shape, without reading the reference; then score."""
    base = gs_[0]
    al = []
    for g in gs_:
        ok = np.isfinite(g[:, 0]) & np.isfinite(base[:, 0])
        r, _, t, _ = gs.fit_plan(g[ok], base[ok])
        al.append((r @ np.nan_to_num(g).T).T + t)
    m = np.mean(al, axis=0)
    r, _, t, _ = gs.fit_plan(m, ref_xy)
    return rms(np.linalg.norm((r @ m.T).T + t - ref_xy, axis=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    pd.set_option("display.width", 200)
    ref, _ = gs.load_reference(REF)
    names = list(ref)
    R = np.array([ref[n][0] for n in names])
    Ry = np.array([ref[n][1] for n in names])
    cfg = gs.Cfg()
    per, maps, yaws = {}, {}, {}
    for d in a.dirs:
        name = Path(d).name
        fl = gs.load_run_csv(d)
        p = gs.run(fl, cfg)
        sc, g, y = fit_to_ref(p, names, R)
        maps[name], yaws[name] = g, y
        per[name] = dict(lm=sc["n_lm"], found=int(np.isfinite(g[:, 0]).sum()), rms_plan=sc["rms_plan"], rms_scaled=sc["rms_plan_scaled"], scale=sc["scale"],
                         rms_yaw=sc["rms_yaw_deg"], tilt_deg=math.degrees(p.tilt), t_motion=fl.t_motion, sightings=len(p.s), keyframes=p.K,
                         max_plan=float(sc["table"].e_plan.max()), table=sc["table"].round(3).to_dict("records"))
        print(f"\n=== {name}")
        print(sc["table"].round(3).to_string(index=False))
        print(f"plan rms {sc['rms_plan']:.3f} m rigid, {sc['rms_plan_scaled']:.3f} with scale {sc['scale']:.4f}; yaw rms {sc['rms_yaw_deg']:.2f} deg; "
              f"tilt {math.degrees(p.tilt):+.2f} deg; {sc['n_lm']} landmarks; {len(p.s)} sightings")

    nm = list(maps)
    avg = {}
    xy = R[:, :2]
    print("\n=== maps averaged: plan rms against exact truth, every choice of k flights ===")
    for k in range(1, len(nm) + 1):
        vals = []
        for combo in itertools.combinations(nm, k):
            if all(np.isfinite(maps[c][:, 0]).all() for c in combo):
                vals.append(mean_map([maps[c] for c in combo], xy))
        if vals:
            avg[k] = dict(mean=float(np.mean(vals)), lo=float(np.min(vals)), hi=float(np.max(vals)), n=len(vals))
            print(f"k={k}: mean {avg[k]['mean']:.3f} m (range {avg[k]['lo']:.3f}-{avg[k]['hi']:.3f}, {avg[k]['n']} combination(s))")
    # the error each gate keeps across flights: the systematic part
    if len(nm) > 1:
        al = []
        for c in nm:
            ok = np.isfinite(maps[c][:, 0])
            r, _, t, _ = gs.fit_plan(maps[c][ok], xy[ok])
            al.append((r @ np.nan_to_num(maps[c]).T).T + t - xy)
        al = np.array(al)
        print("\nper gate, mean error vector across flights and spread about it (m):")
        tb = pd.DataFrame(dict(gate=names, mean_n=al[:, :, 0].mean(0), mean_e=al[:, :, 1].mean(0),
                               mean_plan=np.hypot(al[:, :, 0].mean(0), al[:, :, 1].mean(0)),
                               spread=np.sqrt(((al - al.mean(0)) ** 2).sum(2).mean(0))))
        print(tb.round(3).to_string(index=False))
        print(f"rms of the persistent part {rms(tb.mean_plan):.3f} m; rms flight-to-flight spread {rms(tb.spread):.3f} m")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(dict(per=per, averaged=avg), indent=1, default=float))


if __name__ == "__main__":
    main()
