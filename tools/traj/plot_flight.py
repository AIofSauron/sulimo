#!/usr/bin/env python3
"""plot_flight.py: a course flight's PLAN against its ESTIMATE, one PNG per run and an overview of them side by side.

    python tools/traj/plot_flight.py legolas/latest:4 --out-dir DIR
    python tools/traj/plot_flight.py legolas/0012 legolas/0015 RUN_DIR --out-dir DIR [--flightlogs ROOT]

RUN: a run directory or DRONE/NNNN, DRONE/latest[:N] under the pulled runs' root (tools/flight_run.py). Needs csv/
(./sync-drone.sh DRONE export) and a COURSE phase flown on an se3 table. Writes DIR/<drone>_<NNNN>[_<lapNN>]_plan_vs_estimate.png
per run and DIR/overview_plan_vs_estimate.png.

The plan is the se3 table the run's `course: se3 on .../courses/C/T.csv` event names, read from this checkout's courses/C/T.csv
(checked against the event's duration and length; a mismatch is printed: the table changed since the flight). The estimate is
csv/est.csv, the drone's own belief and not ground truth: the law tracks it, so its agreement with the plan measures control,
not where the drone was (tools/video/flight_detections.py's map-via-estimate overlay is the check on the estimate). Left: the
top view, the course map's openings (inner bar the opening, outer the ring), the geofence the PREFLIGHT check printed. Right,
against time from COURSE entry: progress (the table's s(t) against the law's s), height, cross-track (course.csv) with
|estimate - reference|, and speed (the table's at the law's s against the estimate's).
"""
import argparse
import math
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import flight_run  # noqa: E402

OUTER_M, INNER_M = 2.69875, 1.4986


def load(run):
    R = flight_run.load(run)
    if R["t_course"] is None or not R["table_path"]:
        raise SystemExit(f"plot_flight: {run} flew no COURSE on an se3 table (no `course: se3 on ...` event): nothing to plot "
                         "against a plan")
    if not os.path.isfile(R["table_path"]):
        raise SystemExit(f"plot_flight: the plan {R['table_path']} is not in this checkout")
    R["tab"] = pd.read_csv(R["table_path"])
    R["est"] = pd.read_csv(os.path.join(R["run"], "csv", "est.csv"))
    R["course_csv"] = pd.read_csv(os.path.join(R["run"], "csv", "course.csv"))
    R["openings"] = flight_run.course_map(R["course"])
    if R["se3_s"] is not None:
        dt, ds = float(R["tab"].t.iloc[-1]) - R["se3_s"], float(R["tab"].s.iloc[-1]) - R["se3_m"]
        if abs(dt) > 0.05 or abs(ds) > 0.05:
            print(f"plot_flight: WARNING {R['table']} here is {R['tab'].t.iloc[-1]:.2f} s / {R['tab'].s.iloc[-1]:.1f} m, the flight's "
                  f"was {R['se3_s']:.2f} s / {R['se3_m']:.1f} m: the table changed since the flight")
    return R


def draw_course(ax, R, fs=8):
    seen = {}
    for lab, ((cn, ce, _), (an, ae, _)) in R["openings"].items():
        for w, lw, col in ((OUTER_M, 1.2, "#e8a0a0"), (INNER_M, 3.0, "#c0392b")):
            h = w / 2
            ax.plot([ce - h * an, ce + h * an], [cn + h * ae, cn - h * ae], "-", color=col, lw=lw, solid_capstyle="butt", zorder=3)
        key = (round(cn, 1), round(ce, 1))
        seen[key] = (seen[key] + "/" + lab) if key in seen else lab
    for (cn, ce), txt in seen.items():
        ax.annotate(txt, (ce, cn), xytext=(5, 5), textcoords="offset points", color="#c0392b", fontsize=fs, weight="bold", zorder=5)
    if R["fence"]:
        n0, n1, e0, e1, _ = R["fence"]
        ax.plot([e0, e1, e1, e0, e0], [n0, n0, n1, n1, n0], ":", color="#d35400", lw=1.0, label="geofence (PREFLIGHT)", zorder=1)


def top_view(ax, R, title, legend=True, fs=8):
    est, tab = R["est"], R["tab"]
    t = est.t_mono_s.to_numpy(float)
    t_end = R["t_end"] if R["t_end"] is not None else t[-1]
    t_land = R["t_land"] if R["t_land"] is not None else t[-1]
    draw_course(ax, R, fs)
    ax.plot(tab.pe, tab.pn, "--", color="k", lw=1.0, label=f"plan ({R['table']})", zorder=4)
    fly = (t >= R["t_takeoff"]) & (t <= t_end)
    crs = (t >= R["t_course"]) & (t <= t_land)
    ax.plot(est.py[fly], est.px[fly], "-", color="#95a5a6", lw=1.0, label="estimate, takeoff / hover / land", zorder=5)
    ax.plot(est.py[crs], est.px[crs], "-", color="#1f6fd1", lw=1.4, label="estimate, COURSE", zorder=6)
    i0 = int(np.argmax(t >= R["t_takeoff"]))
    ax.plot(est.py.iloc[i0], est.px.iloc[i0], "o", color="#27ae60", ms=6, zorder=7, label="takeoff")
    if R["t_land"] is not None:
        i1 = int(np.argmax(t >= R["t_land"]))
        ax.plot(est.py.iloc[i1], est.px.iloc[i1], "s", color="#8e44ad", ms=6, zorder=7, label="LAND starts")
    ax.set_xlabel("east (m)")
    ax.set_ylabel("north (m)")
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    ax.set_title(title, fontsize=fs + 2)
    if legend:
        ax.legend(fontsize=fs - 1, loc="lower left", framealpha=0.85)


def stats(R):
    est, crs, tab = R["est"], R["course_csv"], R["tab"]
    t0 = R["t_course"]
    t1 = R["t_land"] if R["t_land"] is not None else float(crs.t_mono_s.iloc[-1])
    c = crs[(crs.t_mono_s >= t0) & (crs.t_mono_s <= t1)]
    et = est.t_mono_s.to_numpy(float)
    ep = np.c_[np.interp(c.t_mono_s, et, est.px), np.interp(c.t_mono_s, et, est.py), np.interp(c.t_mono_s, et, est.pz)]
    xd = c[["x_d_n", "x_d_e", "x_d_d"]].to_numpy(float)
    e = est[(est.t_mono_s >= t0) & (est.t_mono_s <= t1)]
    spd = np.sqrt(e.vx ** 2 + e.vy ** 2 + e.vz ** 2)
    return dict(dur=t1 - t0, dur_plan=float(tab.t.iloc[-1]), ct=c.cross_track.to_numpy(float),
                eh=np.linalg.norm(ep[:, :2] - xd[:, :2], axis=1), ez=ep[:, 2] - xd[:, 2], vmax=float(spd.max()),
                vmax_plan=float(np.sqrt(tab.vn ** 2 + tab.ve ** 2 + tab.vd ** 2).max()), sig=float(np.median(e.sig_p)),
                sig_max=float(e.sig_p.max()), zup_min=float((-e.pz).min()), zup_max=float((-e.pz).max()),
                s_end=float(c.s.iloc[-1]), s_plan=float(tab.s.iloc[-1]))


def figure(R, out):
    est, crs, tab = R["est"], R["course_csv"], R["tab"]
    t0 = R["t_course"]
    t_end = R["t_end"] if R["t_end"] is not None else float(est.t_mono_s.iloc[-1])
    tl = (R["t_land"] if R["t_land"] is not None else float(crs.t_mono_s.iloc[-1])) - t0
    st = stats(R)
    fig = plt.figure(figsize=(18, 10))
    gs = fig.add_gridspec(4, 2, width_ratios=[1.15, 1.0], hspace=0.32, wspace=0.12)
    top_view(fig.add_subplot(gs[:, 0]), R, f"{R['label']}: plan vs estimate (top view, course {R['course']})")
    et = est.t_mono_s.to_numpy(float) - t0
    lo, hi = R["t_takeoff"] - t0 - 1, t_end - t0 + 1
    w = (et >= lo) & (et <= hi)
    ct = crs.t_mono_s.to_numpy(float) - t0
    axs = [fig.add_subplot(gs[i, 1]) for i in range(4)]
    axs[0].plot(tab.t, tab.s, "--", color="k", lw=1.0, label="plan: s(t) of the table")
    axs[0].plot(ct, crs.s, "-", color="#1f6fd1", lw=1.3, label="flown: the law's s (on the estimate)")
    axs[0].set_ylabel("progress s (m)")
    axs[1].plot(ct, -crs.x_d_d, "--", color="k", lw=1.0, label="plan: reference height")
    axs[1].plot(et[w], -est.pz[w], "-", color="#1f6fd1", lw=1.2, label="estimate")
    axs[1].set_ylabel("height (m)")
    a = axs[2]
    a.plot(ct, crs.cross_track, "-", color="#1f6fd1", lw=1.0, label="cross-track (course.csv)")
    ep = np.c_[np.interp(crs.t_mono_s, est.t_mono_s, est.px), np.interp(crs.t_mono_s, est.t_mono_s, est.py),
               np.interp(crs.t_mono_s, est.t_mono_s, est.pz)]
    a.plot(ct, np.linalg.norm(ep - crs[["x_d_n", "x_d_e", "x_d_d"]].to_numpy(float), axis=1), "-", color="#e67e22", lw=0.8,
           alpha=0.8, label="|estimate - reference| (3D)")
    a.axhline(0.479, color="r", ls=":", lw=0.8)
    a.text(0.98, 0.47, "the tables' planned gate clearance 0.48 m", color="r", fontsize=7, va="top", ha="right",
           transform=a.get_yaxis_transform())
    a.set_ylim(0, max(0.55, float(np.nanmax(crs.cross_track)) * 1.1))
    a.set_ylabel("error (m)")
    tsp = np.sqrt(tab.vn ** 2 + tab.ve ** 2 + tab.vd ** 2)
    axs[3].plot(ct, np.interp(crs.s, tab.s, tsp), "--", color="k", lw=1.0, label="plan: speed at the law's s")
    axs[3].plot(et[w], np.sqrt(est.vx ** 2 + est.vy ** 2 + est.vz ** 2)[w], "-", color="#1f6fd1", lw=1.0, label="estimate")
    axs[3].set_ylabel("speed (m/s)")
    axs[3].set_xlabel("t from COURSE entry (s)")
    for a in axs:
        a.set_xlim(lo, hi)
        a.axvspan(lo, 0, color="#ecf0f1", zorder=0)
        a.axvline(tl, color="#8e44ad", lw=0.8, ls="--")
        a.grid(True, alpha=0.3)
        a.legend(fontsize=7, loc="upper left")
    axs[0].text(tl, axs[0].get_ylim()[0], " LAND", color="#8e44ad", fontsize=7, va="bottom")
    txt = (f"COURSE {st['dur']:.1f} s (table {st['dur_plan']:.1f} s); s at LAND {st['s_end']:.1f} of {st['s_plan']:.1f} m; "
           f"{R['land_reason']}\n"
           f"cross-track median {np.median(st['ct']):.2f} / p95 {np.percentile(st['ct'], 95):.2f} / max {st['ct'].max():.2f} m;  "
           f"|est - ref| horizontal median {np.median(st['eh']):.2f} / p95 {np.percentile(st['eh'], 95):.2f} m, height "
           f"{np.median(st['ez']):+.2f} m median (+ = below);  peak speed est {st['vmax']:.1f} vs plan {st['vmax_plan']:.1f} m/s\n"
           f"sig_p median {st['sig']:.2f} m, max {st['sig_max']:.2f}.  The estimate is the drone's own belief, not ground truth: the law "
           f"tracks it, so agreement with the plan is control error only (the detection video's map-via-estimate overlay checks the estimate).")
    fig.text(0.01, 0.005, txt, fontsize=8.5, va="bottom", family="monospace")
    fig.subplots_adjust(left=0.04, right=0.99, top=0.96, bottom=0.11)
    fig.savefig(out, dpi=100)
    plt.close(fig)
    return st


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="run directories, DRONE/NNNN or DRONE/latest[:N]")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--flightlogs", default=None, help="the pulled runs' root (else local.yaml's flightlogs:, else sync-drone's default)")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    Rs = []
    for run in flight_run.find_all(a.runs, a.flightlogs):
        R = load(run)
        tag = re.search(r"(lap\d+)", R["table"] or "")
        out = os.path.join(a.out_dir, f"{R['drone']}_{R['number']}" + (f"_{tag.group(1)}" if tag else "") + "_plan_vs_estimate.png")
        st = figure(R, out)
        Rs.append(R)
        print(f"{R['label']}: {out}\n   COURSE {st['dur']:.1f} s (table {st['dur_plan']:.1f}), s {st['s_end']:.1f}/{st['s_plan']:.1f} m, "
              f"cross-track median {np.median(st['ct']):.2f} p95 {np.percentile(st['ct'], 95):.2f} max {st['ct'].max():.2f} m, "
              f"|est-ref| horizontal median {np.median(st['eh']):.2f} p95 {np.percentile(st['eh'], 95):.2f}, height error median "
              f"{np.median(st['ez']):+.2f}, peak speed est {st['vmax']:.1f} plan {st['vmax_plan']:.1f}, sig_p median {st['sig']:.2f} "
              f"max {st['sig_max']:.2f}, z_up {st['zup_min']:.2f}..{st['zup_max']:.2f}; {R['land_reason']}")
    n = len(Rs)
    cols = min(n, 4)
    rows = math.ceil(n / cols)
    fig, axs = plt.subplots(rows, cols, figsize=(6.2 * cols, 9.5 * rows), squeeze=False)
    for k, R in enumerate(Rs):
        top_view(axs[k // cols][k % cols], R, R["label"], legend=(k == 0), fs=8)
    for k in range(n, rows * cols):
        axs[k // cols][k % cols].axis("off")
    fig.suptitle("plan vs estimate (the drone's own estimate, not ground truth)", fontsize=12)
    fig.tight_layout()
    out = os.path.join(a.out_dir, "overview_plan_vs_estimate.png")
    fig.savefig(out, dpi=90)
    plt.close(fig)
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
