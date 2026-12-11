#!/usr/bin/env python3
"""The racing line timed for Gollum's simulator plant, with a budget left for the course law.
SIMULATOR ONLY.

    python3 -s tools/quad/line_gollum.py                     # line50's path re-timed at both drag ends: the report
    python3 -s tools/quad/line_gollum.py --write             # flight_client/pq1_knots_line_gollum.json,
                                                             # tools/quad/line_gollum_speed.json
    python3 -s tools/quad/line_gollum.py --reshape --out DIR # CMA-ES on the knots (tools/quad/line.py's
                                                             # search) with Gollum's timing: an experiment

The method (tools/quad/gollum_timing.py): the path is line50's (tools/quad/line50.json, Alex's CMA-ES
line, through every gate centre); only its timing is chosen, by timing.py's time-optimal
parametrisation with the plant's drag and the course law's budget (the tilt planned under --tilt of the
law's 50 deg, the specific thrust under --thrust of its 25 m/s^2, the 0.7 g floor, smoothing 0.15 s as
line50). The speed table is the timed reference's speed along the stack's CoursePath of the same knots
(line_speed_table.py's table, every 0.25 m from the race path's start), which is what
the course law's governor and timed_line's feed-forward read.

--reshape runs line.py's CMA-ES (gate knots fixed on their centres, tangents and via knots free, the
prop circle 0.30 m off every frame along the path, the arena, the camera 25 deg up seeing the next gate
on as many approaches as line50) with this timing in place of the generic model's.
"""
import argparse
import copy
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
for _p in (HERE, os.path.join(REPO, "flight_client")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fly             # noqa: E402
import gollum_timing as gt   # noqa: E402
import timing          # noqa: E402

LINE50 = os.path.join(HERE, "line50.json")
KNOTS_OUT = os.path.join(REPO, "flight_client", "pq1_knots_line_gollum.json")
SPEED_OUT = os.path.join(HERE, "line_gollum_speed.json")
NAME = "line_gollum"


def speed_table(knots_path, tr, step=0.25):
    """line_speed_table's table of a sampled reference (tr from Fit.sample), from the knots' hover knot
    as line_speed_table.table builds its path."""
    import course_path
    import line_speed_table
    allk = json.load(open(knots_path))["knots"]
    hover = next((k["pos_ned"] for k in allk if k.get("name") == "hover"), [0.0, 0.0, -1.394])
    path = course_path.CoursePath(np.asarray(hover, float), course_path.race_path(knots_path))
    return line_speed_table.table_of(path, np.asarray(tr["p"], float), np.asarray(tr["speed"], float), step)


def time_line(knots_path, bud, smooth_s=0.15, rate_hz=200.0, drag="high"):
    P = gt.params(drag=drag)
    path = fly.course(1.35, knots=knots_path)
    f = gt.fit(path, P, bud, gt.limits(bud, P, smooth_s=smooth_s))
    return P, path, f, f.sample(rate_hz)


class GollumCost:
    """line.Cost with Gollum's timing (picklable for the pool)."""

    def __init__(self, line_, bud, box, clearance_m, cam, see_min, smooth_s=0.15, ds=0.1, drag="high"):
        import line as L
        self.base = L.Cost(line_, None, box, clearance_m, cam=cam, see_min=see_min)
        self.base.P = gt.params(drag=drag)
        self.lim = gt.limits(bud, self.base.P, smooth_s=smooth_s, ds=ds)
        self.line, self.cam, self.see_min = line_, cam, see_min

    def fit(self, path):
        return gt.GollumFit(path, self.base.P, self.lim, 0.0, float(path.s_end))

    def sight_of(self, x):
        import line as L
        path = L.course_of(self.line.make(x), 1.35)
        return L.sight(self.fit(path), path, self.cam)

    def __call__(self, x):
        import line as L
        try:
            path = L.course_of(self.line.make(x), 1.35)
            f = self.fit(path)
            pen = self.base.penalties(path)
            blind = max(self.see_min - L.sight(f, path, self.cam), 0.0) if self.cam is not None else 0.0
            return f.duration + L.PENALTY * (pen["arena"] + pen["height"] + pen["frames"] + blind)
        except Exception:
            return 1e6


def reshape(a, bud):
    import camera
    import line as L
    from multiprocessing import Pool
    box = L.arena(1.0)
    ln = L.Line(LINE50, 25.0, 12.0, 2.5, 40.0, box)
    cam = camera.load("gollum", a.cam_tilt)
    cost = GollumCost(ln, bud, box, 0.30, cam, 0.0, drag=a.drag)
    x0 = np.zeros(ln.n)
    cost.see_min = cost.sight_of(x0) - 0.02
    os.makedirs(a.out, exist_ok=True)
    log_lines = []

    def log(t):
        print(t, flush=True)
        log_lines.append(t)
    log(f"reshape     {ln.n} parameters from line50; tilt {bud.tilt_deg:g}, thrust {bud.thrust_mps2:g} m/s^2; the camera "
        f"{a.cam_tilt:g} up sees the next gate on >= {cost.see_min:.0%} of the approaches; CMA-ES {a.pop} a generation")
    t0 = time.time()
    with Pool(a.jobs) as pool:
        x, best, hist = L.cma(cost, x0, a.sigma, a.pop, a.generations, pool, log, 1)
    log(f"reshape     {len(hist) - 1} generations in {time.time() - t0:.0f} s; best {best:.2f} s (the start {hist[0][1]:.2f})")
    ln.write(x, os.path.join(a.out, "knots.json"),
             f"tools/quad/line_gollum.py --reshape ({time.strftime('%Y-%m-%d')}): line50 reshaped for Gollum's plant at "
             f"{bud.tilt_deg:g} deg / {bud.thrust_mps2:g} m/s^2.")
    np.save(os.path.join(a.out, "x.npy"), x)
    json.dump(dict(hist=hist, names=[list(n) for n in ln.names], values=ln.values(x).tolist()),
              open(os.path.join(a.out, "search.json"), "w"))
    open(os.path.join(a.out, "search.txt"), "w").write("\n".join(log_lines) + "\n")
    return os.path.join(a.out, "knots.json")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--knots", default=LINE50, help="the path to time (default: line50)")
    ap.add_argument("--tilt", type=float, default=45.0, help="deg: the planned tilt (the law's cap is 50)")
    ap.add_argument("--thrust", type=float, default=21.25, help="m/s^2: the planned specific thrust (the law's cap is 25)")
    ap.add_argument("--smooth-s", type=float, default=0.15)
    ap.add_argument("--write", action="store_true", help=f"write {os.path.relpath(KNOTS_OUT, REPO)} and "
                                                         f"{os.path.relpath(SPEED_OUT, REPO)}")
    ap.add_argument("--knots-out", default=KNOTS_OUT)
    ap.add_argument("--speed-out", default=SPEED_OUT)
    ap.add_argument("--reshape", action="store_true")
    ap.add_argument("--drag", choices=sorted(gt.DRAG_NAMES) + ["both"], default="both",
                    help="the plant's horizontal drag the line is timed on: high (the V5 quadratic), low (the linear "
                         "0.243 /s Gollum's flights measure; tools/ros2/plant/gollum.yaml `drag`), or both (the default): "
                         "timed at each end and the slower of the two speeds taken station by station, so the table "
                         "keeps the budget whichever end the drone is nearer")
    ap.add_argument("--cam-tilt", type=float, default=25.0)
    ap.add_argument("--pop", type=int, default=24)
    ap.add_argument("--generations", type=int, default=150)
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--sigma", type=float, default=0.1, help="the search's first step (line.py: 0.3 from pq1_knots; line50 is "
                    "already a CMA-ES optimum, where 0.3 found nothing better in 10 generations)")
    ap.add_argument("--out", default="/tmp/line_gollum")
    a = ap.parse_args(argv)
    bud = gt.Budget(tilt_deg=a.tilt, thrust_mps2=a.thrust)
    knots = reshape(a, bud) if a.reshape else a.knots
    ends = sorted(gt.DRAG_NAMES) if a.drag == "both" else [a.drag]
    timed = {e: time_line(knots, bud, a.smooth_s, drag=e) for e in ends}
    tabs = {e: speed_table(knots, timed[e][3]) for e in ends}
    lines = []
    for e in ends:
        lines += report_end(a, bud, knots, *timed[e], tabs[e])
    tab = tabs[ends[0]]
    if len(ends) > 1:
        assert all(tabs[e]["s_race"] == tab["s_race"] for e in ends)
        v = np.min([tabs[e]["v"] for e in ends], axis=0)
        slower = {e: float(np.mean(np.asarray(tabs[e]["v"]) <= v + 1e-12)) for e in ends}
        tab = dict(tab, v=[round(float(x), 4) for x in v])
        lines.append(f"both        the slower end at each station: " + ", ".join(f"{e} on {slower[e]:.0%}" for e in ends)
                     + f"; the table's own time {table_time(tab):.2f} s (" + ", ".join(f"{e} {table_time(tabs[e]):.2f}" for e in ends) + ")")
    P, path, f, tr = timed[ends[-1]]
    print("\n".join(lines))
    if a.write:
        doc = json.load(open(knots))
        drag_said = ("its drag at both ends, high and low, the slower speed of the two at each station" if len(ends) > 1
                     else f"its drag at the {a.drag} end")
        note = (f"tools/quad/line_gollum.py ({time.strftime('%Y-%m-%d')}): {os.path.basename(knots)}'s knots, "
                f"{'reshaped and ' if a.reshape else ''}timed for Gollum's simulator plant ({drag_said}; the course law's "
                f"budget: tilt {bud.tilt_deg:g} of 50 deg, thrust {bud.thrust_mps2:g} of 25 m/s^2): {table_time(tab):.2f} s on "
                f"the table, the speed in {os.path.relpath(a.speed_out, REPO).replace(os.sep, '/')}. A simulator candidate, "
                f"never flown.")
        if not a.reshape:
            doc["_README"] = note + " " + doc.get("_README", "")
        with open(a.knots_out, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(doc, fh, indent=1)
            fh.write("\n")
        out = dict(_README=note + " The speed of the timed reference along the stack's path of these knots, every "
                   "0.25 m from the race path's start (negative: the approach from the hover point), for "
                   "--course-speed-table; simulator only.",
                   knots=os.path.relpath(a.knots_out, REPO).replace(os.sep, "/"),
                   timing=dict(tilt_deg=bud.tilt_deg, thrust_mps2=bud.thrust_mps2, thrust_min_g=bud.thrust_min_g,
                               smooth_s=a.smooth_s, drag_end=a.drag,
                               ends={e: dict(model=timed[e][0].name, duration_s=round(timed[e][2].duration, 3),
                                             drag_kl=timed[e][0].drag_kl, drag_kq=timed[e][0].drag_kq,
                                             drag_dz=timed[e][0].drag_dz) for e in ends}),
                   **tab)
        with open(a.speed_out, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(out, fh, indent=0)
            fh.write("\n")
        print(f"wrote {a.knots_out}, {a.speed_out}")
    return 0


def table_time(tab):
    """the time a speed table takes over its race stations (s >= 0)"""
    s, v = np.asarray(tab["s_race"], float), np.asarray(tab["v"], float)
    m = s >= 0.0
    s, v = s[m], v[m]
    return float(np.sum(np.diff(s) / np.maximum(0.5 * (v[1:] + v[:-1]), 1e-3)))


def report_end(a, bud, knots, P, path, f, tr, tab):
    lines = [f"line_gollum {os.path.relpath(os.path.abspath(knots), REPO)} timed for {P.name}: planned tilt {bud.tilt_deg:g} deg "
             f"(the law's {bud.law_tilt_deg:g}), specific thrust {bud.thrust_mps2:g} m/s^2 (the law's {bud.law_thrust_mps2:g}), "
             f"floor {bud.thrust_min_g:g} g, smoothing {a.smooth_s:g} s"] + gt.report(f, tr, P, bud)
    clr = fly.clearance(tr["p"], fly.gates(), P.radius)
    worst = min(clr, key=lambda c: c[1])
    lines.append(f"clearance   the timed reference's prop circle ({P.radius:.2f} m) against every frame: least "
                 f"{worst[1]:.3f} m (gate {worst[0]})")
    lines.append(f"battery     {gt.battery_check(P, bud)}")
    lines.append(f"table       {len(tab['v'])} stations, v {min(tab['v']):.2f}..{max(tab['v']):.2f} m/s; the reference "
                 f"{tab['ref_to_path_m']['median']:.3f} m from the stack's path (max {tab['ref_to_path_m']['max']:.3f})")
    return lines


if __name__ == "__main__":
    sys.exit(main())
