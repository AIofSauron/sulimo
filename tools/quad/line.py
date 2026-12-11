#!/usr/bin/env python3
"""A faster line through the course for the model: the knots moved where the stack lets them
move, the line timed by timing.py, the fastest kept.

    python3 -s tools/quad/line.py --out ~/line50                    # knots.json, line.txt, line.png
    python3 -s tools/quad/fly.py fit --knots ~/line50/knots.json     # fly it, as any other line

What may move, so that the stack could fly the result as it flies pq1_knots.json (the same
pq1_spline.Path, the same CourseProgress):

  gate knots  stay on their opening's centre (CourseProgress checks the knots against the map);
              the tangent may turn up to --gate-yaw-deg off the gate's axis and climb up to
              12 deg either way (pq1_spline's max_climb_deg clamps more)
  the loop    the level loop before gate 6 (via_g4_*): each knot up to --via-m north or east, its
              tangent turned up to --via-yaw-deg
  under 9t    the half-loop's knot (via_g8_0): south to the arena's edge or 0.5 m north, up or
              down 0.8 m, its tangent vertical as now
  both laps   fly the same line: a knot's parameters are its twin's on the other lap (gate_11 is
              gate_0's, via_g15_3 is via_g4_3's), and the third lap's gate 1 is gate 1's

What may not happen, each a penalty of 100 s a metre on the time:

  the prop circle nearer than --clearance-m to any gate's frame (fly.clearance, along the path)
  the path outside the arena: the map's track boundary (85 x 165 ft), the stricter of where the
              PDF draws it and where the survey's shift moves it, 1 m in (--arena-margin-m)
  the path lower than 0.8 m or higher than 4.4 m
  with --cam-tilt, a camera that sees the next gate on less of the approaches than --see-min
              (by default what the start's line sees): sight(), the thrust along the profile's
              and the nose on the gate, a stand-in for the flown camera.visibility

The time is timing.fit's with fly.py's timing defaults at --tilt-max, --thrust-min (0.7, what the
handoff yaw needs at 9t), on a 10 cm grid (0.3 s a line; the 5 cm grid gives the same to 0.1 s).
The search is CMA-ES (Hansen, The CMA Evolution Strategy: A Tutorial, 2016), from the current
knots, a population timed in parallel. The rotors and the flight are fly.py fit's to check.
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

import fly       # noqa: E402
import model     # noqa: E402
import timing    # noqa: E402

KNOTS = os.path.join(REPO, "flight_client", "pq1_knots.json")
MAP = os.path.join(REPO, "flight_client", "course_map_pq1.json")
LOOP, UNDER = "via_g4_", "via_g8_"            # lap 1's via knots; lap 2's are via_g15_*, via_g19_*
TWIN = {"via_g15_": LOOP, "via_g19_": UNDER}
PENALTY = 100.0                                # s a metre


def arena(margin_m=1.0, map_path=MAP):
    """(n_min, n_max, e_min, e_max) the path's centre may reach: the map's track boundary, the
    stricter of the PDF's and the survey-shifted one, margin_m in."""
    with open(map_path, encoding="utf-8") as fh:
        m = json.load(fh)
    src = m["source"]
    w, h = src["track_boundary_ft"]
    ox, oy = src["ned_origin_pdf_ft"]
    ft = src["metres_per_foot"]
    sn, se = m["_survey"]["shift_ned"]
    n0, n1 = -(h - oy) * ft, oy * ft            # PDF +Y is south, +X east
    e0, e1 = -ox * ft, (w - ox) * ft
    return (max(n0, n0 + sn) + margin_m, min(n1, n1 + sn) - margin_m,
            max(e0, e0 + se) + margin_m, min(e1, e1 + se) - margin_m)


def _group(k):
    """The name a knot's parameters go by: its gate's label, or its lap-1 via knot's name."""
    if "gate_id" in k:
        return f"gate {k['lap_gate']}"
    for prefix, lap1 in TWIN.items():
        if k["name"].startswith(prefix):
            return lap1 + k["name"][len(prefix):]
    return k["name"]


class Line:
    """The parameters of a line and the knots they make. x is unbounded; each parameter is
    bound through tanh, x = 0 the knots as they are."""

    def __init__(self, knots_path=KNOTS, gate_yaw_deg=25.0, climb_deg=12.0, via_m=2.5, via_yaw_deg=40.0,
                 arena_box=None):
        with open(knots_path, encoding="utf-8") as fh:
            self.doc = json.load(fh)
        self.knots = self.doc["knots"]
        n_min = (arena_box or arena())[0]
        self.names, self.bounds = [], []          # parameter i: (group, what), (lo, hi)
        seen = set()
        for k in self.knots:
            g = _group(k)
            if g in seen or not ("gate_id" in k or g.startswith(LOOP) or g.startswith(UNDER)):
                continue
            seen.add(g)
            if "gate_id" in k:
                self._add(g, "yaw", -gate_yaw_deg, gate_yaw_deg)
                self._add(g, "climb", -climb_deg, climb_deg)
            elif g.startswith(LOOP):
                self._add(g, "dn", -via_m, via_m)
                self._add(g, "de", -via_m, via_m)
                self._add(g, "yaw", -via_yaw_deg, via_yaw_deg)
            else:
                self._add(g, "dn", min(n_min - float(k["pos_ned"][0]), 0.0), 0.5)
                self._add(g, "dd", -0.8, 0.8)
        self.n = len(self.names)

    def _add(self, group, what, lo, hi):
        self.names.append((group, what))
        self.bounds.append((float(lo), float(hi)))

    def values(self, x):
        """The parameters' values for x: hi tanh(x) above 0, |lo| tanh(x) below."""
        x = np.asarray(x, float)
        lo, hi = np.array(self.bounds).T
        return np.where(x >= 0.0, hi, -lo) * np.tanh(x)

    def make(self, x):
        """The knots for x (a deep copy of the file's)."""
        val = dict(zip(self.names, self.values(x)))
        out = copy.deepcopy(self.knots)
        for k in out:
            g = _group(k)
            if (g, "yaw") not in val and (g, "dn") not in val:
                continue
            p = np.asarray(k["pos_ned"], float)
            t = np.asarray(k.get("tangent_ned", [1.0, 0.0, 0.0]), float)
            if (g, "dn") in val:
                p = p + [val[(g, "dn")], val.get((g, "de"), 0.0), val.get((g, "dd"), 0.0)]
            if (g, "yaw") in val:                  # a horizontal tangent turned, and climbed
                yaw = math.atan2(t[1], t[0]) + math.radians(val[(g, "yaw")])
                c = math.radians(val.get((g, "climb"), 0.0))
                t = np.array([math.cos(c) * math.cos(yaw), math.cos(c) * math.sin(yaw), -math.sin(c)])
            k["pos_ned"], k["tangent_ned"] = [float(v) for v in p], [float(v) for v in t]
        return out

    def write(self, x, path, note):
        doc = copy.deepcopy(self.doc)
        doc["knots"] = self.make(x)
        doc["_README"] = note + " " + self.doc.get("_README", "")
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(doc, fh, indent=1)
            fh.write("\n")


def course_of(knots, hover_alt=1.35):
    """fly.course for a knots list rather than a file."""
    import course_path
    import pq1_spline
    first = next(i for i, k in enumerate(knots) if "gate_id" in k)
    return course_path.CoursePath([0.0, 0.0, -hover_alt], pq1_spline.Path(knots[first:], pq1_spline.SPLINE))


def sight(fit, path, cam, step=3, near_m=3.0, far_m=15.0):
    """The share of the approach's stations (every step-th of the fit's grid, the next crossing
    near_m..far_m away) with that gate's centre in cam's picture: the body's thrust along the
    profile's, its nose on the gate (as the handoff law points it, without its slew). A stand-in
    for camera.visibility on the flown attitude, without sampling it: a few milliseconds a line."""
    idx = np.arange(1, len(fit.s) - 1, step)
    xs = fit.v ** 2 / fit.en2
    x = xs[idx]
    u = (xs[idx + 1] - xs[idx - 1]) / (2.0 * (fit.s[idx + 1] - fit.s[idx - 1]))
    f = u[:, None] * fit.e[idx] + fit._c(idx, x)
    zb = -f / np.linalg.norm(f, axis=1)[:, None]
    p = fit.geo(fit.s[idx])
    prog = path.progress()
    s_cross = np.asarray(prog.s_cross, float)
    k = np.searchsorted(s_cross, fit.s[idx], side="right")
    ok = k < len(s_cross)
    pos = np.asarray(prog.pos_of_open, float)
    centre = pos[[prog.opening_of[min(i, len(s_cross) - 1)] for i in k]]
    d = centre - p
    yaw = np.arctan2(d[:, 1], d[:, 0])
    xc = np.stack([np.cos(yaw), np.sin(yaw), np.zeros(len(yaw))], axis=1)
    yb = np.cross(zb, xc)
    yb /= np.linalg.norm(yb, axis=1)[:, None]
    R = np.stack([np.cross(yb, zb), yb, zb], axis=2)
    dist = np.linalg.norm(d, axis=1)
    appr = ok & (dist >= near_m) & (dist <= far_m)
    seen = cam.in_picture(p, R, centre)
    return float(seen[appr].mean()) if appr.any() else 0.0


class Cost:
    """The time of a line plus its penalties; picklable, for the pool. With a camera, the line may
    not see the next gate on less of its approaches than see_min (sight(), 100 s a unit short)."""

    def __init__(self, line, lim, box, clearance_m, low_m=0.8, high_m=4.4, hover_alt=1.35, cam=None, see_min=0.0):
        self.line, self.lim, self.box, self.clearance_m = line, lim, box, clearance_m
        self.low, self.high, self.hover_alt = low_m, high_m, hover_alt
        self.cam, self.see_min = cam, see_min
        self.P = model.load()
        self.gates = fly.gates()

    def sight_of(self, x):
        path = course_of(self.line.make(x), self.hover_alt)
        return sight(timing.fit(path, self.P, self.lim), path, self.cam)

    def penalties(self, path):
        pts = np.asarray(path.pts, float)
        pts = pts[np.asarray(path.s) <= path.s_end]
        n0, n1, e0, e1 = self.box
        up = -pts[:, 2]
        out = {"arena": float(np.max(np.maximum.reduce([n0 - pts[:, 0], pts[:, 0] - n1, e0 - pts[:, 1],
                                                        pts[:, 1] - e1, np.zeros(len(pts))]))),
               "height": float(np.max(np.maximum(self.low - up, 0) + np.maximum(up - self.high, 0)))}
        clr = fly.clearance(pts[::2], self.gates, self.P.radius)
        out["frames"] = float(sum(max(self.clearance_m - c, 0.0) for _, c, _ in clr))
        out["least_clearance"] = min(c for _, c, _ in clr)
        return out

    def __call__(self, x):
        try:
            path = course_of(self.line.make(x), self.hover_alt)
            f = timing.fit(path, self.P, self.lim)
            pen = self.penalties(path)
            blind = max(self.see_min - sight(f, path, self.cam), 0.0) if self.cam is not None else 0.0
            return f.duration + PENALTY * (pen["arena"] + pen["height"] + pen["frames"] + blind)
        except Exception:                          # a line the spline or the timing cannot take
            return 1e6


def cma(fn, x0, sigma, lam, generations, pool, log=print, seed=1):
    """CMA-ES (Hansen 2016, the tutorial's defaults but lambda): the best x and its cost, and the
    history (generation, best so far, the generation's best, sigma)."""
    rng = np.random.default_rng(seed)
    n = len(x0)
    mu = lam // 2
    w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    w /= w.sum()
    mueff = 1.0 / np.sum(w ** 2)
    cc = (4 + mueff / n) / (n + 4 + 2 * mueff / n)
    cs = (mueff + 2) / (n + mueff + 5)
    c1 = 2 / ((n + 1.3) ** 2 + mueff)
    cmu = min(1 - c1, 2 * (mueff - 2 + 1 / mueff) / ((n + 2) ** 2 + mueff))
    damps = 1 + 2 * max(0.0, math.sqrt((mueff - 1) / (n + 1)) - 1) + cs
    chin = math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
    m = np.array(x0, float)
    pc, ps = np.zeros(n), np.zeros(n)
    B, D, C = np.eye(n), np.ones(n), np.eye(n)
    best_x, best_f = m.copy(), fn(m)
    hist = [(0, best_f, best_f, sigma)]
    log(f"line        generation 0: {best_f:.2f} s (the start)")
    for g in range(1, generations + 1):
        Z = rng.standard_normal((lam, n))
        Y = (Z * D) @ B.T
        X = m + sigma * Y
        F = np.array(pool.map(fn, list(X)))
        order = np.argsort(F)
        if F[order[0]] < best_f:
            best_f, best_x = float(F[order[0]]), X[order[0]].copy()
        yw = w @ Y[order[:mu]]
        m = m + sigma * yw
        ps = (1 - cs) * ps + math.sqrt(cs * (2 - cs) * mueff) * (B @ ((B.T @ yw) / D))
        hsig = np.linalg.norm(ps) / math.sqrt(1 - (1 - cs) ** (2 * g)) / chin < 1.4 + 2 / (n + 1)
        pc = (1 - cc) * pc + hsig * math.sqrt(cc * (2 - cc) * mueff) * yw
        Yb = Y[order[:mu]]
        C = ((1 - c1 - cmu) * C + c1 * (np.outer(pc, pc) + (1 - hsig) * cc * (2 - cc) * C)
             + cmu * (Yb.T * w) @ Yb)
        sigma *= math.exp((cs / damps) * (np.linalg.norm(ps) / chin - 1))
        C = np.triu(C) + np.triu(C, 1).T
        D2, B = np.linalg.eigh(C)
        D = np.sqrt(np.maximum(D2, 1e-20))
        hist.append((g, best_f, float(F[order[0]]), sigma))
        if g % 10 == 0 or g == generations:
            log(f"line        generation {g}: best {best_f:.2f} s, this generation's {F[order[0]]:.2f} s, sigma {sigma:.3f}")
        if sigma * np.max(D) < 1e-3:
            log(f"line        converged at generation {g}")
            break
    return best_x, best_f, hist


def sections(path, f):
    """(from knot, to knot, metres, seconds) between consecutive knots of the race."""
    names = [k["name"] for k in path.race.knots]
    sk = np.minimum(np.asarray(path.s_knot, float), f.s[-1])
    tk = np.interp(sk, f.s, f.t)
    return [(names[i], names[i + 1], sk[i + 1] - sk[i], tk[i + 1] - tk[i]) for i in range(len(names) - 1)]


def plot(paths, fits, labels, box, gates, hist, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(15, 12))
    a = ax[0, 0]
    n0, n1, e0, e1 = box
    a.plot([e0, e1, e1, e0, e0], [n0, n0, n1, n1, n0], color="0.6", ls="--", lw=1, label="the arena, 1 m in")
    for path, f, lab, col in zip(paths, fits, labels, ("0.55", "tab:blue")):
        pts = np.asarray(path.pts)
        a.plot(pts[:, 1], pts[:, 0], color=col, lw=1.5 if col != "0.55" else 1.0, label=f"{lab}: {f.duration:.1f} s")
    for g in gates:
        c, x = np.asarray(g["p"]), np.asarray(g["axis"])
        lft = np.array([-x[1], x[0]]) * fly.GATE["outer"] / 2
        a.plot([c[1] - lft[1], c[1] + lft[1]], [c[0] - lft[0], c[0] + lft[0]], color="tab:red", lw=3)
        a.annotate(g["label"], (c[1], c[0]), textcoords="offset points", xytext=(4, 4), fontsize=8, color="tab:red")
    a.set(xlabel="east (m)", ylabel="north (m)", title="plan")
    a.set_aspect("equal")
    a.legend(fontsize=8, loc="upper right")
    a = ax[0, 1]
    for path, lab, col in zip(paths, labels, ("0.55", "tab:blue")):
        pts = np.asarray(path.pts)
        near = (pts[:, 0] < -9.0) & (np.abs(pts[:, 1] - 10.0) < 8.0)
        a.plot(pts[near, 0], -pts[near, 2], ".", ms=1.5, color=col, label=lab)
    for g in gates:
        if str(g["label"]) in ("9t", "9b"):
            c = np.asarray(g["p"])
            a.plot([c[0], c[0]], [-c[2] - fly.GATE["outer"] / 2, -c[2] + fly.GATE["outer"] / 2], color="tab:red", lw=4)
    a.axvline(n0, color="0.6", ls="--", lw=1)
    a.set(xlabel="north (m)", ylabel="height (m)", title="the climb to 9t and the half-loop to 9b, side on")
    a.set_aspect("equal")
    a.legend(fontsize=8)
    a = ax[1, 0]
    for f, lab, col in zip(fits, labels, ("0.55", "tab:blue")):
        a.plot(f.t, f.v, color=col, label=f"{lab}: {f.duration:.1f} s")
    a.set(xlabel="t (s)", ylabel="speed (m/s)", title="speed against time")
    a.legend(fontsize=8)
    a = ax[1, 1]
    h = np.array(hist)
    a.plot(h[:, 0], h[:, 2], ".", ms=2, color="0.6", label="each generation's best")
    a.plot(h[:, 0], h[:, 1], color="tab:blue", label="the best so far")
    a.set(xlabel="generation", ylabel="time + penalties (s)", title="the search",
          ylim=(min(h[:, 1]) - 0.5, h[0, 1] + 1.0))
    a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_png, dpi=110)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="/tmp/quad8_line", help="the directory for knots.json, line.txt, line.png")
    ap.add_argument("--knots", default=KNOTS, help="the knots to start from (default: flight_client/pq1_knots.json)")
    ap.add_argument("--tilt-max", type=float, default=timing.Limits.tilt_max_deg, help="deg")
    ap.add_argument("--thrust-min", type=float, default=0.7, help="x g: the floor (0.7: what the handoff yaw needs at 9t)")
    ap.add_argument("--gate-yaw-deg", type=float, default=25.0, help="deg a gate knot's tangent may turn off its axis")
    ap.add_argument("--via-m", type=float, default=2.5, help="m the loop's knots may move north or east")
    ap.add_argument("--via-yaw-deg", type=float, default=40.0, help="deg the loop's tangents may turn")
    ap.add_argument("--clearance-m", type=float, default=0.30, help="m between the prop circle and any frame, at least")
    ap.add_argument("--arena-margin-m", type=float, default=1.0, help="m inside the track boundary")
    ap.add_argument("--pop", type=int, default=24, help="CMA-ES population (one line a process)")
    ap.add_argument("--generations", type=int, default=300)
    ap.add_argument("--sigma", type=float, default=0.3, help="the search's first step, in tanh's units")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--x0", default=None, help="start from an earlier search's x.npy (the same --knots and bounds)")
    ap.add_argument("--smooth-s", type=float, default=timing.Limits.smooth_s, help="s: the timing's smoothing window")
    ap.add_argument("--cam-tilt", type=float, default=None,
                    help="deg up: hold the camera's view of the next gate (sight()) at --see-min at least; default: no camera")
    ap.add_argument("--camera", default="gollum", help="the camera (camera.load)")
    ap.add_argument("--see-min", type=float, default=None,
                    help="the share of the approaches the line must see the next gate on (default: the start's own, "
                         "less --see-slack)")
    ap.add_argument("--see-slack", type=float, default=0.02,
                    help="below the start's share, free: a station's frame turning in or out of the picture moves "
                         "the share by about 0.25 points, and at 100 s a unit each would be a step in the cost")
    a = ap.parse_args(argv)
    from multiprocessing import Pool
    import camera
    box = arena(a.arena_margin_m)
    line = Line(a.knots, a.gate_yaw_deg, 12.0, a.via_m, a.via_yaw_deg, box)
    lim = timing.Limits(tilt_max_deg=a.tilt_max, thrust_min=a.thrust_min, smooth_s=a.smooth_s, ds=0.1)
    cam = camera.load(a.camera, a.cam_tilt) if a.cam_tilt is not None else None
    cost = Cost(line, lim, box, a.clearance_m, cam=cam)
    os.makedirs(a.out, exist_ok=True)
    lines = []

    def log(text):
        print(text, flush=True)
        lines.append(text)

    x0 = np.load(a.x0) if a.x0 else np.zeros(line.n)
    if cam is not None:
        cost.see_min = a.see_min if a.see_min is not None else cost.sight_of(x0) - a.see_slack
    log(f"line        {line.n} parameters; the arena N {box[0]:.1f}..{box[1]:.1f} m, E {box[2]:.1f}..{box[3]:.1f} m; "
        f"tilt {a.tilt_max:g} deg, floor {a.thrust_min:g} g, smoothing {a.smooth_s:g} s, clearance {a.clearance_m:g} m"
        + (f"; the camera {a.cam_tilt:g} deg up sees the next gate on at least {cost.see_min:.0%} of the approaches"
           if cam is not None else "") + f"; CMA-ES {a.pop} a generation")
    t0 = time.time()
    with Pool(min(a.pop, os.cpu_count() or 1)) as pool:
        x, best, hist = cma(cost, x0, a.sigma, a.pop, a.generations, pool, log, a.seed)
    log(f"line        {len(hist) - 1} generations in {time.time() - t0:.0f} s")
    # the two lines on the 5 cm grid, and what each section takes
    P = model.load()
    lim5 = timing.Limits(tilt_max_deg=a.tilt_max, thrust_min=a.thrust_min, smooth_s=a.smooth_s)
    old_path, new_path = course_of(line.knots), course_of(line.make(x))
    old, new = timing.fit(old_path, P, lim5), timing.fit(new_path, P, lim5)
    pen = cost.penalties(new_path)
    log(f"\ntime        {old.duration:.2f} s -> {new.duration:.2f} s on the path ({new.duration - old.duration:+.2f} s), "
        f"{old_path.s_end:.1f} m -> {new_path.s_end:.1f} m; bang-bang {old._bb_time():.2f} -> {new._bb_time():.2f} s")
    log(f"checks      least frame clearance {pen['least_clearance']:.3f} m; outside the arena {pen['arena']:.3f} m; "
        f"height {pen['height']:.3f} m" + (f"; the camera sees the next gate on {sight(old, old_path, cam):.0%} -> "
                                            f"{sight(new, new_path, cam):.0%} of the approaches (sight())"
                                            if cam is not None else ""))
    log("sections    from, to: metres and seconds, before -> after")
    for (a0, b0, m0, s0), (_, _, m1, s1) in zip(sections(old_path, old), sections(new_path, new)):
        log(f"              {a0:>10} -> {b0:<10} {m0:5.1f} -> {m1:5.1f} m  {s0:5.2f} -> {s1:5.2f} s")
    log("parameters  " + "; ".join(f"{g} {w} {v:+.2f}" for (g, w), v in zip(line.names, line.values(x))))
    note = (f"tools/quad/line.py ({time.strftime('%Y-%m-%d')}): a line for the quad model at {a.tilt_max:g} deg"
            + (f" with the camera {a.cam_tilt:g} deg up" if cam is not None else "")
            + f", smoothing {a.smooth_s:g} s, {new.duration:.2f} s against {os.path.basename(a.knots)}'s {old.duration:.2f} s; gate knots "
            f"unmoved, tangents turned, the via knots moved. Not flown by the stack.")
    line.write(x, os.path.join(a.out, "knots.json"), note)
    with open(os.path.join(a.out, "line.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    np.save(os.path.join(a.out, "x.npy"), x)
    plot([old_path, new_path], [old, new], ["the knots as they are", "the line"], box, fly.gates(), hist,
         os.path.join(a.out, "line.png"))
    print(f"written     {a.out}/knots.json, line.txt, line.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
