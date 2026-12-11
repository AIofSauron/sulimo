#!/usr/bin/env python3
"""A video of the course map being made: a walk (or a flight) played back from above, each sighting drawn as the ray
the camera measured, and the map solved again on the data so far at a few moments along the way, so the gates appear
and settle as the data comes in. Then the finished map against the course's own map, gate by gate.

    python tools/slam/map_video.py synthetic --out walk_demo.mp4               # the walk ./walk-course demo solves
    python tools/slam/map_video.py walk:flightlogs/quick/gollum/0190_walk --out walk.mp4
    python tools/slam/map_video.py baseline:regression/baseline/gollum_0185 --out 0185.mp4   # flight 0185's sightings
    python tools/slam/map_video.py synthetic baseline:regression/baseline/gollum_0185 --out slam.mp4   # one act each

Each solve is gate_slam.run on the sightings up to that moment (its t_window): the solve ./walk-course runs, cut short.
The path and the rays are the final solve's. The map is drawn in the course map's frame, fitted once at the end as
gate_slam's score fits it (rigid, in plan), so nothing here moves a gate. Needs numpy, scipy, pandas, matplotlib and
OpenCV; H.264 where OpenCV's FFmpeg has it (a browser plays it), else MPEG-4.
"""
import argparse
import math
import os
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import gate_slam as gs  # noqa: E402

W, H, FPS = 1280, 720, 30
HALF_OPENING = 0.75          # m: the drawn bar (the openings are 1.5 m wide)
COLOURS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#17becf", "#bcbd22",
           "#7f7f7f", "#393b79", "#637939"]


def load(source, ref_path):
    kind, _, path = source.partition(":")
    if kind == "synthetic":
        import synthetic_walk
        d = tempfile.mkdtemp(prefix="aigp_map_video_")
        synthetic_walk.write_walk(d)
        return dict(title="The walk, rehearsed: a synthetic walk of the PQ1 course",
                    sub="rendered gate corners through gollum's lens file, solved as ./walk-course solves a walk",
                    fl=gs.load_walk(d), cfg=gs.walk_cfg(), walk=True)
    if kind == "walk":
        return dict(title="A hand-carried walk: " + os.path.basename(os.path.normpath(path)),
                    sub="the drone's own corner pixels through its own camera file", fl=gs.load_walk(path), cfg=gs.walk_cfg(), walk=True)
    if kind == "baseline":
        name = os.path.basename(os.path.normpath(path))
        return dict(title="Gollum's flight 0185: the map from its own sightings" if "0185" in name else "A recorded flight: " + name,
                    sub="the real detector's fixes from the real camera, 2026-09-22", fl=gs.load_replay_baseline(path), cfg=gs.Cfg(), walk=False)
    if kind == "csv":
        return dict(title="A flight's log: " + path, sub="its csv/ folder", fl=gs.load_run_csv(path), cfg=gs.Cfg(), walk=False)
    raise SystemExit(f"map_video: {source}: synthetic | walk:DIR | baseline:DIR | csv:DIR")


def solve_steps(fl, cfg, n):
    """(T, Problem or None, seconds) for the sightings up to n moments, the last being all of them."""
    s = gs.usable(fl, cfg)
    t0, t1 = float(s.t.min()), float(s.t.max())
    out = []
    for k in range(1, n + 1):
        T = t0 + (t1 - t0) * k / n
        c0 = time.time()
        try:
            p = gs.run(fl, cfg, t_window=(-np.inf, T))
        except gs.NothingToMap:
            p = None
        out.append((T, p, time.time() - c0))
        print(f"  solve {k}/{n} to t {T - t0:6.1f} s: {p.G if p else 0} gates ({time.time() - c0:.1f} s)", flush=True)
    return t0, t1, out


class Act:
    def __init__(self, src, ref_path, n_solves):
        self.__dict__.update(load(src, ref_path))
        print(f"{self.title}: solving", flush=True)
        self.t0, self.t1, self.steps = solve_steps(self.fl, self.cfg, n_solves)
        self.p = self.steps[-1][1]
        if self.p is None:
            raise SystemExit(f"map_video: {src}: nothing to map")
        ref, _ = gs.load_reference(ref_path)
        self.ref = ref
        sc = gs.score(self.p, ref_path)
        self.score = sc
        tab = sc["table"]
        a = self.p.gates[tab.lm.values, :2]
        b = np.array([ref[g][0][:2] for g in tab.gate.values])
        self.rr, _, self.tt, self.th = gs.fit_plan(a, b)
        self.err = {g: (float(e), float(y)) for g, e, y in zip(tab.gate.values, tab.e_plan.values, tab.e_yaw_deg.values)}
        pos, _, psi = self.p.poses
        self.kt, self.kpos, self.kpsi = self.p.t, self.align(pos[:, :2]), psi + self.th
        s = self.p.s
        self.st = s.t.values
        lab = self.p.label
        names = self.names_of(self.p)
        self.slab = np.array([names.get(int(l), None) if l >= 0 else None for l in lab], dtype=object)
        # each sighting as a ray: from where the drone was, along the bearing the camera measured, as far as its range
        ps = np.column_stack([np.interp(self.st, self.kt, self.kpos[:, i]) for i in range(2)])
        yaw = np.interp(self.st, self.kt, np.unwrap(self.kpsi))
        zx, zy = s.zx.values, s.zy.values
        self.ray0 = ps
        self.ray1 = ps + np.column_stack([np.cos(yaw) * zx - np.sin(yaw) * zy, np.sin(yaw) * zx + np.cos(yaw) * zy])
        self.stops = [self.align(np.array(x)[None, :2])[0] for x in gs.to_map(self.p).get("stops_ned", [])] if self.walk else []
        self.maps = [(T, self.gates_of(p)) for T, p, _ in self.steps]

    def align(self, xy):
        return (self.rr @ np.asarray(xy, float).T).T + self.tt

    def names_of(self, p):
        """Each landmark of a solve: the course gate it sits on (within 2 m, after the final fit; in height too, so the
        stacked 9t and 9b, one plan position, are told apart), else None."""
        out = {}
        g = self.align(p.gates[:, :2])
        for i in range(p.G):
            d = {k: float(np.sqrt(np.sum((g[i] - v[0][:2]) ** 2) + (p.gates[i, 2] - v[0][2]) ** 2)) for k, v in self.ref.items()}
            k = min(d, key=d.get)
            out[i] = k if d[k] < 2.0 else None
        return out

    def gates_of(self, p):
        if p is None:
            return []
        cov, _ = p.covariance()
        names = self.names_of(p)
        g = self.align(p.gates[:, :2])
        return [dict(xy=g[i], yaw=float(p.gate_yaws[i] + self.th), name=names[i],
                     sig=float(np.sqrt(max(cov[i, 0, 0], cov[i, 1, 1]))), n=int((p.label == i).sum())) for i in range(p.G)]


def bar(ax, xy, yaw, **kw):
    """A gate seen from above: the opening's bar across its through-axis, and a tick along the axis. NED, drawn E-N."""
    n, e = xy
    pn, pe = -math.sin(yaw) * HALF_OPENING, math.cos(yaw) * HALF_OPENING
    ax.plot([e - pe, e + pe], [n - pn, n + pn], solid_capstyle="round", **kw)
    an, ae = math.cos(yaw) * 0.6, math.sin(yaw) * 0.6
    ax.plot([e, e + ae], [n, n + an], lw=max(1.0, kw.get("lw", 2) / 3), color=kw.get("color"), alpha=kw.get("alpha", 1.0))


def render(acts, out, play_s, hold_s, title_s):
    import cv2
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    writer = None
    for fourcc in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*fourcc), FPS, (W, H))
        if writer.isOpened():
            break
    if not writer or not writer.isOpened():
        raise SystemExit(f"map_video: cannot write {out}")
    colour = {}

    def frame():
        fig.canvas.draw()
        a = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
        writer.write(cv2.cvtColor(np.ascontiguousarray(a), cv2.COLOR_RGB2BGR))

    for ai, act in enumerate(acts):
        allxy = np.vstack([np.array([v[0][:2] for v in act.ref.values()]), act.kpos])
        lo, hi = allxy.min(axis=0) - 3.0, allxy.max(axis=0) + 3.0
        for i, k in enumerate(sorted(act.ref)):
            colour.setdefault(k, COLOURS[i % len(COLOURS)])
        n_title, n_play, n_hold = int(title_s * FPS), int(play_s * FPS), int(hold_s * FPS)
        sc = act.score
        for f in range(n_title):
            fig.clf()
            fig.patch.set_facecolor("#0f1720")
            fig.text(0.5, 0.60, f"{ai + 1}. {act.title}", ha="center", color="white", fontsize=24, weight="bold")
            fig.text(0.5, 0.52, act.sub, ha="center", color="#b8c4d0", fontsize=15)
            fig.text(0.5, 0.40, f"{len(act.st)} sightings over {act.t1 - act.t0:.0f} s; the map solved again {len(act.steps)} times "
                     f"on the data so far", ha="center", color="#b8c4d0", fontsize=13)
            frame()
        for f in range(n_play + n_hold):
            u = min(1.0, f / max(1, n_play - 1))
            T = act.t0 + u * (act.t1 - act.t0)
            final = f >= n_play
            fig.clf()
            fig.patch.set_facecolor("white")
            ax = fig.add_axes([0.02, 0.06, 0.50, 0.90])
            ax.set_aspect("equal")
            ax.set_anchor("E")
            ax.set_xlim(lo[1], hi[1])
            ax.set_ylim(lo[0], hi[0])
            ax.set_xlabel("east, m", fontsize=9)
            ax.set_ylabel("north, m", fontsize=9)
            ax.tick_params(labelsize=8)
            ax.grid(alpha=0.25)
            for k, (p3, yaw) in act.ref.items():
                bar(ax, p3[:2], yaw, color="#c8ccd0", lw=7, alpha=0.9)
                ax.text(p3[1] + 0.9, p3[0] + (0.9 if k != "9b" else -1.4), k, fontsize=9, color="#8a9097")
            i_k = np.searchsorted(act.kt, T)
            ax.plot(act.kpos[:i_k, 1], act.kpos[:i_k, 0], color="#4a5866", lw=1.2, alpha=0.8)
            for sxy in act.stops:
                ax.plot(sxy[1], sxy[0], "s", ms=4, color="#4a5866", alpha=0.6)
            if not final:
                recent = np.flatnonzero((act.st > T - 0.6) & (act.st <= T))
                for j in recent[-40:]:
                    c = colour.get(act.slab[j], "#999999")
                    ax.plot([act.ray0[j, 1], act.ray1[j, 1]], [act.ray0[j, 0], act.ray1[j, 0]], color=c, lw=0.8, alpha=0.6)
                if i_k > 0:
                    pe, pn = act.kpos[min(i_k, len(act.kpos) - 1), 1], act.kpos[min(i_k, len(act.kpos) - 1), 0]
                    yaw = float(np.interp(T, act.kt, np.unwrap(act.kpsi)))
                    ax.plot(pe, pn, "o", ms=8, color="#111111", zorder=5)
                    for d in (-0.6, 0.6):        # the camera's view, roughly
                        ax.plot([pe, pe + 3 * math.sin(yaw + d)], [pn, pn + 3 * math.cos(yaw + d)], color="#111111", lw=0.8, alpha=0.5)
            m = [g for t_, g in act.maps if t_ <= T + 1e-9]
            gates = act.maps[-1][1] if final else (m[-1] if m else [])
            for g in gates:
                c = colour.get(g["name"], "#555555")
                ax.add_patch(plt.Circle((g["xy"][1], g["xy"][0]), max(0.08, 2 * g["sig"]), color=c, alpha=0.15, lw=0))
                bar(ax, g["xy"], g["yaw"], color=c, lw=4)
            # the side panel
            x0 = 0.55
            fig.text(x0, 0.92, f"{ai + 1}. {act.title}", fontsize=13, weight="bold", wrap=True)
            seen = int((act.st <= T).sum())
            named = sorted({g["name"] for g in gates if g["name"]})
            lines = [f"time {T - act.t0:6.1f} s of {act.t1 - act.t0:.0f} s", f"sightings used so far: {seen}",
                     f"gates on the map: {len(gates)}  ({len(named)} of {len(act.ref)} course gates)"]
            if final:
                lines += ["", f"the finished map against the course's own:",
                          f"  plan rms {sc['rms_plan']:.3f} m (rigid fit), yaw rms {sc['rms_yaw_deg']:.2f} deg",
                          f"  the camera's tilt, solved: {math.degrees(getattr(act.p, 'total_tilt', act.p.tilt)):+.2f} deg off its file", ""]
                for k in sorted(act.err, key=lambda k: list(act.ref).index(k) if k in act.ref else 99):
                    e, y = act.err[k]
                    lines.append(f"  gate {k:>3s}: {100 * e:5.1f} cm, {y:+5.1f} deg")
            else:
                lines += ["", "grey bars: the course's own map", "coloured bars: the map solved so far (2-sigma ring)",
                          "thin lines: each sighting, the ray the camera measured", "dark line: the solved path"]
            fig.text(x0, 0.86, "\n".join(lines), fontsize=10.5, va="top", family="monospace")
            frame()
    writer.release()
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("sources", nargs="+", help="synthetic | walk:DIR | baseline:DIR | csv:DIR, one act each")
    ap.add_argument("--out", required=True, help="the video, .mp4")
    ap.add_argument("--reference", default=os.path.join(REPO, "flight_client", "course_map_pq1.json"))
    ap.add_argument("--solves", type=int, default=10, help="the map solved again this many times along each act")
    ap.add_argument("--play-s", type=float, default=22.0, help="s of video for each act's data")
    ap.add_argument("--hold-s", type=float, default=6.0, help="s on each finished map")
    ap.add_argument("--title-s", type=float, default=3.0, help="s on each act's title")
    a = ap.parse_args(argv)
    acts = [Act(s, a.reference, a.solves) for s in a.sources]
    render(acts, a.out, a.play_s, a.hold_s, a.title_s)
    print(f"map_video: {a.out}")


if __name__ == "__main__":
    main()
