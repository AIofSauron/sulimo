"""PQ1 reference path: Alex Gross's spline, from branch alex_pq1_config.

The path implementation is copied from run_spline_follower/follow.py on that
branch and SPLINE is the "spline" section of its gains.json. The gate knots are
the supplied coordinate PDF converted to world NED; gate 9's two openings share
one plan-view coordinate and differ in height. Frame matches course_map_pq1.json.
"""
import json
import math
import os

import numpy as np
from scipy.interpolate import BPoly, CubicHermiteSpline

HERE = os.path.dirname(os.path.abspath(__file__))

SPLINE = {"kind": "quintic", "arc_samples": 4000, "exit_extension_m": 3.0,
          "max_climb_deg": 12.0}
SPEED = {"cruise_mps": 7.0, "v_min_mps": 1.5, "a_lat_max": 12.0, "a_brake": 6.0,
         "speed_scale_by_lap_gate": {"5": 0.55, "7": 0.7, "8": 0.8}}


class Path:
    """Spline through the knots + dense arc-length table.

    Knots with no tangent get the unit bisector of their in/out chords.
    kind='hermite' is C1 (curvature steps at knots); 'quintic' prescribes a
    derived second derivative per knot (mean of the Hermite's two one-sided
    limits) and is C2 -- continuous centripetal feed-forward, same knots.
    """

    def __init__(self, knots, cfg):
        self.knots = knots
        pos = np.array([k["pos_ned"] for k in knots], dtype=float)
        tan = self._tangents(pos, knots, math.radians(cfg["max_climb_deg"]))

        # Run-out extension past the last knot so progress never stalls there.
        pos = np.vstack([pos, pos[-1] + tan[-1] * cfg["exit_extension_m"]])
        tan = np.vstack([tan, tan[-1]])

        t = np.concatenate([[0.0], np.cumsum(
            np.maximum(np.linalg.norm(np.diff(pos, axis=0), axis=1), 0.01))])
        if cfg["kind"] == "quintic":
            acc = self._knot_accels(t, pos, tan)
            self.spline = BPoly.from_derivatives(
                t, [[pos[i], tan[i], acc[i]] for i in range(len(t))])
        elif cfg["kind"] == "hermite":
            self.spline = CubicHermiteSpline(t, pos, tan)
        else:
            raise ValueError(f"spline.kind={cfg['kind']!r}: 'hermite' or 'quintic'")

        # Dense arc table: s <-> t, points, unit tangent T(s), dT/ds.
        td = np.linspace(0.0, t[-1], cfg["arc_samples"])
        self.pts = self.spline(td)
        self.s = np.concatenate([[0.0], np.cumsum(
            np.linalg.norm(np.diff(self.pts, axis=0), axis=1))])
        self.length = float(self.s[-1])
        d = self.spline(td, 1)
        self.T = d / np.maximum(np.linalg.norm(d, axis=1), 1e-9)[:, None]
        ds = np.maximum(np.gradient(self.s), 1e-9)
        self.dT = np.gradient(self.T, axis=0) / ds[:, None]
        self.d2T = np.gradient(self.dT, axis=0) / ds[:, None]
        self.kappa = np.linalg.norm(self.dT, axis=1)
        self.slope = self.T[:, 2]                  # +D, so max = steepest descent
        self.s_knot = np.interp(t, td, self.s)     # arc length of each knot

    @staticmethod
    def _tangents(pos, knots, max_climb_rad):
        out = []
        for i, k in enumerate(knots):
            d = np.asarray(k["tangent_ned"], float) if "tangent_ned" in k else (
                (pos[min(i + 1, len(pos) - 1)] - pos[max(i - 1, 0)]))
            d = d / max(np.linalg.norm(d), 1e-9)
            xy = math.hypot(d[0], d[1])            # clamp climb, keep azimuth
            if xy > 1e-6 and abs(d[2]) > xy * math.tan(max_climb_rad):
                d[2] = math.copysign(xy * math.tan(max_climb_rad), d[2])
                d /= np.linalg.norm(d)
            out.append(d)
        return np.array(out)

    @staticmethod
    def _knot_accels(t, p, v):
        """Mean of the C1 Hermite's one-sided d2p/dt2 limits at each knot."""
        n = len(t)
        right = lambda i: (6 * (p[i + 1] - p[i]) - (t[i + 1] - t[i])
                           * (4 * v[i] + 2 * v[i + 1])) / (t[i + 1] - t[i]) ** 2
        left = lambda i: (-6 * (p[i] - p[i - 1]) + (t[i] - t[i - 1])
                          * (2 * v[i - 1] + 4 * v[i])) / (t[i] - t[i - 1]) ** 2
        acc = [right(0)]
        acc += [0.5 * (left(i) + right(i)) for i in range(1, n - 1)]
        acc.append(left(n - 1))
        return np.array(acc)

    def project(self, p, hint=None, back=5.0, fwd=10.0):
        """Arc length of the closest path point.

        With no hint: global argmin. With a hint: search only
        [hint-back, hint+fwd]. A multi-lap course passes through the same
        points twice, so an unwindowed argmin is ambiguous between laps --
        always pass the last known progress once flying.
        """
        i0, i1 = 0, len(self.s)
        if hint is not None:
            # Clamp: a hint past the end leaves the slice empty and argmin raises.
            hint = min(max(float(hint), 0.0), self.length)
            i0 = min(int(np.searchsorted(self.s, hint - back)), len(self.s) - 1)
            i1 = max(int(np.searchsorted(self.s, hint + fwd)), i0 + 1)
        d2 = np.sum((self.pts[i0:i1] - p) ** 2, axis=1)
        return float(self.s[i0 + int(np.argmin(d2))])

    def at(self, s):
        """(position, unit tangent, dT/ds) at arc length s."""
        i = min(np.searchsorted(self.s, np.clip(s, 0, self.length)),
                len(self.s) - 1)
        return self.pts[i], self.T[i], self.dT[i]


def load(knots_path=os.path.join(HERE, "pq1_knots.json")):
    knots = json.load(open(knots_path))["knots"]
    return Path(knots, SPLINE)
