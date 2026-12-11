"""The course as the tracker flies it: a hover approach joined onto the untouched race spline.

    race = race_path()                       # pq1_knots.json without the spawn knot
    path = CoursePath([0, 0, -1.5], race)    # approach from the hover point, then the race

The race path is `pq1_spline.Path` over the gate and shaping knots only -- the
leading spawn and hover knots are dropped, so nothing about where the drone
starts can reach it. (pq1_knots.json's own hover knot, kept for pq1_path and
r1_controller, bends lap 1's first leg by up to 8 cm -- measured in commit
27835f6; here the effect is zero by construction.)
The approach is a separate quintic from the hover point to the first knot that
matches the race path's position, tangent and curvature there (G2), sampled
into the same kind of arc table and concatenated in front of it. Two facts
follow by construction, and test_course_path.py checks both:

  * the race tables (`race.pts`, `race.T`, `race.dT`) are identical whatever
    the hover point, so no lap -- the first included -- depends on it;
  * the joined table past `s_race0` IS the race table, shifted.

Why not one spline through [hover] + knots: `Path._knot_accels` gives each knot
the mean of its two one-sided Hermite limits, so a knot's neighbours shape the
curvature at it. A hover knot in the same list would bend lap 1's first leg.

Frames: world NED, as pq1_knots.json. The hover point is normally the start
box at hover height (0, 0, -hover_alt): note that lap 2's return leg (gate 10
to gate 1) passes about 1.4 m from it, so progress along this path must always
be searched from a hint, never globally (METHOD 6.3); `project` enforces that.
"""
import math
import os

import numpy as np
from scipy.interpolate import BPoly

import pq1_spline

HERE = os.path.dirname(os.path.abspath(__file__))

_KEEP = object()   # "use this path's own stop gate", so None can still mean "none"


# --course-knots: THE list of splines, read by the CLI and yaw_plan alike. `straight` is
# the nominal with a straight lead-in before each gate (tools/make_straight_knots.py).
# `line50` is tools/quad/line.py's line for the quad model at 50 deg (tools/quad/line50.json, copied; a
# simulator candidate, never flown by the stack), the spline --course-yaw plan_localize was planned on.
# `line_gollum` is the same path re-timed for Gollum's simulator plant (tools/quad/line_gollum.py, its speed in
# tools/quad/line_gollum_speed.json; a simulator candidate, never flown): its own name so its own yaw plan.
KNOTS = {"nominal": "pq1_knots.json", "straight": "pq1_knots_straight.json", "line50": "pq1_knots_line50.json",
         "line_gollum": "pq1_knots_line_gollum.json"}


def race_path(knots="nominal", cfg=None):
    """pq1_spline.Path from the first gate knot on: every leading knot without a
    gate_id ('spawn', and the 'hover' knot pq1_knots.json carries for pq1_path)
    is dropped, so the race spline holds nothing about where the drone starts.
    `knots` is a name in KNOTS, or the path of a knots file."""
    import json
    if not os.path.isfile(knots):
        if knots not in KNOTS:
            raise ValueError(f"course knots {knots!r}: one of {list(KNOTS)}, or a knots file")
        knots = os.path.join(HERE, KNOTS[knots])
    knots = json.load(open(knots))["knots"]
    first_gate = next(i for i, k in enumerate(knots) if "gate_id" in k)
    return pq1_spline.Path(knots[first_gate:], cfg or pq1_spline.SPLINE)


class CoursePath:
    """Approach segment + race path, one arc-length parameter s.

    Attributes mirror pq1_spline.Path: pts, T, dT, kappa, s, length; plus
    s_race0 (where the race path starts), s_end (`stop_past_m` past the last
    race knot, inside the exit extension: where the tracker stops) and s_gate
    (arc length of each gate knot, by knot name).
    """

    def __init__(self, hover_ned, race, samples=400, min_approach_m=0.5, stop_past_m=2.0,
                 stop_after_gate=None, run_out_m=2.0, course_map=None):
        self.race = race
        # the course map whose crossings progress() counts: the run's course's (onboard/seqlib/course.py, 2026-12-06), PQ1's when
        # none is named. A path on a walked course's knots with PQ1's map fails course_progress's knots-vs-map check.
        self.course_map = course_map or os.path.join(HERE, "course_map_pq1.json")
        self.stop_past_m = float(stop_past_m)
        # The margin past the LAST knot is a different number from the margin past a
        # NAMED stop gate, and deliberately so -- that is what flew. start_sequence
        # built the path with the default 2.0 and only then clamped to
        # s_gate[name] + --course-stop-past-m, so a full-course run stopped 2 m past
        # the last knot whatever --course-stop-past-m said, while a --gates N run used
        # it. Folding them into one number moves the full-course stop from 282.28 m to
        # 283.28 -- the very end of the 3 m run-out, with no margin left for the
        # deceleration profile. The full course has never been flown; this is not the
        # place to change where it stops.
        self.run_out_m = float(run_out_m)
        self.stop_after_gate = stop_after_gate
        self.hover = np.asarray(hover_ned, float)
        p1, T1, dT1 = race.pts[0], race.T[0], race.dT[0]
        chord = p1 - self.hover
        L = float(np.linalg.norm(chord))
        if L < min_approach_m:
            raise ValueError(f"hover point {self.hover} is {L:.2f} m from the first knot {p1}; "
                             f"need at least {min_approach_m} m of approach")
        # Start tangent: level, toward the first knot; end: the race path's own
        # tangent and curvature. Parameter t in [0, L] with |dp/dt| ~ 1, so the
        # end derivatives are T1 * 1 and dT1 * 1 (curvature per unit arc length).
        t0 = chord.copy()
        t0[2] = 0.0
        t0 = t0 / max(np.linalg.norm(t0), 1e-9)
        self.approach = BPoly.from_derivatives(
            [0.0, L], [[self.hover, t0, np.zeros(3)], [p1, T1, dT1]])
        td = np.linspace(0.0, L, samples)
        pts = self.approach(td)
        s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
        d = self.approach(td, 1)
        T = d / np.maximum(np.linalg.norm(d, axis=1), 1e-9)[:, None]
        ds = np.maximum(np.gradient(s), 1e-9)
        dT = np.gradient(T, axis=0) / ds[:, None]
        self.s_race0 = float(s[-1])
        # concatenate: drop the approach's last sample (it is the race's first)
        self.pts = np.vstack([pts[:-1], race.pts])
        self.T = np.vstack([T[:-1], race.T])
        self.dT = np.vstack([dT[:-1], race.dT])
        self.s = np.concatenate([s[:-1], race.s + self.s_race0])
        self.kappa = np.linalg.norm(self.dT, axis=1)
        self.length = float(self.s[-1])
        self.s_knot = race.s_knot + self.s_race0
        # where the tracker stops: past the last knot (gate 1 of a third lap), inside
        # the spline's own run-out, so the drone ends clear of the frame and the last
        # crossing can be corroborated (CourseProgress needs 0.5 m past the plane)
        self.s_gate = {k["name"]: float(self.s_knot[i]) for i, k in enumerate(race.knots)
                       if "gate_id" in k}
        if stop_after_gate and stop_after_gate not in self.s_gate:
            raise ValueError(f"stop_after_gate {stop_after_gate!r} is not a gate knot; "
                             f"expected one of gate_0..gate_{len(self.s_gate) - 1}")
        self.s_end = self.stop_at(stop_after_gate, stop_past_m)
        self.approach_length = self.s_race0
        # course_progress.CourseProgress's view of the path (pq1_path's names)
        self.total_length = self.length
        self._s_of_gate_id = {int(k["gate_id"]): float(self.s_knot[i]) for i, k in enumerate(race.knots)
                              if "gate_id" in k}
        self._baked_positions = {int(k["gate_id"]): np.asarray(k["pos_ned"], float)
                                 for k in race.knots if "gate_id" in k}

    def stop_at(self, stop_after_gate=_KEEP, past_m=None):
        """THE stop station: `past_m` beyond a named gate knot, or beyond the last
        one, never past the end of the path.

        One computation. It used to be three -- here, in start_sequence's
        course_fence_box (sizing the geofence at parse time), and again in
        enter_course, which MUTATED this object's s_end after construction. A
        fourth, race-relative, decided whether a yaw plan was long enough, with a
        different denominator: that check ran before enter_course shortened the
        path, so it was always the more lenient of the two.
        """
        gate = self.stop_after_gate if stop_after_gate is _KEEP else stop_after_gate
        past = self.stop_past_m if past_m is None else float(past_m)
        s = min(self.length, float(self.s_knot[len(self.race.knots) - 1]) + self.run_out_m)
        if gate:
            s = min(s, self.s_gate[gate] + past)
        return s

    def race_span(self, stop_after_gate=_KEEP, past_m=None):
        """How much RACE path the tracker will read: what a yaw plan must cover."""
        return self.stop_at(stop_after_gate, past_m) - self.s_race0

    def at(self, s):
        """(position, unit tangent, dT/ds) at arc length s."""
        i = min(int(np.searchsorted(self.s, np.clip(s, 0.0, self.length))), len(self.s) - 1)
        return self.pts[i], self.T[i], self.dT[i]

    def project(self, p, hint, back=1.0, fwd=2.0):
        """Arc length of the closest path point within [hint-back, hint+fwd].
        A hint is required: the laps overlap, and lap 2's return leg passes
        within 1.4 m of the hover point, so a global search is ambiguous. The
        window must be shorter than the path between the spline's two passes
        either side of gate 9 (10 m), or the projection jumps across the loop and
        the tangent flips (METHOD 6.3); 3 m is, at 1 m/s and 50 Hz, 150 ticks of
        travel. Gate 6's own loop used to be the tighter of the two (8 m) until
        the level bypass (2026-09-19) removed it."""
        if hint is None:
            raise ValueError("CoursePath.project needs a hint: the laps overlap (METHOD 6.3)")
        # Clamp the window's start into the table: a hint past the end leaves the
        # slice empty and argmin raises (pq1_path clamped; this did not until
        # 2026-09-20, when test_course_path inherited the guard from it).
        i0 = min(int(np.searchsorted(self.s, hint - back)), len(self.s) - 1)
        i1 = max(int(np.searchsorted(self.s, hint + fwd)), i0 + 1)
        d2 = np.sum((self.pts[i0:i1] - np.asarray(p, float)) ** 2, axis=1)
        return float(self.s[i0 + int(np.argmin(d2))])

    def s_of_crossing(self, gate_id):
        """Arc length of a crossing, by table (an opening is flown more than once)."""
        return self._s_of_gate_id[int(gate_id)]

    def unit_tangent(self, s):
        return self.at(s)[1].copy()

    def find_closest_s(self, p, s_hint, window=3.0):
        """Windowed projection, pq1_path's signature; what CourseProgress calls."""
        return self.project(p, hint=float(s_hint), back=window, fwd=window)

    def kappa_max(self, s0, s1):
        """Largest curvature on [s0, s1]."""
        i0 = int(np.searchsorted(self.s, max(s0, 0.0)))
        i1 = max(int(np.searchsorted(self.s, min(s1, self.length))), i0 + 1)
        return float(self.kappa[i0:i1].max())

    def progress(self, map_path=None, rule="sequential", pass_time_s=0.0):
        """course_progress.CourseProgress over this path, from the map's 23 gate
        crossings: the crossing count advances only on a corroborated crossing
        (seen close, then passed), never from s alone (METHOD 6.3). `rule` and
        `pass_time_s` are --course-progress and --course-progress-pass-time-s."""
        import json
        import course_progress
        gates = json.load(open(map_path or self.course_map))["gates"]
        return course_progress.CourseProgress(self, gates, rule=rule, pass_time_s=pass_time_s)

    def describe(self):
        return (f"approach {self.approach_length:.2f} m from N {self.hover[0]:.2f} E {self.hover[1]:.2f} "
                f"z_up {-self.hover[2]:.2f} to the first knot, race {self.race.length:.1f} m "
                f"({len(self.race.knots)} knots, {len(self.s_gate)} gate passes), stop at s {self.s_end:.1f} m; "
                f"tightest radius {1.0 / max(self.kappa.max(), 1e-9):.2f} m, "
                f"first leg heading {math.degrees(math.atan2(self.T[0][1], self.T[0][0])):.1f} deg")
