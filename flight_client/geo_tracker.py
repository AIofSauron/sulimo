"""Geometric path tracker for the drone: body rates and collective thrust from the PQ1 spline.

A pure module -- no I/O, no phases, no arming. The law is r1_controller.py's
`update_geometric_spline` (the flown Round-1 controller, METHOD 6.1) with the
simulator stripped away, term for term:

    governor    v_cmd = min(cruise, sqrt(a_lat / kappa_max over the preview),
                            sqrt(2 a_stop d_to_end)), rate-limited          (:1 in step)
    march       s += v_cmd dt;  s <= closest + lead;  s never decreases     (:2)
    reference   x_d = closest point + lead ALONG the tangent (split-axis),
                v_d = v_cmd T,  a_d = v_cmd^2 dT/ds + v_dot T               (:3)
    outer loop  a_cmd = kx (x_d - p) + kv (v_d - v) + a_d, horizontal norm
                clamped to g tan(tilt_max)                                   (:4)
    tilt        roll_des = atan(a_right / g), pitch_des = -atan(a_fwd / g)
                in the current yaw frame, clamped to tilt_max                (:5)
    yaw         a YawSource says where the nose goes and the reference slews to
                it (aigp/traj/yaw.py): "tangent" the path ahead, "next_gate" the
                next opening, "handoff" the gate ahead until its PnP is lost,
                "plan" the precomputed trajectory (METHOD 6.7). A source returns
                None to hold; that is the only way it can stop the nose      (:6)
    attitude    w = k_att (des - cur) + k_ff * filtered d(ref)/dt - k_damp w_meas,
                clipped, slew-limited (angular acceleration) and low-passed  (:7)
    thrust      T = (g - a_cmd_z) / cos(tilt), per unit mass                 (:8)

What differs from r1_controller.py, and why (METHOD 6.5 has the numbers):

  * Output is body rates in FRD (rad/s) and specific thrust T (m/s^2 along
    body -z). Sticks and throttle are the plant layer's job
    (hover_controller.RateSticks, thrust_to_throttle): the exact inverse of
    Betaflight's rate curve and a one-number thrust map from the measured hover
    throttle, in place of the simulator's rate inversion and affine map.
  * Frames are FRD/NED throughout; pitch is nose-up positive. r1's
    `pitch_c = beta - pitch` mount remap is gone with the simulator's 18 deg
    mount -- the FC board is level with the frame (METHOD 3.4).
  * The tilt decompose is exact (atan) rather than small-angle; r1 noted its
    own over-delivery at high tilt (METHOD 6.1).
  * Gains are PQ1's first-flight set, not Round 1's. r1's k_att = 11/s assumed
    ~30 ms of feedback delay at 250 Hz; over MSP the path is ~130 ms
    (METHOD 6.5), where the hover law's k_att = 4/s already has only 2x margin.
    kx and kv follow it down so the outer loop stays 3-4x slower than the
    attitude loop. Speed is slow on purpose: cruise 1 m/s, tilt 15 deg.
  * The path is course_path.CoursePath (a hover approach joined onto the
    untouched race spline). Progress -- the drone's station on the path and
    the crossing count -- is course_progress.CourseProgress (Johnathan's,
    METHOD 6.3): the station advances on along-track speed and is corrected by
    a bounded windowed projection, never set to a global one; the crossing
    count advances only on a corroborated crossing (seen close, then passed),
    never from s alone. The reference station then leads that by at most
    `max_lead`. The race counter, the landmark map, and every gate-relative or
    camera-framing correction are gone (METHOD 6.4). `yaw_mode="next_gate"`
    points the nose at the next opening (R1's YAW_NEXT_LOS) once vision needs
    it; the default is the tangent ahead.
  * The lap ends at rest: speed ramps down by distance to `s_end`, as the
    circle follower does, and `done` is set there.

    trk = GeometricTracker(path, GeoGains())                   # progress = path.progress()
    trk.reset(p, yaw)                                          # at engage, from the hover
    out = trk.step(dt, p, v, roll, pitch, yaw, w_body)         # rates (rad/s) and thrust (m/s^2)
    trk.progress.note_sighting(opening, range_m, t)            # from the vision thread
    trk.note_fix(label)                                        # yaw_mode="handoff": an accepted fix on a gate
"""
import math

import numpy as np

G = 9.80665

# clamp/wrap_pi had five identical copies; the tilt decompose and the rate
# shaping had two each. One copy now, in aigp (2026-09-20). Re-exported here so
# `geo_tracker.clamp` keeps working for anything that reached in for it.
from aigp.mathx import clamp, wrap_pi                       # noqa: E402,F401
from aigp.control.kernels import rate_shape, tilt_from_accel, tilt_from_accel_vector  # noqa: E402
from aigp.control import Controller                           # noqa: E402
from aigp.registry import COURSE_LAWS, OHIO_TERM_NAMES, YAW_SOURCES, ohio_term_conflict  # noqa: E402
from aigp.registry import ohio_terms as ohio_terms_of     # noqa: E402
from aigp.types import Reference                              # noqa: E402
from aigp.traj import yaw as yawmod                           # noqa: E402


class GeoGains:
    """Every number the tracker uses, SI. The Round-1 value is noted where it differs."""

    def __init__(self, **kw):
        # outer loop (r1: kx 7/7/9, kv 6/6/7 -- for a 30 ms loop at race pace)
        self.kx = np.array([1.2, 1.2, 1.6])       # 1/s^2
        self.kv = np.array([2.0, 2.0, 2.5])       # 1/s
        # Integral term, m/s^2 per m*s, per axis (2026-09-20). 0 = off, which is what every
        # flight through 0145 had: a PD loop only holds where its P term balances what pushes
        # back, so a thrust map anchored at a hover_throttle 7 % low (Frodo 0143-0145: 0.21
        # configured, 0.225 needed) sat 0.28-0.44 m below its reference for the whole course
        # and a 0.4-0.5 m/s2 forward push became a 0.4 m lateral standoff. The hover law's
        # integrators (alt_int, pos_int) absorb both within seconds; this is the same term with
        # the hover law's own sizing rule, ki = kx * omega / 8 (an integral time of 8/omega,
        # slow enough not to shape the response): kx 1.2 -> 0.16, kx_z 1.6 -> 0.25. Clamps in
        # m/s^2: the biases measured were 0.5-0.8 vertical and 0.5 horizontal.
        self.ki = np.array([0.0, 0.0, 0.0])        # 1/s^3; --course-ki-xy, --course-ki-z
        self.a_int_max = np.array([0.6, 0.6, 1.5])  # m/s^2 clamp on the integral, per axis
        self.tilt_max = math.radians(10.0)        # r1: 45 (65 in PARAMS); 15 for a day on 2026-09-21, back to the flown 10
        self.att_slew = math.radians(15.0)        # rad/s on the attitude demand (30 = the hover law's, for a day on 2026-09-21): a fix that moves
                                                  # the estimate 1 m moved the demand 12 deg in one tick (run 0078)
        self.catchup_v = 0.0                      # m/s, --course-catchup-v: 0 = off (the flown law). The position term kx*e_x asks for at most
                                                  # kv*catchup_v per axis, so a drone far from its reference closes at most catchup_v faster than
                                                  # the reference moves (without it the standing excess is kx*e_x_max/kv: 1.6 m/s at kx 4, kv 2.5)
        self.e_x_max = 1.0                        # m, clamp on |e_x|: a jump in the estimate asks for kx * 1 m, ~7 deg
        self.e_v_max = float("inf")               # m/s, clamp on |e_v|: a fix that jumps the velocity estimate asks
                                                  # for at most kv * this (start_sequence: 0.5, 2026-09-18)
        self.a_z_lim = float("inf")               # m/s^2, |vertical demand| on top of a_z_min/max (start_sequence: 1.5)
        self.a_z_min, self.a_z_max = -2.5 * G, 1.0 * G   # r1: same clamp on a_cmd_z (NED)
        # governor (r1: cruise 14, min 12, speed_rate 8, preview 25 m, lead 2.5 m)
        self.cruise = 1.5                         # m/s (the flown default since 2026-09-21; 1.0 before)
        self.v_min = 0.3                          # m/s floor unless stopping
        self.speed_rate = 0.5                     # m/s^2, rate limit on the commanded speed (gentle from rest)
        self.a_lat_max = 2.0                      # m/s^2, curvature cap (METHOD 6.3)
        self.a_stop = 1.0                         # m/s^2, deceleration into the end of the path
        self.curv_preview_m = 4.0                 # m ahead scanned for curvature
        self.max_lead = 0.5                       # m the reference may lead the drone (kx * lead = 0.6 m/s^2)
        self.lead_ramp_s = 1.5                    # r1: the lead ramps in over 1.5 s
        self.ff_acc_max = 10.0                    # m/s^2 clamp on a_d (r1)
        # yaw (r1: horizon 8 m, kyaw 0.6, clamp 30 deg/s)
        self.yaw_horizon_m = 3.0
        self.kyaw = 1.0                           # 1/s
        self.yaw_rate_max = math.radians(90.0)    # the cap on the reference's slew AND on the yaw-rate demand
                                                  # (45 until 2026-09-20 pm). There is NO angle limit on how far
                                                  # the nose may be asked to turn: yaw_follow_max (100 deg) was
                                                  # retired 2026-09-20 -- it pinned the target to the held heading
                                                  # and, testing the error against the quantity it froze, could
                                                  # never un-fire: 0134/0135 flew 11.7 s and 20 m with the nose
                                                  # stuck, backwards through gate 6 -- and is deleted now. A
                                                  # tangent with no azimuth (the vertical loops) is TangentYaw
                                                  # returning None, the only way a source holds the nose.
        self.yaw_mode = "tangent"                 # or "next_gate": the nose on the next opening (camera);
                                                  # or "handoff": the nose on the gate ahead until its PnP is lost,
                                                  # then slowly on the one after (note_fix feeds it);
                                                  # or "plan": the precomputed yaw trajectory (METHOD 6.7),
                                                  # set_yaw_plan() first
        self.k_yaw_ff = 0.0                       # feed-forward of the yaw REFERENCE's own rate into the rate
                                                  # demand. kyaw alone is a proportional chase, so the nose sits
                                                  # rate/kyaw behind a moving reference -- 30 deg at the plan's
                                                  # 30 deg/s, which would push a gate the plan says is in frame
                                                  # out of it exactly while turning. 0 keeps tangent/next_gate/
                                                  # handoff bit-identical to what has flown; yaw_mode="plan" wants
                                                  # 1.0, since the plan's rate is known and bounded in advance.
        self.yaw_gate_release_m = 2.0             # next_gate: back to the tangent this close to the opening
        self.yaw_handoff_s = 0.5                  # handoff: no accepted fix on the gate ahead this long -> turn
        self.yaw_handoff_rate = math.radians(45.0)  # handoff: the yaw reference's rate, rad/s (20 until 2026-09-20 pm,
                                                  # 60 for an hour that evening, 45 since; --course-yaw-dps). Bounded
                                                  # by yaw_rate_max above. With k_yaw_ff 0 the nose would trail a
                                                  # 45 deg/s reference by 45 deg (rate/kyaw), so handoff runs with
                                                  # the feed-forward on, as plan does
        self.yaw_handoff_within_m = 1.0           # handoff: only this close to that gate's plane (not a far dropout);
                                                  # 4 until 2026-09-19 (0098/0099 turned 3.8-4.1 m out)
        # attitude (r1: k_att 11, k_ff 0.6, ff_tau 0.06, no damping)
        self.k_att = 4.0                          # 1/s
        self.k_ff = 0.6
        self.ff_tau = 0.06                        # s
        self.k_damp = 0.15                        # on the measured body rate
        self.rate_max = math.radians(90.0)        # r1: 300
        self.ang_accel_max = math.radians(300.0)  # slew on the rate demand (hover law)
        self.rate_tau = 0.04                      # s, low-pass on the rate demand (hover law)
        # thrust
        self.cos_tilt_floor = 0.4                 # r1
        self.thrust_min, self.thrust_max = 0.3 * G, 1.8 * G   # m/s^2
        self.state_predict_s = 0.0                # propagate attitude by w*tau (r1: 57 ms de-lag)
        # --course-tilt-vector (2026-10-14): 0 the per-axis atan(a / g) decompose and the g tan(tilt)
        # horizontal clamp every flight has flown; 1 the attitude along the whole thrust vector
        # (kernels.tilt_from_accel_vector) and the horizontal clamp at (g - a_z) tan(tilt), the
        # vertical demand served first. Equal in level flight at small angles.
        self.tilt_vector = 0.0
        # --course-law (2026-10-14): which law flies COURSE, a name in aigp.registry.COURSE_LAW_NAMES
        # ("geometric", its old name, an alias of "pq1"). "pq1" is this module's GeometricTracker, the law
        # Gollum flew for 0185; "timed_line" (TimedLineTracker, below: the sim racing line, NOT flown) and
        # "ohio" (OhioTracker, below: NOT flown, pq1 with the terms named in `ohio_terms` switched on, a
        # superset of timed_line) read the fields after this one, which pq1 never does. A term that is off
        # ignores its numbers.
        self.law = "pq1"
        self.ohio_terms = ()                      # names from aigp.registry.OHIO_TERM_NAMES (--course-ohio-terms)
        self.ff_lead_s = 0.0                      # s: dead_time_lead, the horizontal feed-forward this far ahead (the dead time)
        self.ff_lead_thr_s = 0.0                  # s: dead_time_lead, the vertical feed-forward's (dead time and motor lag)
        self.att_lead_s = 0.0                     # s: angle_lag_lead, ANGLE's lag inverted (1 / level_gain)
        self.drag_dx = 0.0                        # 1/s: rotor_drag, D's body-x entry (Faessler et al. 2018)
        self.drag_dy = 0.0                        # 1/s: rotor_drag, D's body-y entry
        self.drag_kq = 0.0                        # 1/m: rotor_drag's quadratic -kq |v_bh| v_bh in the body's plane; timed_line's
                                                  # and command_drag's body-plane drag
        self.drag_dz = 0.0                        # 1/s: timed_line's and command_drag's drag along body z, -dz v_bz
        self.yaw_flat = 0.0                       # timed_line: 1 the heading's demand as the body-z rate through the attitude
        self.yaw_accel_max = float("nan")         # rad/s^2, body_yaw_rate / yaw_flat: the body-z demand's slew (nan: ang_accel_max)
        for k, v in kw.items():
            if not hasattr(self, k):
                raise TypeError(f"GeoGains has no field {k!r}")
            setattr(self, k, np.asarray(v, float) if isinstance(getattr(self, k), np.ndarray)
                    else tuple(v) if k == "ohio_terms" and not isinstance(v, str) else v)


@COURSE_LAWS.register("pq1", doc="the law Gollum flew for 0185 (PQ1 918bc24, bit for bit): a cruise or a timed "
                                  "speed along the spline, the feed-forward at the station, the tilt per axis")
class GeometricTracker(Controller):
    """The law (--course-law pq1, alias geometric). `step()` takes the estimate and returns body rates and
    thrust. Bit for bit the class PQ1 918bc24 flew for Gollum 0185 (tools/replay/course_law_against_pq1.py)."""

    def __init__(self, path, gains=None, progress=None):
        self.path = path
        self.g = gains or GeoGains()
        # course_progress.CourseProgress: the drone's station and the crossing count.
        # None only for a path that cannot build one (no gate table): then the
        # station is a plain windowed projection.
        self.progress = progress if progress is not None else (
            path.progress() if hasattr(path, "progress") else None)
        self.yaw_plan = None            # yaw_mode="plan": set_yaw_plan(yaw_plan.load())
        self.speed_table = None         # --course-speed-table: set_speed_table(s_race, v)
        # Built here, not in step(): an unknown --course-yaw name raises at
        # CONSTRUCTION, which the board does at PREFLIGHT, rather than being a
        # silent fall-through to the tangent on the first tick of COURSE.
        self.yaw_source = self._make_yaw_source()
        self.yaw_ref = yawmod.YawReference()
        self.reset(path.at(0.0)[0], 0.0)

    def _make_yaw_source(self, plan=None):
        g = self.g
        kw = {
            "tangent": dict(horizon_m=g.yaw_horizon_m),
            "next_gate": dict(horizon_m=g.yaw_horizon_m, release_m=g.yaw_gate_release_m),
            "handoff": dict(horizon_m=g.yaw_horizon_m, handoff_s=g.yaw_handoff_s,
                            within_m=g.yaw_handoff_within_m,
                            rate_dps=math.degrees(g.yaw_handoff_rate)),
        }.get(g.yaw_mode, {})
        if issubclass(YAW_SOURCES.get(g.yaw_mode), yawmod.PlanYaw):   # plan, plan_occl
            kw = dict(plan=plan)
        return YAW_SOURCES.build(g.yaw_mode, **kw)   # raises on an unknown name

    def set_yaw_plan(self, plan):
        """Install the precomputed yaw trajectory for yaw_mode="plan" (METHOD 6.7).

        Keyed on race-path arc length, so the plan does not slide along the course
        when the hover point differs from the one it was generated on. Refuses a
        plan that does not cover this path -- PlanYaw.validate is that check, and
        it is the only copy of it now.
        """
        self.yaw_plan = plan
        if isinstance(self.yaw_source, yawmod.PlanYaw):
            self.yaw_source = self._make_yaw_source(plan=plan)
        self.yaw_source.validate(self.path, self.progress)

    def set_speed_table(self, s_race, v):
        """--course-speed-table (2026-10-14, the sim racing line): the governor flies v(s) instead
        of cruise and the curvature cap. `s_race` is arc length from the RACE path's start (the
        path's own s less s_race0; negative on the approach from the hover point), increasing;
        v in m/s, finite and positive. Outside the table the end values hold."""
        s_race, v = np.asarray(s_race, float), np.asarray(v, float)
        if s_race.ndim != 1 or s_race.shape != v.shape or len(s_race) < 2:
            raise ValueError(f"speed table: {s_race.shape} stations against {v.shape} speeds (two or more, one each)")
        if not (np.all(np.isfinite(s_race)) and np.all(np.isfinite(v)) and np.all(np.diff(s_race) > 0) and np.all(v > 0)):
            raise ValueError("speed table: stations must increase and speeds be finite and positive")
        self.speed_table = (s_race + float(getattr(self.path, "s_race0", 0.0)), v)

    def reset(self, p, yaw, s=0.0):
        """Engage at progress s (the hover point is s = 0): the reference starts at the
        drone, the speed at zero, the yaw hold at the current heading; bumpless."""
        g = self.g
        self.s = float(s)
        self.s_prev = self.s
        self.v_cmd = 0.0
        self.t = 0.0
        self.yaw_ref.reset(float(yaw))
        self.yaw_source.reset()
        self.yaw_hold = self.yaw_ref.psi    # unwrapped accumulator; published wrapped
        self.att_ref_prev = None
        self.att_des = np.zeros(2)
        self.ff = np.zeros(2)
        self.w_cmd = np.zeros(3)
        self.done = False
        self.a_int = np.zeros(3)        # the integral term, world NED m/s^2 (seed_integral hands it the hover's)
        self._sat = np.zeros(3, bool)   # which axes the last tick's demand was clamped on: no integration there
        self.p_engage = np.asarray(p, float).copy()
        self.lead_scale = 0.0
        self.fix_t = {}                 # handoff: gate label -> tracker time of its last accepted fix

    def seed_integral(self, a_ne, a_z):
        """Start the integral term at what the hover law had already found in the seconds
        before the course (its pos_int, m/s^2 world NE, and alt_int, throttle -> m/s^2 through
        the thrust map), so the course starts trimmed instead of finding the same bias over
        again. Clamped like the running integral; a nan or None leaves that axis at zero."""
        g = self.g
        a = np.zeros(3)
        if a_ne is not None and np.all(np.isfinite(a_ne)):
            a[:2] = np.asarray(a_ne, float)[:2]
        if a_z is not None and np.isfinite(a_z):
            a[2] = float(a_z)
        self.a_int = np.clip(a, -g.a_int_max, g.a_int_max)
        self.yaw_gate = None            # handoff: the crossing the nose is on (an index)
        self.yaw_target = None          # plan: the opening LABEL the nose is on (not an index)
        _ = g

    def note_fix(self, label):
        """An accepted vision fix on the opening labelled `label` (the map's lap_gate, as
        map_fusion names it), now: what yaw_mode="handoff" watches. Call from the thread
        that calls step()."""
        self.fix_t[str(label)] = self.t

    def note_sighting(self, label, range_m):
        """An accepted RANGED fix on the opening labelled `label`: what the crossing
        counter needs to corroborate a pass. Call from the thread that calls step(),
        beside note_fix.

        Stamped with the tracker's own clock, like note_fix, because
        CourseProgress.advance and .record run on it too -- a mono() stamp here
        would make `blind_s` and `confidence` nonsense.

        Until 2026-09-20 nothing on the board called CourseProgress.note_sighting:
        vision_rx (the VQ2 sim client) was the only caller anywhere, so _try_cross
        returned at its first test on every real flight. `crossing` stayed 0 and
        `confidence` stayed 'dead_reckoned' in every recorded run, and
        "LAND (course complete)" meant the tracker had reached an arc length, not
        that it had flown the gates.
        """
        if self.progress is None or range_m is None:
            return
        r = float(range_m)
        if not math.isfinite(r):
            return
        o = self.progress.opening_of_label.get(str(label))
        if o is not None:
            self.progress.note_sighting(o, r, self.t)

    # ------------------------------------------------------------------ step ---
    # The flown law's tick in its four shared stages (2026-10-14: split out of one step() so the
    # timed_line and ohio laws below can share the governor, the march, the yaw and the rate shaping
    # without a copy; the arithmetic and its order are unchanged, which test_control_native's
    # bit-for-bit comparison against the untouched C++ is the proof of).
    def _enter(self, dt, p, v, roll, pitch, yaw, w_body):
        g = self.g
        dt = clamp(float(dt), 1e-3, 0.05)
        p = np.asarray(p, float)
        v = np.asarray(v, float)
        w = np.asarray(w_body, float)
        self.t += dt
        if g.state_predict_s > 0.0:                       # r1's de-lag, off by default
            roll += w[0] * g.state_predict_s
            pitch += w[1] * g.state_predict_s
            yaw += w[2] * g.state_predict_s
        return dt, p, v, w, roll, pitch, yaw

    def _govern(self, dt, p, v, advance_progress):
        """Steps 1 and 2: the commanded speed and the reference station. Returns
        (closest, rec, remaining, v_dot)."""
        g = self.g
        path = self.path
        # 1. governor: commanded speed from curvature ahead and distance to the end.
        #    The drone's station comes from CourseProgress (speed-advanced, bounded
        #    projection), the reference station marches ahead of it below.
        rec = None
        if self.progress is not None:
            if advance_progress:
                self.progress.advance(p, v, dt, self.t)
            closest = float(self.progress.s)
            rec = self.progress.record(self.t, flying=True)
        else:
            closest = path.project(p, hint=self.s)
        kappa = max(path.kappa_max(self.s, self.s + g.curv_preview_m), 1e-4)
        v_curv = math.sqrt(g.a_lat_max / kappa)
        remaining = max(path.s_end - self.s, 0.0)
        v_stop = math.sqrt(2.0 * g.a_stop * remaining)
        if self.speed_table is not None:
            # a timed line's own speed at the reference station, in place of cruise and the
            # curvature cap; the stop still brakes (--course-speed-table, 2026-10-14)
            target = min(float(np.interp(self.s, self.speed_table[0], self.speed_table[1])), v_stop)
        else:
            target = min(g.cruise, max(v_curv, g.v_min), v_stop)
        v_new = clamp(target, self.v_cmd - g.speed_rate * dt, self.v_cmd + g.speed_rate * dt)
        v_dot = (v_new - self.v_cmd) / dt
        self.v_cmd = v_new

        # 2. march: forward by the commanded speed, never past the lead, never backwards
        self.lead_scale = min(1.0, self.t / g.lead_ramp_s)
        s = self.s + self.v_cmd * dt
        s = min(s, closest + g.max_lead * self.lead_scale)
        s = max(s, self.s_prev)
        s = clamp(s, 0.0, path.length)
        self.s_prev = self.s
        self.s = s
        return closest, rec, remaining, v_dot

    def _yaw_step(self, closest, p, rec, dt):
        """Step 6: ask the source where the nose goes, then slew (aigp/traj/yaw.py). Returns
        d_yaw, the reference's step this tick.

        The four-way if/elif and the follow guard that latched 0134/0135 are gone.
        A source returns None for "no opinion" and the reference holds; that is the
        ONLY way a source can stop the nose, and it cannot latch because the
        decision never reads the held value."""
        g = self.g
        ctx = yawmod.YawCtx(path=self.path, s=self.s, closest=closest, p=p, progress=self.progress,
                            rec=rec, t=self.t, fix_t=self.fix_t)
        yaw_tgt = self.yaw_source.target(ctx)
        src_rate = self.yaw_source.rate_max
        yaw_rate = g.yaw_rate_max if src_rate is None else min(g.yaw_rate_max, src_rate)
        _, d_yaw = self.yaw_ref.step(yaw_tgt, yaw_rate, dt, hold=self.done)
        self.yaw_hold = self.yaw_ref.psi
        self.yaw_gate = self.yaw_source.yaw_gate
        self.yaw_target = self.yaw_source.yaw_target
        return d_yaw

    def _rates(self, dt, a_d, roll, pitch, yaw, w, roll_des, pitch_des, d_yaw):
        """Step 7: attitude -> body-rate demand. Feed-forward from the EXOGENOUS reference
        (a_d only, r1's OMEGA_D block), filtered; damping on the measured rate. In ANGLE only
        the yaw rate of it reaches the FC (guidance.cpp cascade_sticks)."""
        g = self.g
        cyh, syh = math.cos(self.yaw_hold), math.sin(self.yaw_hold)
        ref = np.array([math.atan2(-syh * a_d[0] + cyh * a_d[1], G),
                        -math.atan2(cyh * a_d[0] + syh * a_d[1], G)])
        if self.att_ref_prev is not None:
            raw = (ref - self.att_ref_prev) / dt
            self.ff += (dt / (g.ff_tau + dt)) * (raw - self.ff)
        self.att_ref_prev = ref
        w_raw = np.array([
            g.k_att * (roll_des - roll) + g.k_ff * self.ff[0] - g.k_damp * w[0],
            g.k_att * (pitch_des - pitch) + g.k_ff * self.ff[1] - g.k_damp * w[1],
            g.kyaw * wrap_pi(self.yaw_hold - yaw) + g.k_yaw_ff * d_yaw / dt - g.k_damp * w[2],
        ])
        lim = np.array([g.rate_max, g.rate_max, g.yaw_rate_max])
        self.w_cmd, w_raw = rate_shape(self.w_cmd, w_raw, dt, lim,
                                       g.ang_accel_max, g.rate_tau)
        return w_raw

    def _out(self, dt, thrust, w_raw, x_d, v_d, a_d, a_cmd, roll_des, pitch_des, d_yaw, e_x, p, x_c, closest,
             remaining, rec):
        return {
            "rates": self.w_cmd.copy(), "thrust": thrust, "rates_raw": w_raw,
            # The four-DOF reference as one object. Every field was already here as a
            # loose key; this is the same numbers with the contract attached, so a
            # consumer cannot take the position and miss that the heading goes with it.
            "ref": Reference(p=x_d, v=v_d, a=a_d, yaw=self.yaw_ref.yaw_ref,
                             yaw_rate=d_yaw / dt if dt > 0 else 0.0,
                             s=self.s, done=self.done),
            "s": self.s, "closest": closest, "v_cmd": self.v_cmd, "x_d": x_d, "v_d": v_d, "a_d": a_d,
            "a_cmd": a_cmd, "a_int": self.a_int.copy(), "att_des": np.array([roll_des, pitch_des]), "yaw_ref": self.yaw_ref.yaw_ref,
            "e_x": e_x, "cross_track": float(np.linalg.norm(p - x_c)), "done": self.done,
            "remaining": remaining, "yaw_gate": self.yaw_gate, "yaw_target": self.yaw_target,
            "crossing": rec["crossing"] if rec else -1, "lap": rec["lap"] if rec else -1,
            "finished": bool(rec["finished"]) if rec else False,
            "overshoot": rec["overshoot_m"] if rec else 0.0,
            "confidence": rec["confidence"] if rec else "none",
        }

    def step(self, dt, p, v, roll, pitch, yaw, w_body, advance_progress=True):
        """`advance_progress=False` when the caller advances CourseProgress itself
        (flight_client/main.py does, from its own loop)."""
        g = self.g
        path = self.path
        dt, p, v, w, roll, pitch, yaw = self._enter(dt, p, v, roll, pitch, yaw, w_body)
        closest, rec, remaining, v_dot = self._govern(dt, p, v, advance_progress)
        s = self.s

        # 3. reference: lead only along the track (SPLIT_AXIS), feed-forward from the path
        x_s, T_s, dT_s = path.at(s)
        x_c, T_c, _ = path.at(closest)
        x_d = x_c + T_c * float((x_s - x_c) @ T_c)
        v_d = T_c * self.v_cmd
        a_d = np.clip(self.v_cmd ** 2 * dT_s + v_dot * T_s, -g.ff_acc_max, g.ff_acc_max)
        if remaining <= 0.05 and self.v_cmd < 0.05:
            self.done = True
        if self.done:
            x_d, v_d, a_d = path.at(path.s_end)[0], np.zeros(3), np.zeros(3)

        # 4. outer loop, world NED
        e_x = x_d - p
        e_v = v_d - v
        ev_n = float(np.linalg.norm(e_v))
        if ev_n > g.e_v_max:
            e_v = e_v * (g.e_v_max / ev_n)
        e_n = float(np.linalg.norm(e_x))
        # the integral: not while the error is at its clamp (a jumped estimate, METHOD 6.5),
        # not on an axis whose demand was clamped last tick (windup), not once the path is done.
        # Horizontally only the CROSS-TRACK part of the error is integrated: the reference leads
        # the drone along the track by design (SPLIT_AXIS above), so an along-track integral
        # would wind up against the governor; a push shows up across the track.
        self._integrate(e_x, e_n, T_c, dt)
        p_term = g.kx * e_x * min(1.0, g.e_x_max / max(e_n, 1e-9))
        if g.catchup_v > 0.0:
            p_term = np.clip(p_term, -g.kv * g.catchup_v, g.kv * g.catchup_v)
        a_cmd = p_term + g.kv * e_v + a_d + self.a_int
        a_h = float(np.linalg.norm(a_cmd[:2]))
        a_z_lo, a_z_hi = max(g.a_z_min, -g.a_z_lim), min(g.a_z_max, g.a_z_lim)
        if g.tilt_vector:
            # the vertical first, then what the tilt limit leaves of the horizontal at that thrust
            sat_z = not a_z_lo < a_cmd[2] < a_z_hi
            a_cmd[2] = clamp(a_cmd[2], a_z_lo, a_z_hi)
            a_h_max = max(G - a_cmd[2], 0.0) * math.tan(g.tilt_max)
            if a_h > a_h_max:
                a_cmd[:2] *= a_h_max / a_h
            self._sat[:] = (a_h > a_h_max, a_h > a_h_max, sat_z)
        else:
            a_h_max = G * math.tan(g.tilt_max)
            if a_h > a_h_max:
                a_cmd[:2] *= a_h_max / a_h
            self._sat[:] = (a_h > a_h_max, a_h > a_h_max, not a_z_lo < a_cmd[2] < a_z_hi)
            a_cmd[2] = clamp(a_cmd[2], a_z_lo, a_z_hi)

        # 5. tilt decompose in the current yaw frame (FRD: +roll right wing down, +pitch nose up)
        if g.tilt_vector:
            roll_des, pitch_des = tilt_from_accel_vector(a_cmd, yaw, g.tilt_max)
        else:
            roll_des, pitch_des = tilt_from_accel(a_cmd, yaw, g.tilt_max)
        self.att_des = self.att_des + np.clip(np.array([roll_des, pitch_des]) - self.att_des,
                                              -g.att_slew * dt, g.att_slew * dt)
        roll_des, pitch_des = self.att_des

        # 6. yaw, 7. the rate demand
        d_yaw = self._yaw_step(closest, p, rec, dt)
        w_raw = self._rates(dt, a_d, roll, pitch, yaw, w, roll_des, pitch_des, d_yaw)

        # 8. collective thrust per unit mass, tilt-compensated
        cos_tilt = max(math.cos(roll) * math.cos(pitch), g.cos_tilt_floor)
        thrust = clamp(max(G - a_cmd[2], 0.0) / cos_tilt, g.thrust_min, g.thrust_max)
        return self._out(dt, thrust, w_raw, x_d, v_d, a_d, a_cmd, roll_des, pitch_des, d_yaw, e_x, p, x_c, closest,
                         remaining, rec)

    def _integrate(self, e_x, e_n, T_c, dt):
        """The integral term's growth (step 4): the cross-track and vertical error, not past the
        error clamp, not on an axis clamped last tick, not once done."""
        g = self.g
        if np.any(g.ki > 0) and e_n <= g.e_x_max and not self.done:
            t_h = T_c[:2] / max(float(np.linalg.norm(T_c[:2])), 1e-9)
            e_perp = e_x[:2] - float(e_x[:2] @ t_h) * t_h
            grow = g.ki * np.array([e_perp[0], e_perp[1], e_x[2]]) * dt
            grow[self._sat] = 0.0
            self.a_int = np.clip(self.a_int + grow, -g.a_int_max, g.a_int_max)


@COURSE_LAWS.register("timed_line", doc="the timed racing line: the feed-forward taken ahead by the loop's "
                                         "dead time, ANGLE's lag inverted on the line's attitude, the airframe's "
                                         "drag fed forward, the yaw through the attitude")
class TimedLineTracker(GeometricTracker):
    """--course-law timed_line (2026-10-14, the sim racing line; NOT flown). The flown law's
    governor, march, integral and rate shaping are shared (above); what differs:

      ahead     the feed-forward is the line's acceleration `ff_lead_s` AHEAD of the reference
                station (s + v ff_lead_s), the loop's dead time: the flown law asks for a bend's
                acceleration when the drone is at it, and the stick reaches the airframe that much
                later. The vertical, through the motors and not the attitude, at `ff_lead_thr_s`.
      drag      the thrust vector is a - g - D, D the airframe's drag at the line's velocity there,
                with the body along the vector itself (two fixed-point passes): -kq |v_bh| v_bh in
                the body's plane and -dz v_bz along body z (the stack's V5 vehicle model, the
                simulator plant's). drag_kq = drag_dz = 0: none.
      vector    the attitude along the whole thrust vector (kernels.tilt_from_accel_vector), the
                horizontal held to (g - a_z + drag) tan(tilt_max): the vertical is served first.
      ANGLE     Betaflight's ANGLE loop asks body rates k (target - attitude), k =
                angle_level_strength / 10, a first-order lag of 1 / k (0.16 s measured on the
                plant, 0.15-0.19 s on Frodo). The stick leads the line's own attitude by
                `att_lead_s` x the body rates it needs (p, q from the Euler rates and the heading's
                rate, ZYX), so the attitude arrives on time: the flown law's rate feed-forward
                (k_ff) never reaches the FC in ANGLE. 0: off.
      yaw       `yaw_flat` 1: the heading's demand (kyaw x its error + the reference's rate) made
                the BODY-z rate that turns the Euler heading at it, at this roll and pitch with the
                FC's own pitch rate: psi_dot = (q sin roll + r cos roll) / cos pitch, solved for r;
                slewed at `yaw_accel_max` (the airframe's yaw torque is the limit, not the gyro).
      thrust    the vector's vertical part over the measured tilt, as flown.

    With every field at its default (0, nan) the arithmetic is the flown law's with
    --course-tilt-vector 1, up to the order of the cone's clamp."""

    DT_LEAD = 0.05                        # s between the two feed-forward attitudes the lead's rate comes from
    LEAD_TILT_EXTRA = math.radians(5.0)   # the lead may ask this far past tilt_max (Gollum's level_limit is 55)
    YAW_COS_ROLL_FLOOR = 0.34             # cos 70 deg: r's 1 / cos(roll) stops growing past 70 deg of bank

    def _tab(self, x):
        g = self.g
        return min(float(np.interp(x, self.speed_table[0], self.speed_table[1])),
                   math.sqrt(2.0 * g.a_stop * max(self.path.s_end - x, 0.0)))

    def _ff_at(self, s, v_dot, lead):
        """(a, v): the line's acceleration and velocity (NED) `lead` seconds ahead of station s. The
        speed there from the table (or the commanded speed without one), within what the governor's
        rate limit allows in `lead`; its along-track change v dv/ds from the table (0.25 m either side)."""
        g = self.g
        path = self.path
        if lead > 0.0:
            s_l = min(s + self.v_cmd * lead, path.length)
        else:
            s_l = s
        v_l, vd_l = self.v_cmd, v_dot
        if self.speed_table is not None and lead > 0.0:
            h = 0.25
            v_l = clamp(self._tab(s_l), self.v_cmd - g.speed_rate * lead, self.v_cmd + g.speed_rate * lead)
            vd_l = clamp((self._tab(s_l + h) ** 2 - self._tab(max(s_l - h, 0.0)) ** 2) / (4.0 * h),
                         -g.speed_rate, g.speed_rate)
        _, T, dT = path.at(s_l)
        v2 = v_l ** 2
        a = np.array([clamp(v2 * dT[i] + vd_l * T[i], -g.ff_acc_max, g.ff_acc_max) for i in range(3)])
        return a, np.array([T[0] * v_l, T[1] * v_l, T[2] * v_l])

    def _thrust_vector(self, a, v, yaw):
        """a - g - D (NED): the thrust's specific force for acceleration a at velocity v, the drag
        with the body along the vector itself at heading yaw (two passes); no drag model: a - g."""
        g = self.g
        f = [a[0], a[1], a[2] - G]
        if g.drag_kq > 0.0 or g.drag_dz > 0.0:
            dr = [0.0, 0.0, 0.0]
            for _ in range(2):
                dr = self._drag(v, [f[0] - dr[0], f[1] - dr[1], f[2] - dr[2]], yaw)
            f = [f[0] - dr[0], f[1] - dr[1], f[2] - dr[2]]
        return f

    def _drag(self, v, f, yaw):
        """The plant's drag (specific force, NED) at velocity v, the body z along -f, heading yaw."""
        g = self.g
        roll, pitch = tilt_from_accel_vector((f[0], f[1], G + f[2]), yaw, math.pi / 2.0)
        cr, sr, cp, sp = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch)
        cy, sy = math.cos(yaw), math.sin(yaw)
        # body FRD -> NED, ZYX; its columns are the body axes
        R = ((cp * cy, sr * sp * cy - cr * sy, cr * sp * cy + sr * sy),
             (cp * sy, sr * sp * sy + cr * cy, cr * sp * sy - sr * cy),
             (-sp, sr * cp, cr * cp))
        vb = [R[0][j] * v[0] + R[1][j] * v[1] + R[2][j] * v[2] for j in range(3)]
        sh = math.hypot(vb[0], vb[1])
        db = (-g.drag_kq * sh * vb[0], -g.drag_kq * sh * vb[1], -g.drag_dz * vb[2])
        return [R[i][0] * db[0] + R[i][1] * db[1] + R[i][2] * db[2] for i in range(3)]

    def _rates(self, dt, a_d, roll, pitch, yaw, w, roll_des, pitch_des, d_yaw):
        """Step 7 with the yaw row through the attitude (yaw_flat 1); yaw_flat 0 is the flown row."""
        g = self.g
        if not g.yaw_flat:
            return GeometricTracker._rates(self, dt, a_d, roll, pitch, yaw, w, roll_des, pitch_des, d_yaw)
        cyh, syh = math.cos(self.yaw_hold), math.sin(self.yaw_hold)
        ref = np.array([math.atan2(-syh * a_d[0] + cyh * a_d[1], G),
                        -math.atan2(cyh * a_d[0] + syh * a_d[1], G)])
        if self.att_ref_prev is not None:
            raw = (ref - self.att_ref_prev) / dt
            self.ff += (dt / (g.ff_tau + dt)) * (raw - self.ff)
        self.att_ref_prev = ref
        psi_dot = g.kyaw * wrap_pi(self.yaw_hold - yaw) + g.k_yaw_ff * d_yaw / dt
        r = (psi_dot * math.cos(pitch) - w[1] * math.sin(roll)) / max(math.cos(roll), self.YAW_COS_ROLL_FLOOR)
        w_raw = np.array([
            g.k_att * (roll_des - roll) + g.k_ff * self.ff[0] - g.k_damp * w[0],
            g.k_att * (pitch_des - pitch) + g.k_ff * self.ff[1] - g.k_damp * w[1],
            r,
        ])
        az = g.ang_accel_max if not math.isfinite(g.yaw_accel_max) else g.yaw_accel_max
        lim = np.array([g.rate_max, g.rate_max, g.yaw_rate_max])
        self.w_cmd, w_raw = rate_shape(self.w_cmd, w_raw, dt, lim, np.array([g.ang_accel_max, g.ang_accel_max, az]),
                                       g.rate_tau)
        return w_raw

    def step(self, dt, p, v, roll, pitch, yaw, w_body, advance_progress=True):
        g = self.g
        path = self.path
        dt, p, v, w, roll, pitch, yaw = self._enter(dt, p, v, roll, pitch, yaw, w_body)
        closest, rec, remaining, v_dot = self._govern(dt, p, v, advance_progress)
        s = self.s
        # 6 first: the heading reference's rate is part of the attitude's lead below
        d_yaw = self._yaw_step(closest, p, rec, dt)
        psi_dot = d_yaw / dt

        # 3. the reference: the station's for the feedback, the line ahead for the feed-forward
        x_s, T_s, dT_s = path.at(s)
        x_c, T_c, _ = path.at(closest)
        x_d = x_c + T_c * float((x_s - x_c) @ T_c)
        v_d = T_c * self.v_cmd
        a_d = np.clip(self.v_cmd ** 2 * dT_s + v_dot * T_s, -g.ff_acc_max, g.ff_acc_max)
        a_h, v_ff = self._ff_at(s, v_dot, g.ff_lead_s)
        a_v, _ = self._ff_at(s, v_dot, g.ff_lead_thr_s)
        a_ff = np.array([a_h[0], a_h[1], a_v[2]])
        if remaining <= 0.05 and self.v_cmd < 0.05:
            self.done = True
        if self.done:
            x_d, v_d, a_d = path.at(path.s_end)[0], np.zeros(3), np.zeros(3)
            a_ff, v_ff = np.zeros(3), np.zeros(3)

        # 4. the outer loop, world NED, as flown, on the feed-forward ahead
        e_x = x_d - p
        e_v = v_d - v
        ev_n = float(np.linalg.norm(e_v))
        if ev_n > g.e_v_max:
            e_v = e_v * (g.e_v_max / ev_n)
        e_n = float(np.linalg.norm(e_x))
        self._integrate(e_x, e_n, T_c, dt)
        a_cmd = g.kx * e_x * min(1.0, g.e_x_max / max(e_n, 1e-9)) + g.kv * e_v + a_ff + self.a_int
        a_z_lo, a_z_hi = max(g.a_z_min, -g.a_z_lim), min(g.a_z_max, g.a_z_lim)
        sat_z = not a_z_lo < a_cmd[2] < a_z_hi
        a_cmd[2] = clamp(a_cmd[2], a_z_lo, a_z_hi)
        # the thrust vector, the drag counted; the vertical first, then the cone the tilt leaves
        f = self._thrust_vector(a_cmd, v_ff, yaw)
        up = max(-f[2], 0.0)
        a_hn = math.hypot(f[0], f[1])
        a_h_max = up * math.tan(g.tilt_max)
        sat_h = a_hn > a_h_max
        if sat_h:
            k = a_h_max / a_hn
            f = [f[0] * k, f[1] * k, f[2]]
        self._sat[:] = (sat_h, sat_h, sat_z)
        a_cmd = np.array([f[0], f[1], G - up])        # what the vector asks of the airframe, drag aside

        # 5. the attitude along the vector, and ANGLE's lag inverted on the line's own attitude
        roll_des, pitch_des = tilt_from_accel_vector(a_cmd, yaw, g.tilt_max)
        if g.att_lead_s > 0.0 and not self.done:
            ph = []
            for lead in (g.ff_lead_s, g.ff_lead_s + self.DT_LEAD):
                a_l, v_l = self._ff_at(s, v_dot, lead)
                f_l = self._thrust_vector(a_l, v_l, yaw + psi_dot * lead)
                ph.append(tilt_from_accel_vector((f_l[0], f_l[1], G + f_l[2]), yaw + psi_dot * lead, math.pi / 2.0))
            (r1, p1), (r2, p2) = ph
            rd, pd = (r2 - r1) / self.DT_LEAD, (p2 - p1) / self.DT_LEAD
            wp = rd - psi_dot * math.sin(p1)
            wq = pd * math.cos(r1) + psi_dot * math.sin(r1) * math.cos(p1)
            cap = g.tilt_max + self.LEAD_TILT_EXTRA
            roll_des = clamp(roll_des + g.att_lead_s * wp, -cap, cap)
            pitch_des = clamp(pitch_des + g.att_lead_s * wq, -cap, cap)
        self.att_des = self.att_des + np.clip(np.array([roll_des, pitch_des]) - self.att_des,
                                              -g.att_slew * dt, g.att_slew * dt)
        roll_des, pitch_des = self.att_des

        # 7. the rate demand (in ANGLE the yaw rate only reaches the FC)
        w_raw = self._rates(dt, a_d, roll, pitch, yaw, w, roll_des, pitch_des, d_yaw)

        # 8. the thrust: the vector's vertical over the measured tilt
        cos_tilt = max(math.cos(roll) * math.cos(pitch), g.cos_tilt_floor)
        thrust = clamp(up / cos_tilt, g.thrust_min, g.thrust_max)
        return self._out(dt, thrust, w_raw, x_d, v_d, a_ff, a_cmd, roll_des, pitch_des, d_yaw, e_x, p, x_c, closest,
                         remaining, rec)


@COURSE_LAWS.register("ohio", doc="pq1 with named terms switched on one by one (--course-ohio-terms): the thrust "
                                  "vector, the rotor drag, the throttle curve, the dead-time and ANGLE-lag leads, the "
                                  "body yaw rate, timed_line's own pieces, and what the tilt cap acts on")
class OhioTracker(TimedLineTracker):
    """--course-law ohio (2026-10-14; NOT flown): Gollum's law (pq1, GeometricTracker above) with the
    documented modifications only, each a named term of aigp.registry.OHIO_TERM_NAMES switched on in
    GeoGains.ohio_terms (--course-ohio-terms). A term that is off is pq1's arithmetic, in pq1's order: with
    none on, this IS pq1, bit for bit; with the set `timed_line` and timed_line's numbers it IS timed_line,
    bit for bit (tools/sim_racing/test_ohio_law.py). Its step starts from pq1's; timed_line's code
    (TimedLineTracker above: _tab, _ff_at, _thrust_vector, _drag) is called, not copied.

      thrust_vector   the attitude along the whole thrust vector f = a - g e3 (Lee, Leok and McClamroch,
                      CDC 2010; Mellinger and Kumar, ICRA 2011): the desired body z along -f, the tilt cap on
                      the VECTOR's angle (|f_h| <= (g - a_z) tan tilt_max, the vertical served first) rather
                      than on each axis against g (= pq1's --course-tilt-vector 1 branch). The attitude is
                      handed to the FC in Betaflight 4.4.3 ANGLE's own convention, ZYX Euler roll and pitch
                      (imu.c imuUpdateEulerAngles: roll = atan2(R21, R22), pitch = asin(-R20); pid.c pidLevel
                      compares the stick's angle with exactly those; the simulator's QuadPlant::fc and rpy()
                      the same), which kernels.tilt_from_accel_vector is. The collective is pq1's (g - a_z) /
                      (cos roll cos pitch) on the measured tilt, which is |f| at the attitude asked for. Off:
                      atan(a / g) per axis, the horizontal clamped at g tan(tilt).
      rotor_drag      the rotor drag fed forward in the form of Faessler, Franchi and Scaramuzza (RA-L 3(2)
                      620-626, 2018, eq. 31: a_des = a_fb + a_ref - a_rd + g z_W): a_rd = -R D R^T v with
                      D = diag(dx, dy, 0) (horizontal only), v the REFERENCE velocity and R the reference
                      attitude (the body along a - g e3 - a_rd itself at the heading, two fixed-point passes);
                      drag_dx, drag_dy 1/s, from the fitted plant; with them the airframe's quadratic drag in
                      the same plane, -drag_kq |v_bh| v_bh (1/m; the simulator plant's nominal form,
                      quad_plant.cpp kl + kq |v_h|). Added to the demand before the clamps. Off: no drag
                      anywhere, as flown.
      throttle_curve  the guidance's thrust -> stick map made the inverse of the FC's own throttle path
                      (Betaflight 4.4.3: min_check, the thr_mid / thr_expo curve, thrust_linear, the motor
                      range with dynamic idle; read from the FC dump; aigp.control.fc_throttle, each step's
                      source line there) and the motor's thrust law, anchored at the measured hover with the
                      voltage through the hover throttle; the law itself does not read it. Off: the map flown.
      dead_time_lead  the feed-forward is the reference's acceleration `ff_lead_s` AHEAD of the station (s +
                      v ff_lead_s), the vertical at `ff_lead_thr_s` (timed_line's _ff_at). Off: at the station.
      angle_lag_lead  Betaflight ANGLE asks body rates level_gain x (target - attitude), a first-order lag of
                      1 / level_gain; the stick leads the reference's own attitude by att_lead_s x the body
                      rates it needs (two reference attitudes DT_LEAD apart, ZYX), capped LEAD_TILT_EXTRA past
                      tilt_max per axis (timed_line's). The reference attitude is made the way this tick's
                      attitude is (the vector or per axis, with the drag when one is on). Off: no lead.
      body_yaw_rate   the heading's demand (kyaw x its error + the reference's rate) made the BODY-z rate that
                      turns the Euler heading at the attitude flown, r = (psi_dot cos pitch - q sin roll) /
                      cos roll (cos roll floored at cos 70 deg), the damping on the measured rate kept; slewed at
                      yaw_accel_max (nan: the shared ang_accel_max, as flown). Off: psi_dot sent as r, as flown.
      command_drag    timed_line's drag, as it does it: the plant's model (-drag_kq |v_bh| v_bh in the body's
                      plane, -drag_dz v_bz along body z) at the reference velocity, the body along the WHOLE
                      command's vector after the vertical clamp (timed_line's _thrust_vector), so the cone is
                      what the vertical with its drag leaves. Needs thrust_vector; not with rotor_drag.
      vector_collective  timed_line's vector arithmetic: the cone and the collective from the vector's own
                      vertical up = -f_z, the demand's vertical recorded as g - up, the horizontal norm by
                      hypot, the lead attitudes from (f_x, f_y, g + f_z). The physics of pq1's (g - a_z) / cos;
                      it differs from it by rounding only. Needs thrust_vector.
      no_yaw_damping  timed_line's body-z row: r without pq1's -k_damp w_z. Needs body_yaw_rate.
      yaw_reference_first  timed_line's order: the heading reference steps right after the governor, before step 3 makes
                      the reference (where `done` is set). angle_lag_lead needs this order anyway; off = pq1's order.
      clamp_feedback_only  what the tilt cap acts on. Off (pq1's): the cap scales the whole horizontal demand,
                      feed-forward and feedback alike. On: the feed-forward (the reference's acceleration, with
                      its rotor drag) passes whole and only the feedback (kx e_x + kv e_v + the integral) is
                      scaled, by the largest k in [0, 1] that keeps |ff_h + k fb_h| inside the cap; a
                      feed-forward over the cap by itself is scaled to it, with no feedback. Neither Mellinger
                      and Kumar (2011, F_des = -Kp e_p - Kv e_v + m g z_W + m r''_T) nor Faessler et al. (2018,
                      eq. 31) caps anything: the reference is planned feasible (Mellinger and Kumar enforce the
                      input limits in the trajectory's QP and its temporal scaling), which a cap on the feedback
                      alone keeps. Not with command_drag or vector_collective.

    Order: pq1's, except that the yaw reference steps first, right after the governor, when the ANGLE lead
    needs this tick's heading rate -- where timed_line steps it. It reads `done`, which the reference step
    updates, so on the one tick the course ends the heading reference holds one tick longer than pq1's."""

    # DT_LEAD, LEAD_TILT_EXTRA, YAW_COS_ROLL_FLOOR: timed_line's (TimedLineTracker)

    def __init__(self, path, gains=None, progress=None):
        g = gains or GeoGains()
        terms = g.ohio_terms
        if isinstance(terms, str):
            terms = ohio_terms_of(terms)
        bad = [t for t in terms if t not in OHIO_TERM_NAMES]
        if bad:
            raise ValueError(f"unknown ohio term(s) {', '.join(map(str, bad))}; known: {', '.join(OHIO_TERM_NAMES)}")
        why = ohio_term_conflict(terms)
        if why:
            raise ValueError(why)
        on = frozenset(terms)
        need = {"rotor_drag": ("drag_dx", "drag_dy", "drag_kq"), "dead_time_lead": ("ff_lead_s", "ff_lead_thr_s"),
                "angle_lag_lead": ("att_lead_s",), "command_drag": ("drag_kq", "drag_dz")}
        for term, fields in need.items():
            vals = [float(getattr(g, f)) for f in fields]
            if any(not (x >= 0.0 and math.isfinite(x)) for x in vals):
                raise ValueError(f"ohio: {', '.join(fields)} must be finite and >= 0, got {vals}")
            if term in on and not any(x > 0.0 for x in vals):
                raise ValueError(f"ohio term {term} is on with {' and '.join(fields)} 0: its coefficients come "
                                 "from the fitted plant (runs/archive/ohio_full.yaml), none is assumed")
        if g.tilt_vector:
            raise ValueError("ohio: --course-tilt-vector is pq1's; ohio's thrust vector is its term thrust_vector")
        if g.yaw_flat:
            raise ValueError("ohio: --course-yaw-flat is timed_line's; ohio's are the terms body_yaw_rate and no_yaw_damping")
        self.terms = tuple(t for t in OHIO_TERM_NAMES if t in on)
        self._on_vec, self._on_drag, self._on_lead = "thrust_vector" in on, "rotor_drag" in on, "dead_time_lead" in on
        self._on_alead, self._on_byaw = "angle_lag_lead" in on, "body_yaw_rate" in on
        self._on_cdrag, self._on_vcol = "command_drag" in on, "vector_collective" in on
        self._yaw_damp, self._on_fbclamp = "no_yaw_damping" not in on, "clamp_feedback_only" in on
        self._on_yfirst = "yaw_reference_first" in on or "angle_lag_lead" in on
        GeometricTracker.__init__(self, path, g, progress)

    def _rotor_drag(self, v, f, yaw):
        """rotor_drag's drag at velocity v (NED), the body z along -f at heading yaw (ZYX): the body-frame law of
        Faessler, Franchi and Scaramuzza (2018), -D v_b with D = diag(dx, dy, 0) (horizontal only), and the
        quadratic -kq |v_bh| v_bh in the same plane. The specific force, NED. (timed_line's _drag, the plant's
        model with its body-z term, is command_drag's.)"""
        g = self.g
        roll, pitch = tilt_from_accel_vector((f[0], f[1], G + f[2]), yaw, math.pi / 2.0)
        cr, sr, cp, sp = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch)
        cy, sy = math.cos(yaw), math.sin(yaw)
        # body FRD -> NED, ZYX; its columns are the body axes
        R = ((cp * cy, sr * sp * cy - cr * sy, cr * sp * cy + sr * sy),
             (cp * sy, sr * sp * sy + cr * cy, cr * sp * sy - sr * cy),
             (-sp, sr * cp, cr * cp))
        vb = [R[0][j] * v[0] + R[1][j] * v[1] + R[2][j] * v[2] for j in range(3)]
        sh = math.hypot(vb[0], vb[1])
        db = (-(g.drag_dx + g.drag_kq * sh) * vb[0], -(g.drag_dy + g.drag_kq * sh) * vb[1], 0.0)
        return [R[i][0] * db[0] + R[i][1] * db[1] + R[i][2] * db[2] for i in range(3)]

    def _drag_comp(self, a, v, yaw):
        """-a_rd: what the thrust vector adds to cancel the rotor drag of the reference (acceleration a,
        velocity v) at heading yaw, the reference attitude along a - g e3 - a_rd itself (two fixed-point
        passes, as timed_line's _thrust_vector). NED, m/s^2."""
        f = [a[0], a[1], a[2] - G]
        dr = [0.0, 0.0, 0.0]
        for _ in range(2):
            dr = self._rotor_drag(v, [f[0] - dr[0], f[1] - dr[1], f[2] - dr[2]], yaw)
        return np.array([-dr[0], -dr[1], -dr[2]])

    def _vector_f(self, a, v, yaw):
        """f = a - g e3 (- D): timed_line's _thrust_vector with its drag (the plant's model on the body along f)
        when command_drag is on, and none otherwise (the drag_kq a rotor_drag run carries is not this one's)."""
        if self._on_cdrag:
            return TimedLineTracker._thrust_vector(self, a, v, yaw)
        return [a[0], a[1], a[2] - G]

    def _ref_att(self, s, v_dot, lead, yaw_l):
        """(roll, pitch) of the reference `lead` s ahead, made the way this tick's attitude is: its
        acceleration with the drag of whichever drag term is on, decomposed at heading yaw_l along the vector
        (thrust_vector; from f itself with vector_collective, as timed_line) or per axis; no tilt cap
        (timed_line's lead attitudes)."""
        a_l, v_l = self._ff_at(s, v_dot, lead)
        if self._on_vcol:
            f_l = self._vector_f(a_l, v_l, yaw_l)
            return tilt_from_accel_vector((f_l[0], f_l[1], G + f_l[2]), yaw_l, math.pi / 2.0)
        if self._on_cdrag:
            f_l = self._vector_f(a_l, v_l, yaw_l)
            a_l = np.array([f_l[0], f_l[1], f_l[2] + G])
        elif self._on_drag:
            a_l = a_l + self._drag_comp(a_l, v_l, yaw_l)
        if self._on_vec:
            return tilt_from_accel_vector(a_l, yaw_l, math.pi / 2.0)
        return tilt_from_accel(a_l, yaw_l, math.pi / 2.0)

    def _rates_body_yaw(self, dt, a_d, roll, pitch, yaw, w, roll_des, pitch_des, d_yaw):
        """Step 7 with the yaw row as the body-z rate through the attitude (body_yaw_rate), pq1's damping on
        the measured rate kept unless no_yaw_damping (timed_line's row); the roll and pitch rows, the
        feed-forward filter and the damping are pq1's."""
        g = self.g
        cyh, syh = math.cos(self.yaw_hold), math.sin(self.yaw_hold)
        ref = np.array([math.atan2(-syh * a_d[0] + cyh * a_d[1], G),
                        -math.atan2(cyh * a_d[0] + syh * a_d[1], G)])
        if self.att_ref_prev is not None:
            raw = (ref - self.att_ref_prev) / dt
            self.ff += (dt / (g.ff_tau + dt)) * (raw - self.ff)
        self.att_ref_prev = ref
        psi_dot = g.kyaw * wrap_pi(self.yaw_hold - yaw) + g.k_yaw_ff * d_yaw / dt
        r = (psi_dot * math.cos(pitch) - w[1] * math.sin(roll)) / max(math.cos(roll), self.YAW_COS_ROLL_FLOOR)
        w_raw = np.array([
            g.k_att * (roll_des - roll) + g.k_ff * self.ff[0] - g.k_damp * w[0],
            g.k_att * (pitch_des - pitch) + g.k_ff * self.ff[1] - g.k_damp * w[1],
            r - g.k_damp * w[2] if self._yaw_damp else r,
        ])
        az = g.ang_accel_max if not math.isfinite(g.yaw_accel_max) else g.yaw_accel_max
        lim = np.array([g.rate_max, g.rate_max, g.yaw_rate_max])
        self.w_cmd, w_raw = rate_shape(self.w_cmd, w_raw, dt, lim, np.array([g.ang_accel_max, g.ang_accel_max, az]),
                                       g.rate_tau)
        return w_raw

    @staticmethod
    def _feedback_room(ff, fb, cap):
        """clamp_feedback_only: (ff', k) -- the feed-forward kept whole and the largest k in [0, 1] with
        |ff + k fb| <= cap (2-vectors); a feed-forward over the cap by itself scaled to it, k = 0."""
        fn = math.hypot(ff[0], ff[1])
        if fn >= cap:
            s = cap / fn if fn > 0.0 else 0.0
            return (ff[0] * s, ff[1] * s), 0.0
        bb = fb[0] * fb[0] + fb[1] * fb[1]
        tn = math.hypot(ff[0] + fb[0], ff[1] + fb[1])
        if tn <= cap or bb <= 0.0:
            return (ff[0], ff[1]), 1.0
        fbd = ff[0] * fb[0] + ff[1] * fb[1]
        k = (-fbd + math.sqrt(max(fbd * fbd - bb * (fn * fn - cap * cap), 0.0))) / bb
        return (ff[0], ff[1]), min(max(k, 0.0), 1.0)

    def step(self, dt, p, v, roll, pitch, yaw, w_body, advance_progress=True):
        g = self.g
        path = self.path
        dt, p, v, w, roll, pitch, yaw = self._enter(dt, p, v, roll, pitch, yaw, w_body)
        closest, rec, remaining, v_dot = self._govern(dt, p, v, advance_progress)
        s = self.s
        # 6 first when the ANGLE lead needs this tick's heading rate, where timed_line has it: before step 3
        # updates `done`, which the yaw reference reads (on the tick the course ends it holds one tick longer)
        d_yaw = self._yaw_step(closest, p, rec, dt) if self._on_yfirst else None

        # 3. reference: lead only along the track (SPLIT_AXIS), feed-forward from the path (pq1's), and
        #    with dead_time_lead the feed-forward ahead
        x_s, T_s, dT_s = path.at(s)
        x_c, T_c, _ = path.at(closest)
        x_d = x_c + T_c * float((x_s - x_c) @ T_c)
        v_d = T_c * self.v_cmd
        a_d = np.clip(self.v_cmd ** 2 * dT_s + v_dot * T_s, -g.ff_acc_max, g.ff_acc_max)
        lead_h = g.ff_lead_s if self._on_lead else 0.0
        if self._on_lead:
            a_h, v_ff = self._ff_at(s, v_dot, lead_h)
            a_v, _ = self._ff_at(s, v_dot, g.ff_lead_thr_s)
            a_ff = np.array([a_h[0], a_h[1], a_v[2]])
        else:
            a_ff = a_d
            v_ff = np.array([T_s[0] * self.v_cmd, T_s[1] * self.v_cmd, T_s[2] * self.v_cmd])
        if remaining <= 0.05 and self.v_cmd < 0.05:
            self.done = True
        if self.done:
            x_d, v_d, a_d = path.at(path.s_end)[0], np.zeros(3), np.zeros(3)
            a_ff, v_ff = a_d, np.zeros(3)

        # 4. outer loop, world NED (pq1's), on the feed-forward, the drag cancelled
        e_x = x_d - p
        e_v = v_d - v
        ev_n = float(np.linalg.norm(e_v))
        if ev_n > g.e_v_max:
            e_v = e_v * (g.e_v_max / ev_n)
        e_n = float(np.linalg.norm(e_x))
        self._integrate(e_x, e_n, T_c, dt)
        a_cmd = g.kx * e_x * min(1.0, g.e_x_max / max(e_n, 1e-9)) + g.kv * e_v + a_ff + self.a_int
        c = self._drag_comp(a_ff, v_ff, yaw) if self._on_drag and not self.done else None
        if c is not None:
            a_cmd = a_cmd + c
        fb = ff = None
        if self._on_fbclamp:
            # the feedback and the feed-forward apart as well, for the cap to act on the feedback alone (a_cmd
            # itself is pq1's sum, so a tick the cap does not bind is the term-off tick, bit for bit)
            fb = g.kx * e_x * min(1.0, g.e_x_max / max(e_n, 1e-9)) + g.kv * e_v + self.a_int
            ff = a_ff if c is None else a_ff + c
        a_z_lo, a_z_hi = max(g.a_z_min, -g.a_z_lim), min(g.a_z_max, g.a_z_lim)
        up = None                        # vector_collective: the thrust vector's own vertical
        if self._on_vec:
            # the vertical first, then what the tilt limit leaves of the horizontal at that thrust: the cap
            # on the thrust vector's angle
            sat_z = not a_z_lo < a_cmd[2] < a_z_hi
            a_cmd[2] = clamp(a_cmd[2], a_z_lo, a_z_hi)
            if self._on_cdrag or self._on_vcol:
                # timed_line's thrust vector f = a - g e3 - D (D with command_drag: the plant's drag on this body)
                f = self._vector_f(a_cmd, v_ff, yaw)
                if not self._on_vcol:
                    a_cmd = np.array([f[0], f[1], f[2] + G])
            if self._on_vcol:
                up = max(-f[2], 0.0)
                a_hn = math.hypot(f[0], f[1])
                a_h_max = up * math.tan(g.tilt_max)
                sat_h = a_hn > a_h_max
                if sat_h:
                    k = a_h_max / a_hn
                    f = [f[0] * k, f[1] * k, f[2]]
                self._sat[:] = (sat_h, sat_h, sat_z)
                a_cmd = np.array([f[0], f[1], G - up])
            else:
                a_h_max = max(G - a_cmd[2], 0.0) * math.tan(g.tilt_max)
                sat_h = self._cap(a_cmd, a_h_max, fb, ff)
                self._sat[:] = (sat_h, sat_h, sat_z)
        else:
            a_h_max = G * math.tan(g.tilt_max)
            sat_h = self._cap(a_cmd, a_h_max, fb, ff)
            self._sat[:] = (sat_h, sat_h, not a_z_lo < a_cmd[2] < a_z_hi)
            a_cmd[2] = clamp(a_cmd[2], a_z_lo, a_z_hi)

        # 5. the attitude (FRD: +roll right wing down, +pitch nose up): along the vector in ANGLE's ZYX, or
        #    per axis; then ANGLE's lag inverted on the reference's own attitude
        if self._on_vec:
            roll_des, pitch_des = tilt_from_accel_vector(a_cmd, yaw, g.tilt_max)
        else:
            roll_des, pitch_des = tilt_from_accel(a_cmd, yaw, g.tilt_max)
        if self._on_alead and not self.done:
            psi_dot = d_yaw / dt
            ph = [self._ref_att(s, v_dot, L, yaw + psi_dot * L) for L in (lead_h, lead_h + self.DT_LEAD)]
            (r1, p1), (r2, p2) = ph
            rd, pd = (r2 - r1) / self.DT_LEAD, (p2 - p1) / self.DT_LEAD
            wp = rd - psi_dot * math.sin(p1)
            wq = pd * math.cos(r1) + psi_dot * math.sin(r1) * math.cos(p1)
            cap = g.tilt_max + self.LEAD_TILT_EXTRA
            roll_des = clamp(roll_des + g.att_lead_s * wp, -cap, cap)
            pitch_des = clamp(pitch_des + g.att_lead_s * wq, -cap, cap)
        self.att_des = self.att_des + np.clip(np.array([roll_des, pitch_des]) - self.att_des,
                                              -g.att_slew * dt, g.att_slew * dt)
        roll_des, pitch_des = self.att_des

        # 6. (pq1's place), 7. the rate demand (in ANGLE the yaw rate only reaches the FC)
        if d_yaw is None:
            d_yaw = self._yaw_step(closest, p, rec, dt)
        if self._on_byaw:
            w_raw = self._rates_body_yaw(dt, a_d, roll, pitch, yaw, w, roll_des, pitch_des, d_yaw)
        else:
            w_raw = GeometricTracker._rates(self, dt, a_d, roll, pitch, yaw, w, roll_des, pitch_des, d_yaw)

        # 8. the collective, pq1's and timed_line's: the vector's vertical over the MEASURED tilt -- |f| once
        #    the attitude is the one asked for, and the vertical held while it is not
        cos_tilt = max(math.cos(roll) * math.cos(pitch), g.cos_tilt_floor)
        if up is not None:
            thrust = clamp(up / cos_tilt, g.thrust_min, g.thrust_max)
        else:
            thrust = clamp(max(G - a_cmd[2], 0.0) / cos_tilt, g.thrust_min, g.thrust_max)
        return self._out(dt, thrust, w_raw, x_d, v_d, a_ff, a_cmd, roll_des, pitch_des, d_yaw, e_x, p, x_c, closest,
                         remaining, rec)

    def _cap(self, a_cmd, a_h_max, fb, ff):
        """The horizontal cap, in place on a_cmd; True when it bound. pq1's (fb None): the whole horizontal
        scaled by a_h_max / |a_h|. clamp_feedback_only: ff_h kept (or scaled to the cap alone), the feedback's
        part scaled by the room left."""
        if fb is None:
            a_h = float(np.linalg.norm(a_cmd[:2]))
            if a_h > a_h_max:
                a_cmd[:2] *= a_h_max / a_h
            return a_h > a_h_max
        (f0, f1), k = self._feedback_room(ff[:2], fb[:2], a_h_max)
        if k >= 1.0 and math.hypot(f0, f1) == math.hypot(ff[0], ff[1]):
            return False                 # the cap does not bind: a_cmd is pq1's sum, untouched
        a_cmd[0], a_cmd[1] = f0 + k * fb[0], f1 + k * fb[1]
        return True


PQ1Tracker = GeometricTracker          # --course-law pq1: the same class, by the name it now goes by


def make_course_law(path, gains=None, progress=None):
    """The course law `gains.law` names (--course-law): the registry builds it, so an unknown name
    raises here, at construction -- which the board does at PREFLIGHT. An alias (geometric) is written
    back as the name it stands for (pq1), so the C++ and the logs see one spelling."""
    g = gains or GeoGains()
    g.law = COURSE_LAWS.canonical(g.law)
    return COURSE_LAWS.build(g.law, path=path, gains=g, progress=progress)
