"""Stage 3 of the C++ port: the guidance and control laws in C++ (native/control, _control_native)
behind the faces of the classes that flew 0185, for `start_sequence --native-ctl on`.

    3a  NativeFlightLaw          start_sequence.FlightLaw, the level law
    3b  NativeGeometricTracker   geo_tracker.GeometricTracker, the course law, with its
                                 course_progress.CourseProgress (NativeCourseProgress) and yaw sources
    3c  NativeHoverController    hover_controller.HoverController, the hover law, and the references
                                 it flies: NativeCircleReference, NativeCircleFollower (make_circle),
                                 NativeStepReference
    3d  NativeGateHold           gate_hold.GateHold, the gate hold's references (the anchor stays
                                 the sequence's object: its fusion is the estimator's)

Each class takes what the flown one takes and returns what it returns (types included: the
flight log formats them), so the sequence does not know which one it holds. The arithmetic is
native/control/control_core.cpp; onboard/test_control_native.py holds it to the flown Python bit
for bit, and tools/replay/run.py check --native-ctl holds the whole stack to the baseline.
"""
import numpy as np

import _control_native as _n
from aigp.control import Controller
from aigp.types import Command, Reference


def flight_law_cfg(a, fc_rates):
    """The level law's typed configuration from the resolved options and the FC's rate profile."""
    c = _n.FlightLawCfg()
    c.angle = a.fc_mode == "angle"
    c.att_kp = float(a.att_kp)
    c.max_rate_dps = float(a.max_rate_dps)
    signs = tuple(float(x) for x in a.stick_signs)
    c.stick_signs = (signs + (1.0, 1.0, 1.0))[:3]
    for k in ("max_throttle", "hover_throttle", "thr_band", "idle_throttle", "liftoff_m", "alt_kp", "alt_kd",
              "alt_i_band_m", "alt_ki_level", "alt_i_max", "thr_slew"):
        setattr(c, k, float(getattr(a, k)))
    c.rc_rate, c.srate = float(fc_rates[0]), float(fc_rates[1])
    return c


class NativeFlightLaw(Controller):
    """start_sequence.FlightLaw in C++: the altitude loop on level sticks (angle) or a P attitude
    loop (acro). The same constructor, methods and attributes."""

    NAME = "FlightLaw"

    def __init__(self, a, fc_rates):
        self.a = a
        self.rates = fc_rates
        self._c = _n.FlightLaw(flight_law_cfg(a, fc_rates))

    # the flown class's state, read and written through
    thr_prev = property(lambda self: self._c.thr_prev, lambda self, v: setattr(self._c, "thr_prev", v))
    alt_i = property(lambda self: self._c.alt_i, lambda self, v: setattr(self._c, "alt_i", v))
    lifted = property(lambda self: self._c.lifted, lambda self, v: setattr(self._c, "lifted", v))
    i_active = property(lambda self: self._c.i_active, lambda self, v: setattr(self._c, "i_active", v))

    def reset(self, thr_now):
        self._c.reset(thr_now)

    def sticks_level(self, roll_deg, pitch_deg):
        return self._c.sticks_level(roll_deg, pitch_deg)

    def stick_for_rate(self, rate_dps):
        return self._c.stick_for_rate(rate_dps)

    def limits(self):
        return self._c.limits()

    def throttle(self, z_ref_up, vz_ref_up, z_up, vz_up, dt, integrate=True):
        return self._c.throttle(z_ref_up, vz_ref_up, z_up, vz_up, dt, bool(integrate))

    def step(self, dt, roll_deg, pitch_deg, z_ref_up, vz_ref_up, z_up, vz_up, integrate=True):
        sr, sp, thr, u_min, u_max, alt_i, i_active, lifted = self._c.step(
            dt, roll_deg, pitch_deg, z_ref_up, vz_ref_up, z_up, vz_up, bool(integrate))
        return Command(sticks=(sr, sp, 0.0), throttle=thr, att_ref=np.zeros(2), w_cmd=np.zeros(3),
                       diag=dict(u_min=u_min, u_max=u_max, alt_i=alt_i, i_active=i_active, lifted=lifted))

    def course(self):
        raise NotImplementedError("the course is the spline controller behind the plant layer "
                                  "(START_SEQUENCE.md phase D); this file ends at the hover")


# ============================================================== 3b: the course ==
def _plan_tables(plan):
    """yaw_plan.Plan as its own tables hold it (the stations already less s_race0, radians)."""
    return _n.plan_from_tables(float(plan.s_race0), float(plan.v_ref_mps), float(plan.rate_dps), str(plan.knots),
                               np.asarray(plan._s, float), np.asarray(plan._yaw, float), list(plan._primary))


def _gains(g):
    """geo_tracker.GeoGains -> the C++ struct, every field."""
    c = _n.GeoGains()
    for k in ("kx", "kv", "ki", "a_int_max"):
        setattr(c, k, np.broadcast_to(np.asarray(getattr(g, k), float), (3,)))
    for k in ("tilt_max", "att_slew", "e_x_max", "e_v_max", "a_z_lim", "a_z_min", "a_z_max", "cruise", "v_min",
              "speed_rate", "a_lat_max", "a_stop", "curv_preview_m", "max_lead", "lead_ramp_s", "ff_acc_max",
              "yaw_horizon_m", "kyaw", "yaw_rate_max", "k_yaw_ff", "yaw_gate_release_m", "yaw_handoff_s",
              "yaw_handoff_rate", "yaw_handoff_within_m", "k_att", "k_ff", "ff_tau", "k_damp", "rate_max",
              "ang_accel_max", "rate_tau", "cos_tilt_floor", "thrust_min", "thrust_max", "state_predict_s",
              "tilt_vector", "ff_lead_s", "ff_lead_thr_s", "att_lead_s", "drag_dx", "drag_dy", "drag_kq", "drag_dz",
              "yaw_flat", "yaw_accel_max", "catchup_v"):
        setattr(c, k, float(getattr(g, k)))
    c.yaw_mode = g.yaw_mode
    c.law = g.law                      # --course-law: pq1 (alias geometric), timed_line, ohio (an unknown name raises here)
    from aigp.registry import ohio_terms as _ohio_terms
    c.ohio_terms = list(_ohio_terms(g.ohio_terms) if isinstance(g.ohio_terms, str) else g.ohio_terms)
    return c


class NativeCourseProgress:
    """course_progress.CourseProgress's face on the C++ tracker's own progress: the tables are
    the Python object's (it builds and checks them), `s` and `k` live in C++."""

    def __init__(self, tracker, py_progress):
        self._t = tracker
        self._c = tracker._c.progress
        pp = py_progress
        self.path = pp.path
        self.n_cross, self.n_open = pp.n_cross, pp.n_open
        self.s_cross, self.lap_of, self.lap_gate_of = list(pp.s_cross), list(pp.lap_of), list(pp.lap_gate_of)
        self.opening_of, self.pos_of_open, self.axis_of_open = list(pp.opening_of), pp.pos_of_open, pp.axis_of_open
        self.opening_of_label = dict(pp.opening_of_label)

    s = property(lambda self: self._c.s)
    k = property(lambda self: self._c.k)
    _t_sight = property(lambda self: list(self._c.t_sight))
    _r_sight = property(lambda self: list(self._c.r_sight))
    _t_cross = property(lambda self: self._c.t_cross)
    _t_finish = property(lambda self: self._c.t_finish)
    n_missed = property(lambda self: self._c.n_missed)

    def note_sighting(self, opening, range_m, t):
        self._c.note_sighting(int(opening), float(range_m), float(t))

    def advance(self, p_est, v_est, dt, t):
        self._t._c.progress_advance(np.asarray(p_est, float), np.asarray(v_est, float), float(dt), float(t))

    def _record(self, r):
        """The C++ record with the map's own lap_gate label (the Python object's, as it was)."""
        return {"s_m": r["s_m"], "crossing": r["crossing"], "opening": r["opening"], "lap": r["lap"],
                "lap_gate": self.lap_gate_of[r["kk"]], "s_next_gate_m": r["s_next_gate_m"],
                "d_next_gate_m": r["d_next_gate_m"], "overshoot_m": r["overshoot_m"], "finished": r["finished"],
                "crossed_t": r["crossed_t"], "finish_t": r["finish_t"], "blind_s": r["blind_s"],
                "confidence": r["confidence"]}

    def record(self, t, flying):
        return self._record(self._c.record(float(t), bool(flying)))


class NativeGeometricTracker(Controller):
    """geo_tracker.GeometricTracker in C++: the same constructor, methods, step() dict and the
    attributes the sequence reads. The path's tables and the progress's are the Python
    objects' (built once, at COURSE entry); every tick runs in native/control."""

    NAME = "GeometricTracker"

    def __init__(self, path, gains=None, progress=None):
        import geo_tracker
        self.path = path
        self.g = gains or geo_tracker.GeoGains()
        py_progress = progress if progress is not None else (
            path.progress() if hasattr(path, "progress") else None)
        self.yaw_plan = None
        # the flown class's own construction of its yaw source: an unknown --course-yaw name
        # raises here, and set_yaw_plan validates the plan with it
        self.yaw_source = self._make_yaw_source()
        cpath = _n.CoursePath(np.asarray(path.pts, float), np.asarray(path.T, float), np.asarray(path.dT, float),
                              np.asarray(path.s, float), np.asarray(path.kappa, float), float(path.length),
                              float(path.s_end), float(getattr(path, "s_race0", 0.0)))
        cprog = None
        if py_progress is not None:
            cprog = _n.CourseProgress([float(x) for x in py_progress.s_cross], [int(x) for x in py_progress.lap_of],
                                      [int(x) for x in py_progress.opening_of],
                                      [str(x) for x in py_progress.lap_gate_of],
                                      np.asarray(py_progress.pos_of_open, float).reshape(-1, 3),
                                      np.asarray(py_progress.axis_of_open, float).reshape(-1, 3))
            # --course-progress: the Python object's rule, by name (course_progress.PROGRESS_RULES)
            cprog.resync = getattr(py_progress, "rule_name", "sequential") == "resync"
            cprog.pass_time_s = float(getattr(py_progress, "pass_time_s", 0.0))
        self._c = _n.GeometricTracker(cpath, _gains(self.g), cprog)
        self.progress = NativeCourseProgress(self, py_progress) if py_progress is not None else None

    def _make_yaw_source(self, plan=None):
        import geo_tracker
        return geo_tracker.GeometricTracker._make_yaw_source(self, plan)

    def set_yaw_plan(self, plan):
        from aigp.traj import yaw as yawmod
        self.yaw_plan = plan
        if isinstance(self.yaw_source, yawmod.PlanYaw):
            self.yaw_source = self._make_yaw_source(plan=plan)
        self.yaw_source.validate(self.path, self.progress)
        self._c.set_plan(_plan_tables(plan))

    def set_speed_table(self, s_race, v):
        import geo_tracker
        probe = geo_tracker.GeometricTracker.__new__(geo_tracker.GeometricTracker)
        probe.path = self.path
        geo_tracker.GeometricTracker.set_speed_table(probe, s_race, v)      # the same checks, the same errors
        self.speed_table = probe.speed_table
        self._c.set_speed_table([float(x) for x in np.asarray(s_race, float)], [float(x) for x in np.asarray(v, float)])

    def reset(self, p, yaw, s=0.0):
        self._c.reset(np.asarray(p, float), float(yaw), float(s))

    def seed_integral(self, a_ne, a_z):
        ne = (tuple(float(x) for x in np.asarray(a_ne, float)[:2])
              if a_ne is not None and np.all(np.isfinite(a_ne)) else None)
        z = float(a_z) if a_z is not None and np.isfinite(a_z) else None
        self._c.seed_integral(ne, z)

    def note_fix(self, label):
        self._c.note_fix(str(label))

    def note_sighting(self, label, range_m):
        if self.progress is None or range_m is None:
            return
        self._c.note_sighting(str(label), float(range_m))

    # the state, as the flown class's attributes
    s = property(lambda self: self._c.s)
    s_prev = property(lambda self: self._c.s_prev)
    v_cmd = property(lambda self: self._c.v_cmd)
    t = property(lambda self: self._c.t)
    done = property(lambda self: self._c.done)
    yaw_hold = property(lambda self: self._c.yaw_hold)
    lead_scale = property(lambda self: self._c.lead_scale)
    att_ref_prev = property(lambda self: self._c.att_ref_prev)
    att_des = property(lambda self: self._c.att_des)
    ff = property(lambda self: self._c.ff)
    w_cmd = property(lambda self: self._c.w_cmd)
    a_int = property(lambda self: self._c.a_int)
    p_engage = property(lambda self: self._c.p_engage)
    _sat = property(lambda self: np.array(self._c.sat, bool))
    fix_t = property(lambda self: self._c.fix_t)
    yaw_gate = property(lambda self: self._c.yaw_gate)
    yaw_target = property(lambda self: self._c.yaw_target)

    def step(self, dt, p, v, roll, pitch, yaw, w_body, advance_progress=True):
        o = self._c.step(float(dt), np.asarray(p, float), np.asarray(v, float), float(roll), float(pitch),
                         float(yaw), np.asarray(w_body, float), bool(advance_progress))
        rec = self.progress._record(o["rec"]) if o["rec"] is not None else None
        return {
            "rates": o["rates"], "thrust": o["thrust"], "rates_raw": o["rates_raw"],
            "ref": Reference(p=o["x_d"], v=o["v_d"], a=o["a_d"], yaw=o["ref_yaw"], yaw_rate=o["ref_yaw_rate"],
                             s=o["s"], done=o["done"]),
            "s": o["s"], "closest": o["closest"], "v_cmd": o["v_cmd"], "x_d": o["x_d"], "v_d": o["v_d"],
            "a_d": o["a_d"], "a_cmd": o["a_cmd"], "a_int": o["a_int"], "att_des": o["att_des"],
            "yaw_ref": o["yaw_ref"], "e_x": o["e_x"], "cross_track": o["cross_track"], "done": o["done"],
            "remaining": o["remaining"], "yaw_gate": o["yaw_gate"], "yaw_target": o["yaw_target"],
            "crossing": rec["crossing"] if rec else -1, "lap": rec["lap"] if rec else -1,
            "finished": bool(rec["finished"]) if rec else False,
            "overshoot": rec["overshoot_m"] if rec else 0.0,
            "confidence": rec["confidence"] if rec else "none",
        }


# ============================================================ 3c: the hover law ==
_HOVER_GAINS = ("pos_kp", "pos_kd", "pos_ki", "pos_err_max", "pos_int_max", "tilt_max", "tilt_slew", "att_kp",
                "att_kd", "yaw_kp", "rate_max", "yaw_rate_max", "ang_accel_max", "rate_tau", "hover_throttle",
                "idle_throttle", "max_throttle", "alt_kp", "alt_kd", "alt_ki", "alt_int_max", "thr_slew",
                "thr_floor_frac", "tilt_comp_max")


class _HoverGainsView:
    """The flown HoverGains object, read through; a field written here reaches the C++ law too
    (the sequence used to write g.hover_throttle every tick, and a test still may)."""

    def __init__(self, gains, law):
        object.__setattr__(self, "_g", gains)
        object.__setattr__(self, "_law", law)

    def __getattr__(self, k):
        return getattr(self._g, k)

    def __setattr__(self, k, v):
        setattr(self._g, k, v)
        if k in _HOVER_GAINS:
            c = self._law._c.gains
            setattr(c, k, float(v))
            self._law._c.gains = c


class _Plant:
    """hover_controller.RateSticks's face over the C++ one: the curves are the flown objects
    (the log prints their raw rc_rate / srate / expo), the arithmetic native."""

    def __init__(self, curves, stick_signs):
        self.curves = curves
        self.stick_signs = tuple(float(x) for x in stick_signs)
        self._c = _n.RateSticks([_n.RateCurve(float(c.rc_rate), float(c.srate), float(c.expo), float(c.rate_limit))
                                 for c in curves], self.stick_signs)

    def sticks(self, w_frd):
        return self._c.sticks(np.asarray(w_frd, float))


class NativeHoverController(Controller):
    """hover_controller.HoverController in C++: the same constructor, step() dict and the state
    the sequence and gate_hold read and write (p_ref, yaw_ref, pos_int, alt_int, hold, plant)."""

    NAME = "HoverController"

    def __init__(self, gains, curves, stick_signs=(1.0, 1.0, 1.0), hold="position"):
        cg = _n.HoverGains()
        for k in _HOVER_GAINS:
            setattr(cg, k, float(getattr(gains, k)))
        self.plant = _Plant(curves, stick_signs)
        self.curves = self.plant.curves
        self.stick_signs = self.plant.stick_signs
        self._hold = hold
        self._c = _n.HoverController(cg, self.plant._c, str(hold))
        self.g = _HoverGainsView(gains, self)

    @property
    def hold(self):
        return self._hold

    @hold.setter
    def hold(self, v):
        self._hold = v
        self._c.hold = str(v)

    p_ref = property(lambda self: self._c.p_ref, lambda self, v: setattr(self._c, "p_ref", np.asarray(v, float)))
    yaw_ref = property(lambda self: self._c.yaw_ref, lambda self, v: setattr(self._c, "yaw_ref", float(v)))
    pos_int = property(lambda self: self._c.pos_int, lambda self, v: setattr(self._c, "pos_int", np.asarray(v, float)))
    alt_int = property(lambda self: self._c.alt_int, lambda self, v: setattr(self._c, "alt_int", float(v)))
    att_ref = property(lambda self: self._c.att_ref, lambda self, v: setattr(self._c, "att_ref", np.asarray(v, float)))
    w_cmd = property(lambda self: self._c.w_cmd, lambda self, v: setattr(self._c, "w_cmd", np.asarray(v, float)))
    thr_prev = property(lambda self: self._c.thr_prev, lambda self, v: setattr(self._c, "thr_prev", float(v)))

    def reset(self, throttle_now):
        self._c.reset(float(throttle_now))

    def set_reference(self, p_ne, yaw):
        self._c.set_reference(np.array(p_ne[:2], float), float(yaw))

    def step(self, dt, p, v, roll, pitch, yaw, w_body, z_up, vz_up, z_ref_up, vz_ref_up=0.0,
             v_ref_ne=(0.0, 0.0), a_ff_ne=(0.0, 0.0), hold=None, hover_throttle=None):
        return self._c.step(float(dt), np.asarray(p, float), np.asarray(v, float), float(roll), float(pitch),
                            float(yaw), np.asarray(w_body, float), float(z_up), float(vz_up), float(z_ref_up),
                            float(vz_ref_up), np.asarray(v_ref_ne, float), np.asarray(a_ff_ne, float),
                            None if hold is None else str(hold),
                            None if hover_throttle is None else float(hover_throttle))


def _circle_args(radius, speed, laps, yaw_mode):
    if radius <= 0 or speed <= 0 or laps <= 0:
        raise ValueError("radius, speed and laps must be positive")
    if yaw_mode not in ("fixed", "tangent", "centre"):
        raise ValueError(f"yaw_mode {yaw_mode!r}")


class _CircleAttrs:
    """The attributes hover_controller.circle_landmark_view and the sequence read."""
    p0 = property(lambda self: self._c.p0)
    centre = property(lambda self: self._c.centre)
    yaw0 = property(lambda self: self._c.yaw0)
    R = property(lambda self: self._c.R)
    dir = property(lambda self: self._c.dir)
    theta0 = property(lambda self: self._c.theta0)
    duration = property(lambda self: self._c.duration)
    total = property(lambda self: self._c.total)


class NativeCircleReference(_CircleAttrs):
    """hover_controller.CircleReference in C++ (trajectory tracking: the reference on a clock)."""

    def __init__(self, p0, yaw0, radius, speed, laps=1.0, direction=+1, ramp_s=2.0, yaw_mode="fixed",
                 centre_bearing=None):
        _circle_args(radius, speed, laps, yaw_mode)
        self.yaw_mode = yaw_mode
        self.centre_bearing = centre_bearing
        self._c = _n.CircleReference(np.asarray(p0, float)[:2], float(yaw0), float(radius), float(speed), float(laps),
                                     1.0 if direction >= 0 else -1.0, float(ramp_s), yaw_mode,
                                     None if centre_bearing is None else float(centre_bearing))

    w_max = property(lambda self: self._c.w_max)
    alpha = property(lambda self: self._c.alpha)
    t_ramp = property(lambda self: self._c.t_ramp)
    phi_ramp = property(lambda self: self._c.phi_ramp)
    phi_cruise = property(lambda self: self._c.phi_cruise)
    t_cruise = property(lambda self: self._c.t_cruise)

    def profile(self, t):
        return self._c.profile(float(t))

    def at(self, t):
        return self._c.at(float(t))


class NativeCircleFollower(_CircleAttrs):
    """hover_controller.CircleFollower in C++ (path following: the reference where the drone is)."""

    def __init__(self, p0, yaw0, radius, speed, laps=1.0, direction=+1, ramp_s=2.0, yaw_mode="fixed",
                 centre_bearing=None, speed_ki=2.0, speed_int_max=0.3, speed_int_band=0.25):
        _circle_args(radius, speed, laps, yaw_mode)
        self.yaw_mode = yaw_mode
        self.centre_bearing = centre_bearing
        self._c = _n.CircleFollower(np.asarray(p0, float)[:2], float(yaw0), float(radius), float(speed), float(laps),
                                    1.0 if direction >= 0 else -1.0, float(ramp_s), yaw_mode,
                                    None if centre_bearing is None else float(centre_bearing), float(speed_ki),
                                    float(speed_int_max), float(speed_int_band))

    speed = property(lambda self: self._c.speed)
    accel = property(lambda self: self._c.accel)
    speed_ki = property(lambda self: self._c.speed_ki)
    speed_int_max = property(lambda self: self._c.speed_int_max)
    speed_int_band = property(lambda self: self._c.speed_int_band)
    theta_prev = property(lambda self: self._c.theta_prev)
    phi_raw = property(lambda self: self._c.phi_raw)
    progress = property(lambda self: self._c.progress)
    v_cmd = property(lambda self: self._c.v_cmd)
    i_speed = property(lambda self: self._c.i_speed)
    done = property(lambda self: self._c.done)

    def reset(self):
        self._c.reset()

    def update(self, dt, p_ne, v_ne):
        return self._c.update(float(dt), np.asarray(p_ne, float)[:2], np.asarray(v_ne, float)[:2])


class NativeStepReference:
    """hover_controller.StepReference in C++: the sysid box test's position steps."""

    def __init__(self, p0, yaw0, step_m, arm, hold_s, reps=1):
        import hover_controller as hc
        if arm not in hc.SYSID_BEARINGS:
            raise ValueError(f"arm {arm!r}: one of {sorted(hc.SYSID_BEARINGS)}")
        if step_m <= 0 or hold_s <= 0 or int(reps) < 1:
            raise ValueError("step_m and hold_s must be positive, reps at least 1")
        self.arm = arm
        self._c = _n.StepReference(np.asarray(p0, float)[:2], float(yaw0), float(step_m), hc.SYSID_BEARINGS[arm],
                                   float(hold_s), int(reps))

    p0 = property(lambda self: self._c.p0)
    p_out = property(lambda self: self._c.p_out)
    yaw0 = property(lambda self: self._c.yaw0)
    step_m = property(lambda self: self._c.step_m)
    hold_s = property(lambda self: self._c.hold_s)
    reps = property(lambda self: self._c.reps)
    n_segments = property(lambda self: self._c.n_segments)
    duration = property(lambda self: self._c.duration)

    def at(self, t):
        p_ref, seg, out, done = self._c.at(float(t))
        return {"p_ref": p_ref, "v_ref": np.zeros(2), "a_ff": np.zeros(2), "yaw_ref": self._c.yaw0, "segment": seg,
                "out": out, "done": done}


def make_circle(a, p0, yaw0):
    """seqlib.geometry.make_circle with the C++ circles."""
    import hover_controller as hc
    cls = NativeCircleFollower if a.circle_mode == "follow" else NativeCircleReference
    return cls(p0, yaw0, a.circle_radius, a.circle_speed, laps=a.circle_laps,
               direction=+1 if a.circle_dir == "right" else -1, ramp_s=a.circle_ramp_s, yaw_mode=a.circle_yaw,
               centre_bearing=None if a.circle_centre is None else hc.CENTRE_BEARINGS[a.circle_centre])


# ============================================================ 3d: the gate hold ==
class _SlewView:
    """gate_hold.LineSlew's attributes, read off the C++ law's current slew (p1, L, s)."""

    def __init__(self, c):
        self._c = c

    p1 = property(lambda self: self._c.slew_p1)
    L = property(lambda self: self._c.slew_L)
    s = property(lambda self: self._c.slew_s)


class NativeGateHold:
    """gate_hold.GateHold in C++ (native/control): the approach, hold, transit, turn and re-hover
    references. The anchor stays the object the sequence gave it (its fusion is the
    estimator's); the hover law is whichever the sequence holds, stepped here as the flown
    class stepped it. The same constructor, methods, step() dict and attributes."""

    def __init__(self, gains, curves, stick_signs=(1.0, 1.0, 1.0), anchor=None, hover=None,
                 approach_mps=0.3, approach_accel=0.15, arrive_m=0.15,
                 settle_m=0.15, settle_mps=0.2, settle_deg=10.0, settle_s=1.0,
                 transit_m=0.0, transit_mps=0.5, transit_accel=0.25, turn_deg=180.0, turn_dps=30.0,
                 turn_start_m=1.0, rehover_behind_m=None, rehover_right_m=0.0, blind_margin_s=3.0):
        import gate_hold
        self.hover = hover or NativeHoverController(gains, curves, stick_signs, hold="position")
        self.anchor = anchor or gate_hold.GateAnchor(5.0)
        self._c = _n.GateHold(float(approach_mps), float(approach_accel), float(arrive_m), float(settle_m),
                              float(settle_mps), float(settle_deg), float(settle_s), float(transit_m),
                              float(transit_mps), float(transit_accel), float(turn_deg), float(turn_dps),
                              None if turn_start_m is None else float(turn_start_m),
                              None if rehover_behind_m is None else float(rehover_behind_m),
                              float(rehover_right_m), float(blind_margin_s))
        self.plan = None

    for _k in ("approach_mps", "approach_accel", "arrive_m", "settle_m", "settle_mps", "settle_cos", "settle_s",
               "transit_m", "transit_mps", "transit_accel", "turn", "turn_rate", "turn_start_m", "rehover_behind_m",
               "rehover_right_m", "blind_margin_s", "yaw_ref", "z_ref_up", "settled", "arrived", "s_turn", "t_still",
               "phase", "p_ref"):
        locals()[_k] = property(lambda self, _k=_k: getattr(self._c, _k))
    del _k

    @property
    def slew(self):
        return _SlewView(self._c) if self._c.has_slew else None

    def _view(self):
        an = self.anchor
        return _n.AnchorView(bool(an.latched), an.p_L, an.n_L, float(an.hold_m), float(an.above_m))

    def engage(self, t_now, p, yaw, z_up, throttle_now=None, keep_anchor=False):
        p = np.asarray(p, float)
        if throttle_now is not None:
            self.hover.reset(throttle_now)
        self.hover.hold = "position"
        self.hover.set_reference(p[:2], yaw)
        self._c.engage(np.array([p[0], p[1], 0.0]), float(yaw), float(z_up))
        self.plan = None
        if keep_anchor and self.anchor.t_engaged is not None:
            if self.anchor.latched:
                self._plan_approach()
        else:
            self.anchor.engage(t_now)

    def _plan_approach(self):
        p_hold, yaw = self.anchor.references()
        self._c.plan_approach(np.asarray(p_hold, float), float(yaw))

    def sighting(self, s, eskf, t_now):
        r = self.anchor.sighting(s, eskf, t_now)
        if r == "latched":
            self._plan_approach()
        return r

    def plan_transit(self):
        return self._c.plan_transit(self._view())

    def begin_transit(self, t_now):
        plan = self._c.begin_transit(self._view())
        if plan is None:
            return None
        self.plan = plan
        self.anchor.expect_blind(t_now, plan["blind_s"])
        return plan

    def step(self, dt, t_now, p, v, roll, pitch, yaw, w_body, z_up, vz_up, hover_throttle=None):
        p = np.asarray(p, float)
        v = np.asarray(v, float)
        mode = self.anchor.hold_mode(t_now)
        land = mode == "land"
        set_ref, v_ref, a_ff, err = self._c.step(float(dt), float(t_now), p, v, float(yaw))
        if set_ref:
            self.hover.set_reference(self._c.p_ref[:2], self._c.yaw_ref)
        hold = "position" if mode in ("acquire", "position") else "velocity"
        out = self.hover.step(dt, p, v, roll, pitch, yaw, w_body, z_up, vz_up, self._c.z_ref_up,
                              -float(v_ref[2]), v_ref_ne=v_ref[:2], a_ff_ne=a_ff[:2],
                              hold=hold, hover_throttle=hover_throttle)
        out.update({"phase": self._c.phase, "mode": mode, "land": land, "p_ref": self._c.p_ref,
                    "yaw_ref": self._c.yaw_ref, "z_ref_up": self._c.z_ref_up, "v_ref": v_ref,
                    "latched": self.anchor.latched, "age": self.anchor.age(t_now),
                    "settled": self._c.settled, "arrived": self._c.arrived, "hold_err": err,
                    "blind_left": self.anchor.blind_left(t_now)})
        return out
