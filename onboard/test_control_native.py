#!/usr/bin/env python3
"""Stage 3 of the C++ port: the guidance and control laws in C++ (native/control,
_control_native) against the Python that flew 0185, bit for bit.

    python3 -s onboard/test_control_native.py        (or pytest)

3a, the shared arithmetic: aigp.control.kernels (tilt_from_accel, rate_shape); the plant layer of
hover_controller.py (RateCurve both ways, RateSticks, thrust_to_throttle, hover_throttle_at,
alt_gains_from); aigp.traj.yaw.YawReference; yaw_plan.Plan's lookup; start_sequence.FlightLaw
(the level law), angle and acro, stepped side by side with its whole state compared after
every call. Random inputs plus the edges: zeros, exact limits, NaN and infinities, huge values.

3b, the course law: course_path.CoursePath's lookups (at, project, kappa_max) on the PQ1 course's
own tables; geo_tracker.GeometricTracker with its CourseProgress and each yaw source (tangent,
next_gate, handoff, plan, plan_occl) flying a toy airframe round the course side by side with
the C++ (seqlib.native_ctl.NativeGeometricTracker): fixes, ranged and unranged sightings and
wrong labels from the vision side, re-engages mid-course, a seeded integral, odd dt; with and
without NaN, infinite and absurd estimates. After every tick the whole step() dict (every key,
the Reference included) and the whole state (the progress's too) are compared; an exception
must be the same class on both sides.

3c, the hover law: hover_controller.HoverController beside seqlib.native_ctl.NativeHoverController
on random states, every hold (and one it does not know), the per-tick hover throttle and hold,
the feed-forward, and the sequence's writes into it (pos_int, alt_int, yaw_ref, hold, a gain on
g); the whole step() dict and state after every tick. CircleReference and CircleFollower (a toy
flight round each, now and then onto the centre) and StepReference, with their refusals.

3d, the gate hold: gate_hold.LineSlew and YawSlew (edges: no length, no rate, a negative
acceleration), and GateHold beside seqlib.native_ctl.NativeGateHold, each over its own hover law
(Python / C++) and its own copy of one scripted anchor: acquire, the latch, the approach, the
hold and its settle test, the transit plan, the turn, the re-hover, the anchor going stale and
lost. The step() dict, the law's state and the hover law's state after every tick.

Linux / WSL with native/build.sh control; skips where it is not built.
"""
import math
import os
import random
import struct
import sys
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for _p in (os.path.join(HERE, "msp"), HERE, os.path.join(REPO, "flight_client")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402

try:
    import _control_native as N  # noqa: E402
    SKIP = None
except ImportError as e:
    N = None
    SKIP = str(e)
    if "pytest" in sys.modules:
        import pytest
        pytest.skip(f"native module not built: {SKIP}", allow_module_level=True)

import hover_controller as hc  # noqa: E402
import yaw_plan  # noqa: E402
from aigp.control import kernels  # noqa: E402
from aigp.traj import yaw as yawmod  # noqa: E402

FAILS = []


def bits(x):
    """A float's identity: NaNs alike, -0.0 apart from 0.0."""
    x = float(x)
    return "nan" if x != x else x.hex()


def same(a, b):
    if isinstance(a, (tuple, list)) or isinstance(b, (tuple, list)) or isinstance(a, np.ndarray) \
            or isinstance(b, np.ndarray):
        a, b = list(np.asarray(a, float).ravel()), list(np.asarray(b, float).ravel())
        return len(a) == len(b) and all(bits(x) == bits(y) for x, y in zip(a, b))
    if a is None or b is None:
        return a is b
    if isinstance(a, (bool, np.bool_)) or isinstance(b, (bool, np.bool_)):
        return type(a) is type(b) and a == b
    return bits(a) == bits(b)


class Raised:
    """What a call raised, compared by its Python class (the port raises what the flown code did)."""

    def __init__(self, e):
        self.cls = type(e).__name__
        self.msg = str(e)

    def __repr__(self):
        return f"<raised {self.cls}: {self.msg}>"


def call(f, *args, **kw):
    try:
        return f(*args, **kw)
    except Exception as e:                      # noqa: BLE001  compared by class, both sides
        return Raised(e)


def check(name, py, cc, ctx=""):
    if isinstance(py, Raised) or isinstance(cc, Raised):
        if not (isinstance(py, Raised) and isinstance(cc, Raised) and py.cls == cc.cls):
            FAILS.append(f"{name}: python {py!r} vs C++ {cc!r} {ctx}")
        return
    if not same(py, cc):
        FAILS.append(f"{name}: python {py!r} vs C++ {cc!r} {ctx}")


EDGE = [0.0, -0.0, 1.0, -1.0, 1e-12, -1e-12, 1e300, -1e300, float("inf"), float("-inf"), float("nan"),
        math.pi, -math.pi, 2 * math.pi, 0.5, 1e-3, 0.05, 0.1]


def rnd(rng, scale=1.0):
    r = rng.random()
    if r < 0.08:
        return rng.choice(EDGE)
    if r < 0.2:
        return rng.uniform(-1, 1) * scale * 1e3
    return rng.uniform(-1, 1) * scale


# ---------------------------------------------------------------- kernels --
def test_kernels(n=20000, seed=1):
    rng = random.Random(seed)
    for _ in range(n):
        a = np.array([rnd(rng, 5), rnd(rng, 5), rnd(rng, 5)])
        yaw, tm = rnd(rng, 4), abs(rnd(rng, 0.5))
        check("tilt_from_accel", call(kernels.tilt_from_accel, a, yaw, tm), call(N.tilt_from_accel, a, yaw, tm), (a, yaw, tm))
        w_cmd = np.array([rnd(rng, 2) for _ in range(3)])
        w_raw = np.array([rnd(rng, 3) for _ in range(3)])
        lim = np.array([abs(rnd(rng, 2)) for _ in range(3)])
        dt, acc, tau = abs(rnd(rng, 0.05)), abs(rnd(rng, 6)), abs(rnd(rng, 0.05))
        if rng.random() < 0.01:
            dt, tau = 0.0, 0.0                              # a Python float division by zero
        py = call(kernels.rate_shape, w_cmd, w_raw, dt, lim, acc, tau)
        cc = call(N.rate_shape, w_cmd, w_raw, dt, lim, acc, tau)
        check("rate_shape", py, cc, (w_cmd, w_raw, dt, lim, acc, tau))
    assert not FAILS, "\n".join(FAILS[:20])


# ------------------------------------------------------------- plant layer --
def curve_pairs(rng):
    out = [(55, 75, 0, 1998), (57, 70, 0, 1998), (55, 75, 0, 500), (0, 0, 0, 1998), (0, 75, 0, 1998)]
    for _ in range(40):
        out.append((rng.choice([1, 20, 55, 100, 200, 250, 255]), rng.choice([0, 30, 75, 99, 100, 120]),
                    rng.choice([0, 0, 10, 50, 100]), rng.choice([1998, 3000, 400, 800.5])))
    return out


def test_rate_curves(n=3000, seed=2):
    rng = random.Random(seed)
    for rc, sr, ex, lim in curve_pairs(rng):
        p, c = hc.RateCurve(rc, sr, ex, lim), N.RateCurve(rc, sr, ex, lim)
        check("rate_limit", p.rate_limit, c.rate_limit)
        check("max_rate_dps", call(p.max_rate_dps), call(c.max_rate_dps), (rc, sr, ex, lim))
        for _ in range(n // 10):
            x = rnd(rng, 1.2)
            check("rate_dps", call(p.rate_dps, x), call(c.rate_dps, x), (rc, sr, ex, lim, x))
            d = rnd(rng, 900)
            check("stick_for_rate", call(p.stick_for_rate, d), call(c.stick_for_rate, d), (rc, sr, ex, lim, d))
    assert not FAILS, "\n".join(FAILS[:20])


def test_rate_sticks(n=5000, seed=3):
    rng = random.Random(seed)
    tuning = bytes([55, 0, 75, 75, 70, 0, 54, 68, 114, 6, 0, 57, 55, 0, 0, 100, 206, 7, 206, 7, 206, 7, 0])
    curves = hc.decode_rc_tuning(tuning)
    for signs in ((1.0, 1.0, 1.0), (1.0, -1.0, 1.0), (-1.0, 1.0, -1.0)):
        p = hc.RateSticks(curves, signs)
        c = N.RateSticks([N.RateCurve(k.rc_rate, k.srate, k.expo, k.rate_limit) for k in curves], signs)
        for _ in range(n):
            w = np.array([rnd(rng, 3) for _ in range(3)])
            check("RateSticks.sticks", call(p.sticks, w), call(c.sticks, w), (signs, w))
    assert not FAILS, "\n".join(FAILS[:20])


def test_plant_functions(n=20000, seed=4):
    rng = random.Random(seed)
    for _ in range(n):
        t, h, i, m = rnd(rng, 20), abs(rnd(rng, 0.5)), abs(rnd(rng, 0.1)), abs(rnd(rng, 1))
        check("thrust_to_throttle", call(hc.thrust_to_throttle, t, h, i, m), call(N.thrust_to_throttle, t, h, i, m), (t, h, i, m))
        vb = rng.choice([None, float("nan"), 0.0, -1.0, abs(rnd(rng, 25))])
        vr = rng.choice([None, 0.0, -2.0, abs(rnd(rng, 25))])
        u, e = abs(rnd(rng, 0.4)), rng.choice([1.0, 0.5, 2.0, abs(rnd(rng, 3))])
        check("hover_throttle_at", call(hc.hover_throttle_at, vb, u, vr, e), call(N.hover_throttle_at, vb, u, vr, e), (vb, u, vr, e))
        om, ze, ht, ex = rnd(rng, 5), abs(rnd(rng, 1)), abs(rnd(rng, 0.4)), rng.choice([2.0, 1.0, 1.5, 0.0])
        check("alt_gains_from", call(hc.alt_gains_from, om, ze, ht, ex), call(N.alt_gains_from, om, ze, ht, ex),
              (om, ze, ht, ex))
    assert not FAILS, "\n".join(FAILS[:20])


# ------------------------------------------------------------ YawReference --
def test_yaw_reference(n=30000, seed=5):
    rng = random.Random(seed)
    p, c = yawmod.YawReference(0.3), N.YawReference(0.3)
    for k in range(n):
        if rng.random() < 0.01:
            v = rnd(rng, 10)
            p.reset(v)
            c.reset(v)
        tgt = None if rng.random() < 0.1 else rnd(rng, 7)
        rate, dt, hold = abs(rnd(rng, 2)), abs(rnd(rng, 0.05)), rng.random() < 0.05
        check("YawReference.step", call(p.step, tgt, rate, dt, hold=hold), call(c.step, tgt, rate, dt, hold=hold), (k, tgt))
        check("YawReference.yaw_ref", p.yaw_ref, c.yaw_ref)
        check("YawReference.d_yaw", p.d_yaw, c.d_yaw)
        check("YawReference.psi", p.psi, c.psi)
        if not math.isfinite(p.psi):
            p.reset(0.0)
            c.reset(0.0)
    assert not FAILS, "\n".join(FAILS[:20])


# --------------------------------------------------------------- yaw plan --
def plan_doc(rng, n):
    s, yaw, prim = 3.7, rng.uniform(-200, 200), []
    st = []
    for i in range(n):
        s += rng.choice([0.25, 0.25, 0.25, 0.0, 0.5, 1e-9])     # repeated stations too
        yaw += rng.uniform(-5, 5)
        st.append({"s": s, "yaw_deg": yaw, "primary": rng.choice([None, "1", "2", "5b", "10"])})
    return {"s_race0": 3.7, "v_ref_mps": 1.8, "plan_rate_dps": 36.0, "knots": "nominal", "stations": st}


def native_plan(doc):
    st = doc["stations"]
    return N.YawPlan(float(doc["s_race0"]), float(doc["v_ref_mps"]), float(doc["plan_rate_dps"]),
                     doc.get("knots", "nominal"), [r["s"] for r in st], [r["yaw_deg"] for r in st],
                     [r["primary"] for r in st])


def test_yaw_plan(seed=6):
    rng = random.Random(seed)
    for n in (1, 2, 3, 4, 5, 9, 17, 300):
        doc = plan_doc(rng, n)
        p, c = yaw_plan.Plan(doc), native_plan(doc)
        check("Plan._s", p._s, c.s)
        check("Plan._yaw", p._yaw, c.yaw)
        lo, hi = float(p._s[0]) - 2.0, float(p._s[-1]) + 2.0
        xs = [rng.uniform(lo, hi) for _ in range(3000)] + list(p._s) + [float("nan"), -1e9, 1e9]
        for x in xs:
            check("Plan()", p(x), c(x), (n, x))
            if p.primary(x) != c.primary(x):
                FAILS.append(f"Plan.primary({x}): {p.primary(x)!r} vs {c.primary(x)!r} (n {n})")
    assert not FAILS, "\n".join(FAILS[:20])


# --------------------------------------------------------------- FlightLaw --
def law_args(rng, mode):
    return SimpleNamespace(
        fc_mode=mode, att_kp=rng.choice([4.0, 2.5, abs(rnd(rng, 8))]), max_rate_dps=rng.choice([120.0, 60.0, 400.0]),
        stick_signs=rng.choice([(1.0, 1.0, 1.0), (1.0, -1.0, 1.0), (-1.0, 1.0, 1.0)]),
        max_throttle=rng.choice([0.6, 0.5, 0.8]), hover_throttle=rng.choice([0.38, 0.22, 0.3]),
        thr_band=rng.choice([0.1, 0.05, 0.2]), idle_throttle=rng.choice([0.06, 0.04]),
        liftoff_m=rng.choice([0.15, 0.1]), alt_kp=rng.choice([0.08, 0.1, 0.2]), alt_kd=rng.choice([0.06, 0.08]),
        alt_i_band_m=rng.choice([0.3, 0.5]), alt_ki_level=rng.choice([0.03, 0.05]), alt_i_max=rng.choice([0.05, 0.1]),
        thr_slew=rng.choice([0.5, 1.0, 0.25]))


def test_flight_law(n=4000, seed=7):
    import start_sequence as ss
    from seqlib import native_ctl
    rng = random.Random(seed)
    for case in range(60):
        mode = rng.choice(["angle", "acro"])
        a = law_args(rng, mode)
        rates = rng.choice([(0.55, 0.75), (0.55, 0.0), (1.2, 0.7), (abs(rnd(rng, 2)), abs(rnd(rng, 1)))])
        p, c = ss.FlightLaw(a, rates), native_ctl.NativeFlightLaw(a, rates)
        thr0 = rng.choice([None, 0.0, 0.3, 0.06])
        p.reset(thr0)
        c.reset(thr0)
        z, vz, zr = 0.0, 0.0, 0.6
        for k in range(n // 60):
            dt = rng.choice([0.02, 0.02, 0.019, 0.0, 0.1, abs(rnd(rng, 0.05))])
            z += rng.uniform(-0.05, 0.08)
            vz = rng.uniform(-0.5, 0.5)
            if rng.random() < 0.05:
                zr = rng.choice([0.0, 0.6, 1.5, rnd(rng, 2)])
            r_deg, p_deg = rnd(rng, 30), rnd(rng, 30)
            integ = rng.random() > 0.1
            which = rng.random()
            ctx = (case, k, mode)
            if which < 0.7:
                cp = p.step(dt, r_deg, p_deg, zr, vz * 0.5, z, vz, integrate=integ)
                cc = c.step(dt, r_deg, p_deg, zr, vz * 0.5, z, vz, integrate=integ)
                check("FlightLaw.step sticks", cp.sticks, cc.sticks, ctx)
                check("FlightLaw.step throttle", cp.throttle, cc.throttle, ctx)
                check("FlightLaw.step att_ref", cp.att_ref, cc.att_ref, ctx)
                check("FlightLaw.step w_cmd", cp.w_cmd, cc.w_cmd, ctx)
                if list(cp.diag) != list(cc.diag):
                    FAILS.append(f"FlightLaw.step diag keys {list(cp.diag)} vs {list(cc.diag)}")
                for key in cp.diag:
                    check(f"FlightLaw.step diag[{key}]", cp.diag[key], cc.diag[key], ctx)
                if type(cp).__name__ != type(cc).__name__:
                    FAILS.append(f"FlightLaw.step returns {type(cp)} vs {type(cc)}")
            elif which < 0.85:
                check("FlightLaw.throttle", p.throttle(zr, 0.0, z, vz, dt, integrate=integ),
                      c.throttle(zr, 0.0, z, vz, dt, integrate=integ), ctx)
            else:
                check("FlightLaw.sticks_level", p.sticks_level(r_deg, p_deg), c.sticks_level(r_deg, p_deg), ctx)
                d = rnd(rng, 500)
                check("FlightLaw.stick_for_rate", p.stick_for_rate(d), c.stick_for_rate(d), ctx + (d,))
            check("FlightLaw.limits", p.limits(), c.limits(), ctx)
            for f in ("thr_prev", "alt_i", "lifted", "i_active"):
                check(f"FlightLaw.{f}", getattr(p, f), getattr(c, f), ctx)
    assert not FAILS, "\n".join(FAILS[:20])


# ======================================================= 3b: the course law ==
def same_dict(name, a, b, ctx):
    if isinstance(a, Raised) or isinstance(b, Raised):
        check(name, a, b, ctx)
        return
    if list(a) != list(b):
        FAILS.append(f"{name}: keys {list(a)} vs {list(b)} {ctx}")
        return
    for k in a:
        va, vb = a[k], b[k]
        if k == "ref":
            for f in ("p", "v", "a", "yaw", "yaw_rate", "s", "mode", "done"):
                fa, fb = getattr(va, f), getattr(vb, f)
                if f == "mode":
                    if fa != fb:
                        FAILS.append(f"{name}[ref].mode {fa} vs {fb} {ctx}")
                else:
                    check(f"{name}[ref].{f}", fa, fb, ctx)
        elif isinstance(va, str) or isinstance(vb, str) or va is None or vb is None:
            if va != vb or type(va) is not type(vb):
                FAILS.append(f"{name}[{k}]: {va!r} vs {vb!r} {ctx}")
        elif isinstance(va, (bool, np.bool_)) or isinstance(vb, (bool, np.bool_)):
            if bool(va) != bool(vb) or type(va) is not type(vb):
                FAILS.append(f"{name}[{k}]: {va!r} ({type(va).__name__}) vs {vb!r} ({type(vb).__name__}) {ctx}")
        elif isinstance(va, (int, np.integer)) and not isinstance(va, bool):
            if not isinstance(vb, (int, np.integer)) or int(va) != int(vb):
                FAILS.append(f"{name}[{k}]: {va!r} vs {vb!r} {ctx}")
        else:
            check(f"{name}[{k}]", va, vb, ctx)


def tracker_state(t):
    pr = t.progress
    d = {"s": t.s, "s_prev": t.s_prev, "v_cmd": t.v_cmd, "t": t.t, "done": t.done, "yaw_hold": t.yaw_hold,
         "lead_scale": t.lead_scale, "att_ref_prev": t.att_ref_prev, "att_des": t.att_des, "ff": t.ff,
         "w_cmd": t.w_cmd, "a_int": t.a_int, "p_engage": t.p_engage, "_sat": np.asarray(t._sat, float),
         "fix_t": sorted(t.fix_t.items())}
    if pr is not None:
        d.update({"pr.s": pr.s, "pr.k": pr.k, "pr.t_sight": [np.nan if x is None else x for x in pr._t_sight],
                  "pr.r_sight": [np.nan if x is None else x for x in pr._r_sight],
                  "pr.t_cross": -1.0 if pr._t_cross is None else pr._t_cross,
                  "pr.t_finish": -1.0 if pr._t_finish is None else pr._t_finish})
    return d


def same_state(py_t, cc_t, ctx):
    a, b = tracker_state(py_t), tracker_state(cc_t)
    for k in a:
        if k == "fix_t":
            if [x[0] for x in a[k]] != [x[0] for x in b[k]]:
                FAILS.append(f"state fix_t labels {a[k]} vs {b[k]} {ctx}")
            else:
                check("state fix_t", [x[1] for x in a[k]], [x[1] for x in b[k]], ctx)
        elif a[k] is None or b[k] is None:
            if (a[k] is None) != (b[k] is None):
                FAILS.append(f"state {k}: {a[k]!r} vs {b[k]!r} {ctx}")
        else:
            check(f"state {k}", a[k], b[k], ctx)
    ga, gb = getattr(py_t, "yaw_gate", None), getattr(cc_t, "yaw_gate", None)
    if ga != gb:
        FAILS.append(f"state yaw_gate {ga!r} vs {gb!r} {ctx}")
    ha = getattr(py_t.yaw_source, "handed_at", {})
    hb = cc_t._c.handed_at
    if sorted(ha.items()) != sorted(hb.items()):
        FAILS.append(f"state handed_at {ha} vs {hb} {ctx}")


def synthetic_plan(path, rng):
    """A yaw plan over this path's race span: the tangent's heading, with wiggles and labels."""
    s_race0 = float(path.s_race0)
    st = []
    s = 0.0
    while s < path.s_end - s_race0 + 2.0:
        _, T, _ = path.at(s + s_race0)
        st.append({"s": s + 1.25, "yaw_deg": math.degrees(math.atan2(T[1], T[0])) + rng.uniform(-10, 10),
                   "primary": rng.choice([None, "1", "2", "3", "5b"])})
        s += 0.25
    return yaw_plan.Plan({"s_race0": 1.25, "v_ref_mps": 1.8, "plan_rate_dps": 36.0, "knots": "nominal", "stations": st})


def fly_course(seed, yaw_mode, n_ticks, gains_kw=None, stop_after=None, hover=(0.0, 0.0, -1.35), edges=False,
               record=False):
    """Python and C++ of one law on one drawn flight, compared every tick (FAILS); with record, the Python's
    outputs as exact bit patterns per tick (for comparing two laws on the same draw)."""
    import course_path
    import geo_tracker
    from seqlib import native_ctl
    rng = random.Random(seed)
    race = course_path.race_path("nominal")
    path = course_path.CoursePath(np.array(hover), race, stop_after_gate=stop_after)
    kw = dict(yaw_mode=yaw_mode, cruise=rng.choice([1.5, 2.5, 4.0]), tilt_max=math.radians(rng.choice([10, 15, 25])),
              e_v_max=rng.choice([float("inf"), 0.5]), a_z_lim=rng.choice([float("inf"), 1.5]),
              k_yaw_ff=1.0 if yaw_mode in ("plan", "plan_occl", "plan_stack", "plan_stack_back9t", "plan_stack_back_all", "handoff") else 0.0,
              ki=np.array(rng.choice([[0.0, 0.0, 0.0], [0.16, 0.16, 0.25]])),
              kx=np.array([rng.choice([1.2, 4.0])] * 2 + [1.6]), kv=np.array([rng.choice([2.0, 2.5])] * 2 + [2.5]),
              state_predict_s=rng.choice([0.0, 0.0, 0.05]), tilt_vector=rng.choice([0.0, 0.0, 1.0]))
    kw.update(gains_kw or {})
    g = geo_tracker.GeoGains(**kw)
    pt = geo_tracker.make_course_law(path, g)          # the registry: --course-law
    ct = native_ctl.NativeGeometricTracker(path, geo_tracker.GeoGains(**kw))
    if yaw_mode in ("plan", "plan_occl", "plan_stack", "plan_stack_back9t", "plan_stack_back_all"):
        plan = synthetic_plan(path, rng)
        pt.set_yaw_plan(plan)
        ct.set_yaw_plan(plan)
    if rng.random() < 0.4:
        # --course-speed-table: a wavy timed speed from before the race start to past the end
        st = np.arange(-path.s_race0 - 1.0, path.s_end - path.s_race0 + 5.0, 0.25)
        sv = np.array([rng.uniform(0.5, 1.0) * kw["cruise"] + 0.3 for _ in st])
        pt.set_speed_table(st, sv)
        ct.set_speed_table(st, sv)
    p = np.array(hover, float) + np.array([rng.uniform(-0.2, 0.2), rng.uniform(-0.2, 0.2), rng.uniform(-0.1, 0.1)])
    v = np.zeros(3)
    yaw = rng.uniform(-3, 3)
    pt.reset(p, yaw)
    ct.reset(p, yaw)
    if rng.random() < 0.5:
        a_ne, a_z = rng.choice([(np.array([0.1, -0.2]), 0.3), (None, None), (np.array([np.nan, 1.0]), float("nan")),
                                (np.array([5.0, -5.0]), -9.0)])
        pt.seed_integral(a_ne, a_z)
        ct.seed_integral(a_ne, a_z)
    roll = pitch = 0.0
    w = np.zeros(3)
    labels = [str(x) for x in pt.progress.lap_gate_of] + ["nope", "99"]
    done_at = None
    rec = []
    for k in range(n_ticks):
        ctx = (seed, yaw_mode, k)
        dt = rng.choice([0.02, 0.02, 0.02, 0.019, 0.021, 0.0, 0.2, 1e-4]) if rng.random() < 0.1 else 0.02
        pn, vn = p + np.array([rng.gauss(0, 0.03) for _ in range(3)]), v + np.array([rng.gauss(0, 0.05) for _ in range(3)])
        if edges and rng.random() < 0.02:
            which = rng.randrange(4)
            if which == 0:
                pn = pn.copy(); pn[rng.randrange(3)] = float("nan")
            elif which == 1:
                yaw = float(rng.choice([float("inf"), float("nan")]))
            elif which == 2:
                vn = vn * 1e6
            else:
                pn = pn + 50.0
        adv = rng.random() > 0.02
        a = call(pt.step, dt, pn, vn, roll, pitch, yaw, w, advance_progress=adv)
        b = call(ct.step, dt, pn, vn, roll, pitch, yaw, w, advance_progress=adv)
        same_dict("step", a, b, ctx)
        same_state(pt, ct, ctx)
        if record:
            rec.append(_out_bits(a))
        if FAILS:
            return rec
        if isinstance(a, Raised):
            yaw = rng.uniform(-3, 3)
            pt.reset(p, yaw, s=pt.s)
            ct.reset(p, yaw, s=ct.s)
            continue
        # a toy airframe: the demanded acceleration, lagged, and the attitude it asks for
        acc = np.array(a["a_cmd"]) * 0.9 + np.array([rng.gauss(0, 0.1) for _ in range(3)])
        v = v + acc * 0.02
        p = p + v * 0.02
        roll, pitch = float(a["att_des"][0]) * 0.8, float(a["att_des"][1]) * 0.8
        w = np.array(a["rates"]) * 0.7
        yaw = float(yaw + w[2] * 0.02)
        # vision: fixes and ranged sightings of the gate ahead (and now and then a wrong label)
        if rng.random() < 0.3:
            lab = rng.choice(labels) if rng.random() < 0.1 else str(pt.progress.lap_gate_of[min(pt.progress.k, pt.progress.n_cross - 1)])
            r = rng.choice([rng.uniform(1.0, 9.0), None, float("nan"), float("inf")])
            pt.note_fix(lab)
            ct.note_fix(lab)
            pt.note_sighting(lab, r)
            ct.note_sighting(lab, r)
        if rng.random() < 0.003:
            yaw_r = rng.uniform(-3, 3)
            pt.reset(p, yaw_r, s=pt.s)
            ct.reset(p, yaw_r, s=ct.s)
        if a["done"]:
            done_at = k if done_at is None else done_at
            if k > done_at + 150:                   # the stopped reference compared too
                break
    return rec


def _out_bits(a):
    """A step's outputs as exact bit patterns (floats as their IEEE-754 words, arrays element by element)."""
    if isinstance(a, Raised):
        return ("raised", repr(a))
    out = []
    for k in sorted(a):
        v = a[k]
        if isinstance(v, (float, int, np.floating, np.ndarray, list, tuple)) and not isinstance(v, bool) and                 not (isinstance(v, (list, tuple)) and any(isinstance(x, str) for x in v)):
            try:
                arr = np.atleast_1d(np.asarray(v, float)).ravel()
                out.append((k, tuple(struct.unpack("<q", struct.pack("<d", float(x)))[0] for x in arr)))
                continue
            except (TypeError, ValueError):
                pass
        out.append((k, repr(v)))
    return tuple(out)


def test_course_tracker():
    n = 0
    for mode in ("tangent", "next_gate", "handoff", "plan", "plan_occl", "plan_stack", "plan_stack_back9t", "plan_stack_back_all"):
        for seed in range(4):
            stop = [None, "gate_1", "gate_2", "gate_5"][seed % 4]
            fly_course(100 + seed + 10 * n, mode, 6000, stop_after=stop,
                       hover=(0.0, 0.0, -1.35) if seed % 2 else (0.3, -0.2, -0.6))
            assert not FAILS, "\n".join(FAILS[:20])
        n += 1


def timed_line_gains(rng):
    """--course-law timed_line with its fields drawn: each lead off or on, the drag model off or the
    plant's, the yaw row flown or through the attitude, its slew the shared one or its own."""
    return dict(law="timed_line", ff_lead_s=rng.choice([0.0, 0.05, 0.095]), ff_lead_thr_s=rng.choice([0.0, 0.12, 0.165]),
                att_lead_s=rng.choice([0.0, 0.16, 0.16]), drag_kq=rng.choice([0.0, 0.0493]),
                drag_dz=rng.choice([0.0, 0.495]), yaw_flat=rng.choice([0.0, 1.0]),
                yaw_accel_max=rng.choice([float("nan"), math.radians(400.0)]),
                tilt_max=math.radians(rng.choice([10, 25, 50])), att_slew=math.radians(rng.choice([15, 360])))


def test_course_tracker_timed_line():
    """The timed_line law, Python against C++ bit for bit, its fields drawn at random (2026-10-14)."""
    n = 0
    for mode in ("tangent", "handoff", "plan"):
        for seed in range(4):
            rng = random.Random(500 + seed + 10 * n)
            fly_course(500 + seed + 10 * n, mode, 4000, stop_after=[None, "gate_2", "gate_5", None][seed],
                       gains_kw=timed_line_gains(rng))
            assert not FAILS, "\n".join(FAILS[:20])
        n += 1


def ohio_gains(rng):
    """--course-law ohio with its terms drawn (each on or off, so every combination's arithmetic is met; a
    draw that cannot fly together -- aigp.registry.ohio_term_conflict -- drawn again) and their numbers drawn
    on or off too (a term off must ignore them)."""
    from aigp.registry import OHIO_TERM_NAMES, ohio_term_conflict
    while True:
        terms = tuple(t for t in OHIO_TERM_NAMES if rng.random() < 0.5)
        if ohio_term_conflict(terms) is None:
            break
    kw = dict(law="ohio", ohio_terms=terms, ff_lead_s=rng.choice([0.0, 0.05, 0.095]),
              ff_lead_thr_s=rng.choice([0.0, 0.12, 0.165]), att_lead_s=rng.choice([0.0, 0.16]),
              drag_dx=rng.choice([0.0, 0.25, 0.4]), drag_dy=rng.choice([0.0, 0.3]), drag_kq=rng.choice([0.0, 0.012, 0.05]),
              drag_dz=rng.choice([0.0, 0.495]),
              yaw_accel_max=rng.choice([float("nan"), math.radians(400.0)]),
              tilt_max=math.radians(rng.choice([10, 25, 50])), att_slew=math.radians(rng.choice([15, 360])),
              tilt_vector=0.0)
    # a term on needs its numbers (OhioTracker refuses it otherwise; that refusal has its own test)
    if "dead_time_lead" in terms and not (kw["ff_lead_s"] or kw["ff_lead_thr_s"]):
        kw["ff_lead_s"] = 0.05
    if "angle_lag_lead" in terms and not kw["att_lead_s"]:
        kw["att_lead_s"] = 0.16
    if "rotor_drag" in terms and not (kw["drag_dx"] or kw["drag_dy"]):
        kw["drag_dx"] = 0.25
    if "command_drag" in terms and not (kw["drag_kq"] or kw["drag_dz"]):
        kw["drag_dz"] = 0.495
    return kw


def test_course_tracker_ohio_as_timed_line():
    """ohio with the term set `timed_line` and timed_line's numbers drawn (the leads on, the drag on or off):
    Python ohio, C++ ohio and Python timed_line give the same outputs to the last bit (fly_course compares
    Python and C++ of one law; the timed_line flight is the same draw under its own name)."""
    from aigp.registry import OHIO_TERM_SETS
    for seed in range(4):
        rng = random.Random(900 + seed)
        kw = timed_line_gains(rng)
        kw.update(ff_lead_s=0.05, att_lead_s=0.16, yaw_flat=1.0, tilt_vector=0.0)   # the set's leads and yaw row on
        oh = dict(kw, law="ohio", ohio_terms=OHIO_TERM_SETS["timed_line"] if kw["drag_kq"] or kw["drag_dz"] else
                  tuple(t for t in OHIO_TERM_SETS["timed_line"] if t != "command_drag"), yaw_flat=0.0)
        a = fly_course(900 + seed, "handoff", 3000, stop_after="gate_5", gains_kw=kw, record=True)
        b = fly_course(900 + seed, "handoff", 3000, stop_after="gate_5", gains_kw=oh, record=True)
        assert not FAILS, "\n".join(FAILS[:20])
        assert len(a) == len(b) > 500 and a == b, f"seed {seed}: ohio(timed_line) against timed_line differs"


def test_course_tracker_ohio():
    """The ohio law, Python against C++ bit for bit, its terms and numbers drawn at random (2026-10-14)."""
    n = 0
    for mode in ("tangent", "handoff", "plan"):
        for seed in range(6):
            rng = random.Random(500 + seed + 10 * n)
            fly_course(500 + seed + 10 * n, mode, 4000, stop_after=[None, "gate_2", "gate_5", None, "gate_1", None][seed],
                       gains_kw=ohio_gains(rng))
            assert not FAILS, "\n".join(FAILS[:20])
        n += 1


def test_fc_throttle_path():
    """--course-law ohio's throttle_curve: aigp.control.fc_throttle.FcThrottlePath against the C++ twin, bit
    for bit, on Gollum's settings and on drawn ones (the curve, thrust_linear, min_check, static or dynamic
    idle, the motor exponent), every stick and every thrust asked."""
    from aigp.control import fc_throttle as F
    rng = random.Random(77)
    # (min_check, idle, throttle_curve, thr_mid, thr_expo, thrust_linear, dyn_idle_min_rpm, motor_exp, hover_throttle):
    # Gollum's dump with the measured motor exponent and hover first, then drawn ones (each term on and off)
    sets = [(1050.0, 0.055, True, 54.0, 68.0, 40.0, 2900.0, 2.0, 0.215)] + [
        (rng.choice([1000.0, 1050.0, 1100.0]), rng.choice([0.0, 0.03, 0.055]), rng.random() < 0.7, float(rng.randint(10, 90)),
         float(rng.randint(0, 100)), rng.choice([0.0, 20.0, 40.0, 70.0]), rng.choice([0.0, 2900.0]),
         rng.choice([1.45, 1.9, 2.0, 2.5]), rng.uniform(0.15, 0.35))
        for _ in range(30)]
    n = 0
    for st in sets:
        py_p, cc_p = F.FcThrottlePath(*st), N.FcThrottlePath(*st)
        assert tuple(cc_p.table) == py_p.table, (st, cc_p.table, py_p.table)
        uh = st[8] * rng.uniform(0.8, 1.25)        # the hover throttle at the battery's voltage
        for _ in range(200):
            u = rng.uniform(-0.1, 1.1)
            check("fc collective", py_p.collective(u), cc_p.collective(u), f"{st} u={u!r}")
            check("fc thrust_ratio", py_p.thrust_ratio(u, uh), cc_p.thrust_ratio(u, uh), f"{st} u={u!r}")
            T = rng.uniform(-2.0, 40.0)
            check("fc throttle_for", py_p.throttle_for(T, uh, 0.06, 0.55), cc_p.throttle_for(T, uh, 0.06, 0.55), f"{st} T={T!r}")
            n += 1
    assert not FAILS, "\n".join(FAILS[:20])
    assert n == 6200


def test_course_tracker_pq1_by_its_alias():
    """--course-law geometric is pq1: the same flight under either name, Python against C++."""
    for name in ("pq1", "geometric"):
        fly_course(700, "handoff", 3000, stop_after="gate_2", gains_kw=dict(law=name))
        assert not FAILS, "\n".join(FAILS[:20])
def test_course_tracker_catchup():
    """--course-catchup-v (the position term capped at kv x it per axis), Python against C++ bit for bit, the cap drawn on and off;
    and the cap itself, by number: a drone 1 m (the e_x_max clamp) behind a reference at rest asks for kx x 1 = 4 m/s^2 without
    it and kv x 0.6 = 1.5 m/s^2 with it (kx 4, kv 2.5)."""
    for mode in ("tangent", "handoff"):
        for seed in range(3):
            fly_course(700 + seed, mode, 3000, stop_after="gate_2",
                       gains_kw=dict(catchup_v=[0.0, 0.6, 0.3][seed], kx=np.array([4.0, 4.0, 1.6]), kv=np.array([2.5, 2.5, 2.5])))
            assert not FAILS, chr(10).join(FAILS[:20])
    import course_path
    import geo_tracker
    race = course_path.race_path("nominal")
    got = {}
    for cap in (0.0, 0.6):
        path = course_path.CoursePath(np.array([0.0, 0.0, -1.35]), race, stop_after_gate="gate_2")
        g = geo_tracker.GeoGains(yaw_mode="tangent", kx=np.array([4.0, 4.0, 1.6]), kv=np.array([2.5, 2.5, 2.5]), catchup_v=cap,
                                 tilt_max=math.radians(45.0), att_slew=math.radians(3600.0), speed_rate=0.0, cruise=0.0, v_min=0.0)
        t = geo_tracker.make_course_law(path, g)
        p0 = np.array([0.0, 0.0, -1.35])
        t.reset(p0, 0.0)
        out = t.step(0.02, p0, np.zeros(3), 0.0, 0.0, 0.0, np.zeros(3))
        # the reference is where the drone is (rest, cruise 0): move the drone 1 m back along -N and step again
        out = t.step(0.02, p0 + np.array([-1.0, 0.0, 0.0]), np.zeros(3), 0.0, 0.0, 0.0, np.zeros(3))
        got[cap] = float(np.linalg.norm(np.asarray(out["a_cmd"])[:2]))
    assert got[0.0] > 3.0 and abs(got[0.6] - 1.5) < 0.35, f"the position term: off {got[0.0]:.2f} (want about 4), cap 0.6 {got[0.6]:.2f} (want 1.5 +- the feed-forward)"


def test_course_tracker_edges():
    for mode in ("tangent", "handoff", "next_gate"):
        for seed in range(3):
            fly_course(900 + seed, mode, 2500, edges=True, stop_after="gate_2",
                       gains_kw=dict(lead_ramp_s=[1.5, 0.0, 1.5][seed], a_stop=[1.0, 1.0, -1.0][seed]))
            assert not FAILS, "\n".join(FAILS[:20])


def test_course_path_lookups(n=20000, seed=11):
    import course_path
    from seqlib import native_ctl  # noqa: F401
    rng = random.Random(seed)
    race = course_path.race_path("nominal")
    for hover in ((0.0, 0.0, -1.35), (1.0, 0.5, -0.8)):
        path = course_path.CoursePath(np.array(hover), race, stop_after_gate=rng.choice([None, "gate_3"]))
        c = N.CoursePath(np.asarray(path.pts), np.asarray(path.T), np.asarray(path.dT), np.asarray(path.s),
                         np.asarray(path.kappa), path.length, path.s_end, path.s_race0)
        for _ in range(n):
            s = rng.choice([rng.uniform(-5, path.length + 5), rnd(rng, 300), float(rng.choice(path.s))])
            check("CoursePath.at", call(path.at, s), call(c.at, s), s)
            p = np.array(path.at(min(max(s, 0), path.length))[0]) + np.array([rng.gauss(0, 1.5) for _ in range(3)])
            back, fwd = rng.choice([(1.0, 2.0), (0.5, 0.5), (3.0, 3.0), (0.0, 0.0)])
            check("CoursePath.project", call(path.project, p, hint=s, back=back, fwd=fwd),
                  call(c.project, p, s, back, fwd), (s, back, fwd))
            s1 = s + rng.choice([4.0, 0.0, -1.0, 400.0])
            check("CoursePath.kappa_max", call(path.kappa_max, s, s1), call(c.kappa_max, s, s1), (s, s1))
    assert not FAILS, "\n".join(FAILS[:20])


# ========================================================= 3c: the hover law ==
TUNING = bytes([55, 0, 75, 75, 70, 0, 54, 68, 114, 6, 0, 57, 55, 0, 0, 100, 206, 7, 206, 7, 206, 7, 0])


def hover_gains(rng):
    return hc.HoverGains(pos_kp=rng.choice([0.6, 4.0]), pos_kd=rng.choice([0.9, 2.5]), pos_ki=rng.choice([0.05, 0.0]),
                         pos_err_max=rng.choice([1.0, 0.5]), pos_int_max=rng.choice([0.5, 0.2]),
                         tilt_max=math.radians(rng.choice([8.0, 15.0])), tilt_slew=math.radians(rng.choice([30.0, 90.0])),
                         att_kp=rng.choice([4.0, 6.0]), att_kd=rng.choice([0.15, 0.0]), yaw_kp=rng.choice([1.5, 2.0]),
                         hover_throttle=rng.choice([0.38, 0.236]), thr_floor_frac=rng.choice([0.0, 0.7]),
                         alt_kp=rng.choice([0.1, 0.25]), alt_kd=rng.choice([0.08, 0.15]), alt_ki=rng.choice([0.02, 0.05]))


def hover_state(h):
    return {k: getattr(h, k) for k in ("p_ref", "yaw_ref", "pos_int", "alt_int", "att_ref", "w_cmd", "thr_prev")}


def test_hover_controller(n=40, ticks=600, seed=21):
    from seqlib import native_ctl
    rng = random.Random(seed)
    curves = hc.decode_rc_tuning(TUNING)
    for case in range(n):
        g = hover_gains(rng)
        signs = rng.choice([(1.0, 1.0, 1.0), (1.0, -1.0, 1.0)])
        hold = rng.choice(["position", "velocity", "level"])
        p_ = hc.HoverController(g, curves, signs, hold)
        c_ = native_ctl.NativeHoverController(g, curves, signs, hold)
        thr0 = rng.choice([0.0, 0.3, 0.38])
        p_.reset(thr0)
        c_.reset(thr0)
        ref = np.array([rng.uniform(-2, 2), rng.uniform(-2, 2)])
        yr = rng.uniform(-3, 3)
        p_.set_reference(ref, yr)
        c_.set_reference(ref, yr)
        for k in range(ticks):
            ctx = (case, k, hold)
            r = rng.random()
            if r < 0.01:                              # the sequence's reach-ins
                v = np.array([rng.uniform(-0.3, 0.3), rng.uniform(-0.3, 0.3)])
                p_.pos_int = v.copy(); c_.pos_int = v.copy()
                z = rng.uniform(-0.05, 0.05)
                p_.alt_int = z; c_.alt_int = z
            elif r < 0.02:
                y = rng.uniform(-4, 4)
                p_.yaw_ref = y; c_.yaw_ref = y
            elif r < 0.03:
                h = rng.choice(["position", "velocity", "level"])
                p_.hold = h; c_.hold = h
            elif r < 0.035:
                q = np.array([rng.uniform(-3, 3), rng.uniform(-3, 3), 9.0])      # a 3-vector: [:2] is taken
                p_.set_reference(q, 0.5)
                c_.set_reference(q, 0.5)
            dt = rng.choice([0.02, 0.02, 0.019, 0.0, 0.5, abs(rnd(rng, 0.05))])
            p = np.array([rnd(rng, 2) for _ in range(3)])
            v = np.array([rnd(rng, 1) for _ in range(3)])
            w = np.array([rnd(rng, 1) for _ in range(3)])
            roll, pitch, yaw = rnd(rng, 0.3), rnd(rng, 0.3), rnd(rng, 4)
            z_up, vz_up, zr = rng.uniform(0, 2), rng.uniform(-1, 1), rng.choice([0.6, 1.35, rnd(rng, 2)])
            kw = {}
            if rng.random() < 0.5:
                kw["v_ref_ne"] = (rnd(rng, 1), rnd(rng, 1))
                kw["a_ff_ne"] = np.array([rnd(rng, 1), rnd(rng, 1)])
            if rng.random() < 0.3:
                kw["hold"] = rng.choice(["position", "velocity", "level", "weird"])
            if rng.random() < 0.5:
                kw["hover_throttle"] = rng.choice([0.24, 0.3, np.float64(0.26)])
            vzr = rng.uniform(-0.5, 0.5)
            a = call(p_.step, dt, p, v, roll, pitch, yaw, w, z_up, vz_up, zr, vzr, **kw)
            b = call(c_.step, dt, p, v, roll, pitch, yaw, w, z_up, vz_up, zr, vzr, **kw)
            if isinstance(a, Raised) or isinstance(b, Raised):
                check("HoverController.step", a, b, ctx)
            else:
                if list(a) != list(b):
                    FAILS.append(f"HoverController.step keys {list(a)} vs {list(b)}")
                for key in a:
                    check(f"HoverController.step[{key}]", a[key], b[key], ctx)
            for key, val in hover_state(p_).items():
                check(f"HoverController.{key}", val, getattr(c_, key), ctx)
            check("plant.sticks", p_.plant.sticks(w), c_.plant.sticks(w), ctx)
            if FAILS:
                break
        assert not FAILS, "\n".join(FAILS[:20])


def test_hover_gains_written():
    """A gain written on the law's `g` after construction reaches the C++ (the sequence once did)."""
    from seqlib import native_ctl
    curves = hc.decode_rc_tuning(TUNING)
    p_ = hc.HoverController(hc.HoverGains(), curves)
    c_ = native_ctl.NativeHoverController(hc.HoverGains(), curves)
    for h in (p_, c_):
        h.reset(0.3)
        h.g.hover_throttle = 0.25
        h.g.tilt_max = math.radians(20.0)
    args = (0.02, np.array([1.0, -0.5, -1.0]), np.zeros(3), 0.05, -0.02, 0.3, np.zeros(3), 0.9, 0.0, 1.35)
    for _ in range(50):
        a, b = p_.step(*args), c_.step(*args)
        for key in a:
            check(f"step[{key}] after g writes", a[key], b[key])
    assert not FAILS, "\n".join(FAILS[:20])


def test_circles(seed=22):
    from seqlib import native_ctl
    rng = random.Random(seed)
    for case in range(60):
        kw = dict(laps=rng.choice([1.0, 0.25, 2.0]), direction=rng.choice([+1, -1]), ramp_s=rng.choice([2.0, 0.0, 5.0]),
                  yaw_mode=rng.choice(["fixed", "tangent", "centre"]),
                  centre_bearing=rng.choice([None, math.pi / 2, -math.pi / 2, math.pi, 0.0]))
        p0, yaw0 = (rng.uniform(-2, 2), rng.uniform(-2, 2)), rng.uniform(-3, 3)
        radius, speed = rng.choice([1.0, 0.5, 3.0]), rng.choice([0.5, 1.0, 2.5])
        pr, cr = hc.CircleReference(p0, yaw0, radius, speed, **kw), native_ctl.NativeCircleReference(p0, yaw0, radius, speed, **kw)
        for f in ("centre", "yaw0", "R", "dir", "theta0", "w_max", "alpha", "t_ramp", "phi_ramp", "phi_cruise",
                  "t_cruise", "duration", "total"):
            check(f"CircleReference.{f}", getattr(pr, f), getattr(cr, f), case)
        for t in [rng.uniform(-1, pr.duration + 2) for _ in range(300)] + [0.0, pr.t_ramp, pr.duration]:
            a, b = pr.at(t), cr.at(t)
            if list(a) != list(b):
                FAILS.append(f"CircleReference.at keys {list(a)} vs {list(b)}")
            for key in a:
                check(f"CircleReference.at[{key}]", a[key], b[key], (case, t))
        fk = dict(kw, speed_ki=rng.choice([2.0, 0.0]), speed_int_max=0.3, speed_int_band=rng.choice([0.25, 10.0]))
        pf, cf = hc.CircleFollower(p0, yaw0, radius, speed, **fk), native_ctl.NativeCircleFollower(p0, yaw0, radius, speed, **fk)
        check("CircleFollower.duration", pf.duration, cf.duration, case)
        p, v = np.array(p0, float), np.zeros(2)
        for k in range(3000):
            dt = rng.choice([0.02, 0.02, 0.0, 0.1])
            a, b = pf.update(dt, p, v), cf.update(dt, p, v)
            for key in a:
                check(f"CircleFollower.update[{key}]", a[key], b[key], (case, k))
            for f in ("theta_prev", "phi_raw", "progress", "v_cmd", "i_speed", "done"):
                check(f"CircleFollower.{f}", getattr(pf, f), getattr(cf, f), (case, k))
            if FAILS:
                break
            v = 0.8 * v + 0.2 * np.asarray(a["v_ref"]) + np.array([rng.gauss(0, 0.05), rng.gauss(0, 0.05)])
            p = p + v * 0.02 + (np.array([rng.gauss(0, 0.02), rng.gauss(0, 0.02)]) if rng.random() < 0.9 else
                                np.asarray(pf.centre) - p)        # now and then right onto the centre
            if a["done"] and rng.random() < 0.01:
                break
        assert not FAILS, "\n".join(FAILS[:20])
    for bad in [dict(radius=0.0), dict(speed=-1.0), dict(laps=0.0), dict(yaw_mode="spin")]:
        args = dict(p0=(0, 0), yaw0=0.0, radius=1.0, speed=0.5)
        args.update(bad)
        for cp, cn in ((hc.CircleReference, native_ctl.NativeCircleReference),
                       (hc.CircleFollower, native_ctl.NativeCircleFollower)):
            check(f"{cp.__name__}({bad})", call(cp, **args), call(cn, **args))
    assert not FAILS, "\n".join(FAILS[:20])


def test_step_reference(seed=23):
    from seqlib import native_ctl
    rng = random.Random(seed)
    for case in range(40):
        args = ((rng.uniform(-1, 1), rng.uniform(-1, 1)), rng.uniform(-3, 3), rng.choice([0.5, 1.0]),
                rng.choice(["fwd", "back", "left", "right"]), rng.choice([2.0, 0.7, 3.0]), rng.choice([1, 2, 3]))
        ps, cs = hc.StepReference(*args), native_ctl.NativeStepReference(*args)
        for f in ("p0", "p_out", "yaw0", "n_segments", "duration"):
            check(f"StepReference.{f}", getattr(ps, f), getattr(cs, f), case)
        ts = [rng.uniform(-2, ps.duration + 3) for _ in range(500)] + [0.0, ps.hold_s, ps.duration,
                                                                         float("nan"), float("inf"), -float("inf")]
        for t in ts:
            a, b = call(ps.at, t), call(cs.at, t)
            if isinstance(a, Raised) or isinstance(b, Raised):
                check("StepReference.at", a, b, (case, t))
                continue
            for key in a:
                if isinstance(a[key], (bool, int, np.integer)) and not isinstance(a[key], float):
                    if a[key] != b[key] or type(a[key]) is not type(b[key]):
                        FAILS.append(f"StepReference.at[{key}] {a[key]!r} vs {b[key]!r} {(case, t)}")
                else:
                    check(f"StepReference.at[{key}]", a[key], b[key], (case, t))
    for bad in [("up", 2.0, 1), ("fwd", 0.0, 1), ("fwd", 2.0, 0)]:
        args = ((0, 0), 0.0, 1.0, bad[0], bad[1], bad[2])
        check(f"StepReference{bad}", call(hc.StepReference, *args), call(native_ctl.NativeStepReference, *args))
    assert not FAILS, "\n".join(FAILS[:20])


# ======================================================== 3d: the gate hold ==
def test_line_and_yaw_slews(seed=31):
    import gate_hold
    rng = random.Random(seed)
    for case in range(200):
        p0 = np.array([rnd(rng, 3) for _ in range(3)])
        p1 = p0 + rng.choice([np.zeros(3), np.array([1e-7, 0, 0]), np.array([rnd(rng, 5) for _ in range(3)])])
        vm, ac = rng.choice([0.3, 0.5, 2.0]), rng.choice([0.15, 0.25, 1e-3, -0.1])
        pl, cl = call(gate_hold.LineSlew, p0, p1, vm, ac), call(N.LineSlew, p0, p1, vm, ac)
        if isinstance(pl, Raised) or isinstance(cl, Raised):
            check("LineSlew()", pl, cl, case)
            continue
        for f in ("p0", "p1", "u", "L", "v_max", "accel", "s", "v", "done"):
            check(f"LineSlew.{f}", getattr(pl, f), getattr(cl, f), case)
        for k in range(3000):
            dt = rng.choice([0.02, 0.02, 0.0, 0.3])
            a, b = call(pl.update, dt), call(cl.update, dt)
            if isinstance(a, Raised) or isinstance(b, Raised):
                check("LineSlew.update", a, b, (case, k))
            else:
                for i in range(4):
                    check(f"LineSlew.update[{i}]", a[i], b[i], (case, k))
            for f in ("s", "v", "done"):
                check(f"LineSlew.{f}", getattr(pl, f), getattr(cl, f), (case, k))
            if isinstance(a, Raised) or pl.done:
                break
        L, v, acc = rnd(rng, 10), rng.choice([0.5, 0.0, 2.0]), rng.choice([0.25, 0.0, -1.0])
        check("LineSlew.duration_of", call(gate_hold.LineSlew.duration_of, L, v, acc),
              call(N.LineSlew.duration_of, L, v, acc), (L, v, acc))
        y0, turn, rate = rnd(rng, 3), rng.choice([math.pi, -math.pi / 2, 0.0, 1e-9]), rng.choice([0.5, 0.0, -1.0])
        py_, cy = gate_hold.YawSlew(y0, turn, rate), N.YawSlew(y0, turn, rate)
        for f in ("yaw0", "turn", "rate", "duration", "s", "done"):
            check(f"YawSlew.{f}", getattr(py_, f), getattr(cy, f), case)
        for k in range(400):
            dt = rng.choice([0.02, 0.0, 0.5])
            check("YawSlew.update", py_.update(dt), cy.update(dt), (case, k))
            if py_.done:
                break
    assert not FAILS, "\n".join(FAILS[:20])


def _anchor(rng):
    import gate_hold
    a = gate_hold.GateAnchor(rng.choice([2.0, 3.0, 5.0]), stale_s=rng.choice([1.0, 0.5]), lost_s=rng.choice([3.0, 2.0]),
                             acquire_timeout_s=rng.choice([10.0, 3.0]), above_m=rng.choice([0.0, 0.25]))
    return a


def _latch(a, p_L, n_L, t):
    a.p_L, a.n_L = np.array(p_L, float), np.array(n_L, float)
    a.t_latched = a.t_last_accepted = a.t_last_height = float(t)


def test_gate_hold(seed=32):
    import gate_hold
    from seqlib import native_ctl
    rng = random.Random(seed)
    curves = hc.decode_rc_tuning(TUNING)
    for case in range(30):
        g = hover_gains(rng)
        kw = dict(approach_mps=rng.choice([0.3, 0.8]), settle_m=rng.choice([0.15, 0.5]), settle_s=rng.choice([1.0, 0.3]),
                  transit_m=rng.choice([0.0, 2.0, 3.0]), transit_mps=rng.choice([0.5, 1.0]),
                  turn_deg=rng.choice([180.0, -90.0, 0.0]), turn_dps=rng.choice([30.0, 90.0]),
                  turn_start_m=rng.choice([1.0, None, 5.0]), rehover_behind_m=rng.choice([None, 1.0]),
                  rehover_right_m=rng.choice([0.0, 0.5]), blind_margin_s=3.0)
        a1, a2 = _anchor(random.Random(case)), _anchor(random.Random(case))
        h1 = hc.HoverController(g, curves)
        h2 = native_ctl.NativeHoverController(g, curves)
        gh1 = gate_hold.GateHold(None, None, anchor=a1, hover=h1, **kw)
        gh2 = native_ctl.NativeGateHold(None, None, anchor=a2, hover=h2, **kw)
        for f in ("settle_cos", "turn", "turn_rate", "turn_start_m", "rehover_behind_m"):
            check(f"GateHold.{f}", getattr(gh1, f), getattr(gh2, f), case)
        p, v, yaw = np.array([0.1, -0.2, -1.2]), np.zeros(3), rng.uniform(-3, 3)
        t = 0.0
        for gh in (gh1, gh2):
            gh.engage(t, p, yaw, 1.2, throttle_now=0.3, keep_anchor=False)
        n_L = np.array([math.cos(yaw + math.pi), math.sin(yaw + math.pi), 0.0])
        p_L = p + 4.0 * np.array([math.cos(yaw), math.sin(yaw), 0.0]) + np.array([0.0, 0.0, 0.1])
        latch_at, transit_asked, lost_from = rng.uniform(0.5, 2.0), False, rng.choice([None, 12.0, 30.0])
        roll = pitch = 0.0
        for k in range(4000):
            t += 0.02
            ctx = (case, k)
            if a1.p_L is None and t >= latch_at:
                for a, gh in ((a1, gh1), (a2, gh2)):
                    _latch(a, p_L, n_L, t)
                    gh._plan_approach()
            elif a1.p_L is not None and (lost_from is None or t < lost_from) and rng.random() < 0.5:
                a1.t_last_accepted = a2.t_last_accepted = t          # sightings keep coming
                a1.t_last_height = a2.t_last_height = t
            if gh1.phase == "HOLD" and gh1.settled and not transit_asked:
                transit_asked = True
                q1, q2 = gh1.plan_transit() or {}, gh2.plan_transit() or {}
                if list(q1) != list(q2):
                    FAILS.append(f"plan_transit keys {list(q1)} vs {list(q2)} {ctx}")
                for key in q1:
                    check(f"plan_transit[{key}]", q1[key], q2[key], ctx)
                r1, r2 = gh1.begin_transit(t), gh2.begin_transit(t)
                if (r1 is None) != (r2 is None) or (r1 is not None and list(r1) != list(r2)):
                    FAILS.append(f"begin_transit {r1} vs {r2} {ctx}")
                elif r1 is not None:
                    for key in r1:
                        check(f"begin_transit[{key}]", r1[key], r2[key], ctx)
                check("anchor.t_blind_until", a1.t_blind_until if a1.t_blind_until is not None else -1.0,
                      a2.t_blind_until if a2.t_blind_until is not None else -1.0, ctx)
            dt = 0.02 if rng.random() > 0.05 else rng.choice([0.0, 0.1])
            w = np.array([rnd(rng, 0.2) for _ in range(3)])
            o1 = call(gh1.step, dt, t, p, v, roll, pitch, yaw, w, -p[2], -v[2], hover_throttle=0.3)
            o2 = call(gh2.step, dt, t, p, v, roll, pitch, yaw, w, -p[2], -v[2], hover_throttle=0.3)
            if isinstance(o1, Raised) or isinstance(o2, Raised):
                check("GateHold.step", o1, o2, ctx)
                break
            if list(o1) != list(o2):
                FAILS.append(f"GateHold.step keys {list(o1)} vs {list(o2)}")
            for key in o1:
                if isinstance(o1[key], str) or isinstance(o1[key], bool):
                    if o1[key] != o2[key] or type(o1[key]) is not type(o2[key]):
                        FAILS.append(f"GateHold.step[{key}] {o1[key]!r} vs {o2[key]!r} {ctx}")
                else:
                    check(f"GateHold.step[{key}]", o1[key], o2[key], ctx)
            for f in ("phase", "yaw_ref", "z_ref_up", "settled", "arrived", "s_turn", "t_still"):
                x1, x2 = getattr(gh1, f), getattr(gh2, f)
                if isinstance(x1, str) or x1 is None or x2 is None or isinstance(x1, bool):
                    if x1 != x2:
                        FAILS.append(f"GateHold.{f} {x1!r} vs {x2!r} {ctx}")
                else:
                    check(f"GateHold.{f}", x1, x2, ctx)
            if (gh1.slew is None) != (gh2.slew is None):
                FAILS.append(f"GateHold.slew {gh1.slew} vs {gh2.slew} {ctx}")
            elif gh1.slew is not None:
                for f in ("p1", "L", "s"):
                    check(f"GateHold.slew.{f}", getattr(gh1.slew, f), getattr(gh2.slew, f), ctx)
            for key, val in hover_state(h1).items():
                check(f"hover.{key}", val, getattr(h2, key), ctx)
            if FAILS:
                break
            # a toy airframe following the reference the law set
            a_cmd = 2.0 * (np.append(o1["p_ref"][:2], -o1["z_ref_up"]) - p) - 2.0 * v
            v = v + a_cmd * 0.02 + np.array([rng.gauss(0, 0.01) for _ in range(3)])
            p = p + v * 0.02
            yaw = yaw + 1.5 * hc.wrap_pi(o1["yaw_ref"] - yaw) * 0.02
            if gh1.arrived and rng.random() < 0.01:
                break
        assert not FAILS, "\n".join(FAILS[:20])


if __name__ == "__main__":
    if SKIP:
        print(f"SKIP: native module not built: {SKIP}")
        sys.exit(0)
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    bad = 0
    for t in tests:
        FAILS.clear()
        try:
            t()
            print(f"PASS {t.__name__}")
        except AssertionError as e:
            bad += 1
            print(f"FAIL {t.__name__}:\n{e}")
    print("ALL PASS" if not bad else f"{bad} FAILED")
    sys.exit(1 if bad else 0)
