"""Stage 2a of the C++ port: the filter's orchestration in C++ (eskf15_native.make_full_class,
native/eskf/eskf15_orch.cpp) against the class that flew 0185 (eskf15_native.make_native_class:
the C++ core with the Python reference's own orchestration bound onto it).

    python3 flight_client/test_eskf15_full.py        (or pytest)

Each check drives both classes through the same calls and demands the same state after every
one, bit for bit: p, v, q, ab, wb, P, the clock, the rewind buffer, the flags, the counters,
and every UpdateResult the calls return. The sessions are random: a seed from a rest window,
the pad (the at-rest and ZUPT updates), the arm, then flight with the FC's attitude, gate
fixes captured 0-400 ms back (inside and outside a rewind_scope, some older than the buffer,
some before a reset), yaw fixes, re-anchors and a callable pos_body (gate_hold's path).
Also CPython's math.hypot and the quaternion helpers against their ports.

Linux / WSL with native/build.sh eskf (Ubuntu's numpy 1.21.5, the reference BLAS); skips
where the module is not built.
"""
import math
import os
import random
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import eskf15  # noqa: E402

try:
    import eskf15_native  # noqa: E402
    import _eskf15_native as C  # noqa: E402
    FLOWN = eskf15_native.make_native_class(eskf15)
    FULL = eskf15_native.make_full_class(eskf15, FLOWN)
    SKIP = None
except ImportError as e:             # not built for this Python
    FLOWN = FULL = None
    SKIP = str(e)
    if "pytest" in sys.modules:
        import pytest
        pytest.skip(f"native module not built: {SKIP}", allow_module_level=True)

from aigp import rotations  # noqa: E402


def bits(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return a.shape == b.shape and bool(np.all((a == b) | (np.isnan(a) & np.isnan(b))))


def same_result(a, b):
    if a is None or b is None or isinstance(a, bool):
        return a == b
    if not isinstance(a, eskf15.UpdateResult):
        return type(a) is type(b)
    return (a.name == b.name and a.accepted == b.accepted and a.dof == b.dof
            and ((a.nis is None and b.nis is None) or (a.nis is not None and b.nis is not None and bits(a.nis, b.nis)))
            and bits([a.inflated, a.dp_norm, a.dv_norm, a.dtheta_norm, a.rewound_ms],
                     [b.inflated, b.dp_norm, b.dv_norm, b.dtheta_norm, b.rewound_ms])
            and ((a.innov is None and b.innov is None) or (a.innov is not None and b.innov is not None
                                                             and bits(a.innov, b.innov))))


def state_diff(x, y):
    """The first attribute that differs, or None."""
    for k in ("p", "v", "q", "ab", "wb", "P", "g_ned", "accel_scale"):
        if not bits(getattr(x, k), getattr(y, k)):
            return k
    for k in ("t_us", "armed", "at_rest", "n_stale", "_t_reset_us", "g_seed", "_abz_inflate_us", "_arm_us"):
        if getattr(x, k) != getattr(y, k):
            return f"{k}: {getattr(x, k)!r} vs {getattr(y, k)!r}"
    if x._buf_len() != y._buf_len():
        return f"buffer {x._buf_len()} vs {y._buf_len()}"
    if (x._rw_scope is None) != (y._rw_scope is None):
        return "scope"
    return None


class Twin:
    """The flown class and the full class, called alike, compared after every call."""

    def __init__(self, **kw):
        self.a, self.b = FLOWN(**kw), FULL(**kw)
        self.log = []

    def call(self, name, *args, **kw):
        ra = rb = ea = eb = None
        try:
            ra = getattr(self.a, name)(*args, **kw)
        except Exception as e:                           # noqa: BLE001
            ea = (type(e), str(e))
        try:
            rb = getattr(self.b, name)(*args, **kw)
        except Exception as e:                           # noqa: BLE001
            eb = (type(e), str(e))
        self.log.append(name)
        assert ea == eb, (name, ea, eb, self.log[-8:])
        if name in ("seed_from_rest",):
            ra = rb = None
        if isinstance(ra, tuple) and all(isinstance(v, float) for v in ra):
            assert bits(ra, rb), (name, ra, rb)
        elif isinstance(ra, (float, np.floating)):
            assert bits(ra, rb), (name, ra, rb)
        elif isinstance(ra, np.ndarray) or ra is None and isinstance(rb, np.ndarray):
            assert (ra is None and rb is None) or bits(ra, rb), (name, ra, rb)
        else:
            assert same_result(ra, rb), (name, ra, rb, self.log[-8:])
        d = state_diff(self.a, self.b)
        assert d is None, (name, d, self.log[-8:])
        return ra


def session(rng, n_ticks=900):
    tw = Twin(spawn_yaw=rng.uniform(-math.pi, math.pi))
    scale = np.array([1.0 + rng.uniform(-0.02, 0.02) for _ in range(3)])
    tw.a.accel_scale = scale
    tw.b.accel_scale = scale
    g = np.array([rng.uniform(-0.4, 0.4), rng.uniform(-0.4, 0.4), -9.81 + rng.uniform(-0.25, 0.25)])
    n_w = rng.choice([0, 1, 2, 7, 8, 9, 64, 200])
    W = np.array([[rng.gauss(0, 0.004) + 0.001, rng.gauss(0, 0.004) - 0.002, rng.gauss(0, 0.004)]
                  for _ in range(n_w)]) if n_w else None
    tw.call("seed_from_rest", g, w_samples=W, yaw=rng.choice([None, rng.uniform(-3, 3)]))
    tw.call("at_rest_residual", g + np.array([0.01, -0.02, 0.03]))
    t_us = rng.randrange(10**6, 10**9)
    t_arm = rng.randrange(150, 500)
    gates = [np.array([rng.uniform(-20, 20), rng.uniform(-20, 20), rng.uniform(-2.5, -0.5)]) for _ in range(4)]
    for k in range(n_ticks):
        dt_us = rng.choice([5000, 5000, 5000, 4990, 5012, 25000])
        t_us += dt_us
        on_pad = k < t_arm
        if on_pad:
            a = g + np.array([rng.gauss(0, 0.01) for _ in range(3)])
            w = np.array([rng.gauss(0, 0.002) for _ in range(3)])
        else:
            a = np.array([rng.gauss(0, 0.8), rng.gauss(0, 0.8), -9.81 + rng.gauss(0, 1.0)])
            w = np.array([rng.gauss(0, 0.2) for _ in range(3)])
        tw.call("predict", a, w, dt_us * 1e-6, t_us)
        if on_pad and k % 4 == 0:
            tw.call("update_at_rest", a, w, throttle=rng.choice([None, 0.0, 0.03, 0.2]))
            if k > t_arm - 60:
                tw.call("update_zupt", sigma=rng.choice([None, 0.02]))
        if k == t_arm:
            tw.call("set_armed", True)
        if not on_pad:
            if k % 2 == 0:
                tw.call("update_level_fc", rng.gauss(0, 0.1), rng.gauss(0, 0.1), cap_us=t_us - rng.choice([0, 3000]))
            if k % 7 == 0:
                cap = t_us - rng.choice([0, 20000, 60000, 150000, 400000, 2000000])
                if rng.random() < 0.15:
                    cap = float(cap)                                   # a float stamp, as a caller may pass
                p_L = rng.choice(gates)
                pb = tw.a.R.T @ (p_L - tw.a.p) + np.array([rng.gauss(0, 0.3) for _ in range(3)])
                V = np.diag([rng.uniform(0.05, 1.0) for _ in range(3)])
                n_b = np.array([rng.gauss(0, 1) for _ in range(3)])
                how = rng.random()
                if how < 0.5:
                    ctx_a, ctx_b = tw.a.rewind_scope(cap), tw.b.rewind_scope(cap)
                    ya, yb = ctx_a.__enter__(), ctx_b.__enter__()
                    assert ya == yb, ("scope", ya, yb)
                    try:
                        for _ in range(rng.choice([1, 2, 3])):
                            tw.call("update_landmark_body", pb, p_L, V, cap_us=cap,
                                    att_gain_scale=rng.choice([None, 0.0, 1.0]))
                            tw.call("update_normal_body", n_b, np.array([1.0, 0.0, 0.0]), 0.087, cap_us=cap)
                        if rng.random() < 0.3:
                            tw.call("update_yaw", rng.uniform(-3, 3), 0.1, cap_us=cap)
                        if rng.random() < 0.2:                         # a fix from another epoch rides along
                            tw.call("update_landmark_body", pb, p_L, V, cap_us=cap - 5000)
                    finally:
                        ctx_a.__exit__(None, None, None)
                        ctx_b.__exit__(None, None, None)
                    d = state_diff(tw.a, tw.b)
                    assert d is None, ("scope exit", d)
                elif how < 0.8:
                    tw.call("update_landmark_body", pb, p_L, V, cap_us=cap)
                    tw.call("update_yaw", rng.uniform(-3, 3), 0.2, cap_us=cap)
                else:
                    # gate_hold's partial fit: pos_body evaluated inside the rewind
                    tw.call("update_landmark_body", lambda e: e.R.T @ (p_L - e.p), p_L, V, cap_us=cap)
            if k % 97 == 0:
                tw.call("reanchor", p=rng.choice([None, tw.a.p + 1.0]), v=rng.choice([None, np.zeros(3)]),
                        q=rng.choice([None, tw.a.q * 1.001]), sigma_p=rng.choice([None, 1.0]),
                        sigma_v=rng.choice([None, 0.5]), sigma_yaw=rng.choice([None, 0.3]), why="test")
        if k % 50 == 0:
            tw.call("euler")
            tw.call("yaw_H")
            tw.call("is_stale", t_us - rng.choice([0, 100000, 3000000]))
    return tw


def test_py_hypot():
    """CPython 3.10's math.hypot, ported: random, scaled, subnormal and special values."""
    rng = random.Random(1)
    vals = [0.0, -0.0, 1.0, -1.0, 3.0, 4.0, 1e-300, 5e-324, 1e300, 1.7e308, math.inf, -math.inf, math.nan,
            2.2250738585072014e-308, 1e-320]
    pairs = [(x, y) for x in vals for y in vals]
    for _ in range(300000):
        e = rng.choice([0, 0, 0, -3, 3, -200, 200, -1070, 300])
        pairs.append((rng.uniform(-1, 1) * 10.0 ** e, rng.uniform(-1, 1) * 10.0 ** rng.choice([e, e, 0, -5])))
    for x, y in pairs:
        a, b = math.hypot(x, y), C.py_hypot(x, y)
        assert (a == b and math.copysign(1, a) == math.copysign(1, b)) or (a != a and b != b), (x, y, a, b)


def test_rotations():
    rng = random.Random(2)
    for _ in range(100000):
        q = np.array([rng.gauss(0, 1) for _ in range(4)])
        if rng.random() < 0.5:
            q = q / np.linalg.norm(q)
        assert bits(rotations.quat_to_euler(q), C.quat_to_euler(q)), q
        r, p, y = (rng.uniform(-4, 4) for _ in range(3))
        assert bits(rotations.euler_to_quat(r, p, y), C.euler_to_quat(r, p, y)), (r, p, y)


def test_sessions():
    for seed in range(40):
        session(random.Random(seed))


def test_stale_and_reset():
    """A reset makes every earlier capture stale, inside a scope and out."""
    rng = random.Random(7)
    tw = session(rng, n_ticks=400)
    t = tw.a.t_us
    tw.call("reanchor", sigma_p=2.0, why="test")
    for cap in (t - 10000, t, t + 1, None):
        ca, cb = tw.a.rewind_scope(cap), tw.b.rewind_scope(cap)
        assert ca.__enter__() == cb.__enter__()
        try:
            tw.call("update_landmark_body", np.array([3.0, 0.1, 0.2]), np.array([5.0, 1.0, -1.0]), np.eye(3) * 0.2,
                    cap_us=cap)
        finally:
            ca.__exit__(None, None, None)
            cb.__exit__(None, None, None)
        assert state_diff(tw.a, tw.b) is None
    assert tw.a.n_stale == tw.b.n_stale > 0


def test_level_fc_in_flight():
    """LEVEL_FC_IN_FLIGHT False (the C++ orchestration's): the FC's roll/pitch fuse while unarmed and not once armed."""
    def fused(flag, armed):
        was = eskf15.LEVEL_FC_IN_FLIGHT
        eskf15.LEVEL_FC_IN_FLIGHT = flag
        try:
            e = FULL(spawn_yaw=0.0)
        finally:
            eskf15.LEVEL_FC_IN_FLIGHT = was
        e.seed_from_rest(np.array([0.0, 0.0, -9.81]), yaw=0.0)
        if armed:
            e.set_armed(True)
        e.predict(np.array([0.3, 0.0, -9.81]), np.zeros(3), 0.005, 10**7)
        return e.update_level_fc(0.02, -0.01, cap_us=10**7) is not None
    assert fused(True, True) and fused(True, False), "flown: fused armed and unarmed"
    assert fused(False, False), "off: still fused before the arm"
    assert not fused(False, True), "off: not fused once armed"


def main():
    if FLOWN is None:
        print("SKIP", SKIP)
        return 0
    fails = 0
    for name, f in sorted(globals().items()):
        if name.startswith("test_") and callable(f):
            try:
                f()
                print("PASS", name)
            except AssertionError as e:
                fails += 1
                print("FAIL", name, str(e)[:3000])
    print("ALL PASS" if not fails else f"{fails} FAILED")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
