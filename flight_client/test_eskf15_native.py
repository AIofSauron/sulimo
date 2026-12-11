"""The C++ ESKF (eskf15_native, native/eskf) against the Python reference (eskf15.ESKF15Py).

    native/build.sh eskf                                   # once per Python
    python3 -m pytest flight_client/test_eskf15_native.py -q
    python3 flight_client/test_eskf15_native.py            # the same, without pytest

Skipped when the module is not built. Bit-identity is asserted where numpy's BLAS is the
reference one (Ubuntu's numpy 1.21.5 -- `python3 -s` here, the boards'
version); with OpenBLAS (pip numpy 2.x) the states must agree to 1e-9 relative and every
accept/reject must match. The long comparisons are tools/native/eskf_equiv.py.

Copied into this repository from the old one (afecd4d) on 2026-09-24: the C++ ESKF is what
flew 0185 (--native both). Linux-only in practice -- the module is built on the board or under
WSL (native/build.sh eskf); on a laptop without it every check skips. tools/native/ is not
carried here, so the synthetic-flight comparison that imports eskf_equiv skips too.
"""
import copy
import math
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "tools", "native"))

import eskf15  # noqa: E402

try:
    import eskf15_native  # noqa: E402
    NAT = eskf15_native.make_native_class(eskf15)
    # the base NAT was built on, taken WITH it: test_eskf15_gravity_seed importlib.reload()s eskf15 in the
    # whole suite's one process, which rebinds eskf15.ESKF15Base to a new class object, and the identity
    # checks below then failed in the suite and passed alone (2026-10-13)
    BASE = eskf15.ESKF15Base
    SKIP = None
except ImportError as e:            # not built for this Python
    NAT = None
    BASE = None
    SKIP = str(e)

try:
    import pytest
    needs_native = pytest.mark.skipif(NAT is None, reason=f"native module not built: {SKIP}")
except ImportError:                 # plain-script mode
    pytest = None

    def needs_native(f):
        return f

REF = eskf15.ESKF15Py


def reference_blas():
    """True when numpy's matmul is the reference BLAS's order (no FMA): then the port is
    bit-identical, so the tests demand it."""
    rng = np.random.default_rng(0)
    for _ in range(200):
        A, B = rng.normal(size=(3, 3)), rng.normal(size=(3, 3))
        naive = np.array([[(A[i, 0] * B[0, j] + A[i, 1] * B[1, j]) + A[i, 2] * B[2, j] for j in range(3)]
                          for i in range(3)])
        if not np.array_equal(A @ B, naive):
            return False
    return True


EXACT = reference_blas()


def same(a, b, rtol=1e-9):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if EXACT:
        return a.shape == b.shape and bool(np.all((a == b) | (np.isnan(a) & np.isnan(b))))
    return a.shape == b.shape and np.allclose(a, b, rtol=rtol, atol=1e-12 * max(1.0, float(np.max(np.abs(a)))),
                                              equal_nan=True)


def pair(**kw):
    return REF(**kw), NAT(**kw)


def seeded(**kw):
    r, n = pair(spawn_yaw=0.2, **kw)
    rng = np.random.default_rng(5)
    A = np.array([0.03, -0.02, -9.79]) + rng.normal(0, 0.01, (200, 3))
    W = rng.normal(0, 0.001, (200, 3))
    for e in (r, n):
        e.seed_from_rest(A.mean(axis=0), w_samples=W, yaw=0.2)
    return r, n


def drive(r, n, k0, k1, rate=200.0, armed_at=None, moving=True):
    """The same IMU samples into both; returns the last stamp."""
    for k in range(k0, k1):
        t = 10.0 + k / rate
        s = k / rate
        a = np.array([0.5 * math.sin(s), 0.3 * math.cos(0.7 * s), -9.79 - 0.2 * math.sin(1.3 * s)]) if moving \
            else np.array([0.03, -0.02, -9.79])
        w = np.array([0.1 * math.sin(0.9 * s), 0.08 * math.cos(1.1 * s), 0.2 * math.sin(0.3 * s)]) if moving \
            else np.zeros(3)
        for e in (r, n):
            e.predict(a, w, 1.0 / rate, t_us=int(t * 1e6))
            if armed_at is not None and k == armed_at:
                e.set_armed(True)
    return int((10.0 + (k1 - 1) / rate) * 1e6)


def assert_state(r, n):
    for f in ("p", "v", "q", "ab", "wb", "P", "g_ned"):
        assert same(getattr(r, f), getattr(n, f)), f
    assert r.t_us == n.t_us and r.armed == n.armed and r.at_rest == n.at_rest
    assert len(r._buf) == len(n._buf)
    assert len(r.updates) == len(n.updates)
    assert r.n_predict == n.n_predict and r.n_dt_reject == n.n_dt_reject


# ------------------------------------------------------------------------ tests --
@needs_native
def test_api_surface():
    r, n = pair()
    # the diag(s_a) cache lives in C++; weak references work without the slot
    missing = set(dir(r)) - set(dir(n)) - {"_Dsa", "_Dsa_src", "__weakref__"}
    assert not missing, missing
    assert isinstance(n.P, np.ndarray) and n.P.shape == (15, 15) and n.P.dtype == np.float64
    assert n.p.flags.writeable and n.P.flags.c_contiguous


@needs_native
def test_the_native_class_is_a_real_subclass():
    """Until 2026-09-20 the native class CLASS-ASSIGNED 32 of the reference's
    unbound functions onto a pybind11 subclass. They are inherited now, and the
    MRO order is load-bearing: Core must precede ESKF15Base or the Python
    numerics would shadow the C++ ones."""
    mro = NAT.__mro__
    assert BASE in mro, "the native class must inherit the shared base"
    assert mro.index(eskf15_native.Core) < mro.index(BASE),         f"MRO puts ESKF15Base before Core: {[c.__name__ for c in mro]}"
    assert NAT.BACKEND == "native" and eskf15.PythonESKF15.BACKEND == "python"


@needs_native
def test_the_shared_methods_are_inherited_not_copied():
    """The 32 names that used to be re-bound. Each must resolve to the SAME
    function object as the base's -- a copy would drift, and a rename would
    silently degrade the native class to the Python path."""
    SHARED = ("state", "pos_cov", "inject_collision_burst", "inject_coast_pos_walk",
              "launch_state", "euler", "seed_from_rest", "at_rest_residual",
              "rewind_scope", "apply_at", "_record", "nis_stats", "landmark_S",
              "update_position", "update_velocity", "update_velocity_along",
              "update_drag_body", "drag_H", "thrust_c", "update_model_fuse", "yaw_H",
              "update_yaw", "update_at_rest", "update_zupt", "update_level_fc",
              "_apply_level_fc", "mark_reset", "_stale", "set_armed", "cov_is_healthy",
              "sigma", "_restore")
    assert len(SHARED) == 32   # the list is the DOCUMENTED set; the closure below is the invariant
    base = BASE
    for name in SHARED:
        assert hasattr(base, name), f"{name} left ESKF15Base"
        assert getattr(NAT, name) is getattr(base, name),             f"{name} is not the base's function on the native class"


@needs_native
def test_no_base_method_is_silently_shadowed_by_the_cpp_class():
    """The closure check the hand-typed lists cannot give.

    A method added to ESKF15Base that Core also happens to define is won by Core
    (MRO), so the Python logic is shadowed with nothing to say so. Every such name
    must be one we MEANT to come from C++.
    """
    base = BASE
    meant = {"predict", "transition_matrix", "_propagate_cov", "_inflate_for_gap",
             "_update_rest_state", "_push_snapshot", "_mark_pad", "_inflate_abz",
             "landmark_H", "_inject", "_restore", "reset", "__init__", "__doc__"}
    shadowed = set()
    for name in dir(base):
        if name.startswith("__") and name not in ("__init__",):
            continue
        b = getattr(base, name, None)
        if not callable(b):
            continue
        if name in vars(NAT):          # explicitly overridden: intentional, and visible
            continue
        if getattr(NAT, name, None) is not b:
            shadowed.add(name)
    unexpected = shadowed - meant
    assert not unexpected, (
        f"these ESKF15Base methods are silently won by the C++ class: {sorted(unexpected)}. "
        f"Either they are meant to come from C++ (add them to `meant`) or the Python "
        f"logic in them is being skipped in flight.")


@needs_native
def test_the_cpp_methods_come_from_core():
    """The other half of the MRO contract: these must NOT resolve to the base."""
    for name in ("predict", "_propagate_cov", "_push_snapshot", "_mark_pad",
                 "landmark_H", "_inject", "_inflate_for_gap", "_update_rest_state"):
        assert getattr(NAT, name) is not getattr(BASE, name),             f"{name} resolves to the Python base on the native class"


@needs_native
def test_make_estimator_picks_a_backend():
    assert eskf15.make_estimator("python") is eskf15.PythonESKF15
    nat = eskf15.make_estimator("native")      # a fresh class per call, by design
    assert nat.BACKEND == "native" and eskf15.ESKF15Base in nat.__mro__
    try:
        eskf15.make_estimator("cuda")
    except ValueError as e:
        assert "cuda" in str(e) and "native" in str(e)
    else:
        raise AssertionError("an unknown backend must raise")


@needs_native
def test_short_flight_matches():
    try:
        from eskf_equiv import synthetic          # tools/native/eskf_equiv.py, not in this repository
    except ImportError as e:
        if pytest is not None:
            pytest.skip("tools/native/eskf_equiv.py is not carried here (docs/history/provenance.md): %s" % e)
        print("SKIP test_short_flight_matches: tools/native/eskf_equiv.py is not carried here")
        return
    for variant in ("default", "sim", "euler"):
        st = synthetic(seconds=6.0, seed=3, variant=variant, verbose=False, exact=EXACT)
        assert not st.decision_mismatch, (variant, st.decision_mismatch[:3])
        assert st.max_rel_P < 1e-9 and st.max_dp < 1e-9, (variant, st.report())
        if EXACT:
            assert st.exact_calls == st.calls, (variant, st.report())


@needs_native
def test_arrays_are_the_filters_like_the_reference():
    r, n = seeded()
    drive(r, n, 0, 5)
    held_r, held_n = r.P, n.P              # an array a caller keeps across an update
    before_r, before_n = held_r.copy(), held_n.copy()
    drive(r, n, 5, 6)
    assert np.array_equal(held_n, before_n) and not np.array_equal(n.P, before_n)
    assert np.array_equal(held_r, before_r) and not np.array_equal(r.P, before_r)
    for e in (r, n):                        # a write into the attribute writes the filter
        e.P[eskf15.IP, :] = 0.0
        e.P[:, eskf15.IP] = 0.0
        e.P[eskf15.IP, eskf15.IP] = np.eye(3) * 0.25
        x = e.p
        x[0] += 1.0
        e.v = np.array([0.1, 0.2, 0.3])       # (a list would break the reference's predict)
        e.P = 0.5 * (e.P + e.P.T)
    assert n.P[0, 0] == 0.25 and n.P[0, 5] == 0.0 and n.p[0] == r.p[0]
    drive(r, n, 6, 10)
    assert_state(r, n)


@needs_native
def test_fixes_in_a_scope_and_callable_pos_body():
    r, n = seeded()
    drive(r, n, 0, 40, armed_at=20)
    cap = int((10.0 + 25 / 200.0) * 1e6)
    pL, nL = np.array([6.0, 1.0, -1.35]), np.array([1.0, 0.0, 0.0])
    V = np.diag([0.3, 0.2, 0.2]) ** 2
    seen = {}
    res = {}
    for name, e in (("r", r), ("n", n)):
        with e.rewind_scope(cap) as rewound:
            assert rewound
            assert e._rw_scope["cap_us"] == cap and e.t_us <= cap

            def pos_body(f, name=name):              # evaluated at the capture epoch
                seen[name] = (f.t_us, np.asarray(f.p).copy())
                return np.asarray(f.R).T @ (pL - np.asarray(f.p)) + [0.05, -0.02, 0.01]
            a = e.update_landmark_body(pos_body, pL, V, cap_us=cap, att_gain_scale=1.0)
            b = e.update_normal_body(np.asarray(e.R).T @ nL + [0.0, 0.02, 0.0], nL, 0.08, cap_us=cap)
            c = e.update_landmark_body(np.array([4.0, 0.0, 0.0]), pL, V, cap_us=cap + 1)    # rides along
        res[name] = (a, b, c)
    assert seen["r"][0] == seen["n"][0] <= cap and same(seen["r"][1], seen["n"][1])
    for x, y in zip(res["r"], res["n"]):
        assert type(y) is eskf15.UpdateResult
        assert x.accepted == y.accepted and x.name == y.name and x.dof == y.dof
        assert same(x.nis, y.nis) and same(x.innov, y.innov)
        assert x.rewound_ms == y.rewound_ms or (math.isnan(x.rewound_ms) and math.isnan(y.rewound_ms))
    assert n.updates[-1] is res["n"][2] and n.last_update is res["n"][2]
    assert r.nis_stats() == n.nis_stats() if EXACT else r.nis_stats()[1:] == n.nis_stats()[1:]
    assert_state(r, n)
    for e in (r, n):                                   # older than the buffer: dropped, not applied at now
        u = e.update_landmark_body(np.array([4.0, 0.0, 0.0]), pL, V, cap_us=cap - 5_000_000)
        assert u.name == "stale" and not u.accepted and math.isnan(u.rewound_ms) and e.n_stale == 1
        with e.rewind_scope(None) as rw:
            assert rw is False
    assert_state(r, n)


@needs_native
def test_pad_updates_survive_a_rewind():
    """_mark_pad: a fix captured before the pad updates re-applies them (the 2026-09-18 class of bug)."""
    r, n = seeded()
    for k in range(0, 300):
        t_us = int((10.0 + k / 200.0) * 1e6)
        a = np.array([0.03, -0.02, -9.79])
        for e in (r, n):
            e.predict(a, np.zeros(3), 1 / 200.0, t_us=t_us)
            if not e.update_at_rest(a, np.zeros(3)) and k > 250:
                e.update_zupt()
    cap = int((10.0 + 280 / 200.0) * 1e6)
    for e in (r, n):
        e.update_landmark_body(np.array([5.0, 0.2, 0.0]), np.array([5.0, 0.0, -0.0]), np.eye(3) * 0.1, cap_us=cap)
    assert [u.name for u in r.updates[-12:]] == [u.name for u in n.updates[-12:]]
    assert_state(r, n)
    assert [b["pad"] is None for b in r._buf] == [b["pad"] is None for b in n._buf]


@needs_native
def test_rest_test_reads_a_rest_and_survives_a_rewind():
    """predict(..., a_rest): the at-rest test reads a_rest, not the integrated a_m (the C++ estimator's lead,
    ESKF15_ACC_LAG_S, amplifies the accelerometer's count steps); a rewind replays it with each sample."""
    r, n = seeded()
    quiet = np.array([0.03, -0.02, -9.79])
    for k in range(0, 200):
        t_us = int((10.0 + k / 200.0) * 1e6)
        a_m = quiet + np.array([0.0, 0.0, 0.2 if k % 2 else -0.2])    # past REST_A: what a lead makes of count steps
        for e in (r, n):
            e.predict(a_m, np.zeros(3), 1 / 200.0, t_us=t_us, a_rest=quiet)
    assert r.at_rest and n.at_rest                          # the raw sample is at rest; a_m alone never is
    assert same(r._buf[-1]["a_rest"], quiet) and same(n._buf[-1]["a_rest"], quiet)
    cap = int((10.0 + 150 / 200.0) * 1e6)
    for e in (r, n):
        e.update_landmark_body(np.array([5.0, 0.2, 0.0]), np.array([5.0, 0.0, -0.0]), np.eye(3) * 0.1, cap_us=cap)
        assert e.at_rest                                    # the replay re-ran the test on a_rest
    assert_state(r, n)
    r2, n2 = seeded()                                       # without a_rest: a_m, as before
    for k in range(0, 200):
        for e in (r2, n2):
            e.predict(quiet + np.array([0.0, 0.0, 0.2 if k % 2 else -0.2]), np.zeros(3), 1 / 200.0,
                      t_us=int((10.0 + k / 200.0) * 1e6))
    assert not r2.at_rest and not n2.at_rest
    assert_state(r2, n2)


@needs_native
def test_level_fc_survives_a_rewind():
    """An FC-level update made at now is re-applied when a later fix rewinds past it."""
    r, n = seeded()
    drive(r, n, 0, 40, armed_at=20)
    for e in (r, n):
        u = e.update_level_fc(0.02, -0.01, cap_us=int((10.0 + 39 / 200.0) * 1e6) + 500)
        assert u is not None and u.accepted
    t_last = drive(r, n, 40, 70)
    P_before = r.P.copy()
    for e in (r, n):
        with e.rewind_scope(t_last - 160_000) as rw:        # two samples before the update
            assert rw
    assert same(r.P, P_before, rtol=1e-12)                 # a replay with nothing new changes nothing
    assert [b["pad"] for b in r._buf if b["pad"]][0][0][0] == "level_fc"
    assert [b["pad"] is None for b in r._buf] == [b["pad"] is None for b in n._buf]
    assert_state(r, n)


@needs_native
def test_a_reset_is_not_undone_by_an_earlier_fix():
    """mark_reset: a fix captured before the reset is dropped, a later one rewinds normally."""
    r, n = seeded()
    t_last = drive(r, n, 0, 40)
    for e in (r, n):
        e.p = np.array([-0.8, 0.5, -0.8])
        e.mark_reset()
    t_last = drive(r, n, 40, 70)
    pL, V = np.array([6.0, 1.0, -1.35]), np.eye(3) * 0.04
    for e in (r, n):
        u = e.update_landmark_body(np.array([6.0, 0.4, -0.5]), pL, V, cap_us=int((10.0 + 30 / 200.0) * 1e6))
        assert u.name == "stale" and e.n_stale == 1 and abs(e.p[0] + 0.8) < 0.05
        u = e.update_landmark_body(np.array([6.0, 0.4, -0.5]), pL, V, cap_us=t_last - 100_000 + 1_000)
        assert u.name == "landmark" and u.rewound_ms > 90.0
    assert_state(r, n)


@needs_native
def test_arm_inflation_survives_a_rewind():
    r, n = seeded()
    drive(r, n, 0, 20, moving=False)
    for e in (r, n):
        e.set_armed(True)
        assert e._abz_inflate_us == e.t_us
    drive(r, n, 20, 60)
    cap = int((10.0 + 10 / 200.0) * 1e6)      # before the arm epoch: the replay passes it
    for e in (r, n):
        e.update_landmark_body(np.array([5.0, 0.2, 0.1]), np.array([5.0, 0.0, 0.0]), np.eye(3) * 0.1, cap_us=cap)
    assert_state(r, n)


@needs_native
def test_gaps_duplicates_and_bad_samples():
    r, n = seeded()
    for e in (r, n):
        assert e.predict([0.0, 0.0, -9.8], [0.0, 0.0, 0.0], 0.005, t_us=1000)
        assert not e.predict([0.0, 0.0, -9.8], [0.0, 0.0, 0.0], 0.0, t_us=1000)          # duplicate stamp
        assert not e.predict([0.0, 0.0, -9.8], [0.0, 0.0, 0.0], 0.5, t_us=501000)        # gap: inflate
        assert not e.predict([np.nan, 0.0, -9.8], [0.0, 0.0, 0.0], 0.005, t_us=506000)   # not finite
        assert e.predict([0.0, 0.0, -9.8], [0.0, 0.0, 0.0], 0.005, t_us=511000.5)        # a float stamp
    assert_state(r, n)
    assert isinstance(n.t_us, float) and n._buf[-1]["t_us"] == 511000
    for e in (r, n):                  # ekf.py's respawn: the buffer is stale by construction
        e._buf = []
        e.predict([0.0, 0.0, -9.8], [0.0, 0.0, 0.0], 0.005, t_us=516000)
    assert_state(r, n)
    assert len(n._buf) == 1 and not n._buf[:0]


@needs_native
def test_joint_nis_and_landmark_H():
    r, n = seeded()
    drive(r, n, 0, 30)
    items = [(np.array([5.0, 0.3, 0.1]), np.array([5.0, 0.0, 0.0]), np.eye(3) * 0.1),
             (np.array([9.0, -1.0, 0.2]), np.array([9.0, -1.2, 0.0]), np.diag([0.2, 0.1, 0.1]))]
    a, b = r.joint_landmark_nis(items), n.joint_landmark_nis(items)
    assert a[1] == b[1] == 6 and same(a[0], b[0])
    assert n.joint_landmark_nis([]) == (0.0, 0)
    for pL in (np.array([3.0, 1.0, -1.0]), [1.0, 2.0, 3.0]):
        (H1, h1), (H2, h2) = r.landmark_H(pL), n.landmark_H(pL)
        assert same(H1, H2) and same(h1, h2)
    assert same(r.R, n.R) and same(r.euler(), n.euler())


@needs_native
def test_copy_and_reset():
    r, n = seeded()
    drive(r, n, 0, 30)
    c, d = copy.deepcopy(n), copy.deepcopy(n)
    d.P[0, 0] = 123.0
    assert n.P[0, 0] != 123.0 and c.P[0, 0] != 123.0
    drive(r, c, 30, 40)
    assert_state(r, c)
    for e in (r, n):
        e.reset(p=[1.0, 2.0, 3.0], q=[1.0, 0.0, 0.0, 0.1])
    assert_state(r, n)
    assert len(n._buf) == 0 and n.updates == [] and n._rw_scope is None


@needs_native
def test_switch_and_reload():
    """the ESKF15_NATIVE parameter (true) makes eskf15.ESKF15 the native class, through importlib.reload too
    (test_eskf15_gravity_seed.py reloads with other ESKF15_* settings)."""
    code = (
        "import importlib, os, sys\n"
        f"sys.path.insert(0, {HERE!r})\n"
        "import params; params.override({'ESKF15_NATIVE': True}, 'test')\n"
        "import eskf15\n"
        "assert getattr(eskf15.ESKF15, 'NATIVE', False) and eskf15.ESKF15Py.__name__ == 'PythonESKF15'\n"
        "import params; params._reset_for_tests(); params.override({'ESKF15_NATIVE': True, 'ESKF15_G_FROM_SEED': 0.0}, 'test')\n"
        "eskf15 = importlib.reload(eskf15)\n"
        "e = eskf15.ESKF15(spawn_yaw=0.0)\n"
        "assert getattr(type(e), 'NATIVE', False)\n"
        "e.seed_from_rest([0.0, 0.0, -9.79])\n"
        "assert e.g_seed is None and e.g_ned[2] == 9.81\n"
        "params._reset_for_tests(); params.override({'ESKF15_NATIVE': False}, 'test')\n"
        "eskf15 = importlib.reload(eskf15)\n"
        "assert eskf15.ESKF15 is eskf15.ESKF15Py\n"
        "print('ok')\n")
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert p.returncode == 0 and p.stdout.strip() == "ok", p.stderr


def test_default_is_the_reference():
    code = (f"import sys; sys.path.insert(0, {HERE!r}); import eskf15; "
            "assert eskf15.ESKF15 is eskf15.ESKF15Py and not eskf15.NATIVE; "
            "assert 'eskf15_native' not in sys.modules; print('ok')")
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert p.returncode == 0 and p.stdout.strip() == "ok", p.stderr


if __name__ == "__main__":
    if NAT is None:
        print(f"SKIP: native module not built ({SKIP})")
        sys.exit(0)
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except Exception as ex:           # noqa: BLE001
                fails += 1
                print(f"FAIL {name}: {type(ex).__name__}: {ex}")
    print(f"{'all checks passed' if not fails else f'{fails} failed'} (bit-identical expected: {EXACT})")
    sys.exit(1 if fails else 0)
