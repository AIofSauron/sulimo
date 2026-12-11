#!/usr/bin/env python3
"""Stage 2c of the C++ port: start_sequence.Estimator in C++ (seqlib.native_est.NativeEstimator,
native/eskf/estimator.cpp) against start_sequence.Estimator, the wrapper that flew 0185.

    python3 -s onboard/test_native_est.py

Both over the stage-2a filter (ESKF15_NATIVE_FULL; test_eskf15_full.py holds that one to the
flown class), fed the same raw MSP counts and FC attitudes: samples before the seed, a rest
window, the seed, the pad with and without on_pad, the arm, flight with the FC's attitude,
gaps in the IMU. After every call: the `est` records published (values and types), pose(),
motion(), the pad-ZUPT count and the filters' whole state.

Linux / WSL with native/build.sh eskf; skips where it is not built.
"""
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for _p in (os.path.join(HERE, "msp"), HERE, os.path.join(REPO, "flight_client")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import params  # noqa: E402

try:
    import _eskf15_native  # noqa: E402,F401
    params.override({"ESKF15_NATIVE": True, "ESKF15_NATIVE_FULL": True}, "test_native_est")
    import numpy as np  # noqa: E402
    import start_sequence as ss  # noqa: E402
    from seqlib import native_est  # noqa: E402
    SKIP = None
except ImportError as e:
    SKIP = str(e)
    if "pytest" in sys.modules:
        import pytest
        pytest.skip(f"native module not built: {SKIP}", allow_module_level=True)


class Log:
    def __init__(self):
        self.rows = []

    def pub(self, topic, fields, values, t):
        self.rows.append((topic, tuple(fields), tuple(values), t))

    def event(self, *a):
        pass


def same(a, b):
    if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return list(a) == list(b) and all(same(a[k], b[k]) for k in a)
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        a, b = np.asarray(a, float), np.asarray(b, float)
        return a.shape == b.shape and bool(np.all((a == b) | (np.isnan(a) & np.isnan(b))))
    if a is None or b is None:
        return a is b
    if isinstance(a, (float, np.floating)) and isinstance(b, (float, np.floating)):
        return float(a) == float(b) or (a != a and b != b)
    return type(a) is type(b) and a == b


def filters_same(x, y):
    return all(np.array_equal(getattr(x, k), getattr(y, k)) for k in ("p", "v", "q", "ab", "wb", "P", "g_ned")) \
        and x.t_us == y.t_us and x.armed == y.armed and x.at_rest == y.at_rest and x._buf_len() == y._buf_len()


def raw(rng, flying):
    if flying:
        acc = [int(rng.gauss(0, 60)), int(rng.gauss(0, 60)), int(rng.gauss(-512, 80))]
        gyr = [int(rng.gauss(0, 150)) for _ in range(3)]
    else:
        acc = [int(rng.gauss(3, 2)), int(rng.gauss(-2, 2)), int(rng.gauss(-511, 2))]
        gyr = [int(rng.gauss(1, 1)) for _ in range(3)]
    return acc, gyr


def session(seed):
    rng = random.Random(seed)
    clock = {"t": 1000.0 + rng.uniform(0, 100)}
    ss.mono = native_est.mono = lambda: clock["t"]            # one session clock for both
    axes = ss.ImuAxes(rng.choice(["x,-y,-z", "x,y,z", "-y,x,z"]))
    kw = dict(accel_scale=rng.choice([None, [1.01, 0.99, 1.003]]), sigma_wb0=rng.choice([None, 0.004]))
    la, lb = Log(), Log()
    A = ss.Estimator(axes, 0.3, la, **kw)
    B = native_est.NativeEstimator(axes, 0.3, lb, **kw)
    assert type(A.e).__name__ == type(B.e).__name__ == "FullNativeESKF15"

    def imu(flying, dt=0.005):
        clock["t"] += dt
        acc, gyr = raw(rng, flying)
        A.on_imu(clock["t"], acc, gyr)
        B.on_imu(clock["t"], acc, gyr)

    def check(what):
        pa, pb = A.pose(), B.pose()                             # B's pose() drains its queue first (2d)
        assert same(la.rows, lb.rows), (seed, what, "est records", la.rows[-1:], lb.rows[-1:])
        assert same(pa, pb), (seed, what, "pose")
        for win in (0.5, 2.0):
            assert same(A.motion(win), B.motion(win)), (seed, what, "motion", A.motion(win), B.motion(win))
        assert A.n_pad_zupt == B.n_pad_zupt, (seed, what, "n_pad_zupt")
        assert filters_same(A.e, B.e), (seed, what, "filter")

    for _ in range(40):                                         # before the seed: no predict
        imu(False)
    check("pre-seed")
    # the rest window: the sleep is where the samples arrive
    n_rest = rng.choice([0, 1, 5, 60, 150])
    stats = {}
    for est, mod in ((A, ss), (B, native_est)):
        feed = random.Random(seed * 7 + 1)

        def sleep(s, est=est, feed=feed):
            for k in range(n_rest):
                acc, gyr = raw(feed, False)
                est.on_imu(clock["t"] + 0.005 * (k + 1), acc, gyr)
        real = mod.time.sleep
        mod.time.sleep = sleep
        try:
            stats[mod] = est.rest_window(0.5)
        finally:
            mod.time.sleep = real
    clock["t"] += 0.005 * n_rest
    assert same(stats[ss], stats[native_est]), (seed, "rest stats", stats[ss], stats[native_est])
    if stats[ss]["n"] == 0:
        return
    yaw = rng.uniform(-3, 3)
    assert same(A.seed(stats[ss], yaw), B.seed(stats[native_est], yaw)), (seed, "seed residual")
    check("seed")
    for k in range(rng.choice([150, 400])):                     # the pad
        if k == 60:
            A.on_pad = B.on_pad = True
        imu(False, dt=rng.choice([0.005, 0.005, 0.0049, 0.0125]))
        if k % 4 == 0:
            r, p = rng.gauss(0, 1), rng.gauss(0, 1)
            A.on_attitude(clock["t"], r, p)
            B.on_attitude(clock["t"], r, p)
    check("pad")
    A.set_armed()
    B.set_armed()
    check("arm")
    for k in range(600):                                        # flight
        imu(True, dt=rng.choice([0.005, 0.005, 0.005, 0.03]))
        if k % 3 == 0:
            r, p = rng.gauss(0, 8), rng.gauss(0, 8)
            A.on_attitude(clock["t"], r, p)
            B.on_attitude(clock["t"], r, p)
        if k % 50 == 0:
            check(f"flight {k}")
    check("end")
    return len(la.rows)


def test_sessions():
    n = 0
    for seed in range(25):
        n += session(seed) or 0
    assert n > 1000, n


def test_acc_lag():
    """ESKF15_ACC_LAG_S (EstimatorCore consts ACC_LAG_S): on an accelerometer that ramps, the led filter is the one fed
    the ramp acc_lag_s ahead; a sample after a gap is predicted without the lead; 0 changes nothing."""
    import eskf15
    lag = 0.017
    consts = dict(G=float(ss.G), ACC_1G=float(ss.ACC_1G), GYRO_PER_DPS=float(ss.GYRO_PER_DPS),
                  PAD_UPDATE_MIN_DT=float(ss.PAD_UPDATE_MIN_DT))
    axes = np.eye(3)

    def make(acc_lag):
        e = eskf15.ESKF15(spawn_yaw=0.0)
        c = _eskf15_native.EstimatorCore(e, axes, dict(consts, ACC_LAG_S=acc_lag))
        t = 100.0
        c.rest_begin()
        for _ in range(100):
            t += 0.005
            c.on_imu(t, (0.0, 0.0, -512.0), (0.0, 0.0, 0.0))
        st = c.rest_end()
        c.seed(st["a_mean"], st["w_samples"], 0.0)
        for _ in range(20):
            t += 0.005
            c.on_imu(t, (0.0, 0.0, -512.0), (0.0, 0.0, 0.0))
        c.set_armed()
        return e, c, t

    slope = np.array([400.0, -250.0, -120.0])          # counts a second, from the pad's (0, 0, -512)
    base = np.array([0.0, 0.0, -512.0])
    A, ca, t0 = make(lag)                              # the lead, fed the ramp
    B, cb, _ = make(0.0)                               # no lead, fed the ramp lag ahead
    C, cc, _ = make(0.0)                               # no lead, fed the ramp: the lead must move the state
    t = t0
    for k in range(1, 201):
        t = t0 + 0.005 * k
        cnt = base + slope * (t - t0)
        ca.on_imu(t, tuple(cnt), (0.0, 0.0, 0.0))
        cb.on_imu(t, tuple(cnt + slope * lag), (0.0, 0.0, 0.0))
        cc.on_imu(t, tuple(cnt), (0.0, 0.0, 0.0))
    pa, pb, pc = ca.pose(), cb.pose(), cc.pose()
    for i in (0, 1):                                   # p, v
        assert np.allclose(pa[i], pb[i], rtol=0, atol=1e-9), ("lead != ramp ahead", i, pa[i], pb[i])
    assert np.linalg.norm(np.asarray(pa[1]) - np.asarray(pc[1])) > 1e-3, ("the lead moved nothing", pa[1], pc[1])
    # a gap (over acc_lead_max_dt 0.05 s): that sample's specific force is the sample's own
    t += 0.08
    cnt = base + slope * (t - t0)
    ca.on_imu(t, tuple(cnt), (0.0, 0.0, 0.0))
    cb.on_imu(t, tuple(cnt), (0.0, 0.0, 0.0))
    pa, pb = ca.pose(), cb.pose()
    assert np.allclose(pa[1], pb[1], rtol=0, atol=1e-9), ("a gap was led", pa[1], pb[1])


def test_acc_lag_not_on_the_pad():
    """Before the liftoff (the filter not armed) ESKF15_ACC_LAG_S leads nothing: the pad's specific force is the ground's
    constant reaction, and the one-sample lead only multiplied the armed pad's vibration, which the pad ZUPT turned
    into roll / pitch (up to 1.9 deg by the liftoff on Gollum's logs). The predict, the at-rest test and the rest
    updates all read the raw sample there; after the arm the lead applies (test_acc_lag)."""
    import eskf15
    consts = dict(G=float(ss.G), ACC_1G=float(ss.ACC_1G), GYRO_PER_DPS=float(ss.GYRO_PER_DPS),
                  PAD_UPDATE_MIN_DT=float(ss.PAD_UPDATE_MIN_DT))
    rng = random.Random(7)
    noise = [(rng.gauss(0, 9), rng.gauss(0, 9), rng.gauss(0, 9)) for _ in range(600)]

    def run(acc_lag):
        e = eskf15.ESKF15(spawn_yaw=0.0)
        c = _eskf15_native.EstimatorCore(e, np.eye(3), dict(consts, ACC_LAG_S=acc_lag))
        t = 100.0
        c.rest_begin()
        for _ in range(100):
            t += 0.005
            c.on_imu(t, (0.0, 0.0, -512.0), (0.0, 0.0, 0.0))
        st = c.rest_end()
        c.seed(st["a_mean"], st["w_samples"], 0.0)
        c.on_pad = True
        ar = []
        for k, (nx, ny, nz) in enumerate(noise):                 # the armed pad: 9 counts sd, irregular stamps
            t += 0.005 if k % 3 else 0.0015
            c.on_imu(t, (nx, ny, -512.0 + nz), (0.0, 0.0, 0.0))
            ar.append(e.at_rest)
        return c.pose(), ar

    (pa, va, ea, _), ra = run(0.013)
    (pb, vb, eb, _), rb = run(0.0)
    for x, y in ((pa, pb), (va, vb), (ea, eb)):
        assert np.array_equal(np.asarray(x), np.asarray(y)), ("the lead moved the pad's state", x, y)
    assert ra == rb, "the lead changed the at-rest test on the pad"


def main():
    if SKIP:
        print("SKIP", SKIP)
        return 0
    rc = 0
    for name, fn in (("test_sessions", test_sessions), ("test_acc_lag", test_acc_lag),
                     ("test_acc_lag_not_on_the_pad", test_acc_lag_not_on_the_pad)):
        try:
            fn()
            print("PASS", name)
        except AssertionError as e:
            print("FAIL", name, str(e)[:3000])
            rc = 1
    return rc


if __name__ == "__main__":
    sys.exit(main())
