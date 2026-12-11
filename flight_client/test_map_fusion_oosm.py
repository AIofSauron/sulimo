#!/usr/bin/env python3
"""Out-of-sequence fusion (map_fusion.py oosm_s, --gate-map-oosm-s; 2026-11-09). Plain script (or pytest); the C++ twin is held
to the same checks by test_map_fusion_native.py.

    python3 flight_client/test_map_fusion_oosm.py

1. A group delivered after a newer epoch was fused (GSC's rows behind the main net's next frame) gives exactly what in-order
   delivery gives: the filter's state and covariance bit for bit, every sighting's last record equal, the fusion's own state
   equal. Main and GSC rows of one picture arrive as two calls at the same epoch, in either delivery.
2. Outside the window the group is refused "late", as without the switch, and nothing moves.
   A group behind one offered but not fused (no row accepted) is out of sequence too: that group is offered again.
3. Off (oosm_s 0, the default) is the capture-epochs rule unchanged; oosm_s needs capture_epochs.
"""
import copy
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import eskf15                                            # noqa: E402
import map_fusion as mf                                  # noqa: E402
from aigp.rotations import euler_to_quat                 # noqa: E402
from test_map_fusion_integrate import BY, GATES, OFF, face_sighting   # noqa: E402

try:                                                     # the C++ twin (native/build.sh eskf); skipped where not built
    import eskf15_native
    import map_fusion_native
    FULL = eskf15_native.make_full_class(eskf15, eskf15_native.make_native_class(eskf15))
except ImportError:
    FULL = None

G = np.array([0.0, 0.0, -9.80665])


def _setup(cls=None):
    p_true = BY["1"]["p"] - 6.0 * BY["1"]["axis"]
    yaw = math.atan2(BY["1"]["axis"][1], BY["1"]["axis"][0])
    e = (cls or eskf15.ESKF15)(spawn_yaw=yaw)
    e.seed_from_rest(G, yaw=yaw)
    e.p = p_true + np.array([0.3, -0.2, 0.05])
    e.q = euler_to_quat(0.0, 0.0, yaw)
    P = np.array(e.P, float)
    P[eskf15.IP, eskf15.IP] = np.eye(3) * 0.5 ** 2
    P[eskf15.ITH, eskf15.ITH] = np.diag([math.radians(0.5), math.radians(0.5), math.radians(1.0)]) ** 2
    e.P = P
    return e, p_true, yaw


def _frames(p_true, yaw, n=10, t0=10.100, dt=1 / 30.0, seed=3):
    """n pictures: a main-net group (gates 1 and 2, noisy) and a GSC-like group (gate 1, its own noise) per picture."""
    rng = np.random.default_rng(seed)
    out = []
    for k in range(n):
        t = round(t0 + k * dt, 6)
        main = []
        for lab in ("1", "2"):
            s = face_sighting(lab, p_true, yaw, t)
            s.pos_body = s.pos_body + rng.normal(0.0, 0.04, 3)
            main.append(s)
        g = face_sighting("1", p_true, yaw, t, method="solvepnp")
        g.pos_body = g.pos_body + rng.normal(0.0, 0.03, 3)
        out.append((t, main, [g]))
    return out


def _run(schedule, oosm_s=0.15, t_end_us=10_700_000, native=False):
    """schedule: [(t_deliver_s, sightings)], in delivery order. The filter is propagated (200 Hz IMU) to each delivery's time and
    the call offered; then to t_end. Returns the filter, the fusion and the last record of every sighting (by delivery key)."""
    e, _, _ = _setup(FULL if native else None)
    f = (map_fusion_native.NativeMapFusion if native else mf.MapFusion)(GATES, cam_offset=OFF, tau_c=0.5, capture_epochs=True,
                                                                         oosm_s=oosm_s)
    t_us = 10_000_000
    last = {}
    for t_del, ss, keys in schedule:
        while t_us < int(round(t_del * 1e6)):
            t_us += 5000
            e.predict(G, np.zeros(3), 0.005, t_us)
        res = f.offer(copy.deepcopy(ss), e, t_del)
        for k, r in zip(keys, res.records):
            last[k] = r
        for rss, recs in res.redo:
            for s, r in zip(rss, recs):
                last[_key(s)] = r
    while t_us < t_end_us:
        t_us += 5000
        e.predict(G, np.zeros(3), 0.005, t_us)
    return e, f, last


def _key(s):
    return (round(float(s.t_cap), 6), s.method, tuple(np.round(np.asarray(s.pos_body, float), 9)))


def _sched(frames, lat_main, lat_gsc, monotone):
    """each picture's main group at t + lat_main, its GSC group at t + lat_gsc; monotone: in capture order (main, then GSC, of each
    picture), each no earlier than the one before -- the in-order reference."""
    items = []
    for i, (t, main, gsc) in enumerate(frames):
        items.append((t + lat_main[i], 2 * i, main))
        items.append((t + lat_gsc[i], 2 * i + 1, gsc))
    if monotone:
        items.sort(key=lambda x: x[1])
        tt = -1.0
        for j, (t_d, o, ss) in enumerate(items):
            tt = max(tt, t_d)
            items[j] = (tt, o, ss)
    else:
        items.sort(key=lambda x: (x[0], x[1]))
    return [(t_d, ss, [_key(s) for s in ss]) for t_d, _, ss in items]


def _same(a, b):
    ea, fa, la = a
    eb, fb, lb = b
    for k in ("p", "v", "q", "P", "ab", "wb"):
        assert np.array_equal(getattr(ea, k), getattr(eb, k)), k
    assert la.keys() == lb.keys()
    for k in la:
        ra, rb = la[k], lb[k]
        for f in ("status", "gate", "accepted", "nis", "deweight", "dp"):
            x, y = ra[f], rb[f]
            assert (x == y) or (isinstance(x, float) and math.isnan(x) and math.isnan(y)), (k, f, x, y)
    for k in ("n_offered", "n_accepted", "n_bearing", "t_fused_us", "n_late", "n_partial", "n_partial_accepted"):
        assert getattr(fa, k) == getattr(fb, k), (k, getattr(fa, k), getattr(fb, k))
    assert {g: list(d) for g, d in fa.hist.items() if d} == {g: list(d) for g, d in fb.hist.items() if d}


def test_late_group_equals_in_order():
    _, p_true, yaw = _setup()
    fr = _frames(p_true, yaw)
    rng = np.random.default_rng(5)
    lat_main = list(rng.uniform(0.040, 0.060, len(fr)))
    lat_gsc = list(rng.uniform(0.070, 0.140, len(fr)))            # behind the next picture's main group: out of sequence
    ref = _run(_sched(fr, lat_main, lat_gsc, monotone=True))
    oos = _run(_sched(fr, lat_main, lat_gsc, monotone=False))
    assert oos[1].n_oosm > 0 and oos[1].n_late == 0, (oos[1].n_oosm, oos[1].n_late)
    assert ref[1].n_oosm == 0
    _same(ref, oos)
    assert sum(r["accepted"] for r in oos[2].values()) > 0


def test_cpp_twin():
    """the C++ fusion (NativeMapFusion on the C++ filter) against the Python, both delivered out of sequence, and the C++
    out-of-sequence against the C++ in-order: bit for bit."""
    if FULL is None:
        return
    _, p_true, yaw = _setup()
    fr = _frames(p_true, yaw)
    rng = np.random.default_rng(5)
    lat_main = list(rng.uniform(0.040, 0.060, len(fr)))
    lat_gsc = list(rng.uniform(0.070, 0.140, len(fr)))
    py_full = _run_full(_sched(fr, lat_main, lat_gsc, monotone=False), native=False)
    cpp = _run(_sched(fr, lat_main, lat_gsc, monotone=False), native=True)
    cpp_ref = _run(_sched(fr, lat_main, lat_gsc, monotone=True), native=True)
    assert cpp[1].n_oosm == py_full[1].n_oosm > 0 and cpp[1].n_redo == py_full[1].n_redo
    _same(py_full, cpp)
    _same(cpp_ref, cpp)


def _run_full(schedule, native=False):
    """_run with the Python fusion on the C++ filter (the twin pairing test_map_fusion_native.py uses)."""
    global _setup
    s0 = _setup
    try:
        _setup = lambda cls=None: s0(FULL)          # noqa: E731
        return _run(schedule, native=native)
    finally:
        _setup = s0


def test_behind_a_group_not_fused():
    """a group arriving behind one offered but not fused (every row refused): not late by the fused-epoch rule, but that group's
    records were decided without it -- it is offered again, and the records are the in-order ones (C++ too)."""
    _, p_true, yaw = _setup()
    fr = _frames(p_true, yaw, n=6)
    bad = []
    for k, (t, main, gsc) in enumerate(fr):
        if k % 2:                                                  # every other picture: 4 m off, every row refused
            main, gsc = [copy.deepcopy(s) for s in main], [copy.deepcopy(s) for s in gsc]
            for s in main + gsc:
                s.pos_body = s.pos_body + np.array([0.0, 4.0, 0.0])
        bad.append((t, main, gsc))
    lat_main = [0.040] * len(fr)
    lat_gsc = [0.040 + (0.050 if k % 2 == 0 else 0.0) for k in range(len(fr))]   # picture k's GSC after picture k+1's main
    for native in ((False, True) if FULL is not None else (False,)):
        ref = _run(_sched(bad, lat_main, lat_gsc, monotone=True), native=native)
        oos = _run(_sched(bad, lat_main, lat_gsc, monotone=False), native=native)
        refused = [r for k, r in oos[2].items() if not r["accepted"]]
        assert refused and oos[1].n_oosm > 0 and oos[1].n_late == 0, (len(refused), oos[1].n_oosm, oos[1].n_late)
        _same(ref, oos)


def test_gsc_before_main_of_the_same_picture():
    _, p_true, yaw = _setup()
    fr = _frames(p_true, yaw, n=6)
    lat_main = [0.090] * len(fr)
    lat_gsc = [0.050] * len(fr)                                   # GSC first: the main group arrives at an epoch already fused
    _same(_run(_sched(fr, lat_main, lat_gsc, monotone=False)), _run(_sched(fr, lat_main, lat_gsc, monotone=False)))
    ref = _run(_sched(fr, lat_main, lat_gsc, monotone=True))
    oos = _run(_sched(fr, lat_main, lat_gsc, monotone=False))
    # the reference offers main before GSC; delivered GSC first, the main group comes in at the GSC group's epoch (not late)
    # and is fused after it: the order differs, so only the counts are compared
    assert oos[1].n_late == 0 and ref[1].n_late == 0


def test_outside_the_window_is_late():
    e, p_true, yaw = _setup()
    f = mf.MapFusion(GATES, cam_offset=OFF, tau_c=0.0, capture_epochs=True, oosm_s=0.05)
    t_us = 10_000_000
    while t_us < 10_400_000:
        t_us += 5000
        e.predict(G, np.zeros(3), 0.005, t_us)
    assert f.offer([face_sighting("1", p_true, yaw, 10.300)], e, 10.4).records[0]["accepted"]
    snap = {k: np.array(getattr(e, k), float).copy() for k in ("p", "v", "q", "P")}
    late = f.offer([face_sighting("2", p_true, yaw, 10.200)], e, 10.4)          # 100 ms before the fused epoch
    assert late.records[0]["status"] == "late" and f.n_late == 1 and f.n_oosm == 0 and not late.redo
    for k, v in snap.items():
        assert np.array_equal(getattr(e, k), v), k
    inside = f.offer([face_sighting("2", p_true, yaw, 10.270)], e, 10.4)        # 30 ms: fused out of sequence
    assert inside.records[0]["accepted"] and f.n_oosm == 1 and len(inside.redo) == 1


def test_off_by_default():
    assert mf.MapFusion(GATES, cam_offset=OFF).oosm_us == 0
    try:
        mf.MapFusion(GATES, cam_offset=OFF, oosm_s=0.15)
    except ValueError:
        pass
    else:
        raise AssertionError("oosm_s without capture_epochs must be refused")


def main():
    fails = 0
    for name, f in sorted(globals().items()):
        if name.startswith("test_") and callable(f):
            try:
                f()
                print("PASS", name)
            except AssertionError as e:
                fails += 1
                print("FAIL", name, str(e)[:2000])
    print("ALL PASS" if not fails else f"{fails} FAILED")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
