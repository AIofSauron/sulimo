#!/usr/bin/env python3
"""Per-opening map-error states (map_fusion map_states, --gate-map-states; gsc-fbgate 2026-11-03,
diagnostics/2026-10-25_aligned_fallback_design/step3/progress.md "MAPSTATE DESIGN"). pytest, or a plain script:

    python3 flight_client/test_map_states.py

1. Off by default; refused without the measured map term, with partial rows but no bias states, with consider states.
2. An opening's first fix is fused as without the states: the white part plus the slot's prior is its marginal covariance.
3. The mechanism (synthetic, the 0200 diagnosis's geometry): near fixes of one opening and far fixes of another whose map is
   8 cm off. White map terms move the pose toward the far opening and cost the near opening's gate-relative estimate; with the
   states the far fixes move that opening's offset and the near estimate stays.
4. Retention: one constant slot per map track (9t and 9b share one), never dropped by silence, a reanchor or laps.
5. The C++ filters (core with Python orchestration, core with C++ orchestration) carry the states bit for bit through
   MapFusion(map_states) with full fixes, bearings and partial rows (rewinds, a reanchor, every record's mo_n/e/d).
6. NativeMapFusion(map_states) against MapFusion over test_map_fusion_native's random frames, bit for bit, the states included.
7. --gate-map-floors: off is the fixed model as always; measured changes only Noise's two floors, C++ and Python bit for bit.
"""
import math
import os
import random
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import eskf15                                             # noqa: E402
import map_fusion as mf                                   # noqa: E402
from aigp.rotations import euler_to_quat, quat_to_rot    # noqa: E402

GATES = mf.load_map()
BY = {g["label"]: i for i, g in enumerate(GATES)}
P_L = np.array([g["p"] for g in GATES])
HV = tuple(mf.MAP_SIGMA_HV_MEASURED)
TAU, ETA = 0.454, 0.25
G = 9.80665
CAM = np.zeros(3)


def filt(cls, p, yaw, sigma_p=0.3, sigma_v=0.2, att_deg=0.5):
    e = cls(spawn_yaw=yaw)
    e.seed_from_rest(np.array([0.0, 0.0, -G]), yaw=yaw)
    e.p = np.asarray(p, float).copy()
    e.q = euler_to_quat(0.0, 0.0, yaw)
    P = np.diag(np.diag(e.P))
    P[eskf15.IP, eskf15.IP] = np.eye(3) * sigma_p ** 2
    P[eskf15.IV, eskf15.IV] = np.eye(3) * sigma_v ** 2
    P[eskf15.ITH, eskf15.ITH] = np.eye(3) * math.radians(att_deg) ** 2
    e.P = P
    e.armed = True
    return e


def hover(e, t_us, dt_s):
    f_b = e.R.T @ np.array([0.0, 0.0, -G])
    for _ in range(max(1, int(round(dt_s * 250)))):
        t_us += 4000
        e.predict(f_b, np.zeros(3), 0.004, t_us=t_us)
    return t_us


def body(p, q, P):
    return quat_to_rot(q).T @ (np.asarray(P, float) - np.asarray(p, float))


def fix(zb, t, method="v2+net+pnp+trusted+outer", ranged=True):
    return mf.Sighting(t, zb, None, range_trusted=ranged, reproj_px=0.5, area_px=5000.0, method=method)


def psight(zb, t, R=0.04 ** 2, U=None):
    U = np.eye(3) if U is None else U
    return mf.Sighting(t, zb, None, range_trusted=True, method="amodal+gsc+k3", partial=mf.Partial(U, np.eye(U.shape[1]) * R))


def _classes():
    try:
        import eskf15_native
        nat = eskf15.make_estimator("native")
    except Exception:
        return []
    return [("native", nat), ("native-full", eskf15_native.make_full_class(eskf15, nat))]


# ---------------------------------------------------------------------------- 1. flags
def test_flags():
    f = mf.MapFusion(GATES, cam_offset=CAM)
    assert f.map_states is False and f._cb_slots == 4
    for kw in (dict(), dict(noise=mf.Noise())):
        try:
            mf.MapFusion(GATES, cam_offset=CAM, map_states=True, **kw)
            raise AssertionError("map_states without map_hv accepted")
        except ValueError:
            pass
    for kw in (dict(partial=True), dict(partial=True, partial_corr_tau_s=TAU, partial_corr_consider=True)):
        try:
            mf.MapFusion(GATES, cam_offset=CAM, map_states=True, noise=mf.Noise(map_hv=HV), **kw)
            raise AssertionError("refused combination accepted: %r" % (kw,))
        except ValueError:
            pass
    f = mf.MapFusion(GATES, cam_offset=CAM, map_states=True, noise=mf.Noise(map_hv=HV), partial=True, partial_corr_tau_s=TAU)
    assert f.partial_corr_map == "bias" and f._cb_slots == len(GATES) - len(f.stacks) == 10


# ---------------------------------------------------------------------------- 2. first fix: the marginal
def test_first_fix_is_the_marginal():
    yaw = 0.4
    e0 = filt(eskf15.PythonESKF15, [0.0, 0.0, -1.3], yaw)
    e1 = filt(eskf15.PythonESKF15, [0.0, 0.0, -1.3], yaw)
    e1.enable_colored_bias(1.0, max_slots=10)
    Pg = P_L[BY["2"]]
    zb = body([0.03, -0.02, -1.31], e0.q, Pg)
    Vw = np.diag([0.04, 0.03, 0.05]) ** 2
    Hm = mf.map_sqrt_hv(e0.R, HV)
    r0 = e0.update_landmark_body(zb, Pg, Vw + Hm @ Hm.T)
    r1 = e1.update_landmark_body(zb, Pg, Vw, bias=[(("map", "gate", BY["2"]), Hm, True)])
    assert r0.accepted and r1.accepted
    assert abs(r0.nis - r1.nis) < 1e-9 * max(1.0, r0.nis), (r0.nis, r1.nis)
    assert np.allclose(e0.p, e1.p, atol=1e-12) and np.allclose(e0.P, e1.P, atol=1e-12)
    assert e1.cb.m == 1 and e1.cb.const == [True]


# ---------------------------------------------------------------------------- 3. the mechanism
def _near_far(map_states, seed=3, n=60):
    rng = np.random.default_rng(seed)
    a, b = "1", "2"
    ax = np.asarray(GATES[BY[a]]["axis"], float)
    p_true = P_L[BY[a]] - 5.0 * ax                                 # 5 m in front of gate 1
    p_true[2] = P_L[BY[a]][2]
    yaw = math.atan2(ax[1], ax[0])
    q = euler_to_quat(0.0, 0.0, yaw)
    rng_b = float(np.linalg.norm(P_L[BY[b]] - p_true))
    off_b = np.array([-math.sin(yaw), math.cos(yaw), 0.0]) * 0.08    # gate 2 really stands 8 cm right of its map position
    e = filt(eskf15.PythonESKF15, p_true + [0.01, -0.01, 0.0], yaw, sigma_p=0.05)
    f = mf.MapFusion(GATES, cam_offset=CAM, tau_c=0.0, noise=mf.Noise(map_hv=HV), map_states=map_states)
    t_us = 0
    for k in range(n):
        t_us = hover(e, t_us, 1.0 / 30)
        za = body(p_true, q, P_L[BY[a]]) + rng.standard_normal(3) * 0.01
        zb = body(p_true, q, P_L[BY[b]] + off_b) + rng.standard_normal(3) * 0.01
        f.offer([fix(za, t_us * 1e-6, ), fix(zb, t_us * 1e-6)], e, t_us * 1e-6)
    offs = f.map_offsets(e)
    Pa = P_L[BY[a]] + (offs.get(a, np.zeros(3)) if map_states else 0.0)
    rel = e.R.T @ (Pa - e.p) - body(p_true, q, P_L[BY[a]])
    return float(np.linalg.norm(rel)), offs, rng_b


def test_far_fixes_move_their_opening_not_the_pose():
    err_w, _, rb = _near_far(False)
    err_s, offs, _ = _near_far(True)
    assert 10.0 < rb < 20.0, rb
    assert err_s < 0.6 * err_w, (err_s, err_w)
    assert np.linalg.norm(offs["2"] - offs["1"]) > 0.025, offs     # the inconsistency went into the two offsets (equal priors)


# ---------------------------------------------------------------------------- 4. retention
def test_one_slot_per_track_kept():
    yaw = 0.2
    e = filt(eskf15.PythonESKF15, [0.0, 0.0, -1.3], yaw, sigma_p=0.5)
    f = mf.MapFusion(GATES, cam_offset=CAM, tau_c=0.0, noise=mf.Noise(map_hv=HV), map_states=True)
    q = euler_to_quat(0.0, 0.0, yaw)
    t_us = 0
    for lap in range(3):
        for lab in [g["label"] for g in GATES]:
            for _ in range(3):
                t_us = hover(e, t_us, 0.05)
                e.p = P_L[BY[lab]] - np.array([4.0, 0.0, 0.0])
                f.offer([fix(body(e.p, q, P_L[BY[lab]]), t_us * 1e-6)], e, t_us * 1e-6)
            t_us = hover(e, t_us, 2.0)                               # silence: an OU slot would be pruned
        e.reanchor(p=e.p, sigma_p=0.3, why="test")
        cb = e.cb
        keys = [k for k in cb.keys if k[0] == "map"]
        assert len(keys) == len(set(keys)) == 10 == cb.m and all(cb.const), (lap, cb.keys)
        assert ("map", "stack", BY["9t"], BY["9b"]) in keys or ("map", "stack", BY["9b"], BY["9t"]) in keys, keys


# ---------------------------------------------------------------------------- 5. the C++ filters, scripted
def _parity_run(cls):
    rng = np.random.default_rng(11)
    yaw = 0.3
    e = filt(cls, [2.0, 0.5, -1.35], yaw, sigma_p=0.2, sigma_v=0.1)
    p_true = np.array([2.0, 0.5, -1.35])
    e.p = p_true + [0.12, -0.08, 0.04]
    q = euler_to_quat(0.0, 0.0, yaw)
    f = mf.MapFusion(GATES, cam_offset=CAM, tau_c=0.0, partial=True, partial_floor_m=0.05, partial_corr_tau_s=TAU,
                     partial_corr_eta=ETA, noise=mf.Noise(map_hv=HV), map_states=True)
    labels = [k for k in ("1", "2", "3", "4", "5", "9t", "9b") if k in BY]
    true_off = {k: rng.standard_normal(3) * np.array([0.06, 0.06, 0.027]) for k in labels}
    t_us, n, recs, slots = 0, 0, [], []
    t_us = hover(e, t_us, 0.2)
    while t_us < 4.5e6:
        t_us = hover(e, t_us, 1.0 / 30)
        n += 1
        if 3.0e6 < t_us < 3.04e6:
            e.reanchor(p=e.p, sigma_p=0.1, why="parity")
        lag = int(rng.integers(40, 121)) * 1000 if n % 2 else 0
        cap = (t_us - lag) * 1e-6
        ss = []
        for j, k in enumerate((labels[n % len(labels)], labels[(n // 3) % len(labels)])):
            zb = body(p_true, q, P_L[BY[k]] + true_off[k]) + rng.standard_normal(3) * 0.01
            kind = (n + j) % 4
            if kind == 0:
                ss.append(psight(zb, cap))
            elif kind == 1:
                ss.append(fix(zb, cap, ranged=False, method="v2+corners"))
            else:
                ss.append(fix(zb, cap))
        out = f.offer(ss, e, t_us * 1e-6)
        recs += [(r["status"], r["accepted"], r["nis_f"], r.get("mo_n"), r.get("mo_e"), r.get("mo_d")) for r in out.records]
        cb = e.cb
        slots.append(([], []) if cb is None else (list(cb.keys), list(cb.last_us)))
    cb = e.cb
    return dict(x=np.r_[e.p, e.v, e.q, e.ab, e.wb], P=e.P.copy(), u=cb.u.copy(), X=cb.X.copy(), B=cb.B.copy(),
                keys=list(cb.keys), last=list(cb.last_us), const=list(cb.const), recs=recs, slots=slots)


def _same_run(a, b):
    for k in a:
        x, y = a[k], b[k]
        if isinstance(x, np.ndarray):
            if x.shape != y.shape:
                return "%s: shape %s vs %s" % (k, x.shape, y.shape)
            if not np.array_equal(x, y):
                return "%s: max |d| %.3g" % (k, np.max(np.abs(x - y)))
        elif repr(x) != repr(y):
            return "%s: %r ... vs %r ..." % (k, repr(x)[:160], repr(y)[:160])
    return ""


def test_native_filters_carry_the_map_states_bit_for_bit():
    cls = _classes()
    if not cls:
        print("SKIP native (not built)")
        return
    ref = _parity_run(eskf15.PythonESKF15)
    acc = [r for r in ref["recs"] if r[1]]
    assert len(acc) > 80 and all(r[3] is not None for r in acc), len(acc)
    assert sum(1 for k in ref["keys"] if k[0] == "map") == 6, ref["keys"]     # 1-5 and the 9t/9b stack
    for name, c in cls:
        d = _same_run(ref, _parity_run(c))
        assert not d, (name, d)


# ---------------------------------------------------------------------------- 6. the C++ fusion
def test_native_fusion_map_states_frames():
    try:
        import test_map_fusion_native as TN
    except Exception as ex:                                   # pragma: no cover
        print("SKIP", ex)
        return
    if TN.FULL is None:
        print("SKIP native (not built)")
        return
    used = 0
    for seed in range(8):
        rng = random.Random(4100 + seed)
        nz = mf.Noise(map_hv=rng.choice([HV, (0.08, 0.03)]), pose_cov=seed % 3 == 2)
        p = TN.Pair(rng, noise=nz, map_states=True, **rng.choice([{}, dict(point="mid"), dict(tau_c=0.0, point="mid")]))
        TN.run_frames(rng, p, n_frames=150, maker=TN.sighting_with_cov if seed % 3 == 2 else TN.sighting_mixed,
                      multi_t=seed % 2 == 1)
        ca, cb = p.ea.cb, p.eb.cb
        assert ca is not None and cb is not None and ca.m == cb.m > 0, seed
        for k in ("u", "X", "B"):
            assert np.array_equal(getattr(ca, k), getattr(cb, k)), (seed, k)
        assert ca.const == cb.const and list(ca.last_us) == list(cb.last_us), seed
        used += p.a.n_accepted
    assert used > 100, used
    print("  accepted fixes over the map-state sessions:", used)


# ---------------------------------------------------------------------------- 7. the measured floors (--gate-map-floors)
def test_floors_flag():
    """--gate-map-floors: off builds the fixed model as always; measured sets only Noise's two floors, which the C++ fusion
    receives (map_fusion_native forwards them) and fuses bit for bit with the Python, with and without the map states."""
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), "onboard"))
    from seqlib.map_noise import map_noise
    from types import SimpleNamespace as NS
    base = dict(gate_map_main_sigma_hv_v=HV, gate_map_pose_cov=False)
    n0, n1 = map_noise(NS(**base)), map_noise(NS(gate_map_floors="off", **base))
    assert vars(n0) == vars(n1)
    n2 = map_noise(NS(gate_map_floors="measured", **base))
    assert (n2.r_floor, n2.t_floor) == mf.FLOORS_MEASURED == (0.041, 0.011)
    # det-closemodes3: a bearing row keeps the fixed model's across floor (FLOORS_MEASURED are trusted ranged rows' p90s)
    assert n2.bearing_t_floor == n0.t_floor == 0.2 and n0.bearing_t_floor is None
    assert map_noise(NS(gate_map_floors="measured", gate_map_bearing_floor="measured", **base)).bearing_t_floor is None
    FL3 = ("r_floor", "t_floor", "bearing_t_floor")
    assert {k: v for k, v in vars(n2).items() if k not in FL3} == {k: v for k, v in vars(n0).items() if k not in FL3}
    sb = mf.Sighting(0.0, [4.6, 0.3, -0.2], None, range_trusted=False)
    assert np.allclose(n2.V(sb), n0.V(sb))                                   # a bearing: as the fixed model fuses it
    s = mf.Sighting(0.0, [4.0, 0.3, -0.2], None, range_trusted=True, reproj_px=0.4, area_px=60000.0)
    v0, v2 = n0.V(s), n2.V(s)
    assert np.linalg.eigvalsh(v2)[-1] < np.linalg.eigvalsh(v0)[-1]           # a near fix: tighter than the 0.30 / 0.20 floors
    # method: each listed method its own floors, any other method the defaults; the C++ fusion carries it too
    n3 = map_noise(NS(gate_map_floors="method", **base))
    assert n3.floors_by_method == {k: tuple(v) for k, v in mf.FLOORS_BY_METHOD.items()} and (n3.r_floor, n3.t_floor) == (0.3, 0.2)
    for meth, ref in (("v2+net+pnp+trusted+outer", None), ("v2+net+pnp+trusted+mixed", None), ("v1+classical", n0)):
        s.method = meth
        if ref is None:
            fl = mf.FLOORS_BY_METHOD[meth]
            ref = mf.Noise(map_hv=HV, r_floor=fl[0], t_floor=fl[1])
        assert np.array_equal(n3.V(s), ref.V(s)), meth
    try:
        import map_fusion_native
        map_fusion_native.NativeMapFusion(GATES, noise=n3, cam_offset=CAM)
        # the C++ fusion carries it since the GPN port (2026-11-08): V bit for bit in
        # test_map_fusion_native.test_row_cov_noise_bitwise, whole sessions in test_gpn_frames
    except ImportError:
        pass
    try:
        import test_map_fusion_native as TN
    except Exception as ex:                                   # pragma: no cover
        print("SKIP", ex)
        return
    if TN.FULL is None:
        print("SKIP native (not built)")
        return
    used = 0
    for seed in range(6):
        rng = random.Random(5200 + seed)
        nz = mf.Noise(map_hv=HV, r_floor=mf.FLOORS_MEASURED[0], t_floor=mf.FLOORS_MEASURED[1],
                      bearing_t_floor=[None, 0.2][seed % 3 == 0])      # det-closemodes3: the C++ twin of the bearing floor
        p = TN.Pair(rng, noise=nz, map_states=seed % 2 == 1, **rng.choice([{}, dict(point="mid")]))
        TN.run_frames(rng, p, n_frames=150, maker=TN.sighting_mixed, multi_t=seed % 2 == 1)
        assert np.array_equal(p.ea.P, p.eb.P) and np.array_equal(p.ea.p, p.eb.p), seed
        used += p.a.n_accepted
    assert used > 100, used
    print("  accepted fixes over the measured-floor sessions:", used)


if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("PASS", name)
            except AssertionError as ex:
                fails += 1
                print("FAIL", name, str(ex)[:2000])
    sys.exit(1 if fails else 0)
