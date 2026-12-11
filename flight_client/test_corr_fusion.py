#!/usr/bin/env python3
"""Correlated partial-row errors as augmented filter states (eskf15.ColoredBias, map_fusion partial_corr_tau_s; gsc-corrfus,
diagnostics/2026-10-25_aligned_fallback_design/step3/report_corrfus.md). pytest, or a plain script:

    python3 flight_client/test_corr_fusion.py

1. Off, and on with no track in use, every update is bit-identical to the 15-state filter.
2. A track's first row is fused exactly as without the bias states (its marginal covariance is the same).
3. The augmented update is the Kalman update of the stacked (15 + 3m) state (brute force), the slots index right, and a
   consider-mode slot is never corrected.
4. A rewind carries the bias states: a row fused at a past capture epoch leaves its slot propagated to now.
5. The mechanism: a drifting common offset over 23 rows at 30 Hz, then 1.3 s blind (0185 193.2-195.5 s, synthetic): white
   fusion reads the drift as velocity; the bias states keep the velocity and the position after the blind stretch.
6. Truly white rows: the bias states cost information (the model says rows are correlated) but the filter stays consistent.
7. Flags: off by default, needs partial, exclusive with partial_tau_s and stack_mh.
8. The C++ filters (the core with Python orchestration, and with C++ orchestration) carry the same states: a scripted run with
   rewinds, LRU drops, pruning, a reanchor and full landmark rows is bit-identical to the reference (plain, consider, alias).
9. The map term with the bias states (partial_corr_map, gsc-corrsig): "white" and "bias" give a track's first row exactly the
   marginal covariance of the rows without the bias states, measured map sigma included ("iso" does not); "white" is "iso" bit
   for bit without map_sigma_hv; constant slots never decay and are never pruned, in their own LRU pool; a two-slot row is the
   stacked Kalman update; rows whose map error is one constant offset leave the filter consistent with "bias" (white fusion is
   over-confident); and the C++ filters carry constant slots bit for bit.
"""
import math
import os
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
TAU, ETA = 0.454, 0.25
G = 9.80665


def filt(p, yaw, sigma_p=0.3, sigma_v=0.2, att_deg=0.5):
    e = eskf15.PythonESKF15(spawn_yaw=yaw)
    e.seed_from_rest(np.array([0.0, 0.0, -G]), yaw=yaw)
    e.p = np.asarray(p, float).copy()
    e.q = euler_to_quat(0.0, 0.0, yaw)
    e.P = np.diag(np.diag(e.P))
    e.P[eskf15.IP, eskf15.IP] = np.eye(3) * sigma_p ** 2
    e.P[eskf15.IV, eskf15.IV] = np.eye(3) * sigma_v ** 2
    e.P[eskf15.ITH, eskf15.ITH] = np.eye(3) * math.radians(att_deg) ** 2
    e.armed = True
    return e


def body_centre(p, q, p_L):
    return quat_to_rot(q).T @ (np.asarray(p_L, float) - np.asarray(p, float))


def psight(zb, t, R=0.03 ** 2, U=None, alias=False):
    U = np.eye(3) if U is None else U
    return mf.Sighting(t, zb, None, range_trusted=True, method="gsc", partial=mf.Partial(U, np.eye(U.shape[1]) * R, alias))


def hover(e, t_us, dt_s):
    """predict a hovering (true: still, level) drone for dt_s at 250 Hz"""
    f_b = e.R.T @ np.array([0.0, 0.0, -G])
    n = max(1, int(round(dt_s * 250)))
    for _ in range(n):
        t_us += 4000
        e.predict(f_b, np.zeros(3), 0.004, t_us=t_us)
    return t_us


def _state(e):
    return np.r_[e.p, e.v, e.q, e.ab, e.wb], e.P.copy()


# ---------------------------------------------------------------------------- 1. off / empty: unchanged
def test_enabled_but_unused_is_bit_identical():
    p_true, yaw = np.array([2.0, 0.0, -1.35]), 0.0
    q = euler_to_quat(0.0, 0.0, yaw)
    outs = []
    for on in (False, True):
        e = filt(p_true + [0.1, -0.05, 0.03], yaw)
        if on:
            e.enable_colored_bias(TAU)
        t_us = hover(e, 0, 0.2)
        zb = body_centre(p_true, q, P_L[BY["1"]])
        e.update_landmark_body(zb, P_L[BY["1"]], np.eye(3) * 0.05 ** 2, cap_us=t_us - 20000)
        e.update_landmark_body_partial(zb, np.eye(3)[:, :2], np.eye(2) * 0.04 ** 2, P_L[BY["1"]], cap_us=t_us - 8000)
        t_us = hover(e, t_us, 0.1)
        outs.append(_state(e))
    assert np.array_equal(outs[0][0], outs[1][0]) and np.array_equal(outs[0][1], outs[1][1])


def test_mapfusion_off_is_the_default():
    f = mf.MapFusion(GATES, partial=True)
    assert f.partial_corr_tau_s == 0.0 and not f._corr_on()
    e = filt([2.0, 0.0, -1.35], 0.0)
    q = euler_to_quat(0.0, 0.0, 0.0)
    f.offer([psight(body_centre([2.0, 0.0, -1.35], q, P_L[BY["1"]]), 10.0)], e, 10.0)
    assert e.cb is None


# ---------------------------------------------------------------------------- 2. first row of a track
def test_first_row_is_fused_as_without_the_states():
    p_true, yaw = np.array([2.0, 0.0, -1.35]), 0.0
    q = euler_to_quat(0.0, 0.0, yaw)
    zb = body_centre(p_true, q, P_L[BY["1"]]) + [0.03, -0.02, 0.05]
    recs, st = [], []
    for tau in (0.0, TAU):
        e = filt(p_true + [0.1, -0.05, 0.03], yaw)
        f = mf.MapFusion(GATES, partial=True, partial_corr_tau_s=tau, partial_corr_eta=ETA, tau_c=0.0)
        recs.append(dict(f.offer([psight(zb, 10.0)], e, 10.0).records[0]))
        st.append(_state(e))
    assert recs[0]["accepted"] and recs[1]["accepted"]
    assert abs(recs[0]["nis"] - recs[1]["nis"]) < 1e-9 and abs(recs[0]["nis_f"] - recs[1]["nis_f"]) < 1e-9
    assert np.allclose(st[0][0], st[1][0], atol=1e-12) and np.allclose(st[0][1], st[1][1], atol=1e-14)
    for key in ("v_nn", "v_ee", "v_dd", "v_nd"):
        assert abs(recs[0][key] - recs[1][key]) < 1e-15, key


# ---------------------------------------------------------------------------- 3. the augmented update
def _brute(e, zb, U, Rw, Hb, key, ags, consider=False):
    """the stacked-state Kalman update by hand (attitude gain scaled: K rows of dtheta times ags)"""
    cb = e.cb
    Hk, r, S, V, Hu = e.landmark_partial(zb, U, Rw, P_L[BY["1"]], bias=(key, Hb), full=True)
    Pa = np.block([[e.P, cb.X], [cb.X.T, cb.B]])
    Ha = np.concatenate([Hk, Hu], axis=1)
    S2 = Ha @ Pa @ Ha.T + V
    assert np.allclose(S, S2, atol=1e-15)
    K = Pa @ Ha.T @ np.linalg.inv(S2)
    K[eskf15.ITH] *= ags
    if consider:
        K[eskf15.NX:] = 0.0
    I = np.eye(Pa.shape[0])
    Pn = (I - K @ Ha) @ Pa @ (I - K @ Ha).T + K @ V @ K.T
    return K @ r, Pn


def test_augmented_update_is_the_stacked_kalman_update():
    rng = np.random.default_rng(3)
    p_true, yaw = np.array([2.0, 0.0, -1.35]), 0.0
    q = euler_to_quat(0.0, 0.0, yaw)
    for consider in (False, True):
        e = filt(p_true + [0.1, -0.05, 0.03], yaw)
        e.enable_colored_bias(TAU, consider=consider)
        t_us = hover(e, 0, 0.1)
        U = np.linalg.qr(rng.standard_normal((3, 3)))[0][:, :2]
        Hb = rng.standard_normal((2, 3)) * 0.05
        Rw = np.eye(2) * 0.02 ** 2
        zb = body_centre(p_true, q, P_L[BY["1"]])
        for key in (("gate", 0), ("gate", 1), ("gate", 0)):          # two slots, then the first again
            e.update_landmark_body_partial(zb + rng.standard_normal(3) * 0.03, U, Rw, P_L[BY["1"]], bias=(key, Hb),
                                           att_gain_scale=0.0, gate_chi2=1e9)
            t_us = hover(e, t_us, 1.0 / 30)
        assert e.cb.m == 2 and e.cb.keys == [("gate", 0), ("gate", 1)]
        z = zb + [0.04, -0.03, 0.02]
        p0, u0 = e.p.copy(), e.cb.u.copy()
        dx, Pn = _brute(e, z, U, Rw, Hb, ("gate", 1), 0.0, consider)
        res = e.update_landmark_body_partial(z, U, Rw, P_L[BY["1"]], bias=(("gate", 1), Hb), att_gain_scale=0.0, gate_chi2=1e9)
        assert res.accepted
        assert np.allclose(e.p - p0, dx[eskf15.IP], atol=1e-12)
        assert np.allclose(e.cb.u - u0, dx[eskf15.NX:], atol=1e-12)
        assert np.allclose(e.P, Pn[:eskf15.NX, :eskf15.NX], atol=1e-13)
        assert np.allclose(e.cb.X, Pn[:eskf15.NX, eskf15.NX:], atol=1e-13)
        assert np.allclose(e.cb.B, Pn[eskf15.NX:, eskf15.NX:], atol=1e-13)
        if consider:
            assert np.array_equal(e.cb.u, u0)
        else:
            assert np.max(np.abs(e.cb.u[3:6] - u0[3:6])) > 1e-6        # the slot of track 1 learned, track 0's moved via B
        w = np.linalg.eigvalsh(np.block([[e.P, e.cb.X], [e.cb.X.T, e.cb.B]]))
        assert w.min() > -1e-12


def test_slots_decay_to_their_prior_and_are_dropped():
    p_true, yaw = np.array([2.0, 0.0, -1.35]), 0.0
    q = euler_to_quat(0.0, 0.0, yaw)
    e = filt(p_true, yaw)
    e.enable_colored_bias(TAU)
    t_us = hover(e, 0, 0.1)
    zb = body_centre(p_true, q, P_L[BY["1"]]) + 0.05
    e.update_landmark_body_partial(zb, np.eye(3), np.eye(3) * 0.02 ** 2, P_L[BY["1"]], bias=(("gate", 0), np.eye(3) * 0.05))
    b0 = e.cb.B.copy()
    t1 = hover(e, t_us, TAU)
    rho = math.exp(-(t1 - t_us) * 1e-6 / TAU)
    t_us = t1
    assert np.allclose(e.cb.B, rho ** 2 * b0 + (1 - rho ** 2) * np.eye(3), atol=1e-6)
    t_us = hover(e, t_us, 6 * TAU)
    e.update_landmark_body_partial(zb, np.eye(3), np.eye(3) * 0.02 ** 2, P_L[BY["1"]], bias=(("gate", 1), np.eye(3) * 0.05))
    assert e.cb.keys == [("gate", 1)]                                   # gate 0's slot was silent > 5 tau: dropped


# ---------------------------------------------------------------------------- 4. rewind
def test_a_row_fused_in_the_past_leaves_its_slot_propagated_to_now():
    p_true, yaw = np.array([2.0, 0.0, -1.35]), 0.0
    q = euler_to_quat(0.0, 0.0, yaw)
    e = filt(p_true + [0.1, 0.0, 0.0], yaw)
    f = mf.MapFusion(GATES, partial=True, partial_corr_tau_s=TAU, partial_corr_eta=ETA, tau_c=0.0)
    t_us = hover(e, 0, 0.5)
    cap = (t_us - 100000) * 1e-6                                       # captured 100 ms ago
    rec = f.offer([psight(body_centre(p_true, q, P_L[BY["1"]]) + [0.05, 0.0, 0.0], cap)], e, t_us * 1e-6).records[0]
    assert rec["accepted"]
    assert e.cb.m == 1 and abs(e.cb.last_us[0] - cap * 1e6) <= 2000
    u_now = e.cb.u.copy()
    # the same row applied at its epoch by hand, then propagated: u decays by exp(-0.1 / tau)
    assert np.linalg.norm(u_now) > 0
    e2 = filt(p_true + [0.1, 0.0, 0.0], yaw)
    f2 = mf.MapFusion(GATES, partial=True, partial_corr_tau_s=TAU, partial_corr_eta=ETA, tau_c=0.0)
    t2 = hover(e2, 0, 0.4)
    f2.offer([psight(body_centre(p_true, q, P_L[BY["1"]]) + [0.05, 0.0, 0.0], t2 * 1e-6)], e2, t2 * 1e-6)
    t2 = hover(e2, t2, 0.1)
    assert np.allclose(e2.cb.u, u_now, atol=1e-9), (e2.cb.u, u_now)
    assert np.allclose(e2.p, e.p, atol=1e-9)


# ---------------------------------------------------------------------------- 5. the mechanism
def _drift_case(kw, seed=1):
    """hover; 23 rows of gate 1 at 30 Hz whose common error drifts 0.02 -> 0.14 m (N) and 0.01 -> 0.08 m (E) in the world, each
    with a 0.15 m sigma and 1 cm white noise; then 1.3 s blind. Returns (|v| error after the rows, |p| error after the blind)."""
    rng = np.random.default_rng(seed)
    p_true, yaw = np.array([2.0, 0.0, -1.35]), 0.0
    q = euler_to_quat(0.0, 0.0, yaw)
    e = filt(p_true, yaw, sigma_p=0.1, sigma_v=0.1)
    f = mf.MapFusion(GATES, partial=True, tau_c=0.0, partial_floor_m=0.05, partial_map_sigma=0.055, **kw)
    t_us = hover(e, 0, 0.2)
    for i in range(23):
        a = i / 22.0
        err_w = np.array([0.02 + 0.12 * a, 0.01 + 0.07 * a, 0.0]) + rng.standard_normal(3) * 0.01
        zb = body_centre(p_true, q, P_L[BY["1"]]) - quat_to_rot(q).T @ err_w   # the centre seen as if the drone were err_w off
        t_us = hover(e, t_us, 1.0 / 30)
        f.offer([psight(zb, t_us * 1e-6, R=0.15 ** 2 - 0.05 ** 2 - 0.055 ** 2)], e, t_us * 1e-6)
    dv = float(np.linalg.norm(e.v[:2]))
    hover(e, t_us, 1.3)
    return dv, float(np.linalg.norm(e.p[:2] - p_true[:2]))


def test_drifting_common_error_is_not_read_as_velocity():
    dv0, dp0 = _drift_case({})
    dvT, dpT = _drift_case(dict(partial_tau_s=0.423))
    dvC, dpC = _drift_case(dict(partial_corr_tau_s=TAU, partial_corr_eta=ETA))
    dvS, dpS = _drift_case(dict(partial_corr_tau_s=TAU, partial_corr_eta=ETA, partial_corr_consider=True))
    print("white |dv| %.3f |dp| %.3f | OU-inflation %.3f %.3f | bias states %.3f %.3f | consider %.3f %.3f"
          % (dv0, dp0, dvT, dpT, dvC, dpC, dvS, dpS))
    # the bias states take a large share of the drift as the offset's (the rest is what the model itself allows as velocity:
    # under an OU + nugget error a 0.12 m drift over 0.73 s is a one-sigma event of either)
    assert dvC < 0.75 * dv0 and dpC < 0.75 * dp0, (dv0, dp0, dvC, dpC)


# ---------------------------------------------------------------------------- 6. rows drawn from the model: consistent
def _model_rows(corr, seed, n=90):
    rng = np.random.default_rng(seed)
    p_true, yaw = np.array([2.0, 0.0, -1.35]), 0.0
    q = euler_to_quat(0.0, 0.0, yaw)
    e = filt(p_true + [0.15, -0.1, 0.05], yaw, sigma_p=0.2, sigma_v=0.1)
    kw = dict(partial_corr_tau_s=TAU, partial_corr_eta=ETA) if corr else {}
    f = mf.MapFusion(GATES, partial=True, tau_c=0.0, partial_map_sigma=0.0, partial_floor_m=0.0, **kw)
    t_us = hover(e, 0, 0.2)
    nis, u, acc = [], rng.standard_normal(3), 0
    for _ in range(n):
        t0 = t_us
        t_us = hover(e, t_us, 1.0 / 30)
        rho = math.exp(-(t_us - t0) * 1e-6 / TAU)
        u = rho * u + math.sqrt(1 - rho * rho) * rng.standard_normal(3)
        err = 0.05 * (math.sqrt(1 - ETA) * u + math.sqrt(ETA) * rng.standard_normal(3))
        r = f.offer([psight(body_centre(p_true, q, P_L[BY["1"]]) + err, t_us * 1e-6, R=0.05 ** 2)], e, t_us * 1e-6).records[0]
        acc += bool(r["accepted"])
        if np.isfinite(r["nis_f"]):
            nis.append(r["nis_f"])
    return e.p - p_true, np.sqrt(np.diag(e.P)[:3]), np.mean(nis), acc


def test_rows_from_the_model_stay_consistent():
    """rows whose error IS the model (a unit OU of tau through sqrtm((1 - eta) R) plus a white eta R), 3 s at 30 Hz, 8 draws: with the
    bias states the NIS averages ~ k, the error is inside the filter's own sigma, and it is smaller than white fusion's, which is
    over-confident (its z^2 along the range axis is several times 1)."""
    z2, err2, nis = {True: [], False: []}, {True: [], False: []}, []
    for corr in (True, False):
        for seed in range(8):
            d, s, mn, acc = _model_rows(corr, seed)
            z2[corr].append((d / s) ** 2)
            err2[corr].append(float(d @ d))
            if corr:
                nis.append(mn)
                assert acc >= 88, acc
    zc, zw = np.mean(z2[True], axis=0), np.mean(z2[False], axis=0)
    print("rows from the model: mean NIS %.2f (k 3); z^2 per axis bias states %s, white %s; mean |err|^2 %.4f vs %.4f"
          % (np.mean(nis), np.round(zc, 2), np.round(zw, 2), np.mean(err2[True]), np.mean(err2[False])))
    assert 2.0 < np.mean(nis) < 4.0
    assert np.max(zc) < 2.5 and np.max(zw) > 3.0
    assert np.mean(err2[True]) < np.mean(err2[False])


# ---------------------------------------------------------------------------- 7. flags
def test_flags():
    for bad in (dict(partial_corr_tau_s=0.4), dict(partial=True, partial_corr_tau_s=-1.0),
                dict(partial=True, partial_corr_tau_s=0.4, partial_tau_s=0.4),
                dict(partial=True, partial_corr_tau_s=0.4, stack_mh=True),
                dict(partial=True, partial_corr_tau_s=0.4, partial_corr_eta=1.0)):
        try:
            mf.MapFusion(GATES, **bad)
            assert False, bad
        except ValueError:
            pass
    e = eskf15.PythonESKF15()
    e.enable_colored_bias(TAU)
    e.enable_colored_bias(TAU)
    try:
        e.enable_colored_bias(0.3)
        assert False
    except ValueError:
        pass
    e.reset()
    assert e.cb is not None and e.cb.m == 0 and e.cb.tau == TAU


# ---------------------------------------------------------------------------- 8. the C++ filter: the same numbers
def _classes():
    """(name, class) of every C++ filter class that is built: the one that flew (C++ core, Python orchestration) and the
    stage-2a one (orchestration in C++ too). [] when the module is not built."""
    try:
        import eskf15_native
        nat = eskf15.make_estimator("native")
    except Exception:
        return []
    return [("native", nat), ("native-full", eskf15_native.make_full_class(eskf15, nat))]


def _parity_run(cls, consider=False, alias=False, cmap="iso", hv=None):
    """a scripted 5.2 s run through MapFusion with the bias states: hover with a slow sway, rows of six tracks (gates 1-4 and the 9t/9b
    stack) at 30 Hz, half of them captured 40-120 ms in the past (rewinds), more tracks than slots (LRU drops), a 2 s silent stretch
    (prune), a reanchor and a full landmark row in the middle. Returns everything that should match."""
    rng = np.random.default_rng(7)
    yaw = 0.3
    e = cls(spawn_yaw=yaw)
    e.seed_from_rest(np.array([0.0, 0.0, -G]), yaw=yaw)
    p_true = np.array([2.0, 0.5, -1.35])
    e.p = p_true + [0.12, -0.08, 0.04]
    e.q = euler_to_quat(0.0, 0.0, yaw)
    P = np.diag(np.diag(e.P))
    P[eskf15.IP, eskf15.IP] = np.eye(3) * 0.2 ** 2
    P[eskf15.IV, eskf15.IV] = np.eye(3) * 0.1 ** 2
    e.P = P
    e.armed = True
    f = mf.MapFusion(GATES, partial=True, tau_c=0.0, partial_floor_m=0.05, partial_map_sigma=0.055, alias_consider=alias,
                     partial_corr_tau_s=TAU, partial_corr_eta=ETA, partial_corr_consider=consider, partial_corr_map=cmap,
                     map_sigma_hv=hv)
    q = euler_to_quat(0.0, 0.0, yaw)
    labels = [k for k in ("1", "2", "3", "4", "9t", "9b") if k in BY]
    t_us, n, recs, slots = 0, 0, [], []
    t_us = hover(e, t_us, 0.2)
    off = {k: rng.standard_normal(3) * 0.04 for k in labels}
    while t_us < 5.2e6:
        t_us = hover(e, t_us, 1.0 / 30)
        n += 1
        if 2.4e6 < t_us < 4.4e6 and n % 2:
            continue                                              # thinned stretch: tracks fall silent and are pruned
        if 3.0e6 < t_us < 3.04e6:
            e.reanchor(p=e.p, sigma_p=0.1, why="parity")
        k = labels[(n // 7) % len(labels)] if t_us < 2.4e6 else labels[n % 2]
        lag = int(rng.integers(40, 121)) * 1000 if n % 2 else 0
        cap = (t_us - lag) * 1e-6
        off[k] = 0.95 * off[k] + rng.standard_normal(3) * 0.01
        zb = body_centre(p_true, q, P_L[BY[k]]) + off[k] + rng.standard_normal(3) * 0.01
        out = f.offer([psight(zb, cap, R=0.04 ** 2, alias=alias and k in ("9t", "9b"))], e, t_us * 1e-6)
        recs += [(r["accepted"], r["nis_f"]) for r in out.records]
        cb = e.cb
        slots.append(([], []) if cb is None else (list(cb.keys), list(cb.last_us)))
        if n == 40:
            e.update_landmark_body(body_centre(p_true, q, P_L[BY["1"]]), P_L[BY["1"]], np.eye(3) * 0.05 ** 2)
    cb = e.cb
    return dict(x=np.r_[e.p, e.v, e.q, e.ab, e.wb], P=e.P.copy(), u=cb.u.copy(), X=cb.X.copy(), B=cb.B.copy(),
                keys=list(cb.keys), last=list(cb.last_us), const=list(cb.const), recs=recs, slots=slots)


def _same_run(a, b):
    """'' if the two runs are the same bit for bit, else the first difference"""
    for k in a:
        x, y = a[k], b[k]
        if isinstance(x, np.ndarray):
            if x.shape != y.shape:
                return "%s: shape %s vs %s" % (k, x.shape, y.shape)
            if not np.array_equal(x, y):
                return "%s: max |d| %.3g" % (k, np.max(np.abs(x - y)))
        elif repr(x) != repr(y):
            return "%s: %r ... vs %r ..." % (k, repr(x)[:120], repr(y)[:120])
    return ""


def test_native_filter_has_the_same_states_bit_for_bit():
    cls = _classes()
    if not cls:
        print("SKIP native (not built)")
        return
    for kw in (dict(), dict(consider=True), dict(alias=True)):
        ref = _parity_run(eskf15.PythonESKF15, **kw)
        assert sum(a for a, _ in ref["recs"]) > 60 and max(len(k) for k, _ in ref["slots"]) == 4, kw
        assert any(len(k) < 4 for k, _ in ref["slots"][-20:]), kw      # the silent stretch pruned slots
        for name, c in cls:
            d = _same_run(ref, _parity_run(c, **kw))
            assert not d, (name, kw, d)


def test_native_filter_states_settings():
    for name, c in _classes():
        e = c()
        assert e.cb is None
        e.enable_colored_bias(TAU)
        e.enable_colored_bias(TAU)
        try:
            e.enable_colored_bias(0.3)
            assert False, name
        except ValueError:
            pass
        assert e.cb.m == 0 and e.cb.tau == TAU
        e.reset()
        assert e.cb is not None and e.cb.m == 0 and e.cb.tau == TAU, name


# ---------------------------------------------------------------------------- 9. the map term with the bias states (gsc-corrsig)
HV = mf.MAP_SIGMA_HV_MEASURED


def test_partial_corr_map_flags():
    f = mf.MapFusion(GATES, partial=True, partial_corr_tau_s=TAU)
    assert f.partial_corr_map == "iso"                                   # the constructor's default: as merged
    for bad in (dict(partial=True, partial_corr_map="white"), dict(partial=True, partial_corr_map="bias"),
                dict(partial=True, partial_corr_tau_s=TAU, partial_corr_map="nope")):
        try:
            mf.MapFusion(GATES, **bad)
            assert False, bad
        except ValueError:
            pass


def _first_row(kw, yaw=0.7, k=2):
    p_true = np.array([2.0, 0.0, -1.35])
    q = euler_to_quat(0.03, -0.05, yaw)
    U = np.linalg.qr(np.random.default_rng(5).standard_normal((3, 3)))[0][:, :k]
    zb = body_centre(p_true, q, P_L[BY["1"]]) + [0.03, -0.02, 0.05]
    e = filt(p_true + [0.1, -0.05, 0.03], yaw)
    e.q = q
    f = mf.MapFusion(GATES, partial=True, tau_c=0.0, partial_map_sigma=0.055, **kw)
    rec = dict(f.offer([psight(zb, 10.0, U=U)], e, 10.0).records[0])
    return rec, _state(e)


def test_first_row_marginal_matches_the_rows_without_the_states():
    """with the measured map sigma, a track's first row under "white" and "bias" has the marginal covariance (and so the NIS and the
    update) of the rows without the bias states (_partial_R); "iso" -- the merged behaviour -- has not"""
    for k in (1, 2, 3):
        ref, st0 = _first_row(dict(map_sigma_hv=HV), k=k)
        assert ref["accepted"], k
        for cmap in ("white", "bias"):
            rec, st = _first_row(dict(map_sigma_hv=HV, partial_corr_tau_s=TAU, partial_corr_eta=ETA, partial_corr_map=cmap), k=k)
            assert rec["accepted"], (k, cmap)
            assert abs(rec["nis"] - ref["nis"]) < 1e-9 and abs(rec["nis_f"] - ref["nis_f"]) < 1e-9, (k, cmap, rec["nis"], ref["nis"])
            assert np.allclose(st[0], st0[0], atol=1e-12) and np.allclose(st[1], st0[1], atol=1e-14), (k, cmap)
            for key in ("v_nn", "v_ee", "v_dd", "v_nd", "v_ne", "v_ed"):
                assert abs(rec[key] - ref[key]) < 1e-15, (k, cmap, key)
        iso, _ = _first_row(dict(map_sigma_hv=HV, partial_corr_tau_s=TAU, partial_corr_eta=ETA), k=k)
        assert abs(iso["nis"] - ref["nis"]) > 1e-4, k                    # the gap this fixes: iso ignores map_sigma_hv


def _rows_run(kw, n=40, seed=2):
    rng = np.random.default_rng(seed)
    p_true, yaw = np.array([2.0, 0.0, -1.35]), 0.4
    q = euler_to_quat(0.0, 0.0, yaw)
    e = filt(p_true + [0.1, -0.05, 0.03], yaw)
    f = mf.MapFusion(GATES, partial=True, tau_c=0.0, partial_map_sigma=0.055, partial_corr_tau_s=TAU, partial_corr_eta=ETA, **kw)
    t_us = hover(e, 0, 0.2)
    out = []
    for i in range(n):
        t_us = hover(e, t_us, 1.0 / 30)
        g = ("1", "2")[(i // 10) % 2]
        U = np.eye(3)[:, :2] if i % 3 else np.eye(3)
        zb = body_centre(p_true, q, P_L[BY[g]]) + rng.standard_normal(3) * 0.03
        out += [(r["accepted"], r["nis_f"]) for r in f.offer([psight(zb, t_us * 1e-6, U=U)], e, t_us * 1e-6).records]
    return _state(e), out, e.cb


def test_white_is_iso_without_measured_sigma():
    a, b = _rows_run(dict()), _rows_run(dict(partial_corr_map="white"))
    assert sum(x for x, _ in a[1]) > 30
    assert np.array_equal(a[0][0], b[0][0]) and np.array_equal(a[0][1], b[0][1]) and repr(a[1]) == repr(b[1])
    assert np.array_equal(a[2].B, b[2].B) and a[2].keys == b[2].keys


def test_constant_slots():
    """constant slots: rho 1 (u, their B block and their columns of X untouched by the decay apart from F), cross terms with an OU
    slot scaled by its rho, never pruned for silence, their own LRU pool"""
    cb = eskf15.ColoredBias(TAU, max_slots=2)
    rng = np.random.default_rng(11)
    for key, c in ((("gate", 0), False), (("map", "gate", 0), True)):
        cb.add(key, 0, const=c)
    A = rng.standard_normal((6, 6))
    cb.B = A @ A.T / 6 + np.eye(6)
    cb.X = rng.standard_normal((eskf15.NX, 6)) * 0.01
    cb.u = rng.standard_normal(6)
    B0, X0, u0 = cb.B.copy(), cb.X.copy(), cb.u.copy()
    dt = 0.1
    rho = math.exp(-dt / TAU)
    cb.decay(dt)
    assert np.array_equal(cb.u[3:], u0[3:]) and np.array_equal(cb.B[3:, 3:], 0.5 * (B0[3:, 3:] + B0[3:, 3:].T))
    assert np.array_equal(cb.X[:, 3:], X0[:, 3:])
    assert np.allclose(cb.u[:3], rho * u0[:3]) and np.allclose(cb.X[:, :3], rho * X0[:, :3])
    assert np.allclose(cb.B[:3, :3], rho * rho * B0[:3, :3] + (1 - rho * rho) * np.eye(3))
    assert np.allclose(cb.B[:3, 3:], rho * B0[:3, 3:])
    cb.prune(int(100 * TAU * 1e6))                                       # long silence: the OU slot goes, the constant stays
    assert cb.keys == [("map", "gate", 0)] and cb.const == [True]
    for i, c in ((1, True), (2, True), (1, False), (2, False), (3, False)):
        cb.add((("map", "gate", i) if c else ("gate", i)), 1000 * i + (0 if c else 1), const=c)
    assert sorted(k for k, c in zip(cb.keys, cb.const) if c) == [("map", "gate", 1), ("map", "gate", 2)]
    assert sorted(k for k, c in zip(cb.keys, cb.const) if not c) == [("gate", 2), ("gate", 3)]
    c2 = cb.copy()
    assert c2.const == cb.const and c2.keys == cb.keys


def test_two_slot_row_is_the_stacked_kalman_update():
    rng = np.random.default_rng(4)
    p_true, yaw = np.array([2.0, 0.0, -1.35]), 0.3
    q = euler_to_quat(0.0, 0.0, yaw)
    e = filt(p_true + [0.1, -0.05, 0.03], yaw)
    e.enable_colored_bias(TAU)
    t_us = hover(e, 0, 0.1)
    U = np.linalg.qr(rng.standard_normal((3, 3)))[0][:, :2]
    Hb, Hm = rng.standard_normal((2, 3)) * 0.05, U.T @ mf.map_sqrt_hv(e.R, HV)
    Rw = np.eye(2) * 0.02 ** 2
    zb = body_centre(p_true, q, P_L[BY["1"]])
    for i in range(4):
        t = ("gate", i % 2)
        e.update_landmark_body_partial(zb + rng.standard_normal(3) * 0.03, U, Rw, P_L[BY["1"]], gate_chi2=1e9, att_gain_scale=0.0,
                                       bias=[(t, Hb, False), (("map",) + t, Hm, True)])
        t_us = hover(e, t_us, 1.0 / 30)
    assert e.cb.m == 4 and e.cb.const == [False, True, False, True]
    bias = [(("gate", 1), Hb, False), (("map", "gate", 1), Hm, True)]
    z = zb + [0.04, -0.03, 0.02]
    Hk, r, S, V, Hu = e.landmark_partial(z, U, Rw, P_L[BY["1"]], bias=bias, full=True)
    cb = e.cb
    assert np.array_equal(Hu[:, 6:9], Hb) and np.array_equal(Hu[:, 9:12], Hm) and not Hu[:, :6].any()
    Pa = np.block([[e.P, cb.X], [cb.X.T, cb.B]])
    Ha = np.concatenate([Hk, Hu], axis=1)
    S2 = Ha @ Pa @ Ha.T + V
    assert np.allclose(S, S2, atol=1e-15)
    K = Pa @ Ha.T @ np.linalg.inv(S2)
    K[eskf15.ITH] *= 0.0
    I = np.eye(Pa.shape[0])
    Pn = (I - K @ Ha) @ Pa @ (I - K @ Ha).T + K @ V @ K.T
    dx = K @ r
    p0, u0 = e.p.copy(), cb.u.copy()
    assert e.update_landmark_body_partial(z, U, Rw, P_L[BY["1"]], bias=bias, att_gain_scale=0.0, gate_chi2=1e9).accepted
    assert np.allclose(e.p - p0, dx[eskf15.IP], atol=1e-12) and np.allclose(e.cb.u - u0, dx[eskf15.NX:], atol=1e-12)
    assert np.allclose(e.P, Pn[:eskf15.NX, :eskf15.NX], atol=1e-13) and np.allclose(e.cb.B, Pn[eskf15.NX:, eskf15.NX:], atol=1e-13)
    # a track without slots is scored against both priors
    Hk1, _, S1, V1 = e.landmark_partial(z, U, Rw, P_L[BY["1"]], bias=[(("gate", 7), Hb, False), (("map", "gate", 7), Hm, True)])
    assert np.allclose(S1, Hk1 @ e.P @ Hk1.T + V1 + Hb @ Hb.T + Hm @ Hm.T, atol=1e-15)


def _map_offset_rows(cmap, seed, hv=(0.08, 0.04), n=90):
    """rows of one opening whose error is the model's network part (unit OU through sqrtm((1 - eta) Rn) plus white eta Rn) PLUS one
    constant world map offset drawn from diag(h, h, v)^2. Returns the position error's chi^2 against the filter's own P_pp."""
    rng = np.random.default_rng(seed)
    p_true, yaw = np.array([2.0, 0.0, -1.35]), 0.5
    q = euler_to_quat(0.0, 0.0, yaw)
    Rq = quat_to_rot(q)
    e = filt(p_true + [0.1, -0.08, 0.05], yaw, sigma_p=0.2, sigma_v=0.1)
    f = mf.MapFusion(GATES, partial=True, tau_c=0.0, partial_floor_m=0.0, partial_map_sigma=0.0, map_sigma_hv=hv,
                     partial_corr_tau_s=TAU, partial_corr_eta=ETA, partial_corr_map=cmap)
    m_w = rng.standard_normal(3) * np.array([hv[0], hv[0], hv[1]])
    t_us = hover(e, 0, 0.2)
    u = rng.standard_normal(3)
    for _ in range(n):
        t0 = t_us
        t_us = hover(e, t_us, 1.0 / 30)
        rho = math.exp(-(t_us - t0) * 1e-6 / TAU)
        u = rho * u + math.sqrt(1 - rho * rho) * rng.standard_normal(3)
        err = 0.02 * (math.sqrt(1 - ETA) * u + math.sqrt(ETA) * rng.standard_normal(3)) + Rq.T @ m_w
        f.offer([psight(body_centre(p_true, q, P_L[BY["1"]]) + err, t_us * 1e-6, R=0.02 ** 2)], e, t_us * 1e-6)
    d = e.p - p_true
    return float(d @ np.linalg.solve(e.P[eskf15.IP, eskf15.IP], d))


def test_constant_map_error_is_counted_once():
    """one opening seen 3 s at 30 Hz with a constant map offset: "bias" keeps the position's own chi^2_3 near 3 (the map offset is in
    the filter's covariance once); "white" averages the map term down N times and is over-confident"""
    zb = np.mean([_map_offset_rows("bias", s) for s in range(12)])
    zw = np.mean([_map_offset_rows("white", s) for s in range(12)])
    print("constant map offset: position chi^2_3 mean, bias %.2f, white %.2f (3 is consistent)" % (zb, zw))
    assert zb < 6.0 and zw > 2.0 * zb, (zb, zw)


def test_native_filter_carries_constant_slots_bit_for_bit():
    cls = _classes()
    if not cls:
        print("SKIP native (not built)")
        return
    for kw in (dict(cmap="bias", hv=HV), dict(cmap="bias"), dict(cmap="bias", hv=HV, alias=True),
               dict(cmap="bias", hv=HV, consider=True), dict(cmap="white", hv=HV)):
        ref = _parity_run(eskf15.PythonESKF15, **kw)
        assert sum(a for a, _ in ref["recs"]) > 60, kw
        if kw["cmap"] == "bias":
            nconst = [sum(1 for k in ks if k[0] == "map") for ks, _ in ref["slots"]]
            assert max(nconst) == 4 and nconst[-1] >= 2, (kw, nconst[-5:])         # the map pool filled, kept through the silence
            assert any(len(ks) - c < 4 for (ks, _), c in zip(ref["slots"][-20:], nconst[-20:])), kw   # the OU slots were pruned
        for name, c in cls:
            d = _same_run(ref, _parity_run(c, **kw))
            assert not d, (name, kw, d)


if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("PASS", name)
            except AssertionError as ex:
                fails += 1
                print("FAIL", name, ex)
    sys.exit(1 if fails else 0)
