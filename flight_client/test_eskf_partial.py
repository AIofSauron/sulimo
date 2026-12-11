#!/usr/bin/env python3
"""eskf15.update_landmark_body_partial and map_fusion's partial sightings (MapFusion(partial=True)): the rank-k
measurement of the gate-relative position projected on the subspace the fallback's solver observed
(diagnostics/2026-10-25_aligned_fallback_design/eskf_partial). pytest, or a plain script:

    python3 flight_client/test_eskf_partial.py

1. Consistency: with the true error drawn from the filter's own P and the measurement noise from R_sub, the NIS of
   an observable rank-k measurement is chi^2_k (mean ~ k, ~5 % past the 95 % quantile, ~1 % past 99 %), k = 1, 2, 3.
2. An unobserved direction's variance does not shrink (and the observed ones do); k = 3 with U = I is the full
   landmark update with V = R_sub.
3. A swapped stack member (9t's centre fused as 9b) is rejected by the chi^2_k 99 % gate; MapFusion matches a 9t
   partial to 9t and an alias-flagged one to the 9t/9b mixture, which leaves the stack axis alone.
4. Off (the default): a sighting carrying a partial is fused exactly as the same sighting without one.
"""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import eskf15                                             # noqa: E402
import map_fusion as mf                                   # noqa: E402
from aigp.rotations import euler_to_quat, quat_mul, quat_from_rotvec, quat_to_rot   # noqa: E402

GATES = mf.load_map()
BY = {g["label"]: i for i, g in enumerate(GATES)}
P_L = np.array([g["p"] for g in GATES])


def filt(p, yaw, sigma_p=0.3, att_deg=0.5, cls=None):
    e = (cls or eskf15.PythonESKF15)(spawn_yaw=yaw)
    e.seed_from_rest(np.array([0.0, 0.0, -9.80665]), yaw=yaw)
    e.p = np.asarray(p, float).copy()
    e.q = euler_to_quat(0.0, 0.0, yaw)
    e.P = np.diag(np.diag(e.P))                           # no cross terms: the tests below read single directions
    e.P[eskf15.IP, eskf15.IP] = np.eye(3) * sigma_p ** 2
    e.P[eskf15.ITH, eskf15.ITH] = np.eye(3) * math.radians(att_deg) ** 2
    return e


def basis(k, rng):
    Q, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    return Q[:, :k]


def body_centre(p, q, p_L):
    return quat_to_rot(q).T @ (np.asarray(p_L, float) - np.asarray(p, float))


# ---------------------------------------------------------------------------- 1. NIS is chi^2_k
def nis_trials(k, n=1500, seed=7):
    rng = np.random.default_rng(seed + k)
    p_hat, yaw = np.array([10.0, 2.5, -1.4]), 0.3
    g = BY["2"]
    out = []
    for _ in range(n):
        e = filt(p_hat, yaw, sigma_p=0.25, att_deg=0.8)
        U = basis(k, rng)
        A = rng.standard_normal((k, k)) * 0.08
        Rs = A @ A.T + np.eye(k) * 0.03 ** 2
        L = np.linalg.cholesky(e.P)
        dx = L @ rng.standard_normal(eskf15.NX)            # the true error, drawn from the filter's own P
        p_true = e.p + dx[eskf15.IP]
        q_true = quat_mul(e.q, quat_from_rotvec(dx[eskf15.ITH]))
        z_body = body_centre(p_true, q_true, P_L[g])
        noise = np.linalg.cholesky(Rs) @ rng.standard_normal(k)
        # the publisher's centre: its projection carries the noise; the part outside span(U) is arbitrary (here 3 m off)
        pb = U @ (U.T @ z_body + noise) + (np.eye(3) - U @ U.T) @ (z_body + 3.0)
        res = e.update_landmark_body_partial(pb, U, Rs, P_L[g], gate_chi2=1e9)
        out.append(res.nis)
    return np.array(out)


def test_nis_is_chi2_k():
    for k in (1, 2, 3):
        nis = nis_trials(k)
        m = float(nis.mean())
        f95 = float((nis > eskf15.CHI2_95[k]).mean())
        f99 = float((nis > eskf15.CHI2_99[k]).mean())
        print(f"k={k}: mean NIS {m:.3f} (want {k}), past 95 % {f95:.3f}, past 99 % {f99:.3f}")
        assert abs(m - k) < 0.1 * k + 0.06, (k, m)
        assert 0.035 <= f95 <= 0.068, (k, f95)
        assert f99 <= 0.02, (k, f99)


def test_gate_is_chi2_k_99():
    e = filt([10.0, 2.5, -1.4], 0.3)
    g = BY["2"]
    U = np.array([[0.0], [1.0], [0.0]])
    Rs = np.array([[0.05 ** 2]])
    zb = body_centre(e.p, e.q, P_L[g])
    S = float(e.landmark_partial(zb, U, Rs, P_L[g])[2][0, 0])
    for frac, want in ((0.95, True), (1.05, False)):     # an innovation at 0.95 / 1.05 x the gate's radius
        e2 = filt([10.0, 2.5, -1.4], 0.3)
        off = math.sqrt(eskf15.CHI2_99[1] * S) * frac
        res = e2.update_landmark_body_partial(zb + U[:, 0] * off, U, Rs, P_L[g])
        assert res.accepted is want, (frac, res)
        assert res.dof == 1 and res.name == "landmark_partial"


# ---------------------------------------------------------------------------- 2. what moves and what does not
def test_unobserved_direction_does_not_shrink():
    rng = np.random.default_rng(1)
    for k in (1, 2):
        e = filt([10.0, 2.5, -1.4], 0.0)                   # level, yaw 0: body = world for the position
        U = basis(k, rng)
        N = np.linalg.svd(np.eye(3) - U @ U.T)[0][:, :3 - k]     # the unobserved directions
        P0 = e.P[eskf15.IP, eskf15.IP].copy()
        zb = body_centre(e.p, e.q, P_L[BY["2"]]) + U @ (0.05 * np.ones(k))
        res = e.update_landmark_body_partial(zb, U, np.eye(k) * 0.05 ** 2, P_L[BY["2"]])
        assert res.accepted
        P1 = e.P[eskf15.IP, eskf15.IP]
        for j in range(N.shape[1]):
            n = N[:, j]
            assert abs(n @ P1 @ n - n @ P0 @ n) < 1e-12, (k, n @ P1 @ n, n @ P0 @ n)
        for j in range(k):                                 # ... and the observed ones did shrink
            assert U[:, j] @ P1 @ U[:, j] < 0.5 * (U[:, j] @ P0 @ U[:, j])
        # the state moved only inside span(U) (body = world here)
        dp = e.p - np.array([10.0, 2.5, -1.4])
        assert np.linalg.norm(N.T @ dp) < 1e-12


def test_k3_identity_is_the_full_update():
    a = filt([10.0, 2.5, -1.4], 0.3)
    b = filt([10.0, 2.5, -1.4], 0.3)
    V = np.diag([0.04, 0.09, 0.02])
    zb = body_centre(a.p, a.q, P_L[BY["2"]]) + np.array([0.02, -0.03, 0.01])
    ra = a.update_landmark_body_partial(zb, np.eye(3), V, P_L[BY["2"]])
    rb = b.update_landmark_body(zb, P_L[BY["2"]], V)
    assert ra.accepted and rb.accepted
    assert abs(ra.nis - rb.nis) < 1e-9
    assert np.allclose(a.p, b.p, atol=1e-12) and np.allclose(a.P, b.P, atol=1e-12)


# ---------------------------------------------------------------------------- 3. the 9t/9b stack
def test_swapped_member_rejected_by_the_gate():
    p_true, yaw = np.array([-12.0, 10.0, -2.6]), math.pi   # 5 m in front of the stack, level between the members
    e = filt(p_true, yaw, sigma_p=0.3)
    zb = body_centre(p_true, e.q, P_L[BY["9t"]])           # what the camera saw: 9t
    for k, U in ((3, np.eye(3)), (2, np.eye(3)[:, [0, 2]]), (1, np.eye(3)[:, [2]])):
        e2 = filt(p_true, yaw, sigma_p=0.3)
        res = e2.update_landmark_body_partial(zb, U, np.eye(k) * 0.05 ** 2, P_L[BY["9b"]])   # fused as 9b
        assert not res.accepted and res.nis > eskf15.CHI2_99[k], (k, res)
        assert np.array_equal(e2.p, p_true)
    res = e.update_landmark_body_partial(zb, np.eye(3), np.eye(3) * 0.05 ** 2, P_L[BY["9t"]])
    assert res.accepted


def sighting(p_true, q, label, U, Rs, alias=False, t=10.0, method="gsc"):
    zb = body_centre(p_true, q, P_L[BY[label]])
    return mf.Sighting(t, zb, None, range_trusted=True, method=method, partial=mf.Partial(U, Rs, alias))


def test_fusion_matches_the_member_and_the_alias_mixture():
    p_true, yaw = np.array([-12.0, 10.0, -2.6]), math.pi
    q = euler_to_quat(0.0, 0.0, yaw)
    f = mf.MapFusion(GATES, partial=True)
    assert f.stacks == [(BY["9t"], BY["9b"])]
    # a full (k = 3) partial of 9t: 9t, not 9b
    e = filt(p_true + [0.1, -0.1, 0.05], yaw)
    r = f.offer([sighting(p_true, q, "9t", np.eye(3), np.eye(3) * 0.05 ** 2)], e, 10.0).records[0]
    assert r["status"] == "matched" and r["gate"] == "9t" and r["accepted"], r
    # the alias-invariant subspace (lateral + range; body x forward, y right, z down): fused as the stack's mixture
    e = filt(p_true + [0.2, -0.15, 0.3], yaw)
    e.P[2, 2] = 0.8 ** 2                                   # a loose height, as after seconds of IMU bridging
    z0 = e.p[2]
    U = np.eye(3)[:, [0, 1]]
    f = mf.MapFusion(GATES, partial=True)
    r = f.offer([sighting(p_true, q, "9t", U, np.eye(2) * 0.05 ** 2, alias=True)], e, 10.0).records[0]
    assert r["status"] == "matched" and r["gate"] in ("9t", "9b") and r["accepted"], r
    assert abs(e.p[2] - z0) < 1e-9                        # the stack axis is untouched
    assert abs(e.p[0] - p_true[0]) < 0.05 and abs(e.p[1] - p_true[1]) < 0.05
    assert f.n_partial_accepted == 1
    # without the flag the same sighting is a single-member candidate pair inside the strict tie-break: still the mixture
    e = filt(p_true + [0.2, -0.15, 0.3], yaw)
    e.P[2, 2] = 0.8 ** 2
    f = mf.MapFusion(GATES, partial=True)
    r = f.offer([sighting(p_true, q, "9t", U, np.eye(2) * 0.05 ** 2, alias=False)], e, 10.0).records[0]
    assert r["status"] == "matched" and r["accepted"], r
    assert abs(e.p[2] - (p_true[2] + 0.3)) < 1e-9


def test_image_named_member_is_not_folded_into_the_mixture():
    """ho9 L3s1e11 e5: after 2 s of alias-only partials the height has drifted 1.2 m; a full fix of the member GSC
    resolved from the image must correct the height, not be folded into the stack mixture by the drifted state."""
    p_true, yaw = np.array([-12.0, 10.0, -2.6]), math.pi
    q = euler_to_quat(0.0, 0.0, yaw)
    drift = np.array([0.0, 0.0, 1.17])
    out = {}
    for member in (None, "9t"):
        e = filt(p_true + drift, yaw)
        e.P[2, 2] = 0.8 ** 2
        s = sighting(p_true, q, "9t", np.eye(3), np.eye(3) * 0.05 ** 2)
        s.partial.member = member
        r = mf.MapFusion(GATES, partial=True).offer([s], e, 10.0).records[0]
        out[member] = (r, abs(e.p[2] - p_true[2]))
    r, dz = out[None]
    assert r["status"] == "matched" and dz > 1.0, (r, dz)          # today: mixture, the height stays wrong
    r, dz = out["9t"]
    assert r["status"] == "matched" and r["gate"] == "9t" and r["accepted"] and dz < 0.1, (r, dz)
    # a named member that the image got wrong (9b) is still refused by the chi2 gate
    e = filt(p_true, yaw, sigma_p=0.3)
    s = sighting(p_true, q, "9t", np.eye(3), np.eye(3) * 0.05 ** 2)
    s.partial.member = "9b"
    r = mf.MapFusion(GATES, partial=True).offer([s], e, 10.0).records[0]
    assert not r["accepted"], r


def test_full_sighting_of_the_gate_beats_its_partial():
    p_true, yaw = np.array([2.0, 0.0, -1.35]), 0.0
    q = euler_to_quat(0.0, 0.0, yaw)
    e = filt(p_true + [0.1, 0.0, 0.0], yaw)
    full = mf.Sighting(10.0, body_centre(p_true, q, P_L[BY["1"]]), None, range_trusted=True, method="v2+pnp",
                       reproj_px=0.3, area_px=40000.0)
    part = sighting(p_true, q, "1", np.eye(3)[:, [1]], np.eye(1) * 0.05 ** 2)
    recs = mf.MapFusion(GATES, partial=True).offer([full, part], e, 10.0).records
    assert recs[0]["status"] == "matched" and recs[0]["accepted"]
    assert recs[1]["status"] == "duplicate" and not recs[1]["accepted"]


# ---------------------------------------------------------------------------- 3b. two hypotheses (stack_mh), reacquire
def _psight(p_true, q, label, t, R=0.03 ** 2, U=None, alias=False, member=None):
    U = np.eye(3) if U is None else U
    zb = body_centre(p_true, q, P_L[BY[label]])
    s = mf.Sighting(t, zb, None, range_trusted=True, method="gsc", partial=mf.Partial(U, np.eye(U.shape[1]) * R, alias))
    s.partial.member = member
    return s


def _stack_case():
    """The drone sees 9b; its state has drifted 1.6 m UP with a loose height (sigma 0.8 m), so 9t is the state-nearer
    member (1.1 m vs 1.6 m)."""
    yaw = math.pi
    q = euler_to_quat(0.0, 0.0, yaw)
    p_true = np.array([-12.0, 10.0, P_L[BY["9b"]][2]])
    up = (P_L[BY["9t"]] - P_L[BY["9b"]]) / np.linalg.norm(P_L[BY["9t"]] - P_L[BY["9b"]])
    e = filt(p_true + 1.6 * up, yaw)
    e.P[2, 2] = 0.8 ** 2
    return p_true, q, e


def test_state_association_picks_the_wrong_member_and_two_hypotheses_recover_on_gate_8():
    out = {}
    for name, kw in (("by_state", dict(stack_margin=0.0)), ("mh", dict(stack_mh=True))):
        p_true, q, e = _stack_case()
        f = mf.MapFusion(GATES, partial=True, **kw)
        r = f.offer([_psight(p_true, q, "9b", 10.0)], e, 10.0).records[0]
        assert r["status"] == "matched" and r["gate"] == "9t", (name, r)          # both take the state-nearer member
        dz_after_stack = abs(e.p[2] - p_true[2])
        r8 = f.offer([_psight(p_true, q, "8", 10.1)], e, 10.1).records[0]
        out[name] = (dz_after_stack, abs(e.p[2] - p_true[2]), r8, f)
    dz0, dz1, r8, _ = out["by_state"]
    assert dz0 > 2.0 and dz1 > 2.0 and not r8["accepted"], out["by_state"][:3]   # locked 2.7 m off; gate 8 refused
    dz0, dz1, r8, f = out["mh"]
    assert dz0 > 2.0 and f.n_mh_split == 1                                       # dominant wrong, the other member kept
    assert f.n_mh_switch == 1 and r8["accepted"] and dz1 < 0.1, (dz1, r8, f.mh_log)
    assert not f.mh_alts                                                          # gate 8 collapsed the bank


def test_alias_updates_leave_the_weights_alone():
    p_true, q, e = _stack_case()
    f = mf.MapFusion(GATES, partial=True, stack_mh=True)
    f.offer([_psight(p_true, q, "9b", 10.0)], e, 10.0)
    assert len(f.mh_alts) == 1
    w0, dz0 = f.mh_alts[0]["logw"], f.mh_alts[0]["dx"][2]
    # the alias-invariant subspace: body x (range) and y (lateral) -- the stack axis is body z (level, yaw pi)
    for i in range(5):
        f.offer([_psight(p_true, q, "9b", 10.05 + 0.03 * i, U=np.eye(3)[:, [0, 1]], alias=True)], e, 10.05 + 0.03 * i)
    assert abs(f.mh_alts[0]["logw"] - w0) < 1e-9 and abs(f.mh_alts[0]["dx"][2] - dz0) < 0.05


def test_one_image_misname_does_not_collapse_the_bank():
    yaw = math.pi
    q = euler_to_quat(0.0, 0.0, yaw)
    p_true = np.array([-12.0, 10.0, P_L[BY["9b"]][2]])
    mid = 0.5 * (P_L[BY["9t"]][2] + P_L[BY["9b"]][2])
    e = filt(np.array([-12.0, 10.0, mid]), yaw)                # the state exactly between the members
    e.P[2, 2] = 1.5 ** 2
    f = mf.MapFusion(GATES, partial=True, stack_mh=True)
    f.offer([_psight(p_true, q, "9b", 10.0, member="9t")], e, 10.0)   # the image names the WRONG member
    assert len(f.mh_alts) == 1 and math.exp(f.mh_alts[0]["logw"]) >= 0.01, f.mh_log
    assert abs(math.exp(f.mh_alts[0]["logw"]) - 1 / 50) < 0.01                # 49:1 from the name alone, not a collapse


def test_reacquire_fires_on_consistent_refusals_not_on_one_outlier():
    yaw = math.pi
    q = euler_to_quat(0.0, 0.0, yaw)
    p_true = np.array([-12.0, 10.0, -1.4])
    for consistent in (True, False):
        e = filt(p_true + np.array([0.0, 0.0, 1.4]), yaw, sigma_p=0.15)    # 1.4 m low, sigma 0.15: overconfident
        f = mf.MapFusion(GATES, partial=True, reacquire=True)
        acc = []
        for i in range(3):
            pt = p_true if (consistent or i != 1) else p_true + np.array([2.0, -1.5, 0.0])
            r = f.offer([_psight(pt, q, "8", 10.0 + 0.05 * i)], e, 10.0 + 0.05 * i).records[0]
            acc.append(bool(r["accepted"]))
        if consistent:
            assert acc == [False, False, True] and f.n_reacq == 1 and abs(e.p[2] - p_true[2]) < 0.2, (acc, e.p, f.mh_log)
        else:
            assert f.n_reacq == 0 and not any(acc), (acc, f.mh_log)


def test_mh_v2_spawned_alternative_takes_its_defining_sighting():
    """Post hoc (hypothesis2.md amendment 2), the ho9 L4s1p095 trace: the state has drifted toward 9t with a tight
    height (sigma 0.5 m), the image names 9b correctly, association by state still picks 9t, and 9b's own NIS is
    outside the gate. v1 spawns 9b with dx = -K r_dom (the dominant's prior, not 9b); v2 spawns it at 9b and recovers
    on gate 8."""
    yaw = math.pi
    q = euler_to_quat(0.0, 0.0, yaw)
    p_true = np.array([-12.0, 10.0, P_L[BY["9b"]][2]])
    ax = P_L[BY["9t"]] - P_L[BY["9b"]]
    L = float(np.linalg.norm(ax))
    out = {}
    for v2 in (False, True):
        e = filt(p_true + (L - 0.7) * ax / L, yaw)
        e.P[2, 2] = 0.5 ** 2
        f = mf.MapFusion(GATES, partial=True, stack_mh=True, mh_v2=v2)
        r = f.offer([_psight(p_true, q, "9b", 10.0, member="9b")], e, 10.0).records[0]
        assert r["gate"] == "9t" and f.n_mh_split == 1, (v2, r, f.mh_log)
        z_alt = e.p[2] + f.mh_alts[0]["dx"][2]
        r8 = f.offer([_psight(p_true, q, "8", 10.1)], e, 10.1).records[0]
        out[v2] = (abs(z_alt - p_true[2]), abs(e.p[2] - p_true[2]), r8["accepted"], f)
    assert out[False][0] > 0.5, out[False][:3]                    # v1: the "9b" alternative is not at 9b
    dz_alt, dz, acc8, f = out[True]
    assert dz_alt < 0.3 and f.n_mh_switch == 1 and acc8 and dz < 0.15, (out[True][:3], f.mh_log)


def test_mh_v2_unnamed_stack_sightings_leave_the_weights_alone():
    p_true, q, e = _stack_case()
    f = mf.MapFusion(GATES, partial=True, stack_mh=True, mh_v2=True)
    f.offer([_psight(p_true, q, "9b", 10.0)], e, 10.0)
    assert len(f.mh_alts) == 1
    rng = np.random.default_rng(3)
    for i in range(4):                                             # unnamed, noisy: each component explains it with its own member
        s = _psight(p_true, q, "9b", 10.03 + 0.03 * i)
        s.pos_body = s.pos_body + rng.normal(0.0, 0.03, 3)
        w0 = f.mh_alts[0]["logw"]
        f.offer([s], e, 10.03 + 0.03 * i)
        assert len(f.mh_alts) == 1 and abs(f.mh_alts[0]["logw"] - w0) < 1e-12, f.mh_log
    w0 = f.mh_alts[0]["logw"]
    f.offer([_psight(p_true, q, "9b", 10.2, member="9b")], e, 10.2)   # a named one still counts
    assert f.n_mh_switch == 1 or f.mh_alts[0]["logw"] > w0, f.mh_log


# ---------------------------------------------------------------------------- 3c. alias_consider (round 3, hypothesis3.md)
STACK_AXIS = (P_L[BY["9t"]] - P_L[BY["9b"]]) / np.linalg.norm(P_L[BY["9t"]] - P_L[BY["9b"]])


def _leaky_alias_basis(e, leak, k=2, seed=0):
    """an alias-invariant subspace (k columns, body frame) that sees the body stack axis through |U^T R^T a| = leak:
    the publisher's axis is the filter's tilted by asin(leak) (an attitude difference of a few degrees)"""
    a_b = e.R.T @ STACK_AXIS
    rng = np.random.default_rng(seed)
    w = np.cross(a_b, rng.standard_normal(3))
    w /= np.linalg.norm(w)
    a_pub = math.sqrt(1.0 - leak ** 2) * a_b + leak * w            # the publisher's stack axis
    U = np.linalg.svd(np.eye(3) - np.outer(a_pub, a_pub))[0][:, :2]
    if k == 1:
        U = U[:, [int(np.argmax(np.abs(U.T @ a_b)))]]
    return U, float(np.linalg.norm(U.T @ a_b))


def _correlated_filter(p, yaw, seed=5):
    """a filter whose P has cross terms (height with north/east/velocity/bias), as after seconds of flight"""
    e = filt(p, yaw, sigma_p=0.4)
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((eskf15.NX, eskf15.NX)) * 0.15
    D = np.sqrt(np.diag(e.P))
    Q = np.diag(D) @ (np.eye(eskf15.NX) * 0.6 + 0.4 * (A @ A.T) / eskf15.NX) @ np.diag(D)
    e.P = 0.5 * (Q + Q.T)
    e.P[2, 2] = 0.8 ** 2
    return e


def test_alias_consider_leaves_the_stack_channel_exactly():
    p_true, yaw = np.array([-12.0, 10.0, -2.6]), math.pi
    out = {}
    for cons in (False, True):
        e = _correlated_filter(p_true + [0.1, -0.1, 0.4], yaw)
        U, leak = _leaky_alias_basis(e, 0.08)
        assert abs(leak - 0.08) < 1e-9
        C = e.stack_consider_basis(STACK_AXIS)
        assert np.allclose(C.T @ C, np.eye(3), atol=1e-12)
        P0, x0 = e.P.copy(), np.r_[e.p, e.v, np.zeros(3), e.ab, e.wb]
        zb = body_centre(p_true, e.q, P_L[BY["9t"]])                 # the camera saw 9t; the publisher can't tell
        res = e.update_landmark_body_partial(zb, U, np.eye(2) * 0.03 ** 2, None, alias_p_L=P_L[[BY["9t"], BY["9b"]]],
                                             consider_axis=STACK_AXIS if cons else None)
        assert res.accepted, res
        x1 = np.r_[e.p, e.v, np.zeros(3), e.ab, e.wb]
        out[cons] = (C.T @ P0 @ C, C.T @ e.P @ C, C.T @ (x1 - x0), e.P.copy(), P0)
    c0, c1, dxc, P1, P0 = out[True]
    assert np.max(np.abs(c1 - c0)) <= 1e-12, c1 - c0                  # the stack channel's covariance: untouched
    assert np.max(np.abs(dxc)) <= 1e-12, dxc                           # ... and its state
    assert np.trace(P1[0:2, 0:2]) < np.trace(P0[0:2, 0:2])            # the horizontal still learned something
    c0, c1, _, _, _ = out[False]
    assert c1[0, 0] < 0.97 * c0[0, 0], (c1[0, 0], c0[0, 0])            # without: the leak shrinks a^T P_pp a


def test_alias_only_stretch_leaves_sigma_z_to_the_prediction():
    """2 s at 30 Hz of alias-only updates with a leak |U^T R^T a| = 0.08, between 250 Hz IMU predictions (hover):
    with the stack channel considered, sigma_z ends where pure prediction puts it; without, the leak shrinks it."""
    p_true, yaw = np.array([-12.0, 10.0, -2.6]), math.pi
    sig = {}
    for arm in ("pred", "consider", "leak"):
        e = _correlated_filter(p_true + [0.05, -0.05, 0.3], yaw)
        e.armed = True
        f_b = e.R.T @ np.array([0.0, 0.0, -9.80665])
        t_us, dt = 0, 1.0 / 250
        for i in range(500):
            e.predict(f_b, np.zeros(3), dt, t_us=t_us)
            t_us += int(dt * 1e6)
            if arm != "pred" and i % 8 == 7:
                U, _ = _leaky_alias_basis(e, 0.08, seed=i)
                zb = body_centre(p_true, e.q, P_L[BY["9b"]])
                e.update_landmark_body_partial(zb, U, np.eye(2) * 0.03 ** 2, None, alias_p_L=P_L[[BY["9t"], BY["9b"]]],
                                               consider_axis=STACK_AXIS if arm == "consider" else None, gate_chi2=1e9)
        sig[arm] = math.sqrt(STACK_AXIS @ e.P[eskf15.IP, eskf15.IP] @ STACK_AXIS)
    print("sigma along the stack after 2 s: pred %.3f consider %.3f leak %.3f" % (sig["pred"], sig["consider"], sig["leak"]))
    assert sig["consider"] >= 0.999 * sig["pred"], sig
    assert sig["leak"] < 0.8 * sig["pred"], sig


def test_alias_consider_in_the_fusion_and_the_bank():
    p_true, q, e0 = _stack_case()
    out = {}
    for cons in (False, True):
        p_true, q, e = _stack_case()
        f = mf.MapFusion(GATES, partial=True, stack_mh=True, alias_consider=cons)
        f.offer([_psight(p_true, q, "9b", 10.0)], e, 10.0)
        assert len(f.mh_alts) == 1
        dz0, s0, z0 = f.mh_alts[0]["dx"][2], e.P[2, 2], e.p[2]
        U, _ = _leaky_alias_basis(e, 0.08)
        for i in range(5):
            f.offer([_psight(p_true, q, "9b", 10.05 + 0.03 * i, U=U, alias=True)], e, 10.05 + 0.03 * i)
        out[cons] = (f.mh_alts[0]["dx"][2] - dz0, e.P[2, 2] - s0, e.p[2] - z0, f.n_partial_accepted)
    dd, ds, dz, n = out[True]
    assert n == 6 and abs(dd) < 1e-9 and abs(ds) < 1e-9 and abs(dz) < 1e-9, out[True]
    assert out[False][3] == 6 and (abs(out[False][0]) > 1e-3 or out[False][1] < -1e-4), out[False]


def test_alias_consider_on_the_native_filter():
    """the replay flies NativeESKF15: its _correct falls back to the reference for a consider gain"""
    try:
        import eskf15_native
        nat = eskf15_native.make_native_class(eskf15)
    except ImportError:
        print("SKIP native not built")
        return
    p_true, yaw = np.array([-12.0, 10.0, -2.6]), math.pi
    out = []
    for cls in (eskf15.PythonESKF15, nat):
        e = _correlated_filter(p_true + [0.1, -0.1, 0.4], yaw)
        n = filt(p_true, yaw, cls=cls)
        n.p, n.v, n.q, n.P = e.p.copy(), e.v.copy(), e.q.copy(), e.P.copy()
        U, _ = _leaky_alias_basis(n, 0.08)
        C = n.stack_consider_basis(STACK_AXIS)
        c0 = C.T @ n.P @ C
        res = n.update_landmark_body_partial(body_centre(p_true, n.q, P_L[BY["9t"]]), U, np.eye(2) * 0.03 ** 2, None,
                                             alias_p_L=P_L[[BY["9t"], BY["9b"]]], consider_axis=STACK_AXIS)
        assert res.accepted and np.max(np.abs(C.T @ n.P @ C - c0)) <= 1e-12
        out.append((n.p.copy(), np.array(n.P)))
    assert np.allclose(out[0][0], out[1][0], atol=1e-12) and np.allclose(out[0][1], out[1][1], atol=1e-12)


def test_stack_kind_assoc_keeps_stack_rows_in_the_stack():
    """amendment 1 (post hoc): the drone looks at gate 8 from a state drifted so that gate 8 fits a row the image named
    9b (ho9 L4s1p095 e7.5): without the flag the named row is fused as gate 8; with it, only 9b is a candidate and
    the row is refused by the gate (abstain). An alias row is never fused as a single opening."""
    yaw = math.pi
    q = euler_to_quat(0.0, 0.0, yaw)
    p_true = np.array([-12.0, 10.0, P_L[BY["9b"]][2]])
    zb8 = body_centre(p_true, q, P_L[BY["8"]])
    out = {}
    for kind in (False, True):
        for mh in (False, True):
            e = filt(p_true, yaw, sigma_p=0.3)
            s = mf.Sighting(10.0, zb8, None, range_trusted=True, method="gsc",
                            partial=mf.Partial(np.eye(3)[:, [0, 1]], np.eye(2) * 0.03 ** 2, False, "9b"))
            r = mf.MapFusion(GATES, partial=True, stack_mh=mh, stack_kind_assoc=kind).offer([s], e, 10.0).records[0]
            out[(kind, mh)] = r
    assert out[(False, False)]["gate"] == "8" and out[(False, False)]["accepted"], out[(False, False)]
    for mh in (False, True):
        assert not out[(True, mh)]["accepted"] and out[(True, mh)]["gate"] in ("9t", "9b"), out[(True, mh)]
    # an alias row that fits gate 8 better than the stack: only the mixture is a candidate
    e = filt(p_true, yaw, sigma_p=0.3)
    s = mf.Sighting(10.0, zb8, None, range_trusted=True, method="gsc",
                    partial=mf.Partial(np.eye(3)[:, [0, 1]], np.eye(2) * 0.03 ** 2, True))
    r = mf.MapFusion(GATES, partial=True, stack_kind_assoc=True).offer([s], e, 10.0).records[0]
    assert r["gate"] in ("9t", "9b") and not r["accepted"], r
    assert mf.MapFusion(GATES, partial=True).stack_kind_assoc is False


def test_alias_consider_off_is_the_default_path():
    p_true, yaw = np.array([-12.0, 10.0, -2.6]), math.pi
    q = euler_to_quat(0.0, 0.0, yaw)
    outs = []
    for kw in ({}, dict(alias_consider=False)):
        e = _correlated_filter(p_true + [0.2, -0.15, 0.3], yaw)
        U, _ = _leaky_alias_basis(e, 0.06)
        f = mf.MapFusion(GATES, partial=True, **kw)
        recs = [dict(r) for r in f.offer([sighting(p_true, q, "9t", U, np.eye(2) * 0.04 ** 2, alias=True)], e, 10.0).records]
        outs.append((recs, e.p.copy(), e.P.copy()))
    (ra, pa, Pa), (rb, pb, Pb) = outs
    assert ra[0]["accepted"] and np.array_equal(pa, pb) and np.array_equal(Pa, Pb)
    for key in ra[0]:
        va, vb = ra[0][key], rb[0][key]
        assert (va == vb) or (isinstance(va, float) and math.isnan(va) and math.isnan(vb)), key
    assert mf.MapFusion(GATES, partial=True).alias_consider is False
    try:
        mf.MapFusion(GATES, alias_consider=True)
        assert False, "alias_consider without partial must refuse"
    except ValueError:
        pass


def test_partial_tau_inflates_rows_after_the_first_of_a_track():
    """gsc-stackfus (step3/hypothesis_stackfus.md): with partial_tau_s, a row fused dt after the previous fused row of the same track
    (opening, or stack mixture) gets its covariance times (1 + rho) / (1 - rho), rho = exp(-dt / tau); the first row of a track, a row
    on another track, and everything with the flag off are fused as before."""
    p_true, yaw = np.array([2.0, 0.0, -1.35]), 0.0
    q = euler_to_quat(0.0, 0.0, yaw)
    tau, dt = 0.423, 1.0 / 30.0
    recs = {}
    for t_s in (0.0, tau):
        e = filt(p_true, yaw, sigma_p=0.3)
        f = mf.MapFusion(GATES, partial=True, partial_tau_s=t_s, tau_c=0.0)      # tau_c 0: the flown setting
        r1 = dict(f.offer([_psight(p_true, q, "1", 10.0)], e, 10.0).records[0])
        r2 = dict(f.offer([_psight(p_true, q, "1", 10.0 + dt)], e, 10.0 + dt).records[0])
        r3 = dict(f.offer([_psight(p_true, q, "2", 10.0 + 2 * dt)], e, 10.0 + 2 * dt).records[0])
        r4 = dict(f.offer([_psight(p_true, q, "1", 12.0)], e, 12.0).records[0])
        recs[t_s] = (r1, r2, r3, r4)
    for r in recs[0.0]:
        assert r["deweight"] == 1.0, r
    r1, r2, r3, r4 = recs[tau]
    rho = math.exp(-dt / tau)
    assert r1["accepted"] and r1["deweight"] == 1.0
    assert r2["accepted"] and abs(r2["deweight"] - (1 + rho) / (1 - rho)) < 1e-9, r2["deweight"]
    assert r3["deweight"] == 1.0, r3["deweight"]                     # another track
    rho4 = math.exp(-(2.0 - dt) / tau)
    assert abs(r4["deweight"] - (1 + rho4) / (1 - rho4)) < 1e-9 and r4["deweight"] < 1.02
    assert mf.MapFusion(GATES, partial=True).partial_tau_s == 0.0
    for bad in (dict(partial_tau_s=0.4), dict(partial=True, partial_tau_s=-1.0)):
        try:
            mf.MapFusion(GATES, **bad)
            assert False, bad
        except ValueError:
            pass


# ---------------------------------------------------------------------------- 4. off by default
def test_off_reads_no_partial():
    p_true, yaw = np.array([2.0, 0.0, -1.35]), 0.0
    q = euler_to_quat(0.0, 0.0, yaw)
    outs = []
    for with_partial in (False, True):
        e = filt(p_true + [0.2, -0.1, 0.05], yaw)
        s = mf.Sighting(10.0, body_centre(p_true, q, P_L[BY["1"]]), None, range_trusted=True, method="gsc",
                        reproj_px=0.5, area_px=30000.0,
                        partial=mf.Partial(np.eye(3)[:, [1]], np.eye(1) * 1e-4) if with_partial else None)
        rec = mf.MapFusion(GATES).offer([s], e, 10.0).records[0]
        outs.append((dict(rec), e.p.copy(), e.P.copy()))
    a, b = outs
    assert a[0].keys() == b[0].keys()
    for key in a[0]:
        va, vb = a[0][key], b[0][key]
        assert (va == vb) or (isinstance(va, float) and math.isnan(va) and math.isnan(vb)), key
    assert np.array_equal(a[1], b[1]) and np.array_equal(a[2], b[2])
    assert mf.MapFusion(GATES).partial is False
    f = mf.MapFusion(GATES, partial=True)
    assert f.stack_mh is False and f.reacquire is False and f.mh_v2 is False and f.stack_margin == 13.8 and f.partial_map_sigma == 0.15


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
