#!/usr/bin/env python3
"""range_network.py -- the course from gate-to-gate distances alone: no IMU, no attitude, no pose.

Two gates in one frame give their separation directly, |z_a - z_b|, whatever the drone's position
and yaw are (roll and pitch level it, for the plan distance). Each pair's distances are reduced to
one per pass, and the plan positions come from a free-network adjustment over those: the same
adjustment a surveyor runs on taped or lasered distances. Stacked openings are one station.

This is what `_survey` in course_map_pq1.json looks like: "range-network", 2-D, the two openings of
gate 9 with the same sigma. It is a test of whether that is how such a map could have been made,
and a cross-check on gate_slam that shares neither its IMU nor its yaw.
"""
from __future__ import annotations

import math

import numpy as np

import gate_slam as gs


def pair_distances(p, tau_s=2.0, r_max=20.0):
    """(a, b, per-pass median plan distance, frames in that pass) from a solved Problem's labels.

    The labels are all it takes from the solve. The distances use only the two sightings and the
    FC's roll and pitch, so no error in the solved poses can reach them.
    """
    # every usable sighting, not just the ones on keyframes: the keyframes thin out what co-visibility needs
    s = p.usable
    lab = gs.dedupe(s, gs.reassociate(p, s, p.cfg))
    keep = lab >= 0
    s, lab = s[keep].reset_index(drop=True), lab[keep]
    frames = {}
    roll = np.interp(s.t.values, p.fl.t_att, p.fl.roll)
    pitch = np.interp(s.t.values, p.fl.t_att, p.fl.pitch)
    z = gs.level(roll, pitch) @ s[["zx", "zy", "zz"]].values[:, :, None]
    z = z[:, :, 0]
    for i, t in enumerate(s.t.values):
        if s.r.values[i] <= r_max:
            frames.setdefault(t, []).append(i)
    rows = []
    for t, idx in frames.items():
        for u in range(len(idx)):
            for v in range(u + 1, len(idx)):
                i, j = idx[u], idx[v]
                a, b = int(lab[i]), int(lab[j])
                if a == b:
                    continue
                if a > b:
                    a, b, i, j = b, a, j, i
                rows.append((a, b, t, float(np.linalg.norm(z[i, :2] - z[j, :2])), float(max(s.r.values[i], s.r.values[j]))))
    out = []
    rows.sort()
    k = 0
    while k < len(rows):
        a, b = rows[k][:2]
        m = k
        while m < len(rows) and rows[m][:2] == (a, b):
            m += 1
        pair = rows[k:m]
        k = m
        start = 0
        for q in range(1, len(pair) + 1):
            if q == len(pair) or pair[q][2] - pair[q - 1][2] > tau_s:
                seg = pair[start:q]
                start = q
                if len(seg) >= 3:
                    d = np.array([x[3] for x in seg])
                    rng = np.array([x[4] for x in seg])
                    out.append((a, b, float(np.median(d)), len(seg), float(np.median(rng)),
                                float(1.4826 * np.median(np.abs(d - np.median(d))))))
    return out


def stations(gates):
    """Openings stacked over one point are one station: gate index -> station."""
    n = len(gates)
    st = -np.ones(n, int)
    c = 0
    for a in range(n):
        if st[a] < 0:
            st[a] = c
            for b in range(a + 1, n):
                if st[b] < 0 and np.linalg.norm(gates[a][:2] - gates[b][:2]) < 1.5:
                    st[b] = c
            c += 1
    return st, c


def adjust(x0, obs, iters=30, huber=2.5, sig_floor=0.03, sig_frac=0.004):
    """Free-network adjustment: x (n,2) from distances, with the datum held by minimum constraints
    (no mean shift or turn), so the covariance is the inner-constraint one a free network reports."""
    x = np.array(x0, float)
    n = len(x)
    a = np.array([o[0] for o in obs])
    b = np.array([o[1] for o in obs])
    d = np.array([o[2] for o in obs])
    sig = np.hypot(sig_floor, sig_frac * d)
    # the constraint rows: no translation, no rotation about the centroid
    for _ in range(iters):
        dx = x[a] - x[b]
        L = np.linalg.norm(dx, axis=1)
        u = dx / L[:, None]
        res = (L - d) / sig
        w = np.sqrt(np.where(np.abs(res) <= huber, 1.0, huber / np.maximum(np.abs(res), 1e-9)))
        J = np.zeros((len(d), 2 * n))
        ii = np.arange(len(d))
        for c in range(2):
            J[ii, 2 * a + c] = u[:, c] / sig * w
            J[ii, 2 * b + c] = -u[:, c] / sig * w
        c0 = x - x.mean(axis=0)
        E = np.zeros((3, 2 * n))
        E[0, ::2] = 1.0
        E[1, 1::2] = 1.0
        E[2, ::2] = -c0[:, 1]
        E[2, 1::2] = c0[:, 0]
        N = J.T @ J
        A = np.block([[N, E.T], [E, np.zeros((3, 3))]])
        g = np.r_[-J.T @ (res * w), np.zeros(3)]
        step = np.linalg.lstsq(A, g, rcond=None)[0][:2 * n]
        x = x + step.reshape(n, 2)
        if np.linalg.norm(step) < 1e-6:
            break
    dx = x[a] - x[b]
    L = np.linalg.norm(dx, axis=1)
    res = (L - d) / sig
    # the a-posteriori scale, and the inner-constraint covariance
    dof = max(len(d) - (2 * n - 3), 1)
    chi = float((res ** 2).sum() / dof)
    u = dx / L[:, None]
    J = np.zeros((len(d), 2 * n))
    ii = np.arange(len(d))
    for c in range(2):
        J[ii, 2 * a + c] = u[:, c] / sig
        J[ii, 2 * b + c] = -u[:, c] / sig
    cov = np.linalg.pinv(J.T @ J)
    return x, cov, chi, res


def rank_ok(x, obs):
    """Is the network rigid? 2n - 3 independent distances, tested on the geometry itself."""
    n = len(x)
    a = np.array([o[0] for o in obs])
    b = np.array([o[1] for o in obs])
    dx = x[a] - x[b]
    u = dx / np.linalg.norm(dx, axis=1, keepdims=True)
    J = np.zeros((len(a), 2 * n))
    ii = np.arange(len(a))
    for c in range(2):
        J[ii, 2 * a + c] = u[:, c]
        J[ii, 2 * b + c] = -u[:, c]
    return np.linalg.matrix_rank(J, tol=1e-6) == 2 * n - 3, int(np.linalg.matrix_rank(J, tol=1e-6)), 2 * n - 3


def solve(p, tau_s=2.0):
    """The network over a solved Problem's labels. x0 only breaks the reflection and starts it near."""
    st, ns = stations(p.gates)
    pd_ = pair_distances(p, tau_s=tau_s)
    obs = [(st[a], st[b], d, nf, r, mad) for a, b, d, nf, r, mad in pd_ if st[a] != st[b]]
    x0 = np.zeros((ns, 2))
    for s_ in range(ns):
        x0[s_] = p.gates[st == s_, :2].mean(axis=0)
    # a deliberately rough start: the network has to do the work
    rng = np.random.default_rng(0)
    x0 = x0 + rng.normal(0, 0.5, x0.shape)
    x, cov, chi, res = adjust(x0, obs)
    return dict(station=st, n_station=ns, x=x, cov=cov, chi=chi, res=res, obs=obs, rigid=rank_ok(x, obs))


if __name__ == "__main__":
    fl = gs.load_replay_baseline("regression/baseline/gollum_0185")
    p = gs.run(fl, gs.Cfg())
    r = solve(p)
    print(f"{len(r['obs'])} per-pass distances over {r['n_station']} stations; rigid {r['rigid']}; a-posteriori variance {r['chi']:.2f}")
    print(math.sqrt(r["chi"]))
