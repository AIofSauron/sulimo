#!/usr/bin/env python3
"""report_0185.py -- gate_slam and range_network on flight 0185, every number scored against the
survey, which neither solve reads. It writes results.json beside --out and prints the tables.

    python tools/slam/report_0185.py --out diagnostics/2026-11-05_gate_slam
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gate_slam as gs                                # noqa: E402
import range_network as rn                            # noqa: E402

BASE = "regression/baseline/gollum_0185"
REF = "flight_client/course_map_pq1.json"


def rms(a):
    return float(np.sqrt(np.mean(np.asarray(a) ** 2)))


def named(p, sc):
    """landmark -> race name, from the score's matching. Used for printing and comparing only."""
    return {int(r.lm): r.gate for r in sc["table"].itertuples()}


def formal(p, sc):
    """Each gate's formal sigma in the survey's plan frame, after removing the datum.

    The raw covariance carries the distance from the first keyframe (the gauge), which a rigid fit
    takes out, so what is comparable to the rigid score is the covariance of the gates relative to
    their centroid, turned into the reference's frame."""
    r, J = p.residuals(p.x)
    import scipy.sparse as sp
    import scipy.sparse.linalg as spl
    A = (J.T @ J).tocsc()
    lu = spl.splu(A + sp.diags(np.full(p.n, 1e-9), format="csc"), permc_spec="COLAMD")
    G = p.G
    idx = np.r_[[p.ig(g) for g in range(G)], [p.ig(g) + 1 for g in range(G)]]
    rhs = np.zeros((p.n, len(idx)))
    rhs[idx, np.arange(len(idx))] = 1.0
    C = lu.solve(rhs)[idx]
    # remove shift and turn about the centroid: the projection a rigid fit applies
    g = p.gates[:, :2] - p.gates[:, :2].mean(axis=0)
    E = np.zeros((3, 2 * G))
    E[0, :G] = 1.0
    E[1, G:] = 1.0
    E[2, :G] = -g[:, 1]
    E[2, G:] = g[:, 0]
    Q = np.eye(2 * G) - E.T @ np.linalg.solve(E @ E.T, E)
    C = Q @ C @ Q.T
    th = math.radians(sc["rot_deg"])
    R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    out = {}
    for k in range(G):
        c = np.array([[C[k, k], C[k, k + G]], [C[k + G, k], C[k + G, k + G]]])
        c = R @ c @ R.T
        out[k] = (math.sqrt(c[0, 0]), math.sqrt(c[1, 1]))
    return out


def split_flight(fl, cfg):
    """The flight's sightings in two halves in time, each solved alone, and compared on the gates both saw."""
    p_all = gs.run(fl, cfg)
    t0, t1 = fl.sightings.t.min(), fl.sightings.t.max()
    mid = 0.5 * (fl.t_motion + t1)

    def half(lo, hi):
        # the whole flight's solve supplied the labels and the first iterate, so the two halves can be compared
        # by landmark; the back end sees only this half's sightings and the IMU
        imu = gs.Imu(fl)
        fe = gs.frontend(fl, gs.usable(fl, cfg), imu, cfg)
        s_all = p_all.usable
        keep = (s_all.t.values >= lo) & (s_all.t.values <= hi)
        lab = gs.dedupe(s_all, gs.reassociate(p_all, s_all, cfg))
        lab = np.where(keep, lab, -1)
        present = np.unique(lab[lab >= 0])
        counts = {g: int((lab == g).sum()) for g in present}
        present = np.array([g for g in present if counts[g] >= 10])
        rem = -np.ones(p_all.G, int)
        rem[present] = np.arange(len(present))
        lab2 = np.where(lab >= 0, rem[np.clip(lab, 0, None)], -1)
        t_kf = gs.keyframes(fe.t, cfg)
        pose, vel, psi = p_all.poses
        p0 = gs._interp_state(t_kf, p_all.t, pose)
        v0 = gs._interp_state(t_kf, p_all.t, vel)
        y0 = np.interp(t_kf, p_all.t, psi)
        q = gs.Problem(fl, imu, cfg, t_kf, p0, v0, y0, s_all, lab2, p_all.gates[present]).solve()
        return q, present

    (qa, ia), (qb, ib) = half(t0, mid), half(mid, t1)
    both = np.intersect1d(ia, ib)
    a = qa.gates[[list(ia).index(g) for g in both], :2]
    b = qb.gates[[list(ib).index(g) for g in both], :2]
    r, _, t, _ = gs.fit_plan(a, b)
    e = (r @ a.T).T + t - b
    ya = qa.gate_yaws[[list(ia).index(g) for g in both]]
    yb = qb.gate_yaws[[list(ib).index(g) for g in both]]
    th = math.atan2(r[1, 0], r[0, 0])
    ey = np.degrees(gs.wrap_axis(ya + th - yb))
    sc_all = gs.score(p_all, REF)
    nm = named(p_all, sc_all)
    return dict(mid_t=float(mid), n_gates_both=len(both), gates=[nm.get(int(g), str(g)) for g in both],
                rms_plan_between_halves=rms(np.linalg.norm(e, axis=1)), per_gate=np.linalg.norm(e, axis=1).round(3).tolist(),
                rms_yaw_between_halves=rms(ey), n_a=len(ia), n_b=len(ib))


def sensitivity(fl, cfg):
    variants = {
        "as chosen": {},
        "along x2": dict(sa0=cfg.sa0 * 2, sa1=cfg.sa1 * 2),
        "along /2": dict(sa0=cfg.sa0 / 2, sa1=cfg.sa1 / 2),
        "across x2": dict(sc0=cfg.sc0 * 2, sc1=cfg.sc1 * 2),
        "across /2": dict(sc0=cfg.sc0 / 2, sc1=cfg.sc1 / 2),
        "imu x3": dict(sig_v0=cfg.sig_v0 * 3, sig_p0=cfg.sig_p0 * 3, sig_acc=cfg.sig_acc * 3),
        "imu /3": dict(sig_v0=cfg.sig_v0 / 3, sig_p0=cfg.sig_p0 / 3, sig_acc=cfg.sig_acc / 3),
        "tau_c 0.2 s": dict(tau_c=0.2),
        "tau_c 2 s": dict(tau_c=2.0),
        "huber 1.5": dict(huber=1.5),
        "huber 5": dict(huber=5.0),
        "keyframes 5 Hz": dict(kf_dt=0.2),
        "keyframes 30 Hz": dict(kf_dt=0.03),
        "heights free": dict(sig_z=None),
        "no tilt": dict(sig_tilt=math.radians(0.001)),
    }
    out = {}
    for name, kw in variants.items():
        p = gs.run(fl, replace(cfg, **kw))
        s = gs.score(p, REF)
        out[name] = dict(n_lm=s["n_lm"], rms_plan=s["rms_plan"], rms_plan_scaled=s["rms_plan_scaled"], scale=s["scale"],
                         rms_yaw=s["rms_yaw_deg"], tilt_deg=math.degrees(p.tilt))
    return out


def network(p, sc):
    r = rn.solve(p)
    ref, ref_sig = gs.load_reference(REF)
    nm = named(p, sc)
    # stations against the reference, through the labels
    st_names = {}
    for lm, st in enumerate(r["station"]):
        st_names.setdefault(int(st), []).append(nm.get(lm, "?"))
    a = np.array([r["x"][s] for s in sorted(st_names)])
    b = np.array([ref[st_names[s][0]][0][:2] for s in sorted(st_names)])
    rr, _, t, th = gs.fit_plan(a, b)
    e = (rr @ a.T).T + t - b
    rs, sc_, ts, _ = gs.fit_plan(a, b, scale=True)
    es = sc_ * (rs @ a.T).T + ts - b
    # the formal sigmas, turned into the reference's frame, scaled by the a-posteriori variance
    C = r["cov"] * max(r["chi"], 1.0)
    sig = {}
    for s in sorted(st_names):
        c = np.array([[C[2 * s, 2 * s], C[2 * s, 2 * s + 1]], [C[2 * s + 1, 2 * s], C[2 * s + 1, 2 * s + 1]]])
        c = rr @ c @ rr.T
        sig[s] = (math.sqrt(c[0, 0]), math.sqrt(c[1, 1]))
    pairs = {}
    for o in r["obs"]:
        pairs.setdefault((min(o[0], o[1]), max(o[0], o[1])), []).append(o[2])
    rows = [dict(station="/".join(st_names[s]), e_n=e[i, 0], e_e=e[i, 1], e_plan=float(np.hypot(*e[i])), sig_n=sig[s][0], sig_e=sig[s][1],
                 degree=sum(1 for k in pairs if s in k)) for i, s in enumerate(sorted(st_names))]
    return dict(table=pd.DataFrame(rows), rms=rms(np.linalg.norm(e, axis=1)), rms_scaled=rms(np.linalg.norm(es, axis=1)), scale=sc_,
                rigid=r["rigid"], n_obs=len(r["obs"]), n_pairs=len(pairs), chi=r["chi"], n_station=r["n_station"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--fast", action="store_true", help="skip the sensitivity sweep")
    a = ap.parse_args()
    pd.set_option("display.width", 200)
    cfg = gs.Cfg()
    fl = gs.load_replay_baseline(BASE)
    p = gs.run(fl, cfg)
    sc = gs.score(p, REF)
    cov, chi = p.covariance()
    print("=== 1. gate_slam, no map, no labels ===")
    f = formal(p, sc)
    ref, ref_sig = gs.load_reference(REF)
    t_ = sc["table"].copy()
    t_["sig_n"] = [f[int(k)][0] for k in t_.lm]
    t_["sig_e"] = [f[int(k)][1] for k in t_.lm]
    t_["norm_err"] = np.hypot(t_.e_n / t_.sig_n, t_.e_e / t_.sig_e)
    t_["survey_x_cm"] = [ref_sig[g]["x"] for g in t_.gate]
    t_["survey_y_cm"] = [ref_sig[g]["y"] for g in t_.gate]
    order = sc["order"]
    t_ = t_.set_index("gate").reindex(order).reset_index()
    print(t_.round(3).to_string(index=False))
    print(f"plan rms {sc['rms_plan']:.3f} m rigid, {sc['rms_plan_scaled']:.3f} m with scale {sc['scale']:.4f}; yaw rms {sc['rms_yaw_deg']:.2f} deg; "
          f"tilt {math.degrees(p.tilt):+.2f} deg; a-posteriori variance {chi:.2f}; kept {len(p.s)} sightings on {p.K} keyframes")

    print("\n=== 2. the range network: distances only, no IMU, no yaw ===")
    net = network(p, sc)
    print(net["table"].round(3).to_string(index=False))
    print(f"{net['n_obs']} per-pass distances, {net['n_pairs']} pairs, {net['n_station']} stations, rigid {net['rigid']}; "
          f"rms {net['rms']:.3f} m rigid, {net['rms_scaled']:.3f} m with scale {net['scale']:.4f}; a-posteriori variance {net['chi']:.2f}")

    print("\n=== 3. the flight split in two, each half solved alone ===")
    sp_ = split_flight(fl, cfg)
    print(json.dumps(sp_, indent=1))

    sens = {}
    if not a.fast:
        print("\n=== 4. sensitivity to the choices ===")
        sens = sensitivity(fl, cfg)
        print(pd.DataFrame(sens).T.round(3).to_string())

    if a.out:
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "results.json").write_text(json.dumps(dict(
            slam=dict(table=t_.to_dict("records"), rms_plan=sc["rms_plan"], rms_plan_scaled=sc["rms_plan_scaled"], scale=sc["scale"],
                      rms_yaw_deg=sc["rms_yaw_deg"], tilt_deg=math.degrees(p.tilt), chi=chi, sightings=len(p.s), keyframes=p.K),
            network=dict(table=net["table"].to_dict("records"), rms=net["rms"], rms_scaled=net["rms_scaled"], scale=net["scale"],
                         rigid=[bool(net["rigid"][0]), int(net["rigid"][1]), int(net["rigid"][2])], n_obs=net["n_obs"], n_pairs=net["n_pairs"],
                         n_station=net["n_station"], chi=net["chi"]),
            split=sp_, sensitivity=sens), indent=1, default=float))


if __name__ == "__main__":
    main()
