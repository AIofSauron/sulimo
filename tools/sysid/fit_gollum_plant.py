#!/usr/bin/env python3
"""Gollum's simulator plant fitted from its PQ1 flights (the real drone, never the virtual qualifier).

    python tools/sysid/fit_gollum_plant.py [RUN_DIR ...] [--out DIR]

RUN_DIR: a PQ1 run folder with csv/ (export_aigplog.py's layout) and events.txt; default every Gollum
run that flew HOVER or COURSE in ../AIGP-Physical-Qualifier/Logs/gollum and ../flightlogs/gollum (the
copy in Logs wins). Writes DIR/fit.json and prints the report.

Everything is the board's own record: fc_attitude.csv (the FC's attitude, ANGLE's own estimate), cmd.csv
(the sticks, throttle and loaded voltage the board sent), fc_imu.csv (MSP_RAW_IMU, 512 counts a g, board
x fwd / y left / z up), est.csv (the ESKF: position, velocity, attitude). There is no truth: the drag
and the thrust map are read off the IMU's specific force, which needs none.

1. The attitude loop, per axis, over each airborne span: the FC's ANGLE target (stick x level_limit,
   the profile's 55 deg) to the FC's attitude, as dead time + first-order lag + gain (sysid_step.py's
   fit, on a 100 Hz grid, delay 0-200 ms by 10, tau 0-400 ms by 10). The dead time is the whole chain
   the stack sees: the law's tick to the RC frame, the FC, and the attitude's MSP reply back.
2. The thrust map: the specific force along body z (the IMU's z, |f_z|) against the throttle sent (its
   first-order lag at the plant's 50 ms motor time constant), in two forms --
     the stack's    f / g = (u V / (u_h v_ref))^n                 (u the throttle, V the loaded voltage)
     the plant's    f / g = (o(u) (V / v_ref)^m / o_h)^n          (o the motor output: idle + (1 - idle)
                                                                    x the stick past min_check)
   n and the hover throttle u_h at v_ref 23.2 V by least squares on log f (0.1 s means, the takeoff's
   first 0.3 m and the landing excluded), and m with n.
3. The drag, two ways, horizontal only:
     body      the IMU's body-x and body-y specific force IS the drag (thrust is along body z), against
               the body-frame velocity (est.csv's velocity rotated by the FC's attitude): f = -c v (linear),
               f = -k |v_h| v (quadratic), and both; the fit's speed range said, since below ~2 m/s the
               two forms cannot be told apart
     tan       sysid_step.py's dv/dt = a (-g tan pitch) - c v + b along the heading (and the roll axis
               across it), as METHOD 6.5 read Frodo's box steps
   Per run and pooled; the spread over runs is the uncertainty carried.
4. Inertia and yaw torque: no log constrains them (the FC's rate loop is not logged, only its outcome):
   kept [estimate].
"""
import argparse
import csv
import json
import math
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
PQ1 = os.path.join(os.path.dirname(REPO), "AIGP-Physical-Qualifier")
ROOTS = (os.path.join(PQ1, "Logs", "gollum"), os.path.join(os.path.dirname(REPO), "flightlogs", "gollum"))
G = 9.80665
LEVEL_LIMIT = 55.0          # Gollum's PID profile 2 (CLI), dump 2026-09-22_1_acclpf10
MOTOR_TAU = 0.05            # params.yaml MODEL_TAU_A, the plant's motor_tau_s
FC_IDLE = 0.055             # dshot_idle_value 550, Gollum's dump
FC_MIN_CHECK = 1050.0       # min_check
V_REF = 23.2


def rd(run, name):
    p = os.path.join(run, "csv", name)
    if not os.path.exists(p):
        return None
    with open(p, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None
    out = {}
    for k in rows[0]:
        try:
            out[k] = np.array([float(x[k]) if x[k] not in ("", None) else np.nan for x in rows])
        except ValueError:
            out[k] = np.array([x[k] for x in rows])
    return out


def phases(run):
    ev = []
    p = os.path.join(run, "events.txt")
    if not os.path.exists(p):
        return ev
    for ln in open(p, errors="replace"):
        m = re.match(r"\s*([\d.]+)\s+phase\s+(\S+)", ln)
        if m:
            ev.append((float(m.group(1)), m.group(2)))
    return ev


def spans(ph, names):
    """[(t0, t1)] of the phases named."""
    out = []
    for i, (t, n) in enumerate(ph):
        if n in names:
            out.append((t, ph[i + 1][0] if i + 1 < len(ph) else np.inf))
    return out


def in_spans(t, sp):
    m = np.zeros(len(t), bool)
    for a, b in sp:
        m |= (t >= a) & (t < b)
    return m


def first_order_delay(t, u, y, dt=0.01, delays=np.arange(0, 0.201, 0.01), taus=np.arange(0.0, 0.401, 0.01)):
    """(rms, delay, tau, gain, trim) of y ~ gain x lag(delay(u)) + trim on a uniform grid; u, y mean-removed per
    contiguous stretch is not needed: the trim is fitted."""
    tg = np.arange(t[0], t[-1], dt)
    ug, yg = np.interp(tg, t, u), np.interp(tg, t, y)
    best = None
    for d in delays:
        k = int(round(d / dt))
        ud = np.concatenate([np.full(k, ug[0]), ug[:len(ug) - k]]) if k else ug
        for tau in taus:
            al = dt / (tau + dt)
            from scipy.signal import lfilter      # the lag as a recursive filter
            z = lfilter([al], [1.0, -(1.0 - al)], ud - ud[0]) + ud[0]
            X = np.column_stack([z, np.ones(len(z))])
            c, *_ = np.linalg.lstsq(X, yg, rcond=None)
            r = float(np.sqrt(np.mean((X @ c - yg) ** 2)))
            if best is None or r < best[0]:
                best = (r, float(d), float(tau), float(c[0]), float(c[1]))
    return best


def motor_out(u):
    us = 1000.0 + 1000.0 * np.asarray(u, float)
    return FC_IDLE + (1.0 - FC_IDLE) * np.clip((us - FC_MIN_CHECK) / (2000.0 - FC_MIN_CHECK), 0.0, 1.0)


def lag(t, x, tau):
    from scipy.signal import lfilter
    dt = np.median(np.diff(t))
    al = dt / (tau + dt)
    return lfilter([al], [1.0, -(1.0 - al)], x - x[0]) + x[0]


def means(t, x, w=0.1):
    """0.1 s bin means (bins with any NaN dropped by the caller)."""
    b = np.floor((t - t[0]) / w).astype(int)
    n = np.bincount(b)
    keep = n > 0
    out = []
    for xi in x:
        s = np.bincount(b, weights=xi)
        out.append(s[keep] / n[keep])
    return out


def rot(roll, pitch, yaw):
    """body FRD -> world NED, ZYX, rad arrays: (N, 3, 3)."""
    cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    R = np.empty((len(roll), 3, 3))
    R[:, 0, 0] = cy * cp; R[:, 0, 1] = cy * sp * sr - sy * cr; R[:, 0, 2] = cy * sp * cr + sy * sr
    R[:, 1, 0] = sy * cp; R[:, 1, 1] = sy * sp * sr + cy * cr; R[:, 1, 2] = sy * sp * cr - cy * sr
    R[:, 2, 0] = -sp; R[:, 2, 1] = cp * sr; R[:, 2, 2] = cp * cr
    return R


def fit_run(run):
    name = os.path.basename(run.rstrip("/\\"))
    ph = phases(run)
    air = spans(ph, ("TAKEOFF", "HOVER", "COURSE", "GATE_HOLD", "CIRCLE", "SYSID", "LAND"))
    exc = spans(ph, ("HOVER", "COURSE", "GATE_HOLD", "CIRCLE", "SYSID"))
    course = spans(ph, ("COURSE",))
    if not exc:
        return None
    att, cmd, imu, est = rd(run, "fc_attitude.csv"), rd(run, "cmd.csv"), rd(run, "fc_imu.csv"), rd(run, "est.csv")
    if att is None or cmd is None or imu is None or est is None:
        return None
    out = dict(run=name, phases=[n for _, n in ph], course_s=float(sum(min(b, cmd["t_mono_s"][-1]) - a for a, b in course)))
    # ---- 1. the attitude loop ------------------------------------------------------------------
    ta, tc = att["t_mono_s"], cmd["t_mono_s"]
    loops = {}
    for axis, stick, meas, sign in (("roll", "stick_r", "roll_deg", 1.0), ("pitch", "stick_p", "pitch_deg", 1.0)):
        res = []
        for a, b in exc:
            m = (tc >= a) & (tc < min(b, tc[-1]))
            if m.sum() < 200:
                continue
            t = tc[m]
            target = cmd[stick][m] * LEVEL_LIMIT
            y = np.interp(t, ta, att[meas])
            if np.std(target) < 0.3:          # nothing to fit in a still hover
                continue
            r = first_order_delay(t, target, y)
            res.append(dict(span=[float(a), float(min(b, tc[-1]))], rms_deg=r[0], delay_s=r[1], tau_s=r[2], gain=r[3],
                            trim_deg=r[4], target_std_deg=float(np.std(target))))
        loops[axis] = res
    out["attitude"] = loops
    # ---- 2. the thrust map ---------------------------------------------------------------------
    ti = imu["t_mono_s"]
    fmag = np.abs(imu["az"]) * G / 512.0          # |the specific force along body z|: the thrust per mass (and z drag)
    V = np.interp(ti, tc, np.where(np.isfinite(cmd["v_bat"]), cmd["v_bat"], np.nan))
    zup = np.interp(ti, tc, cmd["z_up"])
    m = in_spans(ti, air) & (zup > 0.25) & np.isfinite(V)
    if m.sum() > 500:
        # the throttle's path to the thrust (the RC frame, the ESC, the motor; the IMU's own filter) as a delay and a
        # lag, chosen by the fit's R^2 on a grid -- with none, the exponent reads low (errors in the regressor)
        dts = float(np.median(np.diff(ti)))
        best = None
        for d in (0.0, 0.02, 0.04, 0.06, 0.08, 0.10):
            u = np.interp(ti - d, tc, cmd["throttle"])
            for tau in (0.0, 0.02, 0.05, 0.08, 0.12):
                ul = lag(ti, u, tau) if tau else u
                tb, fb, ub, Vb = means(ti[m], [ti[m], fmag[m], ul[m], V[m]])
                ok = np.isfinite(fb) & np.isfinite(Vb) & (fb > 2.0) & (ub > 0.05)
                fb, ub, Vb = fb[ok], ub[ok], Vb[ok]
                X = np.column_stack([np.log(ub * Vb), np.ones(len(ub))])
                c, *_ = np.linalg.lstsq(X, np.log(fb / G), rcond=None)
                y = np.log(fb / G)
                r2 = float(1.0 - np.var(y - X @ c) / np.var(y))
                if best is None or r2 > best[0]:
                    best = (r2, d, tau, fb, ub, Vb, c)
        r2, d, tau, fb, ub, Vb, c = best
        n_s = float(c[0])
        uh_s = float(math.exp(-c[1] / n_s) / V_REF)
        # the hover throttle at v_ref with the flown exponent 2 held, and with 1
        uh2 = float(np.exp(np.mean(np.log(ub * Vb) - np.log(fb / G) / 2.0)) / V_REF)
        # the plant's form: log(f/g) = n log o + n m log V + const
        ob = motor_out(ub)
        X2 = np.column_stack([np.log(ob), np.log(Vb / V_REF), np.ones(len(ob))])
        c2, *_ = np.linalg.lstsq(X2, np.log(fb / G), rcond=None)
        n_p = float(c2[0])
        o_h2 = float(np.exp(np.mean(np.log(ob * Vb / V_REF) - np.log(fb / G) / 2.0)))     # o_hover at n 2, v_exp 1
        uh_p = float(((o_h2 - FC_IDLE) / (1.0 - FC_IDLE) * (2000.0 - FC_MIN_CHECK) + FC_MIN_CHECK - 1000.0) / 1000.0)
        out["_thrust_bins"] = dict(lf=np.log(fb / G), luv=np.log(ub * Vb), lo=np.log(ob), lv=np.log(Vb / V_REF), r2=r2)
        out["thrust"] = dict(samples=int(len(fb)), delay_s=d, lag_s=tau, r2=r2,
                             u_spread_p2_p98=float(np.ptp(np.percentile(ub / np.median(ub), [2, 98]))),
                             f_spread_p2_p98_g=float(np.ptp(np.percentile(fb / G, [2, 98]))),
                             V_range=[float(Vb.min()), float(Vb.max())],
                             stack_form=dict(n=n_s, u_hover_at_v_ref=uh_s),
                             stack_form_n2=dict(u_hover_at_v_ref=uh2),
                             plant_form=dict(n=n_p, v_exp=float(c2[1] / c2[0]), u_hover_at_v_ref_n2=uh_p))
    # ---- 3. drag -------------------------------------------------------------------------------
    te = est["t_mono_s"]
    me = in_spans(te, exc)
    if me.sum() > 200:
        t = te[me]
        roll = np.radians(np.interp(t, ta, att["roll_deg"]))
        pitch_fc = np.interp(t, ta, att["pitch_deg"])
        # the estimator's attitude (FRD, nose-up positive) for the rotation; the FC's for ANGLE only
        R = rot(np.radians(est["roll_deg"][me]), np.radians(est["pitch_deg"][me]), np.radians(est["yaw_deg"][me]))
        vw = np.column_stack([est["vx"][me], est["vy"][me], est["vz"][me]])
        vb = np.einsum("nji,nj->ni", R, vw)                    # R^T v
        fx = np.interp(t, ti, imu["ax"]) * G / 512.0          # board x fwd = body x
        fy = -np.interp(t, ti, imu["ay"]) * G / 512.0         # board y left -> body y right
        tb, vbx, vby, fbx, fby = means(t, [t, vb[:, 0], vb[:, 1], fx, fy], 0.2)
        sp = np.hypot(vbx, vby)
        vv = np.concatenate([vbx, vby])
        ff = np.concatenate([fbx, fby])
        sh = np.concatenate([sp, sp])
        bx = np.concatenate([np.ones(len(vbx)), np.zeros(len(vby))])
        by = 1.0 - bx
        def lsq(cols):
            X = np.column_stack(cols + [bx, by])            # each axis its own offset (the accelerometer's bias)
            c, *_ = np.linalg.lstsq(X, ff, rcond=None)
            r = ff - X @ c
            cov = np.linalg.inv(X.T @ X) * np.var(r)
            return c, np.sqrt(np.diag(cov)), float(np.sqrt(np.mean(r ** 2)))
        cl, sl, rl = lsq([-vv])
        cq, sq, rq = lsq([-sh * vv])
        cb, sb, rb = lsq([-vv, -sh * vv])
        out["_drag_bins"] = dict(vv=vv, ff=ff, sh=sh, bx=bx)
        out["drag_body"] = dict(samples=int(len(vv)), speed_p50=float(np.median(sp)), speed_p95=float(np.percentile(sp, 95)),
                                speed_max=float(sp.max()),
                                linear=dict(c=float(cl[0]), se=float(sl[0]), rms=rl),
                                quadratic=dict(k=float(cq[0]), se=float(sq[0]), rms=rq),
                                both=dict(c=float(cb[0]), c_se=float(sb[0]), k=float(cb[1]), k_se=float(sb[1]), rms=rb),
                                offsets=[float(cl[1]), float(cl[2])])
        # sysid_step.py's form along the heading: dv/dt = a (-g tan pitch) - c v + b, the heading frame's velocity
        yaw = np.radians(est["yaw_deg"][me])
        vf = vw[:, 0] * np.cos(yaw) + vw[:, 1] * np.sin(yaw)
        vr = -vw[:, 0] * np.sin(yaw) + vw[:, 1] * np.cos(yaw)
        pe, re_ = np.radians(est["pitch_deg"][me]), np.radians(est["roll_deg"][me])
        tb, vfb, vrb, peb, reb = means(t, [t, vf, vr, pe, re_], 0.1)
        res = {}
        for lab, v_, ang, sgn in (("forward", vfb, peb, -1.0), ("lateral", vrb, reb, 1.0)):
            dv = np.gradient(v_, tb)
            X = np.column_stack([sgn * G * np.tan(ang), -v_, np.ones(len(v_))])
            c, *_ = np.linalg.lstsq(X, dv, rcond=None)
            pred = X @ c
            r2 = 1 - np.sum((dv - pred) ** 2) / np.sum((dv - dv.mean()) ** 2)
            Xq = np.column_stack([sgn * G * np.tan(ang), -np.abs(v_) * v_, np.ones(len(v_))])
            cq_, *_ = np.linalg.lstsq(Xq, dv, rcond=None)
            r2q = 1 - np.sum((dv - Xq @ cq_) ** 2) / np.sum((dv - dv.mean()) ** 2)
            res[lab] = dict(a=float(c[0]), c=float(c[1]), b=float(c[2]), r2=float(r2), quad_k=float(cq_[1]), quad_r2=float(r2q),
                            speed_p95=float(np.percentile(np.abs(v_), 95)))
        out["drag_tan"] = res
    return out


def default_runs():
    seen, runs = set(), []
    for root in ROOTS:
        if not os.path.isdir(root):
            continue
        for d in sorted(os.listdir(root)):
            p = os.path.join(root, d)
            if d in seen or not os.path.isdir(os.path.join(p, "csv")):
                continue
            ph = [n for _, n in phases(p)]
            if "HOVER" in ph or "COURSE" in ph:
                seen.add(d)
                runs.append(p)
    return runs


def att_pool(res, axis):
    """The attitude loop over the runs: each run's span with the target moving (std > 1 deg) and the fit
    holding (rms < 1.5 deg); median and range over those runs."""
    L = [s for x in res for s in x["attitude"].get(axis, []) if s["target_std_deg"] > 1.0 and s["rms_deg"] < 1.5]
    if not L:
        return None
    f = lambda k: [s[k] for s in L]
    return dict(n=len(L), runs=sorted({x["run"] for x in res for s in x["attitude"].get(axis, []) if s in L}),
                **{k: dict(median=float(np.median(f(k))), p10=float(np.percentile(f(k), 10)), p90=float(np.percentile(f(k), 90)))
                   for k in ("delay_s", "tau_s", "gain", "rms_deg")})


def thrust_pool(res, rng):
    """The throttle exponent with each run's own intercept (its own hover throttle: the airframe changed between
    days), common slope; the plant's form likewise with a common voltage exponent. Bootstrap over runs."""
    R = [x for x in res if "_thrust_bins" in x]
    def fit(sel):
        rows_s, rows_p, y = [], [], []
        for j, x in enumerate(sel):
            b = x["_thrust_bins"]
            oh = np.zeros((len(b["lf"]), len(sel)))
            oh[:, j] = 1.0
            rows_s.append(np.column_stack([b["luv"], oh]))
            rows_p.append(np.column_stack([b["lo"], b["lv"], oh]))
            y.append(b["lf"])
        y = np.concatenate(y)
        cs, *_ = np.linalg.lstsq(np.vstack(rows_s), y, rcond=None)
        cp, *_ = np.linalg.lstsq(np.vstack(rows_p), y, rcond=None)
        return float(cs[0]), float(cp[0]), float(cp[1] / cp[0])
    n_s, n_p, m_p = fit(R)
    bs = np.array([fit([R[i] for i in rng.integers(0, len(R), len(R))]) for _ in range(200)])
    W = [x for x in R if x["_thrust_bins"]["r2"] >= 0.5]       # the runs the throttle explains at least half the thrust of
    nw = fit(W)[0] if len(W) >= 2 else None
    bw = np.array([fit([W[i] for i in rng.integers(0, len(W), len(W))])[0] for _ in range(200)]) if len(W) >= 2 else None
    return dict(runs=len(R),
                well_fit_runs=[x["run"] for x in W], well_fit_stack_n=nw,
                well_fit_stack_n_p05_p95=None if bw is None else [float(np.percentile(bw, 5)), float(np.percentile(bw, 95))],
                per_run_n_median=float(np.median([x["thrust"]["stack_form"]["n"] for x in R])), stack_n=n_s, stack_n_p05_p95=[float(np.percentile(bs[:, 0], 5)), float(np.percentile(bs[:, 0], 95))],
                plant_n=n_p, plant_n_p05_p95=[float(np.percentile(bs[:, 1], 5)), float(np.percentile(bs[:, 1], 95))],
                plant_v_exp=m_p, plant_v_exp_p05_p95=[float(np.percentile(bs[:, 2], 5)), float(np.percentile(bs[:, 2], 95))])


def drag_pool(res, rng):
    """Linear, quadratic and both, each run and axis its own accelerometer offset; bootstrap over runs."""
    R = [x for x in res if "_drag_bins" in x]
    def fit(sel, cols):
        X, y = [], []
        for j, x in enumerate(sel):
            b = x["_drag_bins"]
            off = np.zeros((len(b["vv"]), 2 * len(sel)))
            off[:, 2 * j] = b["bx"]
            off[:, 2 * j + 1] = 1.0 - b["bx"]
            base = [-b["vv"]] if cols == "lin" else [-b["sh"] * b["vv"]] if cols == "quad" else [-b["vv"], -b["sh"] * b["vv"]]
            X.append(np.column_stack(base + [off]))
            y.append(b["ff"])
        X, y = np.vstack(X), np.concatenate(y)
        c, *_ = np.linalg.lstsq(X, y, rcond=None)
        return c[:1 if cols != "both" else 2], float(np.sqrt(np.mean((y - X @ c) ** 2)))
    out = dict(runs=len(R))
    sp = np.concatenate([x["_drag_bins"]["sh"] for x in R])
    out["speed_p50"], out["speed_p95"], out["speed_max"] = float(np.median(sp)), float(np.percentile(sp, 95)), float(sp.max())
    for cols in ("lin", "quad", "both"):
        c, r = fit(R, cols)
        bs = np.array([fit([R[i] for i in rng.integers(0, len(R), len(R))], cols)[0] for _ in range(200)])
        out[cols] = dict(coef=[float(v) for v in c], rms=r,
                         p05=[float(v) for v in np.percentile(bs, 5, axis=0)], p95=[float(v) for v in np.percentile(bs, 95, axis=0)])
    return out


def wmean(x, w):
    x, w = np.asarray(x, float), np.asarray(w, float)
    return float(np.sum(x * w) / np.sum(w))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    runs = a.runs or default_runs()
    res = []
    for r in runs:
        try:
            x = fit_run(r)
        except Exception as e:                 # a broken log is reported, not fatal
            print(f"{os.path.basename(r)}: not read ({type(e).__name__}: {e})")
            continue
        if x:
            res.append(x)
    print(f"{len(res)} runs read")
    hdr = "run        course_s | roll delay/tau/gain (n) | pitch delay/tau/gain | thrust n(stack) u_h | n(plant) v_exp u_h | drag c /s (se) k /m (se) v_p95 | tan fwd a c b R2"
    print(hdr)
    for x in res:
        def att(ax):
            L = [s for s in x["attitude"].get(ax, []) if s["target_std_deg"] > 1.0]
            if not L:
                return "--"
            w = [s["target_std_deg"] ** 2 * (s["span"][1] - s["span"][0]) for s in L]
            return f"{wmean([s['delay_s'] for s in L], w) * 1e3:.0f}/{wmean([s['tau_s'] for s in L], w) * 1e3:.0f}/{wmean([s['gain'] for s in L], w):.2f} ({len(L)})"
        th = x.get("thrust")
        db, dt_ = x.get("drag_body"), x.get("drag_tan")
        print(f"{x['run']:12s} {x['course_s']:5.0f} | {att('roll'):22s} | {att('pitch'):20s} | "
              + (f"{th['stack_form']['n']:.2f} (R2 {th['r2']:.2f}, {th['delay_s'] * 1e3:.0f}+{th['lag_s'] * 1e3:.0f} ms) "
                 f"u_h(n 2) {th['stack_form_n2']['u_hover_at_v_ref']:.3f} | {th['plant_form']['n']:.2f} "
                 f"{th['plant_form']['v_exp']:.2f} {th['plant_form']['u_hover_at_v_ref_n2']:.3f}" if th else "-- | --")
              + (f" | {db['linear']['c']:.3f} ({db['linear']['se']:.3f}) {db['quadratic']['k']:.3f} ({db['quadratic']['se']:.3f}) "
                 f"{db['speed_p95']:.2f}" if db else " | --")
              + (f" | {dt_['forward']['a']:.2f} {dt_['forward']['c']:.3f} {dt_['forward']['b']:+.2f} {dt_['forward']['r2']:.2f}" if dt_ else ""))
    rng = np.random.default_rng(1)
    pooled = dict(attitude={ax: att_pool(res, ax) for ax in ("roll", "pitch")}, thrust=thrust_pool(res, rng),
                  drag=drag_pool(res, rng))
    print("\npooled:")
    print(json.dumps(pooled, indent=1))
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        clean = [{k: v for k, v in x.items() if not k.startswith("_")} for x in res]
        json.dump(dict(pooled=pooled, runs=clean), open(os.path.join(a.out, "fit.json"), "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
