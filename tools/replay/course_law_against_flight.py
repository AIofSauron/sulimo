#!/usr/bin/env python3
"""The course law driven tick by tick with a flown run's own inputs, its outputs against what the board
logged (2026-10-14; the proof that --course-law pq1 is what Gollum flew for 0185).

    python3 -s tools/replay/course_law_against_flight.py RUN_DIR [--tree TREE] [--json OUT]

RUN_DIR is a PQ1 run with csv/ (course, cmd, est, mapgate, hover, fc_imu) and meta.json. TREE is the
repository whose flight_client/ supplies the law (default: this one); PQ1's own 918bc24 is a TREE too
(`git -C AIGP-Physical-Qualifier archive 918bc24 flight_client | tar -x -C DIR`), so the same inputs
can be put through both.

What a COURSE tick read on the board (PQ1 918bc24 onboard/start_sequence.py control() and
command_course()), and where each comes from here:
  dt        now - t_prev, clamped [1e-3, 0.1] (:1471): consecutive course/cmd stamps, int(now 1e9)
            (seqlib/runlog.py:149), so known to 1 ns, not to the bit
  p         est.pose() after _poll_gate (:2250); cmd.csv's px/py/pz is est.pose() BEFORE _poll_gate
            (:1484, logged :2008): the same unless a fix landed in the tick's poll or the IMU thread
            predicted in between
  v         est.pose(): vz is cmd.csv's -vz_up (z_up() :889); v_n, v_e are not logged at the tick, so
            they are SOLVED from the logged a_cmd_n/e (the outer loop is affine in v off its clamps);
            a_cmd_d is then a check, not a fit. The solved v is reported against est.csv's v
  roll, pitch  the FC's MSP attitude (--att-source fc, :2106-2111): radians of a 0.1 deg value,
            recovered exactly from course.csv's degrees
  yaw       the ESKF's, recovered to the bit from course.csv's degrees (the float whose degrees()
            is the logged repr)
  w_body    est.e.w_body (:2252), not logged: the newest fc_imu gyro (16.4 counts per deg/s, FRD)
            less est.csv's bias. Only the rates' damping reads it, so `rates` is compared approximately
  fixes     mapgate rows stamped with the tick's `now`, accepted and not bearing-only: note_fix and
            note_sighting before the step (:2759-2767)
State forced from the previous logged row before each tick (so a residual is that tick's own): s,
v_cmd, the progress station (closest), att_des, a_int. The integral's seed (enter_course's
seed_integral, logged to 2 decimals only) is solved from the first row.
"""
import argparse
import bisect
import copy
import csv
import json
import math
import os
import sys

import numpy as np

G = 9.80665
HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def rad_of_deg(x_deg):
    """The float r with math.degrees(r) == x_deg (the board logged math.degrees(r) as repr), searched
    over the ulps around math.radians(x_deg). Returns (r, n_candidates)."""
    r0 = math.radians(x_deg)
    if math.degrees(r0) == x_deg:
        cands = [r0]
    else:
        cands = []
    lo = hi = r0
    for _ in range(64):
        lo, hi = math.nextafter(lo, -math.inf), math.nextafter(hi, math.inf)
        for r in (lo, hi):
            if math.degrees(r) == x_deg:
                cands.append(r)
        if cands and len(cands) >= 1 and _ > 4:
            break
    if not cands:
        return r0, 0
    cands.sort(key=lambda r: abs(r - r0))
    return cands[0], len(cands)


def load_run(run):
    c = os.path.join(run, "csv")
    meta = json.load(open(os.path.join(run, "meta.json")))
    course = rows(os.path.join(c, "course.csv"))
    cmd = {int(r["timestamp_ns"]): r for r in rows(os.path.join(c, "cmd.csv"))}
    cmd_ns = sorted(cmd)
    est = rows(os.path.join(c, "est.csv"))
    est_ns = [int(r["timestamp_ns"]) for r in est]
    imu = rows(os.path.join(c, "fc_imu.csv"))
    imu_ns = [int(r["timestamp_ns"]) for r in imu]
    fixes = {}
    for r in rows(os.path.join(c, "mapgate.csv")):
        if int(r["accepted"]) and not int(r["bearing"]):
            fixes.setdefault(int(r["timestamp_ns"]), []).append((r["gate"], float(r["range_m"])))
    hover = rows(os.path.join(c, "hover.csv"))
    return meta, course, cmd, cmd_ns, est, est_ns, imu, imu_ns, fixes, hover


def build(meta, hover, t0_ns):
    import course_path
    import geo_tracker
    from aigp.registry import YAW_SOURCES
    a = meta["args"]
    hv = [r for r in hover if int(r["timestamp_ns"]) < t0_ns][-1]
    hover_ned = np.array([float(hv["p_ref_n"]), float(hv["p_ref_e"]), -float(a["hover_alt"])])
    race = course_path.race_path(a["course_knots"])
    path = course_path.CoursePath(hover_ned, race, stop_past_m=a["course_stop_past_m"],
                                  stop_after_gate=a["course_stop_after_gate"] or None)
    kw = dict(cruise=a["course_cruise"], tilt_max=math.radians(a["course_tilt_max_deg"]),
              att_slew=math.radians(a["course_att_slew_dps"]), e_v_max=a["course_ev_max"], a_z_lim=a["course_az_max"],
              yaw_mode=a["course_yaw"], k_yaw_ff=YAW_SOURCES.get(a["course_yaw"]).feed_forward,
              yaw_handoff_s=a["course_yaw_handoff_s"], yaw_handoff_rate=math.radians(a["course_yaw_dps"]))
    # the --course-* gains (PQ1 seqlib.args.COURSE_GAIN_DESTS, the same table in both trees for these)
    xyz = lambda xy, z: np.array([a[xy], a[xy], a[z]], float)   # noqa: E731
    kw.update(kx=xyz("course_kx_xy", "course_kx_z"), kv=xyz("course_kv_xy", "course_kv_z"),
              ki=xyz("course_ki_xy", "course_ki_z"), a_int_max=xyz("course_int_max_xy", "course_int_max_z"),
              e_x_max=a["course_ex_max"], a_lat_max=a["course_a_lat_max"], max_lead=a["course_max_lead"],
              k_att=a["course_k_att"], k_damp=a["course_k_damp"], a_stop=a["course_a_stop"],
              speed_rate=a["course_speed_rate"])
    g = geo_tracker.GeoGains(**kw)
    trk = (geo_tracker.make_course_law(path, g) if hasattr(geo_tracker, "make_course_law")
           else geo_tracker.GeometricTracker(path, g))
    return trk, path, hover_ned


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run")
    ap.add_argument("--tree", default=HERE)
    ap.add_argument("--json", default=None)
    ap.add_argument("--csv", default=None, help="per-tick residuals")
    ap.add_argument("--debug-ticks", default=None, help="A:B, print the fit's residuals on these ticks")
    o = ap.parse_args()
    sys.path[:0] = [os.path.join(o.tree, "flight_client"), os.path.join(o.tree, "onboard")]
    import hover_controller as hc
    meta, course, cmd, cmd_ns, est, est_ns, imu, imu_ns, fixes, hover = load_run(o.run)
    a = meta["args"]
    ns = [int(r["timestamp_ns"]) for r in course]
    trk, path, hover_ned = build(meta, hover, ns[0])
    g = trk.g

    def f(r, k):
        return float(r[k])

    def rp(r):
        roll, nr = rad_of_deg(f(r, "roll"))
        pitch, npi = rad_of_deg(f(r, "pitch"))
        yaw, ny = rad_of_deg(f(r, "yaw"))
        return roll, pitch, yaw, (nr, npi, ny)

    # reset as enter_course did: p at the call (the tick before the first COURSE row), yaw the ESKF's
    i_prev = bisect.bisect_left(cmd_ns, ns[0]) - 1
    c_prev = cmd[cmd_ns[i_prev]]
    roll0, pitch0, yaw0, _ = rp(course[0])
    trk.reset(np.array([f(c_prev, "px"), f(c_prev, "py"), f(c_prev, "pz")]), yaw0)
    t_prev_ns = cmd_ns[i_prev]

    out_rows = []
    worst = {}
    exact = {}
    n_amb = 0

    def note(name, got, want, tick):
        d = np.abs(np.atleast_1d(np.asarray(got, float)) - np.atleast_1d(np.asarray(want, float)))
        m = float(np.nanmax(d)) if d.size else 0.0
        w = worst.get(name)
        if w is None or m > w[0]:
            worst[name] = (m, tick)
        e = exact.setdefault(name, [0, 0])
        e[0] += int(m == 0.0)
        e[1] += 1
        return m

    memo_share = None
    for k, r in enumerate(course):
        t_ns = ns[k]
        c = cmd.get(t_ns)
        if c is None or c["phase"] != "COURSE":
            continue
        dt = max(1e-3, min((t_ns - t_prev_ns) * 1e-9, 0.1))
        t_prev_ns = t_ns
        p = np.array([f(c, "px"), f(c, "py"), f(c, "pz")])
        vz = -f(c, "vz_up")
        roll, pitch, yaw, amb = rp(r)
        n_amb += int(any(x != 1 for x in amb))
        j = bisect.bisect_right(est_ns, t_ns) - 1
        e = est[j]
        v_est = np.array([f(e, "vx"), f(e, "vy"), f(e, "vz")])
        wb = np.radians([f(e, "wb_x_dps"), f(e, "wb_y_dps"), f(e, "wb_z_dps")])
        ji = bisect.bisect_right(imu_ns, t_ns) - 1
        im = imu[ji]
        gyro = np.radians(np.array([f(im, "gx"), -f(im, "gy"), -f(im, "gz")]) / 16.4)
        w = gyro - wb
        # the fixes of this tick's _poll_gate, before the step
        for lab, rng in fixes.get(t_ns, []):
            trk.note_fix(lab)
            trk.note_sighting(lab, rng)
        # the state the previous row logged (k > 0)
        if k > 0:
            q = course[k - 1]
            trk.s = f(q, "s")
            trk.v_cmd = f(q, "v_cmd")
            if trk.progress is not None:
                trk.progress.s = f(q, "closest")
            trk.att_des = np.array([rad_of_deg(f(q, "roll_des"))[0], rad_of_deg(f(q, "pitch_des"))[0]])
            trk.a_int = np.array([f(q, "a_int_n"), f(q, "a_int_e"), f(q, "a_int_d")])
            # the heading reference: the logged (wrapped) one on the accumulator's own turn
            yr = rad_of_deg(f(q, "yaw_ref"))[0]
            trk.yaw_ref.psi = yr + 2.0 * math.pi * round((trk.yaw_ref.psi - yr) / (2.0 * math.pi))
            trk.yaw_hold = trk.yaw_ref.psi
        if memo_share is None:
            memo_share = {id(trk.path): trk.path}        # shared, never written by a step
            if trk.progress is not None:
                memo_share[id(trk.progress._lk)] = trk.progress._lk
        a_log = np.array([f(r, "a_cmd_n"), f(r, "a_cmd_e"), f(r, "a_cmd_d")])

        # v_n, v_e solved from a_cmd_n, a_cmd_e: a trial step with est's, then the outer loop inverted
        v = np.array([v_est[0], v_est[1], vz])
        solved = "est"
        for _ in range(3):
            trial = copy.deepcopy(trk, memo=dict(memo_share))
            ot = trial.step(dt, p, v, roll, pitch, yaw, w)
            if k == 0:          # the integral's seed: what the first row's a_int says it was
                trk.a_int = np.array([f(r, "a_int_n"), f(r, "a_int_e"), f(r, "a_int_d")]) - (ot["a_int"] - trk.a_int)
                trial = copy.deepcopy(trk, memo=dict(memo_share))
                ot = trial.step(dt, p, v, roll, pitch, yaw, w)
            e_x, e_n = np.asarray(ot["e_x"]), float(np.linalg.norm(ot["e_x"]))
            base = g.kx * e_x * min(1.0, g.e_x_max / max(e_n, 1e-9)) + np.asarray(ot["a_d"]) + np.asarray(ot["a_int"])
            a_h_max = G * math.tan(g.tilt_max)
            if math.hypot(a_log[0], a_log[1]) >= a_h_max * (1.0 - 1e-12):
                solved = "est (tilt clamp)"
                break
            R = (a_log - base)[:2] / g.kv[:2]           # = clip(e_v)_h
            v_d = np.asarray(ot["v_d"])
            e_vz = v_d[2] - vz
            if math.hypot(R[0], R[1], e_vz) <= g.e_v_max * (1.0 + 1e-12):
                e_h = R
            else:                                        # the clamp: e_v (0.5 / |e_v|) = (R_h, ?)
                c2 = g.e_v_max ** 2 - R[0] ** 2 - R[1] ** 2
                if c2 <= 0.0 or abs(e_vz) < 1e-9:
                    solved = "est (velocity clamp, unsolvable)"
                    break
                scale = math.sqrt(c2) / abs(e_vz)        # = 0.5 / |e_v|
                e_h = R / scale
            v_new = np.array([v_d[0] - e_h[0], v_d[1] - e_h[1], vz])
            done = np.array_equal(v_new, v)
            v = v_new
            solved = "solved"
            if done:
                break
        # Stage B: where the checks fail with cmd.csv's p (a fix landed in the tick's _poll_gate, or the
        # IMU thread predicted between the two est.pose() reads, or between those and z_up()'s, which gives
        # vz), p and v solved together from a_cmd, a_int, cross_track and closest (8 equations, 6 unknowns:
        # 2 left over as the check); damped Gauss-Newton from cmd.csv's p, steps of at most 5 cm, and
        # cmd.csv's p kept unless it converges
        a_int_log = np.array([f(r, "a_int_n"), f(r, "a_int_e"), f(r, "a_int_d")])

        def resid(x):
            tr = copy.deepcopy(trk, memo=dict(memo_share))
            ox = tr.step(dt, x[:3], x[3:6], roll, pitch, yaw, w)
            rr = [*(np.asarray(ox["a_cmd"]) - a_log)]
            if k > 0:
                rr += [*(np.asarray(ox["a_int"]) - a_int_log) * 100.0]     # ~ki dt: scaled to a_cmd's size
            rr += [ox["cross_track"] - f(r, "cross_track"), ox["closest"] - f(r, "closest")]
            return np.array(rr)

        def checks_ok(x):
            tr = copy.deepcopy(trk, memo=dict(memo_share))
            ox = tr.step(dt, x[:3], x[3:6], roll, pitch, yaw, w)
            d = [abs(ox["a_cmd"][2] - a_log[2]), abs(ox["cross_track"] - f(r, "cross_track")),
                 abs(ox["closest"] - f(r, "closest"))]
            if k > 0:
                d += list(np.abs(np.asarray(ox["a_int"]) - a_int_log))
            return max(d) <= 1e-9

        x0 = np.r_[p, v]
        p_solved = "no"
        fit = 0.0
        if not checks_ok(x0):
            x = x0.copy()
            r0 = resid(x)
            for _ in range(12):
                J = np.empty((r0.size, 6))
                for jj in range(6):
                    xp = x.copy()
                    xp[jj] += 1e-7
                    J[:, jj] = (resid(xp) - r0) / 1e-7
                dx = np.linalg.lstsq(J, -r0, rcond=None)[0]
                lim = float(np.abs(dx[:3]).max())
                if lim > 0.05:
                    dx *= 0.05 / lim
                for _bt in range(8):
                    r1 = resid(x + dx)
                    if np.linalg.norm(r1) < np.linalg.norm(r0):
                        break
                    dx *= 0.5
                else:
                    break
                x, r0 = x + dx, r1
                if float(np.abs(r0).max()) < 1e-11:
                    break
            fit = float(np.abs(r0).max())
            if o.debug_ticks and int(o.debug_ticks.split(":")[0]) <= k < int(o.debug_ticks.split(":")[1]):
                print("tick", k, "fix", int(t_ns in fixes), "dp", np.round(x[:3] - x0[:3], 5), "dv", np.round(x[3:] - x0[3:], 4),
                      "resid", np.array2string(r0, precision=3), "r(x0)", np.array2string(resid(x0), precision=3))
            if fit < 1e-8 and float(np.linalg.norm(x[:3] - x0[:3])) < 0.5:
                p, v, p_solved = x[:3], x[3:6].copy(), "yes"
            else:
                p_solved = "failed"
        out = trk.step(dt, p, v, roll, pitch, yaw, w)
        rec = dict(tick=k, t=t_ns * 1e-9, solved=solved, p_solved=p_solved,
                   dp_cmd=float(np.linalg.norm(p - np.array([f(c, "px"), f(c, "py"), f(c, "pz")]))),
                   dv_est=float(np.linalg.norm(v[:2] - v_est[:2])), fix=int(t_ns in fixes),
                   fit_resid=fit)
        rec["s"] = note("s", out["s"], f(r, "s"), k)
        rec["closest"] = note("closest", out["closest"], f(r, "closest"), k)
        rec["v_cmd"] = note("v_cmd", out["v_cmd"], f(r, "v_cmd"), k)
        rec["remaining"] = note("remaining", out["remaining"], f(r, "remaining"), k)
        rec["cross_track"] = note("cross_track", out["cross_track"], f(r, "cross_track"), k)
        rec["x_d"] = note("x_d", out["x_d"], [f(r, "x_d_n"), f(r, "x_d_e"), f(r, "x_d_d")], k)
        rec["a_cmd_h"] = note("a_cmd_h (solved for)", out["a_cmd"][:2], a_log[:2], k)
        rec["a_cmd_d"] = note("a_cmd_d (check)", out["a_cmd"][2], a_log[2], k)
        rec["a_int"] = note("a_int", out["a_int"], [f(r, "a_int_n"), f(r, "a_int_e"), f(r, "a_int_d")], k) if k else 0.0
        rec["thrust"] = note("thrust", out["thrust"], f(r, "thrust"), k)
        rec["att_des"] = note("att_des (deg)", np.degrees(out["att_des"]), [f(r, "roll_des"), f(r, "pitch_des")], k)
        rec["yaw_ref"] = note("yaw_ref (deg)", (math.degrees(out["yaw_ref"]) - f(r, "yaw_ref") + 180.0) % 360.0 - 180.0, 0.0, k)
        rec["rates"] = note("rates (deg/s, w approximate)", np.degrees(out["rates"]),
                            [f(r, "wr_cmd"), f(r, "wp_cmd"), f(r, "wy_cmd")], k)
        for name, key in (("crossing", "crossing"), ("lap", "lap"), ("done", "done"), ("finished", "finished")):
            rec[name] = note(name, int(out[key]), int(r[name]), k)
        rec["confidence"] = note("confidence", 0.0 if str(out["confidence"]) == r["confidence"] else 1.0, 0.0, k)
        # the throttle and the angle sticks (command_course :2268-2276, cascade_sticks :2237-2241)
        lim = math.radians(a["level_limit_deg"])
        sr = max(-1.0, min(1.0, out["att_des"][0] / lim)) * a["stick_signs"][0]
        sp = max(-1.0, min(1.0, -out["att_des"][1] / lim)) * a["stick_signs"][1]
        rec["stick_r"] = note("stick_r", sr, f(c, "stick_r"), k)
        rec["stick_p"] = note("stick_p", sp, f(c, "stick_p"), k)
        thr = hc.thrust_to_throttle(out["thrust"], f(c, "u_hover"), a["idle_throttle"], a["max_throttle"])
        kp = bisect.bisect_left(cmd_ns, t_ns) - 1
        thr_prev = f(cmd[cmd_ns[kp]], "throttle") if kp >= 0 else 0.0
        if thr_prev:
            thr = max(thr_prev - a["thr_slew"] * dt, min(thr_prev + a["thr_slew"] * dt, thr))
        rec["throttle"] = note("throttle", thr, f(c, "throttle"), k)
        out_rows.append(rec)

    n = len(out_rows)
    print(f"{o.run}: {n} COURSE ticks through {o.tree}/flight_client "
          f"({sum(1 for x in out_rows if x['solved'] == 'solved')} with v_n/v_e solved, "
          f"{sum(1 for x in out_rows if x['fix'])} with a ranged fix in the tick's poll; "
          f"{n_amb} with an attitude whose degrees() has more than one float)")
    ps = [x for x in out_rows if x["p_solved"] == "yes"]
    pf = [x for x in out_rows if x["p_solved"] == "failed"]
    print(f"  p and v solved together on {len(ps)} ticks ({sum(x['fix'] for x in ps)} of them with a fix): "
          f"p moved from cmd.csv's by median {np.median([x['dp_cmd'] for x in ps]) if ps else 0:.4f} m, "
          f"p95 {np.percentile([x['dp_cmd'] for x in ps], 95) if ps else 0:.4f}, the fit's worst residual "
          f"{max([x['fit_resid'] for x in ps], default=0):.2e}; not solvable on {len(pf)} "
          f"({sum(x['fix'] for x in pf)} with a fix)")
    print(f"  solved v against est.csv's newest row: median {np.median([x['dv_est'] for x in out_rows]):.4f} m/s, "
          f"p95 {np.percentile([x['dv_est'] for x in out_rows], 95):.4f}")
    print(f"  {'output':34s} {'max |diff|':>12s} {'at tick':>8s} {'exact ticks':>14s}")
    for name, (m, tick) in worst.items():
        ex = exact[name]
        print(f"  {name:34s} {m:12.3e} {tick:8d} {ex[0]:7d}/{ex[1]:<6d}")
    keys = ("s", "closest", "v_cmd", "remaining", "x_d", "a_cmd_h", "a_cmd_d", "a_int", "cross_track", "thrust", "att_des",
            "stick_r", "stick_p", "throttle", "yaw_ref", "rates", "crossing")
    classes = {}
    for cls, sel in (("inputs as logged (cmd.csv p)", lambda x: x["p_solved"] == "no"),
                     ("p solved (the pose moved in the tick)", lambda x: x["p_solved"] == "yes"),
                     ("p not solvable", lambda x: x["p_solved"] == "failed")):
        rr = [x for x in out_rows if sel(x)]
        if not rr:
            continue
        print(f"  {cls}: {len(rr)} ticks")
        print(f"    {'output':12s} {'exact':>7s} {'<=1e-12':>8s} {'<=1e-9':>8s} {'p99':>10s} {'max':>10s}")
        classes[cls] = {}
        for key in keys:
            xx = np.array([x[key] for x in rr], float)
            classes[cls][key] = dict(exact=int((xx == 0).sum()), le1e12=int((xx <= 1e-12).sum()),
                                     le1e9=int((xx <= 1e-9).sum()), p99=float(np.percentile(xx, 99)), max=float(xx.max()))
            c_ = classes[cls][key]
            print(f"    {key:12s} {c_['exact']:7d} {c_['le1e12']:8d} {c_['le1e9']:8d} {c_['p99']:10.2e} {c_['max']:10.2e}")
    summary = dict(classes=classes, run=o.run, tree=o.tree, ticks=n, worst={k: v[0] for k, v in worst.items()},
                   worst_tick={k: v[1] for k, v in worst.items()}, exact={k: v for k, v in exact.items()})
    for q in (50, 95, 99):
        summary[f"p{q}"] = {key: float(np.percentile([x[key] for x in out_rows], q)) for key in
                            ("s", "closest", "v_cmd", "x_d", "a_cmd_d", "a_int", "thrust", "att_des", "yaw_ref", "rates")}
    if o.json:
        json.dump(summary, open(o.json, "w"), indent=1)
    if o.csv:
        with open(o.csv, "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(out_rows[0].keys()))
            wr.writeheader()
            wr.writerows(out_rows)


if __name__ == "__main__":
    main()
