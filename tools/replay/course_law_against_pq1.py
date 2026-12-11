#!/usr/bin/env python3
"""--course-law pq1 against the law PQ1 flew (918bc24, Gollum's 0185), bit for bit (2026-10-14).

    python3 -s tools/replay/course_law_against_pq1.py --pq1-tree DIR [--run RUN_DIR]
        [--flights 40] [--native]

DIR holds PQ1 918bc24's flight_client/ and onboard/ (`git -C AIGP-Physical-Qualifier archive 918bc24
flight_client onboard | tar -x -C DIR`). Each tree runs in its own interpreter (the module names are the
same), the same scenarios through its own GeometricTracker (and, with --native, this tree's C++ too),
every output and every piece of the tracker's state written per tick as float.hex; the parent compares
the texts. The scenarios:

  random    closed-loop toy flights from seeded draws: the hover point, the gains around 0185's (tilt
            5-35 deg, slew, cruise 0.5-4 m/s, the integral, every clamp), the yaw law (tangent,
            next_gate, handoff, plan on PQ1's pq1_yaw_plan.json), the stop gate, dt jittered across
            and past its clamp, ranged fixes and sightings on the gate ahead and on others, noise on
            the state
  recorded  RUN_DIR's own COURSE inputs (cmd.csv's p, est.csv's v, the FC's roll/pitch and the ESKF's
            yaw from course.csv, the gyro less the bias, the tick's ranged fixes), the law free-running
            on them from the reset on, both laps

Inputs are made in the parent and handed to both trees as the same floats; numpy and the interpreter are
the same for both, so any difference is the law's.
"""
import argparse
import bisect
import csv
import json
import math
import os
import subprocess
import sys
from types import MappingProxyType

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
G = 9.80665
FLOWN = MappingProxyType(dict(kx=[4.0, 4.0, 1.6], kv=[2.5, 2.5, 2.5], ki=[0.15, 0.15, 0.25], a_int_max=[0.6, 0.6, 1.5], e_x_max=1.0,
             e_v_max=0.5, a_z_lim=1.5, att_slew=math.radians(25.0), tilt_max=math.radians(10.0), cruise=1.5,
             a_lat_max=0.8, max_lead=0.5, a_stop=1.0, speed_rate=0.5, k_att=4.0, k_damp=0.15))   # 0185's, read-only


def hexs(x):
    a = np.atleast_1d(np.asarray(x, float)).ravel()
    return ",".join(float(v).hex() for v in a)


def state_text(t, out, native):
    """One tick's outputs and the tracker's state, float.hex. `native`: the C++ tracker, which steps its
    own yaw source (the Python object's fields are not its state) and has no YawReference."""
    pr = t.progress
    keys = ("rates", "rates_raw", "thrust", "s", "closest", "v_cmd", "x_d", "v_d", "a_d", "a_cmd", "a_int", "att_des",
            "yaw_ref", "e_x", "cross_track", "remaining", "overshoot")
    parts = [f"{k}={hexs(out[k])}" for k in keys]
    parts += [f"{k}={out[k]}" for k in ("done", "crossing", "lap", "finished", "confidence", "yaw_gate", "yaw_target")]
    ref = out.get("ref")
    if ref is not None:
        parts += [f"ref.yaw_rate={hexs(ref.yaw_rate)}", f"ref.yaw={hexs(ref.yaw)}"]
    st = dict(s=t.s, s_prev=t.s_prev, v_cmd=t.v_cmd, t=t.t, yaw_hold=t.yaw_hold, lead_scale=t.lead_scale,
              att_des=t.att_des, ff=t.ff, w_cmd=t.w_cmd, a_int=t.a_int, **({} if native else {"psi": t.yaw_ref.psi}))
    parts += [f"st.{k}={hexs(v)}" for k, v in st.items()]
    parts.append("st.att_ref_prev=" + ("None" if t.att_ref_prev is None else hexs(t.att_ref_prev)))
    parts.append("st.sat=" + ",".join(str(int(x)) for x in t._sat))
    parts.append("st.fix_t=" + ";".join(f"{k}:{float(v).hex()}" for k, v in sorted(t.fix_t.items())))
    if pr is not None:
        parts += [f"pr.s={hexs(pr.s)}", f"pr.k={pr.k}",
                  "pr.r_sight=" + ",".join("None" if x is None else float(x).hex() for x in pr._r_sight),
                  "pr.t_sight=" + ",".join("None" if x is None else float(x).hex() for x in pr._t_sight),
                  f"pr.t_cross={pr._t_cross!r}", f"pr.t_finish={pr._t_finish!r}"]
    ys = t.yaw_source
    if not native:
        parts.append("ys=" + repr(sorted((k, v) for k, v in vars(ys).items() if isinstance(v, (int, float, str, type(None))))))
    return "|".join(parts)


# ---------------------------------------------------------------- worker (one tree) --------
def worker(tree, spec_file, native):
    sys.path[:0] = [os.path.join(tree, "flight_client"), os.path.join(tree, "onboard")]
    import course_path
    import geo_tracker
    spec = json.load(open(spec_file))
    out_lines = []
    for sc in spec["scenarios"]:
        race = course_path.race_path(sc["knots"])
        path = course_path.CoursePath(np.array(sc["hover"]), race, stop_past_m=sc["stop_past_m"],
                                      stop_after_gate=sc["stop_after_gate"])
        kw = {k: (np.asarray(v, float) if isinstance(v, list) else v) for k, v in sc["gains"].items()}
        g = geo_tracker.GeoGains(**kw)
        if native:
            from seqlib.native_ctl import NativeGeometricTracker
            trk = NativeGeometricTracker(path, g)
        else:
            trk = geo_tracker.GeometricTracker(path, g)     # PQ1's class; in this tree --course-law pq1's
            if hasattr(geo_tracker, "make_course_law"):
                assert type(geo_tracker.make_course_law(path, geo_tracker.GeoGains(**kw))) is geo_tracker.GeometricTracker
        if sc.get("yaw_plan"):
            import yaw_plan
            trk.set_yaw_plan(yaw_plan.load(sc["yaw_plan"]))
        trk.reset(np.array(sc["reset_p"]), sc["reset_yaw"])
        if sc.get("seed"):
            trk.seed_integral(np.array(sc["seed"][:2]), sc["seed"][2])
        closed = sc["kind"] == "random"
        if closed:
            rng = np.random.default_rng(sc["rng"])
            p = np.array(sc["reset_p"], float)
            v = np.zeros(3)
            roll = pitch = 0.0
            yaw = sc["reset_yaw"]
            w = np.zeros(3)
        for i, tk in enumerate(sc["ticks"]):
            for lab, rng_m in tk.get("fix", []):
                trk.note_fix(lab)
                if rng_m is not None:
                    trk.note_sighting(lab, rng_m)
            if closed:
                n = tk["noise"]
                o = trk.step(tk["dt"], p + n[:3], v + n[3:6], roll + n[6], pitch + n[7], yaw + n[8], w + n[9:12])
                dtc = min(max(tk["dt"], 1e-3), 0.05)
                v = v + (0.9 * np.asarray(o["a_cmd"]) + np.array(n[12:15])) * dtc
                p = p + v * dtc
                roll += (o["att_des"][0] - roll) * min(1.0, dtc / 0.18)
                pitch += (o["att_des"][1] - pitch) * min(1.0, dtc / 0.18)
                w = 0.8 * np.asarray(o["rates"])
                yaw += w[2] * dtc
                # a sighting of whatever the counter waits for, sometimes, from the plant's own state
                if trk.progress is not None and tk.get("sight_ahead") is not None:
                    pr = trk.progress
                    lab = str(pr.lap_gate_of[min(pr.k, pr.n_cross - 1)])
                    trk.note_fix(lab)
                    trk.note_sighting(lab, tk["sight_ahead"])
            else:
                o = trk.step(tk["dt"], np.array(tk["p"]), np.array(tk["v"]), tk["roll"], tk["pitch"], tk["yaw"],
                             np.array(tk["w"]))
            out_lines.append(f"{sc['name']}#{i}|" + state_text(trk, o, native))
    sys.stdout.write("\n".join(out_lines) + "\n")


# ---------------------------------------------------------------- the scenarios ------------
def random_scenarios(n, pq1_tree):
    sc = []
    plan_file = os.path.join(pq1_tree, "flight_client", "pq1_yaw_plan.json")
    labels = sorted({str(x["lap_gate"]) for x in json.load(open(os.path.join(pq1_tree, "flight_client",
                                                                             "course_map_pq1.json")))["gates"]})
    nominal = os.path.join(pq1_tree, "flight_client", "pq1_knots.json")
    for i in range(n):
        r = np.random.default_rng(1000 + i)
        mode = ["tangent", "next_gate", "handoff", "plan"][i % 4]
        gains = dict(FLOWN)
        gains.update(yaw_mode=mode, k_yaw_ff=1.0 if mode in ("handoff", "plan") else float(r.choice([0.0, 1.0])),
                     yaw_handoff_s=0.5, yaw_handoff_rate=math.radians(45.0))
        if i % 5:        # every fifth flight on 0185's gains exactly; the rest drawn around them
            gains.update(kx=list(r.uniform(0.5, 5.0, 3)), kv=list(r.uniform(0.5, 4.0, 3)),
                         ki=list(r.choice([0.0, 0.1, 0.3], 3)), a_int_max=list(r.uniform(0.2, 2.0, 3)),
                         e_x_max=float(r.uniform(0.3, 2.0)), e_v_max=float(r.uniform(0.2, 2.0)),
                         a_z_lim=float(r.uniform(0.5, 4.0)), att_slew=math.radians(float(r.uniform(5, 200))),
                         tilt_max=math.radians(float(r.uniform(5, 35))), cruise=float(r.uniform(0.5, 4.0)),
                         a_lat_max=float(r.uniform(0.3, 3.0)), max_lead=float(r.uniform(0.2, 2.0)),
                         a_stop=float(r.uniform(0.5, 3.0)), speed_rate=float(r.uniform(0.2, 3.0)),
                         k_att=float(r.uniform(1, 8)), k_damp=float(r.uniform(0, 0.5)),
                         state_predict_s=float(r.choice([0.0, 0.0, 0.03])))
        stop = [None, "gate_1", "gate_4", "gate_10", None][i % 5]
        hover = [float(r.normal(-0.7, 0.4)), float(r.normal(0.7, 0.4)), -float(r.uniform(1.0, 1.6))]
        ticks = []
        for k in range(int(r.integers(1500, 3500))):
            dt = float(r.choice([r.uniform(0.015, 0.03), r.uniform(0.015, 0.03), r.uniform(0.0, 0.12)]))
            tk = dict(dt=dt, noise=list(np.r_[r.normal(0, 0.02, 3), r.normal(0, 0.05, 3), r.normal(0, 0.005, 3),
                                              r.normal(0, 0.05, 3), r.normal(0, 0.3, 3)]))
            if r.random() < 0.3:
                tk["sight_ahead"] = float(r.uniform(0.5, 8.0))
            if r.random() < 0.05:
                lab = labels[int(r.integers(0, len(labels)))]
                tk["fix"] = [[lab, float(r.uniform(1, 15)) if r.random() < 0.7 else None]]
            ticks.append(tk)
        sc.append(dict(name=f"random{i}", kind="random", rng=int(1000 + i), knots=nominal,
                       hover=hover, stop_past_m=float(r.choice([2.0, 3.0])), stop_after_gate=stop, gains=gains,
                       yaw_plan=plan_file if mode == "plan" else None, reset_p=hover,
                       reset_yaw=float(r.uniform(-math.pi, math.pi)),
                       seed=[float(r.normal(0, 0.1)), float(r.normal(0, 0.1)), float(r.normal(0, 0.3))] if i % 3 else None,
                       ticks=ticks))
    return sc


def recorded_scenario(run, pq1_tree):
    sys.path.insert(0, os.path.join(HERE, "tools", "replay"))
    import course_law_against_flight as cf
    meta, course, cmd, cmd_ns, est, est_ns, imu, imu_ns, fixes, hover = cf.load_run(run)
    a = meta["args"]
    ns = [int(r["timestamp_ns"]) for r in course]
    hv = [r for r in hover if int(r["timestamp_ns"]) < ns[0]][-1]
    hover_ned = [float(hv["p_ref_n"]), float(hv["p_ref_e"]), -float(a["hover_alt"])]
    i_prev = bisect.bisect_left(cmd_ns, ns[0]) - 1
    c_prev = cmd[cmd_ns[i_prev]]
    xyz = lambda xy, z: [a[xy], a[xy], a[z]]   # noqa: E731
    gains = dict(cruise=a["course_cruise"], tilt_max=math.radians(a["course_tilt_max_deg"]),
                 att_slew=math.radians(a["course_att_slew_dps"]), e_v_max=a["course_ev_max"], a_z_lim=a["course_az_max"],
                 yaw_mode=a["course_yaw"], k_yaw_ff=1.0, yaw_handoff_s=a["course_yaw_handoff_s"],
                 yaw_handoff_rate=math.radians(a["course_yaw_dps"]),
                 kx=xyz("course_kx_xy", "course_kx_z"), kv=xyz("course_kv_xy", "course_kv_z"),
                 ki=xyz("course_ki_xy", "course_ki_z"), a_int_max=xyz("course_int_max_xy", "course_int_max_z"),
                 e_x_max=a["course_ex_max"], a_lat_max=a["course_a_lat_max"], max_lead=a["course_max_lead"],
                 k_att=a["course_k_att"], k_damp=a["course_k_damp"], a_stop=a["course_a_stop"],
                 speed_rate=a["course_speed_rate"])
    ticks = []
    t_prev = cmd_ns[i_prev]
    for k, r in enumerate(course):
        c = cmd.get(ns[k])
        if c is None or c["phase"] != "COURSE":
            continue
        j = bisect.bisect_right(est_ns, ns[k]) - 1
        e = est[j]
        ji = bisect.bisect_right(imu_ns, ns[k]) - 1
        im = imu[ji]
        gyro = np.radians(np.array([float(im["gx"]), -float(im["gy"]), -float(im["gz"])]) / 16.4)
        w = gyro - np.radians([float(e["wb_x_dps"]), float(e["wb_y_dps"]), float(e["wb_z_dps"])])
        ticks.append(dict(dt=max(1e-3, min((ns[k] - t_prev) * 1e-9, 0.1)),
                          p=[float(c["px"]), float(c["py"]), float(c["pz"])],
                          v=[float(e["vx"]), float(e["vy"]), -float(c["vz_up"])],
                          roll=cf.rad_of_deg(float(r["roll"]))[0], pitch=cf.rad_of_deg(float(r["pitch"]))[0],
                          yaw=cf.rad_of_deg(float(r["yaw"]))[0], w=list(w),
                          fix=[[lab, rng] for lab, rng in fixes.get(ns[k], [])]))
        t_prev = ns[k]
    return dict(name=os.path.basename(run.rstrip("/")), kind="recorded", knots=a["course_knots"], hover=hover_ned,
                stop_past_m=a["course_stop_past_m"], stop_after_gate=a["course_stop_after_gate"] or None, gains=gains,
                reset_p=[float(c_prev["px"]), float(c_prev["py"]), float(c_prev["pz"])],
                reset_yaw=cf.rad_of_deg(float(course[0]["yaw"]))[0],
                seed=[float(course[0]["a_int_n"]), float(course[0]["a_int_e"]), float(course[0]["a_int_d"])],
                ticks=ticks)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pq1-tree", required=True)
    ap.add_argument("--run", default=None)
    ap.add_argument("--flights", type=int, default=40)
    ap.add_argument("--native", action="store_true", help="this tree's C++ (NativeGeometricTracker) as a third")
    ap.add_argument("--work", default=None, help="where the scenario file and the texts go")
    ap.add_argument("--worker", nargs=2, metavar=("TREE", "SPEC"))
    ap.add_argument("--worker-native", action="store_true")
    o = ap.parse_args()
    if o.worker:
        return worker(o.worker[0], o.worker[1], o.worker_native)
    work = o.work or os.path.join(os.path.expanduser("~"), "pq1_law_equivalence")
    os.makedirs(work, exist_ok=True)
    scen = random_scenarios(o.flights, o.pq1_tree)
    if o.run:
        scen.append(recorded_scenario(o.run, o.pq1_tree))
    spec = os.path.join(work, "scenarios.json")
    json.dump(dict(scenarios=scen), open(spec, "w"))
    texts = {}
    sides = [("pq1 918bc24", o.pq1_tree, False), ("this tree", HERE, False)] + ([("this tree, C++", HERE, True)] if o.native else [])
    for name, tree, nat in sides:
        cmd = [sys.executable, "-s", os.path.abspath(__file__), "--pq1-tree", o.pq1_tree, "--worker", tree, spec] + \
              (["--worker-native"] if nat else [])
        res = subprocess.run(cmd, capture_output=True, text=True, cwd=work)
        if res.returncode:
            sys.exit(f"{name}: worker failed\n{res.stderr[-4000:]}")
        texts[name] = res.stdout.splitlines()
        open(os.path.join(work, name.replace(" ", "_").replace(",", "") + ".txt"), "w").write(res.stdout)
    ref = texts["pq1 918bc24"]
    n_float = sum(x.count("0x") for x in ref)
    print(f"{len(scen)} scenarios ({sum(s['kind'] == 'random' for s in scen)} random closed-loop, "
          f"{sum(s['kind'] == 'recorded' for s in scen)} recorded), {len(ref)} ticks, {n_float} floats per side")
    rc = 0
    for name, lines in texts.items():
        if name == "pq1 918bc24":
            continue
        strip = (lambda x: "|".join(f for f in x.split("|") if not f.startswith(("ys=", "st.psi="))))             if "C++" in name else (lambda x: x)
        diff = [i for i, (x, y) in enumerate(zip(ref, lines)) if strip(x) != strip(y)]
        if len(lines) != len(ref):
            diff.append(min(len(lines), len(ref)))
        print(f"  {name} against pq1 918bc24: {len(diff)} ticks differ" +
              ("" if not diff else f"; first: {ref[diff[0]][:200]} ... vs {lines[diff[0]][:200]}"))
        if diff:
            a_, b_ = ref[diff[0]].split("|"), lines[diff[0]].split("|")
            for x, y in zip(a_, b_):
                if x != y:
                    print(f"    {x[:160]}\n    {y[:160]}")
                    break
            rc = 1
    return rc


if __name__ == "__main__":
    sys.exit(main() or 0)
