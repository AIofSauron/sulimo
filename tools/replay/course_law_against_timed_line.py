#!/usr/bin/env python3
"""--course-law timed_line (restored 2026-10-15) against the law the sim racing line flew, and --course-law ohio
with the term set `timed_line` against both, bit for bit.

    python3 -s tools/replay/course_law_against_timed_line.py --ref-tree DIR [--flights 48]

DIR holds the tree of sim-racing-line-bottlenecks (HEAD 6da6496: flight_client/, onboard/, tools/quad/ and, for
the C++ side, its built flight_client/_control_native*.so; `git archive sim-racing-line-bottlenecks | tar -x -C DIR`).
Each side runs in its own interpreter (the module names are the same): the same scenarios through its own
tracker, every output and every piece of the tracker's state written per tick as float.hex, the parent comparing
the texts. The sides:

  ref py       DIR's geo_tracker.TimedLineTracker (the reference)
  ref cpp      DIR's NativeGeometricTracker with law timed_line
  this py      this tree's TimedLineTracker
  this cpp     this tree's NativeGeometricTracker, law timed_line
  ohio py      this tree's OhioTracker, law ohio, ohio_terms = the set `timed_line` less the terms whose numbers a
               scenario leaves at 0 (command_drag with no drag, dead_time_lead / angle_lag_lead with no lead,
               body_yaw_rate + no_yaw_damping with yaw_flat 0)
  ohio cpp     the same on this tree's C++

The scenarios are closed-loop toy flights from seeded draws (the plant is a first-order lag on the tilt and the
acceleration, driven by the tracker's own outputs): the hover point, the gains around the racing profile's
(tilt 10-50 deg, slew 15-360 deg/s, cruise 0.5-6 m/s, the integral, kx/kv around 4, every clamp), timed_line's own
numbers each off or on (ff_lead_s, ff_lead_thr_s, att_lead_s, drag_kq, drag_dz, yaw_flat, yaw_accel_max), the yaw law
(tangent, next_gate, handoff, plan_localize on line_gollum's plan), the knots (nominal or line_gollum's) with
and without line_gollum's speed table, the stop gate, dt jittered across and past its clamp, ranged fixes and
sightings, noise on the state, the integral seeded. Inputs are made in the parent and handed to every side as the
same floats.
"""
import argparse
import hashlib
import json
import math
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
G = 9.80665
KNOTS = {"nominal": "flight_client/pq1_knots.json", "line_gollum": "flight_client/pq1_knots_line_gollum.json"}
PLANS = {"plan_localize": "flight_client/pq1_yaw_plan_localize_line_gollum.json"}
SPEED_TABLE = "tools/quad/line_gollum_speed.json"
# the set `timed_line` of aigp.registry.OHIO_TERM_SETS
OHIO_TIMED = ("thrust_vector", "dead_time_lead", "angle_lag_lead", "body_yaw_rate", "command_drag",
              "vector_collective", "no_yaw_damping", "yaw_reference_first")


def hexs(x):
    a = np.atleast_1d(np.asarray(x, float)).ravel()
    return ",".join(float(v).hex() for v in a)


def state_text(t, out, native):
    """One tick's outputs and the tracker's state, float.hex. `native`: the C++ tracker steps its own yaw source."""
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
    if not native:
        parts.append("ys=" + repr(sorted((k, v) for k, v in vars(t.yaw_source).items()
                                         if isinstance(v, (int, float, str, type(None))))))
    return "|".join(parts)


def as_ohio(gains):
    """timed_line's gains as ohio's: the set `timed_line` less the terms whose numbers are 0, yaw_flat as the two
    yaw terms."""
    g = dict(gains, law="ohio")
    terms = set(OHIO_TIMED)
    if not (g.get("drag_kq") or g.get("drag_dz")):
        terms -= {"command_drag"}
    if not (g.get("ff_lead_s") or g.get("ff_lead_thr_s")):
        terms -= {"dead_time_lead"}
    if not g.get("att_lead_s"):
        terms -= {"angle_lag_lead"}
    if not g.get("yaw_flat"):
        terms -= {"body_yaw_rate", "no_yaw_damping"}
    g["yaw_flat"] = 0.0
    g["ohio_terms"] = [t for t in OHIO_TIMED if t in terms]
    return g


# ---------------------------------------------------------------- worker (one side) --------
def worker(tree, spec_file, variant):
    sys.path[:0] = [os.path.join(tree, "flight_client"), os.path.join(tree, "onboard")]
    import course_path
    import geo_tracker
    native = variant.endswith("cpp")
    spec = json.load(open(spec_file))
    out_lines = []
    for sc in spec["scenarios"]:
        race = course_path.race_path(os.path.join(tree, KNOTS[sc["knots"]]))
        path = course_path.CoursePath(np.array(sc["hover"]), race, stop_past_m=sc["stop_past_m"],
                                      stop_after_gate=sc["stop_after_gate"])
        gains = as_ohio(sc["gains"]) if variant.startswith("ohio") else dict(sc["gains"])
        kw = {k: (np.asarray(v, float) if isinstance(v, list) and k != "ohio_terms" else v) for k, v in gains.items()}
        if "ohio_terms" in kw:
            kw["ohio_terms"] = tuple(kw["ohio_terms"])
        g = geo_tracker.GeoGains(**kw)
        if native:
            from seqlib.native_ctl import NativeGeometricTracker
            trk = NativeGeometricTracker(path, g)
        else:
            trk = geo_tracker.make_course_law(path, g)
            want = "OhioTracker" if variant.startswith("ohio") else "TimedLineTracker"
            assert type(trk).__name__ == want, (type(trk).__name__, want)
        if sc.get("yaw_plan"):
            import yaw_plan
            trk.set_yaw_plan(yaw_plan.load(os.path.join(tree, PLANS[sc["yaw_plan"]])))
        if sc.get("speed_s"):
            trk.set_speed_table(np.array(sc["speed_s"]), np.array(sc["speed_v"]))
        trk.reset(np.array(sc["reset_p"]), sc["reset_yaw"])
        if sc.get("seed"):
            trk.seed_integral(np.array(sc["seed"][:2]), sc["seed"][2])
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
            n = tk["noise"]
            o = trk.step(tk["dt"], p + n[:3], v + n[3:6], roll + n[6], pitch + n[7], yaw + n[8], w + n[9:12])
            dtc = min(max(tk["dt"], 1e-3), 0.05)
            v = v + (0.9 * np.asarray(o["a_cmd"]) + np.array(n[12:15])) * dtc
            p = p + v * dtc
            roll += (o["att_des"][0] - roll) * min(1.0, dtc / 0.18)
            pitch += (o["att_des"][1] - pitch) * min(1.0, dtc / 0.18)
            w = 0.8 * np.asarray(o["rates"])
            yaw += w[2] * dtc
            if trk.progress is not None and tk.get("sight_ahead") is not None:
                pr = trk.progress
                lab = str(pr.lap_gate_of[min(pr.k, pr.n_cross - 1)])
                trk.note_fix(lab)
                trk.note_sighting(lab, tk["sight_ahead"])
            out_lines.append(f"{sc['name']}#{i}|" + state_text(trk, o, native))
    sys.stdout.write("\n".join(out_lines) + "\n")


# ---------------------------------------------------------------- the scenarios ------------
def scenarios(n, ref_tree):
    st = json.load(open(os.path.join(ref_tree, SPEED_TABLE)))
    labels = sorted({str(x["lap_gate"]) for x in json.load(open(os.path.join(ref_tree, "flight_client",
                                                                             "course_map_pq1.json")))["gates"]})
    sc = []
    for i in range(n):
        r = np.random.default_rng(3000 + i)
        mode = ["tangent", "next_gate", "handoff", "plan_localize"][i % 4]
        gains = dict(kx=[4.0, 4.0, 1.6], kv=[4.0, 4.0, 4.0], ki=[0.15, 0.15, 0.25], a_int_max=[0.6, 0.6, 1.5],
                     e_x_max=1.0, e_v_max=0.5, a_z_lim=1.5, att_slew=math.radians(float(r.choice([15, 25, 360]))),
                     tilt_max=math.radians(float(r.choice([10, 25, 35, 50]))), cruise=float(r.uniform(0.5, 6.0)),
                     a_lat_max=float(r.uniform(0.5, 8.0)), max_lead=0.5, a_stop=1.0,
                     speed_rate=float(r.uniform(0.5, 4.0)), k_att=4.0, k_damp=0.15, yaw_mode=mode,
                     k_yaw_ff=1.0 if mode in ("handoff", "plan_localize") else float(r.choice([0.0, 1.0])),
                     yaw_handoff_s=0.5, yaw_handoff_rate=math.radians(45.0), law="timed_line",
                     ff_lead_s=float(r.choice([0.0, 0.05, 0.095])), ff_lead_thr_s=float(r.choice([0.0, 0.12, 0.165])),
                     att_lead_s=float(r.choice([0.0, 0.16, 0.19])), drag_kq=float(r.choice([0.0, 0.0493, 0.03])),
                     drag_dz=float(r.choice([0.0, 0.495, 1.2])), yaw_flat=float(r.choice([0.0, 1.0, 1.0])),
                     yaw_accel_max=float(r.choice([float("nan"), math.radians(400.0), math.radians(150.0)])))
        if i % 4:       # the rest drawn around the profile
            gains.update(kx=list(r.uniform(1.0, 5.0, 3)), kv=list(r.uniform(1.0, 5.0, 3)),
                         ki=list(r.choice([0.0, 0.1, 0.3], 3)), a_int_max=list(r.uniform(0.2, 2.0, 3)),
                         e_x_max=float(r.uniform(0.3, 2.0)), e_v_max=float(r.uniform(0.2, 2.0)),
                         a_z_lim=float(r.uniform(0.5, 4.0)), max_lead=float(r.uniform(0.2, 2.0)),
                         state_predict_s=float(r.choice([0.0, 0.0, 0.03])))
        stop = [None, "gate_1", "gate_4", "gate_10", None][i % 5]
        speed = i % 3 != 0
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
        knots = "line_gollum" if mode == "plan_localize" or speed else "nominal"
        table = speed and knots == "line_gollum"
        sc.append(dict(name=f"flight{i}", knots=knots, hover=hover, stop_past_m=float(r.choice([2.0, 3.0])),
                       stop_after_gate=stop, gains=gains, yaw_plan=mode if mode in PLANS else None,
                       speed_s=st["s_race"] if table else None,
                       speed_v=[float(x) * float(r.uniform(0.8, 1.0)) for x in st["v"]] if table else None,
                       reset_p=hover, reset_yaw=float(r.uniform(-math.pi, math.pi)),
                       seed=[float(r.normal(0, 0.1)), float(r.normal(0, 0.1)), float(r.normal(0, 0.3))] if i % 3 else None,
                       ticks=ticks))
    return sc


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ref-tree", help="the sim racing line's tree")
    ap.add_argument("--flights", type=int, default=48)
    ap.add_argument("--work", default=None)
    ap.add_argument("--worker", nargs=3, metavar=("TREE", "SPEC", "VARIANT"))
    o = ap.parse_args()
    if o.worker:
        return worker(*o.worker)
    for f in ("tools/quad/line_gollum_speed.json", "flight_client/pq1_knots_line_gollum.json", "flight_client/pq1_knots.json",
              "flight_client/pq1_yaw_plan_localize_line_gollum.json"):
        a, b = (hashlib.md5(open(os.path.join(t, f), "rb").read()).hexdigest() for t in (o.ref_tree, HERE))
        assert a == b, f"{f} differs between the trees"
    work = o.work or os.path.join(os.path.expanduser("~"), "timed_line_equivalence")
    os.makedirs(work, exist_ok=True)
    scen = scenarios(o.flights, o.ref_tree)
    spec = os.path.join(work, "scenarios.json")
    json.dump(dict(scenarios=scen), open(spec, "w"))
    sides = [("ref py", o.ref_tree, "timed_py"), ("ref cpp", o.ref_tree, "timed_cpp"), ("this py", HERE, "timed_py"),
             ("this cpp", HERE, "timed_cpp"), ("ohio py", HERE, "ohio_py"), ("ohio cpp", HERE, "ohio_cpp")]
    texts = {}
    for name, tree, var in sides:
        res = subprocess.run([sys.executable, "-s", os.path.abspath(__file__), "--worker", tree, spec, var],
                             capture_output=True, text=True, cwd=work)
        if res.returncode:
            sys.exit(f"{name}: worker failed\n{res.stderr[-4000:]}")
        texts[name] = res.stdout.splitlines()
        open(os.path.join(work, name.replace(" ", "_") + ".txt"), "w").write(res.stdout)
    ref = texts["ref py"]
    print(f"{len(scen)} closed-loop flights, {len(ref)} ticks, {sum(x.count('0x') for x in ref)} floats per side")
    rc = 0
    for name, lines in texts.items():
        if name == "ref py":
            continue
        strip = (lambda x: "|".join(f for f in x.split("|") if not f.startswith(("ys=", "st.psi=")))) \
            if "cpp" in name else (lambda x: x)
        diff = [i for i, (x, y) in enumerate(zip(ref, lines)) if strip(x) != strip(y)]
        if len(lines) != len(ref):
            diff.append(min(len(lines), len(ref)))
        print(f"  {name} against ref py (sim-racing-line-bottlenecks' TimedLineTracker): {len(diff)} ticks differ")
        if diff:
            rc = 1
            i = diff[0]
            for x, y in zip(strip(ref[i]).split("|"), strip(lines[i]).split("|")):
                if x != y:
                    print(f"    first at #{i}: {x[:200]}\n    {y[:200]}")
                    break
    return rc


if __name__ == "__main__":
    sys.exit(main() or 0)
