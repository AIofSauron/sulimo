#!/usr/bin/env python3
"""Read one gate run from the pad -- the hand-carried, props-off test of PAD_HANDHELD_TEST.md,
or a flight -- and print what decides it: the latch, the sightings by method, the phases,
the height, the hold error, and the cascade's demand against the displacement.

    ~/target/pad_run_report.py ~/flightlogs/0012_auto        # on the board
    python onboard/pad_run_report.py "path/to/0012_auto"      # on the laptop, a pulled run

Exports flight.aigplog to csv/ first if that has not been done (export_aigplog.py).
"""
import collections
import csv
import json
import math
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
GATE_NEAR_M = 3.0      # a gate's plane crossed further from its opening than this is another part of the course


def load(run, topic):
    path = os.path.join(run, "csv", topic + ".csv")
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except (TypeError, ValueError):
                pass
    return rows


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    run = sys.argv[1].rstrip("/\\")
    if not os.path.isdir(os.path.join(run, "csv")):
        subprocess.run([sys.executable, os.path.join(HERE, "export_aigplog.py"), os.path.join(run, "flight.aigplog")],
                       check=True, stdout=subprocess.DEVNULL)
    print(f"== {os.path.basename(run)}")

    # ---- the story, from events.txt ---------------------------------------
    keep = re.compile(r"engage|gate_latched|liftoff|phase |gate_hold|gate hold|gate source|gate fusion|gate lost|"
                      r"not latched|not taking off|cut|land|SETTLE|DONE|verdict|FAIL|warn|yaw_gate|map_init|"
                      r"map_fixes|course:|hover throttle|start_pose|map fusion|camera_pitch|camera pitch", re.I)
    t_lift = t_latch = None
    ev_path = os.path.join(run, "events.txt")
    if os.path.exists(ev_path):
        print("-- events")
        for line in open(ev_path, encoding="utf-8", errors="replace"):
            if keep.search(line):
                print("  " + line.rstrip()[:150])
                m = re.match(r"\s*([\d.]+)\s+(\S+)", line)
                if m and m.group(2) == "gate_latched" and t_latch is None:
                    t_latch = float(m.group(1))
                if m and m.group(2) == "liftoff" and t_lift is None:
                    t_lift = float(m.group(1))
    if t_latch is not None:
        print(f"  latched at {t_latch:.1f} s" + (f", {t_lift - t_latch:.1f} s before liftoff" if t_lift else ", no liftoff"))
    else:
        crs = load(run, "course")      # a course run latches no single gate: its progress is the answer
        print(f"  course: s {crs[0]['s']:.1f} -> {crs[-1]['s']:.1f} m, done {int(crs[-1]['done'])}" if crs else "  NO LATCH")

    # ---- sightings --------------------------------------------------------
    gate = load(run, "gate")
    if gate:
        print(f"-- gate topic: {len(gate)} sightings")
        c = collections.Counter((r["method"], r["reason"] if r["accepted"] != 1 else "ok") for r in gate)
        for (m, why), n in c.most_common():
            print(f"   {n:5d}  {m:10s} {why}")
        acc = [r for r in gate if r["accepted"] == 1]
        if acc:
            print(f"   accepted {len(acc)}: range {mean(r['range_m'] for r in acc):.2f} m "
                  f"[{min(r['range_m'] for r in acc):.2f}, {max(r['range_m'] for r in acc):.2f}], "
                  f"az {mean(r['az_deg'] for r in acc):+.1f} deg, el {mean(r['el_deg'] for r in acc):+.1f} deg "
                  f"(negative = the gate above the camera), reproj {mean(r['reproj_px'] for r in acc):.2f} px, "
                  f"with the height {sum(1 for r in acc if r['height'] == 1)} of {len(acc)}")
            fused = [r for r in acc if r["result"] == "fused"]
            rej = [r for r in acc if r["result"] == "rejected"]
            print(f"   fused {len(fused)}, rejected by the filter {len(rej)}, "
                  f"rewound {mean(r['rewound_ms'] for r in fused):.0f} ms" if fused else "   nothing fused")
        det = sorted(r["det_ms"] for r in gate if isinstance(r.get("det_ms"), float) and r["det_ms"] > 0)
        if det:
            print(f"   det_ms median {det[len(det) // 2]:.0f}, max {det[-1]:.0f} -> {1000.0 / det[len(det) // 2]:.1f} Hz")
        # the method through the run: one line per change (accepted sightings only)
        seq, last = [], None
        for r in acc:
            key = r["method"] + ("" if r["height"] == 1 else "(no height)")
            if key != last:
                seq.append((r["t_cap"], key))
                last = key
        if seq:
            t0 = seq[0][0]
            print("   method over time: " + " -> ".join(f"{k} @{t - t0:.1f}s" for t, k in seq[:14])
                  + (" ..." if len(seq) > 14 else ""))

    # ---- anchor -----------------------------------------------------------
    an = load(run, "anchor")
    if an:
        a = an[-1]
        modes = collections.Counter(r["mode"] for r in an)
        print(f"-- anchor: latched {int(a['latched'])}, fused {int(a['n_fused'])}, rejected {int(a['n_rejected'])}, "
              f"partial {int(a.get('n_partial', 0))} (members-only {int(a.get('n_partial_lr', 0))}); "
              f"mode " + ", ".join(f"{k} {v}" for k, v in modes.most_common()))
        if a["latched"]:
            print(f"   landmark N {a['p_L_n']:.2f} E {a['p_L_e']:.2f} D {a['p_L_d']:.2f} "
                  f"({-a['p_L_d']:.2f} m above the pad; the opening centre is 1.394), normal N {a['n_L_n']:+.2f} E {a['n_L_e']:+.2f}")

    # ---- phases and height ------------------------------------------------
    cmd = load(run, "cmd")
    if cmd:
        phases, last = [], None
        for r in cmd:
            if r["phase"] != last:
                phases.append((r["t_mono_s"], r["phase"]))
                last = r["phase"]
        t0 = phases[0][0]
        print("-- phases: " + " -> ".join(f"{p} @{t - t0:.1f}s" for t, p in phases))
        zmax = max(r["z_up"] for r in cmd)
        print(f"   z_up max {zmax:.2f} m (fence_up: see the geofence check in the events)")
        for ph in ("TAKEOFF", "HOVER", "CIRCLE", "GATE_HOLD", "COURSE", "LAND"):
            rows = [r for r in cmd if r["phase"] == ph]
            if rows:
                print(f"   {ph:9s} {len(rows):5d} ticks, {rows[-1]['t_mono_s'] - rows[0]['t_mono_s']:5.1f} s: "
                      f"z_up {rows[0]['z_up']:.2f} -> {rows[-1]['z_up']:.2f} m, z_ref {rows[-1]['z_ref_up']:.2f}, "
                      f"sig_p {rows[-1]['sig_p']:.2f} m, |stick| max r {max(abs(r['stick_r']) for r in rows):.2f} "
                      f"p {max(abs(r['stick_p']) for r in rows):.2f} y {max(abs(r['stick_y']) for r in rows):.2f}"
                      + (f", throttle {mean(r['throttle'] for r in rows):.3f} against u_hover "
                         f"{mean(r['u_hover'] for r in rows):.3f}" if "u_hover" in rows[0] else "")
                      + (f" at {mean(r['v_bat'] for r in rows if r['v_bat'] == r['v_bat']):.2f} V"
                         if "v_bat" in rows[0] and any(r["v_bat"] == r["v_bat"] for r in rows) else ""))
        # Autonomous steady-hover throttle measurement: settled HOVER samples (skip first 2 s,
        # |z_up - z_ref_up| < 0.15 m, |vz_up| < 0.15 m/s, tilt_deg < 6 deg). Outputs ready-to-paste
        # onboard/autonomy.yaml values (hover_throttle and hover_v_ref) plus the 23.2 V equivalent.
        hrows = [r for r in cmd if r["phase"] == "HOVER"]
        if len(hrows) >= 2 and hrows[-1]["t_mono_s"] - hrows[0]["t_mono_s"] >= 3.0 and "throttle" in hrows[0]:
            t_settle = hrows[0]["t_mono_s"] + 2.0
            steady = [r for r in hrows if r["t_mono_s"] >= t_settle
                      and abs(r["z_up"] - r["z_ref_up"]) < 0.15
                      and abs(r.get("vz_up", 0.0)) < 0.15
                      and abs(r.get("tilt_deg", 0.0)) < 6.0
                      and r["throttle"] == r["throttle"] and r["throttle"] > 0.05]
            if len(steady) >= 10:
                thrs = sorted(r["throttle"] * math.cos(math.radians(r.get("tilt_deg", 0.0))) for r in steady)
                med_thr = thrs[len(thrs) // 2]
                mean_thr = mean(thrs)
                std_thr = math.sqrt(sum((x - mean_thr) ** 2 for x in thrs) / len(thrs))
                vbats = [r["v_bat"] for r in steady if "v_bat" in r and r["v_bat"] == r["v_bat"] and r["v_bat"] > 5.0]
                if not vbats:
                    bat_rows = load(run, "fc_battery")
                    if bat_rows:
                        t_lo, t_hi = steady[0]["t_mono_s"], steady[-1]["t_mono_s"]
                        vbats = [r["voltage_v"] for r in bat_rows
                                 if t_lo <= r["t_mono_s"] <= t_hi
                                 and r["voltage_v"] == r["voltage_v"] and r["voltage_v"] > 5.0]
                span_s = steady[-1]["t_mono_s"] - steady[0]["t_mono_s"]
                if vbats:
                    v_ref = mean(vbats)
                    thr_232 = med_thr * (v_ref / 23.2) ** 1.0
                    print(f"-- hover throttle fit: {len(steady)} settled samples ({span_s:.1f} s): "
                          f"median {med_thr:.4f} (std {std_thr:.4f}) at loaded {v_ref:.2f} V "
                          f"(at 23.2 V: {thr_232:.4f})")
                    print(f"   autonomy.yaml:  hover_throttle: {med_thr:.3f}   hover_v_ref: {v_ref:.2f}")
                else:
                    print(f"-- hover throttle fit: {len(steady)} settled samples ({span_s:.1f} s): "
                          f"median {med_thr:.4f} (std {std_thr:.4f}); no valid v_bat in steady window")

    # ---- the circle -------------------------------------------------------
    # --circle-radius: the CIRCLE phase logs the hover topic with the lap's cross-track
    # and progress (start_sequence.py); the gate topic says how the gate looked from it
    hov = load(run, "hover")
    circ_span = [(r["t_mono_s"]) for r in cmd if r["phase"] == "CIRCLE"] if cmd else []
    if hov and circ_span:
        ta, tb = circ_span[0], circ_span[-1]
        lap = [r for r in hov if ta <= r["t_mono_s"] <= tb]
        if lap:
            prog = lap[-1]["circle_progress"]
            ct = [abs(r["circle_cross"]) for r in lap]
            e = [math.hypot(r["err_n"], r["err_e"]) for r in lap]
            print(f"-- circle: {tb - ta:.1f} s, progress {math.degrees(prog):.0f} deg of the lap "
                  f"({prog / (2 * math.pi):.0%}); cross-track mean {mean(ct):.2f} m, max {max(ct):.2f}; "
                  f"position error mean {mean(e):.2f} m, max {max(e):.2f}; tilt max {max(r['tilt_deg'] for r in lap):.1f} deg; "
                  f"reference N {min(r['p_ref_n'] for r in lap):.2f}..{max(r['p_ref_n'] for r in lap):.2f} "
                  f"E {min(r['p_ref_e'] for r in lap):.2f}..{max(r['p_ref_e'] for r in lap):.2f}")
            gl = [r for r in gate if ta <= r["t_cap"] <= tb] if gate else []
            acc = [r for r in gl if r["accepted"] == 1]
            if gl:
                gaps, last = [], None
                for r in sorted(acc, key=lambda r: r["t_cap"]):
                    if last is not None:
                        gaps.append(r["t_cap"] - last)
                    last = r["t_cap"]
                print(f"   the gate from the lap: {len(acc)} of {len(gl)} sightings accepted, range "
                      + (f"{min(r['range_m'] for r in acc):.1f}-{max(r['range_m'] for r in acc):.1f} m, az "
                         f"{min(r['az_deg'] for r in acc):+.0f}..{max(r['az_deg'] for r in acc):+.0f} deg, longest gap "
                         f"{max(gaps) if gaps else 0.0:.1f} s (lost at 3); method "
                         + ", ".join(f"{k} {v}" for k, v in collections.Counter(r["method"] for r in acc).most_common())
                         if acc else "none accepted"))

    # ---- the map fusion (--gate-map): did vision run, and how fast ----------------
    asc = load(run, "assoc")
    if asc:
        dm = sorted(r["det_ms"] for r in asc if isinstance(r.get("det_ms"), float) and r["det_ms"] == r["det_ms"]
                    and r["det_ms"] > 0)
        fl = [r["lost_s"] for r in asc if isinstance(r.get("lost_s"), float) and r["lost_s"] < 1e5]
        a_ = asc[-1]
        print(f"-- map fusion: {int(a_['det_frames'])} frames through the detector"
              + (f", det_ms median {dm[len(dm) // 2]:.0f} -> {1000.0 / dm[len(dm) // 2]:.1f} Hz" if dm else ", no det_ms")
              + f"; fixes accepted {int(a_['n_accepted'])} of {int(a_['n_offered'])} offered ({int(a_['n_bearing'])} bearing-only)"
              + (f"; longest silence {max(fl):.1f} s" if fl else "; never a fix")
              + f"; sigma_h at the end {a_['sig_h']:.2f} m")

    # ---- the course -------------------------------------------------------
    # --law course: the course topic (the tracker's every tick) and the map fixes by gate;
    # where the estimate crossed each gate plane, and how long the fixes had been silent then
    crs = load(run, "course")
    if crs:
        ct = sorted(r["cross_track"] for r in crs)
        print(f"-- course: {len(crs)} ticks, {crs[-1]['t_mono_s'] - crs[0]['t_mono_s']:.1f} s, s {crs[0]['s']:.1f} -> "
              f"{crs[-1]['s']:.1f} m, done {int(crs[-1]['done'])}; cross-track median {ct[len(ct) // 2]:.2f} m, "
              f"max {ct[-1]:.2f}; v_cmd max {max(r['v_cmd'] for r in crs):.2f} m/s; attitude demand max "
              f"roll {max(abs(r['roll_des']) for r in crs):.1f} pitch {max(abs(r['pitch_des']) for r in crs):.1f} deg")
        mg = load(run, "mapgate")
        acc = [r for r in mg if r["accepted"] == 1 and crs[0]["t_mono_s"] <= r["t_cap"] <= crs[-1]["t_mono_s"]]
        if acc:
            print("   map fixes in COURSE by gate: " + ", ".join(
                f"{int(g) if isinstance(g, float) else g} {n}" for g, n in collections.Counter(r["gate"] for r in acc).most_common()))
        # the course the run flew (its bundle.json), else PQ1's survey
        mp = os.path.join("flight_client", "course_map_pq1.json")
        bp = os.path.join(run, "bundle.json")
        if os.path.exists(bp):
            mp = (json.load(open(bp, encoding="utf-8")).get("course") or {}).get("map") or mp
        map_path = os.path.join(HERE, "..", mp)
        if not os.path.exists(map_path):
            print(f"   no {mp} here: the gates' crossings are not read")
        elif cmd:
            print(f"   gates of {mp}, in order:")
            ts = [f_["t_cap"] for f_ in acc]
            fly = [r for r in cmd if r["phase"] in ("COURSE", "LAND")]
            i0, missed = 1, []
            for g in json.load(open(map_path, encoding="utf-8"))["gates"]:      # every lap's, in the order flown: each is looked for after the last
                C, ax = g["opening_centre_ned"], g["through_axis_ned"]
                side = lambda r: (r["px"] - C[0]) * ax[0] + (r["py"] - C[1]) * ax[1]
                right = lambda r: -(r["px"] - C[0]) * ax[1] + (r["py"] - C[1]) * ax[0]
                for i in range(i0, len(fly)):
                    r = fly[i]
                    if side(fly[i - 1]) < 0 <= side(r) and abs(right(r)) <= GATE_NEAR_M:
                        lat = right(r)
                        quiet = r["t_mono_s"] - max([t for t in ts if t <= r["t_mono_s"]], default=float("nan"))
                        print(f"   lap {g['lap'] + 1} gate {g['lap_gate']} plane at {r['t_mono_s'] - crs[0]['t_mono_s']:.1f} s into COURSE: "
                              f"the estimate {lat:+.2f} m right, {r['z_up'] - (-C[2]):+.2f} m above the opening centre; "
                              f"{quiet:.2f} s since the last map fix")
                        i0 = i + 1
                        break
                else:
                    missed.append(f"lap {g['lap'] + 1} gate {g['lap_gate']}")
            if missed:
                print(f"   never crossed within {GATE_NEAR_M:g} m of the opening: " + ", ".join(missed))

    # ---- the hold ---------------------------------------------------------
    gh = load(run, "gatehold")
    if gh:
        subs, last = [], None
        for r in gh:
            if r["sub"] != last:
                subs.append((r["t_mono_s"], r["sub"]))
                last = r["sub"]
        t0 = subs[0][0]
        print("-- gatehold: " + " -> ".join(f"{s} @{t - t0:.1f}s" for t, s in subs))
        hold = [r for r in gh if r["sub"] == "HOLD"]
        if hold:
            e = [math.hypot(r["err_n"], r["err_e"]) for r in hold]
            print(f"   HOLD {len(hold)} ticks: position error mean {mean(e):.2f} m, max {max(e):.2f} m; "
                  f"yaw_ref {hold[-1]['yaw_ref']:+.1f} deg, yaw {hold[-1]['yaw']:+.1f}; "
                  f"mode " + ", ".join(f"{k} {v}" for k, v in collections.Counter(r["mode"] for r in hold).most_common()))
            # the demand against the displacement, in the body's axes, 2 s bins: the sign
            # check. Read from the cmd topic -- the sticks the FC received -- because the
            # hover topic is not logged in GATE_HOLD (that phase logs gatehold). In ANGLE
            # stick_r = roll_ref / level_limit and stick_p = -pitch_ref / level_limit, so the
            # point to the right wants stick_r > 0 and the point ahead wants stick_p > 0
            print("   demand vs displacement (2 s bins, from the sticks sent; the point to the right -> stick_r > 0, "
                  "ahead -> stick_p > 0):")
            cmd_gh = sorted((r["t_mono_s"], r) for r in cmd if r["phase"] == "GATE_HOLD") if cmd else []
            t_start = hold[0]["t_mono_s"]
            bins = collections.defaultdict(list)
            for r in hold:
                bins[int((r["t_mono_s"] - t_start) // 2.0)].append(r)
            for b in sorted(bins):
                rows = bins[b]
                yaw = math.radians(mean(r["yaw"] for r in rows))
                en, ee = mean(r["err_n"] for r in rows), mean(r["err_e"] for r in rows)
                fwd, rgt = math.cos(yaw) * en + math.sin(yaw) * ee, -math.sin(yaw) * en + math.cos(yaw) * ee
                ta, tb = rows[0]["t_mono_s"], rows[-1]["t_mono_s"]
                crows = [r for t, r in cmd_gh if ta <= t <= tb]
                if not crows:
                    print(f"     {2 * b:3d}-{2 * b + 2:<3d}s  point ahead {fwd:+.2f} m, right {rgt:+.2f} m  ->  no cmd rows")
                    continue
                sr, sp = mean(r["stick_r"] for r in crows), mean(r["stick_p"] for r in crows)
                verdict = ""
                if abs(rgt) > 0.15:
                    verdict += " roll " + ("too small to read" if abs(sr) < 0.003 else "OK" if (sr > 0) == (rgt > 0) else "WRONG SIGN")
                if abs(fwd) > 0.15:
                    verdict += " pitch " + ("too small to read" if abs(sp) < 0.003 else "OK" if (sp > 0) == (fwd > 0) else "WRONG SIGN")
                print(f"     {2 * b:3d}-{2 * b + 2:<3d}s  point ahead {fwd:+.2f} m, right {rgt:+.2f} m  ->  "
                      f"stick_r {sr:+.3f}, stick_p {sp:+.3f}{verdict}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
