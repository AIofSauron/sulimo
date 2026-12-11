#!/usr/bin/env python3
"""Keyframes for native/control/traj/gen_traj from the course's route and map.

    python3 tools/traj/keyframes.py OUT.txt [--knots flight_client/pq1_knots.json]
                                            [--map flight_client/course_map_pq1.json] [--pass-m 1.0] [--stop-past-m 2.0]
                                            [--half-loop-m M] [--approach-m LABEL=M ...] [--runout-gate LABEL ...]
                                            [--gate6-north] [--apex-cut-m M] [--start-back-m M]

The route is the knots' order (both laps, gate 1 a third time, the gate-6 loop and the 9t/9b half
loop as their `via` knots); every gate's position and through-axis is the map's (the survey). Each
gate gives three keyframes on its axis, `--pass-m` before, at and after the opening centre, so the
crossing is square to the opening (a velocity direction is not a linear constraint: Mellinger &
Kumar 2011 flew hoops the same way). Passing `--pass-m 0` emits only the opening keyframe for a
diagonal racing line. The heading is a keyframe at each opening (its axis) and at the ends, and
free between. Start: the hover point at rest (or `--start-back-m` south of it); end: `--stop-past-m`
past the last gate at rest.

`--half-loop-m` moves the 9t/9b half loop's via knot to that many metres past 9t's opening along its
axis, its height kept (the knots put it ~2 m past). Sim run 0028 (2026-10-26) flew 4: at 2 the 180 deg
turn and the 2.7 m drop share ~2.8 s, two motors sit at idle, airmode lifts the drone and it reaches 9b
0.9-2.3 m high (runs 0023-0025). It costs ~3.5 s; whether the venue has the room is not known.

`--approach-m LABEL=M` (repeatable) adds a keyframe M metres before that opening's centre on its axis, its height, heading free:
the run-in straight and level for its last M metres instead of `--pass-m`'s, so the camera keeps the gate in view closer
(tools/traj/vis_gaps.py; 9t: 2026-11-22). Every crossing of the label gets it.

`--runout-gate LABEL` (repeatable) appends a pass through that opening after the last knot and before `--stop-past-m` (e.g.
`--runout-gate 2 --stop-past-m 4.0` so the timed finish through gate 1 stays at cruise speed and the drone lands cleanly past gate 2,
or `--runout-gate 2 --runout-gate 3 --stop-past-m 4.0` for high-speed >14 m/s braking).

`--gate6-north` replaces the wide southern loop between gates 5 and 6 (its `via` knots) with a level 3-waypoint northern cut
relative to gate 6's opening and axis (+1.0 m along / +3.4 m left, -3.3 m / +2.6 m, -3.3 m / 0.0 m: > 2.0 m clear of gate 6's
north outer frame, ~6.3 m shorter per lap, removing the southern hairpin that bottlenecks gen_traj).

`--apex-cut-m M` shifts each interior gate crossing laterally inside the opening (up to +-M m, capped at 0.25 m) toward the
corner bisector between incoming and outgoing waypoints for a faster racing line while preserving prop-tip clearance.

`--start-back-m M` shifts the initial at-rest keyframe M m south of the hover point (refused if within 1.0 m of gate 10) so
RefTable::bridge_from gently backs up during COURSE entry for a longer rolling-start runway into gate 1.

Output lines: `gate LABEL cn ce cd an ae ad` (each opening once, for the clearance check) and
`kf n e d psi psi_fixed`.
"""
import argparse
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out")
    ap.add_argument("--knots", default=os.path.join(ROOT, "flight_client", "pq1_knots.json"))
    ap.add_argument("--map", default=os.path.join(ROOT, "flight_client", "course_map_pq1.json"))
    ap.add_argument("--pass-m", type=float, default=1.0)
    ap.add_argument("--stop-past-m", type=float, default=2.0)
    ap.add_argument("--half-loop-m", type=float, default=None)
    ap.add_argument("--approach-m", action="append", default=[], metavar="LABEL=M")
    ap.add_argument("--runout-gate", action="append", default=[], metavar="LABEL",
                    help="append pass keyframes through this opening label after the last knot before --stop-past-m")
    ap.add_argument("--gate6-north", action="store_true",
                    help="cut north of gate 6 (level 3-waypoint arc) instead of the wide southern loop between gates 5 and 6")
    ap.add_argument("--split-s-g6", action="store_true",
                    help="over-the-top Split-S turnaround above and behind gate 6 into its eastward opening (use with gen_traj --allow-inverted --full-att)")
    ap.add_argument("--corkscrew-9t", action="store_true",
                    help="smooth climb-crest into 9t and 2-knot banked corkscrew behind 9t->9b (eliminates 5.7 m freefall balloon for sub-10 s upright laps)")
    ap.add_argument("--split-s-9t", action="store_true",
                    help="tight inverted Split-S half-loop behind 9t->9b (use with gen_traj --allow-inverted --full-att)")
    ap.add_argument("--apex-cut-m", type=float, default=0.0,
                    help="max lateral shift (m, <= 0.25) inside each interior opening toward the corner bisector")
    ap.add_argument("--start-back-m", type=float, default=0.0,
                    help="m south of hover point to place the initial at-rest keyframe for a rolling-start runway into gate 1")
    a = ap.parse_args()
    if a.pass_m < 0.0:
        sys.exit(f"keyframes: --pass-m must be >= 0 (got {a.pass_m})")
    if a.apex_cut_m < 0.0 or a.apex_cut_m > 0.25:
        sys.exit(f"keyframes: --apex-cut-m must be in [0, 0.25] (got {a.apex_cut_m})")
    if a.start_back_m < 0.0:
        sys.exit(f"keyframes: --start-back-m must be >= 0 (got {a.start_back_m})")
    approach = {k: float(v) for k, v in (x.split("=", 1) for x in a.approach_m)}

    knots = json.load(open(a.knots))["knots"]
    gates = {g["gate_id"]: g for g in json.load(open(a.map))["gates"]}
    by_label = {}
    for g in gates.values():
        by_label.setdefault(str(g["lap_gate"]), g)
    hover = next(k for k in knots if k["name"] == "hover")

    # Safety check: never back the start keyframe into gate 10's frame
    hpos = list(hover["pos_ned"])
    if a.start_back_m > 0.0:
        g10 = by_label.get("10")
        if g10 is not None and (hpos[0] - a.start_back_m) < (g10["opening_centre_ned"][0] + 1.0):
            sys.exit(
                f"keyframes: --start-back-m {a.start_back_m} puts start at N={hpos[0]-a.start_back_m:.2f}, "
                f"within 1.0 m of gate 10 (N={g10['opening_centre_ned'][0]:.2f})"
            )
        hpos[0] -= a.start_back_m

    # Build ordered sequence of ('gate', g) / ('via', pos) so apex cutting can see neighbours cleanly
    seq = []
    in_g6_north = False
    in_9t_cork = False
    last_g = None
    for k in knots:
        if "gate_id" in k:
            in_g6_north = False
            in_9t_cork = False
            g = gates[k["gate_id"]]
            if (a.corkscrew_9t or a.split_s_9t) and str(g["lap_gate"]) == "9t" and last_g is not None:
                c8 = last_g["opening_centre_ned"]
                c9 = g["opening_centre_ned"]
                seq.append(("via", [c8[0] + 0.62 * (c9[0] - c8[0]), c8[1] + 0.62 * (c9[1] - c8[1]), -3.75]))
            seq.append(("gate", g))
            last_g = g
            if a.split_s_9t and str(g["lap_gate"]) == "9t":
                c9, ax9 = g["opening_centre_ned"], g["through_axis_ned"]
                l9 = [ax9[1], -ax9[0], 0.0]                  # NED left of 9t's south-pointing axis = east (+E)
                ln9 = math.hypot(l9[0], l9[1])
                l9 = [l9[0] / ln9, l9[1] / ln9, 0.0]
                # Tight vertical Split-S half-loop behind 9t: crest 0.50 m above 9t -> crisp downward pull (a_d > g -> inverted >110 deg) -> pull out upright through 9b
                for along_m, left_m, z_d in ((1.30, 0.25, -4.60), (1.65, 0.15, -2.50)):
                    seq.append(("via", [c9[0] + along_m * ax9[0] + left_m * l9[0],
                                        c9[1] + along_m * ax9[1] + left_m * l9[1], z_d]))
                in_9t_cork = True
            elif a.corkscrew_9t and str(g["lap_gate"]) == "9t":
                c9, ax9 = g["opening_centre_ned"], g["through_axis_ned"]
                l9 = [ax9[1], -ax9[0], 0.0]                  # NED left of 9t's south-pointing axis = east (+E)
                ln9 = math.hypot(l9[0], l9[1])
                l9 = [l9[0] / ln9, l9[1] / ln9, 0.0]
                for along_m, left_m, z_d in ((2.8, -0.5, -3.85), (3.2, 2.2, -1.85)):
                    seq.append(("via", [c9[0] + along_m * ax9[0] + left_m * l9[0],
                                        c9[1] + along_m * ax9[1] + left_m * l9[1], z_d]))
                in_9t_cork = True
            if a.split_s_g6 and str(g["lap_gate"]) == "5":
                if "6" not in by_label:
                    sys.exit("keyframes: --split-s-g6 requires gate label '6' in the map")
                g6 = by_label["6"]
                c6, ax6 = g6["opening_centre_ned"], g6["through_axis_ned"]
                l6 = [ax6[1], -ax6[0], 0.0]                  # NED left of gate 6's eastward axis = north (+N)
                ln = math.hypot(l6[0], l6[1])
                l6 = [l6[0] / ln, l6[1] / ln, 0.0]
                # Climb cleanly >1.4 m over gate 6's 2.74 m outer top bar, crest & invert behind/west of gate 6, pull through eastbound into opening
                for along_m, left_m, z_d in ((0.1, 0.5, -4.30), (-1.8, 0.2, -3.35)):
                    seq.append(("via", [c6[0] + along_m * ax6[0] + left_m * l6[0],
                                        c6[1] + along_m * ax6[1] + left_m * l6[1], z_d]))
                in_g6_north = True
            elif a.gate6_north and str(g["lap_gate"]) == "5":
                if "6" not in by_label:
                    sys.exit("keyframes: --gate6-north requires gate label '6' in the map")
                g6 = by_label["6"]
                c6, ax6 = g6["opening_centre_ned"], g6["through_axis_ned"]
                l6 = [ax6[1], -ax6[0], 0.0]                  # NED left of travel (north of gate 6's eastward axis)
                ln = math.hypot(l6[0], l6[1])
                l6 = [l6[0] / ln, l6[1] / ln, 0.0]
                pts = ((1.0, 3.4), (-3.3, 2.6), (-3.3, 0.0)) if a.pass_m >= 0.5 else ((0.8, 3.3), (-3.2, 2.4))
                for along_m, left_m in pts:
                    pos = [c6[i] + along_m * ax6[i] + left_m * l6[i] for i in range(3)]
                    seq.append(("via", pos))
                in_g6_north = True
        elif k["name"].startswith("via"):
            if in_g6_north or in_9t_cork:
                continue
            pos = list(k["pos_ned"])
            if a.half_loop_m is not None and last_g is not None and str(last_g["lap_gate"]) == "9t":
                c0, ax0 = last_g["opening_centre_ned"], last_g["through_axis_ned"]
                pos = [c0[0] + a.half_loop_m * ax0[0], c0[1] + a.half_loop_m * ax0[1], pos[2]]
            seq.append(("via", pos))
    for rg in a.runout_gate:
        if rg not in by_label:
            sys.exit(f"keyframes: --runout-gate {rg!r}: unknown gate label (have {', '.join(sorted(by_label))})")
        seq.append(("gate", by_label[rg]))

    def pos_of(item):
        return item[1]["opening_centre_ned"] if item[0] == "gate" else item[1]

    lines, kf, seen = [], [], set()
    psi_prev = 0.0                       # spawn yaw 0: the nose along gate 1's axis (north)

    def heading(axis):
        nonlocal psi_prev
        psi = math.atan2(axis[1], axis[0])
        psi += 2 * math.pi * round((psi_prev - psi) / (2 * math.pi))   # unwrap to the nearest turn
        psi_prev = psi
        return psi

    kf.append((*hpos, 0.0, 1))
    last = None
    for idx, item in enumerate(seq):
        if item[0] == "gate":
            g = item[1]
            c, ax = list(g["opening_centre_ned"]), list(g["through_axis_ned"])
            label = str(g["lap_gate"])
            if label not in seen:
                seen.add(label)
                lines.append(f"gate {label} {c[0]} {c[1]} {c[2]} {ax[0]} {ax[1]} {ax[2]}")
            psi = heading(ax)

            c_use = list(c)
            if a.apex_cut_m > 0.0 and 0 < idx < len(seq) - 1:
                p_prev = pos_of(seq[idx - 1])
                p_next = pos_of(seq[idx + 1])
                vi_n, vi_e = c[0] - p_prev[0], c[1] - p_prev[1]
                vo_n, vo_e = p_next[0] - c[0], p_next[1] - c[1]
                ni, no = math.hypot(vi_n, vi_e), math.hypot(vo_n, vo_e)
                if ni > 0.5 and no > 0.5:
                    bis_n, bis_e = vo_n / no - vi_n / ni, vo_e / no - vi_e / ni
                    ln_ax = math.hypot(ax[0], ax[1])
                    ln_n, ln_e = ax[1] / ln_ax, -ax[0] / ln_ax
                    shift = max(-a.apex_cut_m, min(a.apex_cut_m, 0.5 * (bis_n * ln_n + bis_e * ln_e)))
                    c_use[0] += shift * ln_n
                    c_use[1] += shift * ln_e

            if label in approach:
                kf.append((*[c[i] - approach[label] * ax[i] for i in range(3)], psi, 0))
            if a.pass_m > 0.0:
                kf.append((*[c_use[i] - a.pass_m * ax[i] for i in range(3)], psi, 0))
            kf.append((*c_use, psi, 1))
            if a.pass_m > 0.0:
                kf.append((*[c_use[i] + a.pass_m * ax[i] for i in range(3)], psi, 0))
            last = (c, ax, psi)
        else:
            kf.append((*item[1], psi_prev, 0))

    c, ax, psi = last
    kf.append((*[c[i] + a.stop_past_m * ax[i] for i in range(3)], psi, 1))

    with open(a.out, "w") as f:
        f.write("\n".join(lines + [f"kf {n} {e} {d} {p} {fx}" for n, e, d, p, fx in kf]) + "\n")
    print(f"{len(kf)} keyframes, {len(seen)} openings -> {a.out}")


if __name__ == "__main__":
    main()
