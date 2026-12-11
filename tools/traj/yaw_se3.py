#!/usr/bin/env python3
"""The heading for a gen_traj table, from what the camera sees (--course-law se3).

    python3 tools/traj/yaw_se3.py IN.csv OUT.csv --tilt-deg 15 [--rate-dps 80] [--objective view|find]

The position trajectory and its timing are fixed; only psi, psi_d and psi_dd are rewritten
(the position, thrust and tilt of a flat output do not depend on the heading). At every
DT_S step each heading on a 1 deg grid is scored with the attitude se3 will fly there (the
flatness of the table's acceleration and the drag, as flatness.cpp) and the camera's real
field (Gollum's calibration, as flight_client/yaw_plan.py measures it):

  score    every opening whose outer ring is wholly in frame (with yaw_plan's margins), by
           yaw_plan's range and incidence weights
  required each crossing's own opening wholly in frame from PASS_RANGE_M to CROSS_BLIND_M
           short of it, where some heading can do it (MISS_PENALTY)
  partial  a ring cut by the frame edge inside LOC_MAX_RANGE_M (PARTIAL_PENALTY): the detector
           measures the part it sees as the gate. Sim run 0026 (2026-10-26): 9b's centre at
           -53 deg in a +-45 deg field, read 14 deg off, pulled the estimate 0.5 m sideways

A dynamic program picks the best heading sequence under --rate-dps; a smoother penalising the
yaw acceleration (Whittaker's), stiffened until its peak is under --accel-dps2, takes out the
grid's steps. Sim run 0027 (2026-10-26) flew a 0.1 s Gaussian instead: 526 deg/s2 of jitter
at low throttle lifted it 0.8 m into gate 1's top bar. The old and new headings are scored
alike and printed.

--objective find (the course's tables since 2026-11-22, make_tilt_tables.py) scores instead what the detector can FIND
(tools/traj/vis_gaps.py: ml_gsc's gsc_findable, or --find-rule v3), and the dynamic program also carries how long the camera
has gone without a findable gate, so it keeps the worst gap short (find_dp); the crossing requirement, the rate ceiling and the
smoother are the same. The view score wanted whole rings inside wide margins and penalised cut rings, so it turned the nose
off gates the detector could still find.

--objective face (2026-12-06, Neel: the heading "easily flagged" between the look-ahead table and "default looking at gate") faces
the gate being flown through, as the course law that flew 0185 did (--course-yaw handoff): the heading at every step is the bearing
in the horizontal plane to the next crossing's opening centre; inside CROSS_BLIND_M of it, the opening's own through axis (the way
the drone flies through it), so the nose does not swing round the post it passes; with the next opening less than FACE_PLAN_MIN_M
away in plan (9b under 9t) no bearing is defined and the heading is left where it is. The same dynamic program (each degree off
costs FACE_COST_PER_DEG, a turn TURN_PENALTY a degree, the rate ceiling) and the same smoother; after the last crossing it holds.
It reads nothing of the detector: it is the 0185 law's heading on the se3 table. The run file selects it with
`course_se3_heading: face_gate` (onboard/seqlib/tilt_tables.py; make_tilt_tables.py --heading face_gate writes the table).
"""
import argparse
import csv
import math
import os
import sys

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, os.path.join(ROOT, "flight_client"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import params                                           # noqa: E402

DT_S = 0.05
STEP_DEG = 1.0
TURN_PENALTY = 0.06          # per degree turned, yaw_plan's
MISS_PENALTY = 50.0
PARTIAL_PENALTY = 5.0        # per cut-off ring in range: more than any one opening scores
BLIND_PENALTY = 20.0
G = 9.80665
# --objective find (find_dp): a frame with no findable gate costs FIND_BLIND_S per step, and FIND_BLIND_SLOPE more for each step
# the blind run has lasted past FIND_GAP_S (Neel's 0.25 s bar), so one long gap costs more than several short ones (the score
# is the WORST gap); a findable gate earns FIND_SEEN x (0.3 + yaw_plan's range weight)
FIND_SEEN = 1.0
FIND_BLIND_S = 5.0
FIND_BLIND_SLOPE = 10.0
FIND_GAP_S = 0.25
FIND_MAX_RUN_S = 3.0
FIND_ROBUST_DEG = 6          # on the 1 deg grid: the nose lags the reference by up to ~10 deg (yaw_plan.HORIZ_MARGIN_DEG)
# --objective face: each degree between a heading and the next opening's bearing costs FACE_COST_PER_DEG (a turn costs TURN_PENALTY
# a degree, so the heading follows the bearing as fast as the rate ceiling lets it); no bearing when the opening is under
# FACE_PLAN_MIN_M away in plan (the stacked 9b straight under 9t)
FACE_COST_PER_DEG = 1.0
FACE_PLAN_MIN_M = 1.0


def find_dp(a, ts, t, P, V, A, psi, h0, offs, turn, score_at, yaw_plan, rmax, cross, pass_range_m):
    """The heading grid's path that keeps the gaps between frames with a FINDABLE gate short (--objective find): a dynamic
    program over (heading, steps since the last findable frame), each step scored by what vis_gaps.Findability finds at that
    heading on the table's attitude (--find-rule), less the blind cost (FIND_*), the turn penalty and, as --objective view, the
    crossing's own opening wholly in frame from PASS_RANGE_M to CROSS_BLIND_M where some heading can (MISS_PENALTY), falling back
    to keeping that opening FINDABLE by --find-rule when the whole outer ring no longer fits (prevents spinning sideways into
    distant oblique gates over the start box)."""
    import vis_gaps
    F = vis_gaps.Findability(a.tilt_deg)
    n, m = len(ts), len(psi)
    nb = int(round(FIND_MAX_RUN_S / DT_S))
    k_gap = int(round(FIND_GAP_S / DT_S))
    seen = np.zeros((n, m), bool)
    gain = np.zeros((n, m))
    for i, tt in enumerate(ts):
        k = min(int(round(tt / (t[1] - t[0]))), len(t) - 1)
        R = vis_gaps.body_rotations(V[k], A[k], psi, a.drag, a.drag_kq)
        f = F.masks(P[k][None] + R @ F.lever, R, (a.find_rule,))[a.find_rule]          # headings x gates
        r = np.linalg.norm(F.centres - P[k], axis=1)
        w = np.array([0.3 + yaw_plan._range_w(x) if x <= rmax else 0.0 for x in r])
        _, _, req = score_at(k, psi)
        if req.all():
            nxt = next((j for tc, j in cross if tc > t[k]), None)
            if nxt is not None and yaw_plan.CROSS_BLIND_M <= r[nxt] <= pass_range_m and f[:, nxt].any():
                req = f[:, nxt]
        raw = f.any(1)
        # robust to the nose's lag: a heading counts when every heading within FIND_ROBUST_DEG of it finds a gate too, where any
        # heading can be that robust; else the heading itself
        q = sum(np.roll(raw, d) for d in range(-FIND_ROBUST_DEG, FIND_ROBUST_DEG + 1))
        full = q == 2 * FIND_ROBUST_DEG + 1
        seen[i] = full if full.any() else raw
        gain[i] = FIND_SEEN * (f * w).sum(1) * (q / (2 * FIND_ROBUST_DEG + 1)) - MISS_PENALTY * ~req
    cost = FIND_BLIND_S + FIND_BLIND_SLOPE * np.maximum(0, np.arange(nb + 1) - k_gap)    # by the run's length in steps
    best = np.full((nb + 1, m), -np.inf)
    best[0 if seen[0, h0] else 1, h0] = 0.0
    bb = np.zeros((n, nb + 1, m), np.int16)
    bh = np.zeros((n, nb + 1, m), np.int16)
    cols = np.arange(m)
    for i in range(1, n):
        cand = np.stack([np.roll(best, o, axis=1) - turn[q] for q, o in enumerate(offs)])   # offsets x runs x headings
        pick = np.argmax(cand, 0)
        M = np.take_along_axis(cand, pick[None], 0)[0]
        prev_h = (cols[None] - offs[pick]) % m
        new = np.full((nb + 1, m), -np.inf)
        s = seen[i]
        jb = np.argmax(M, 0)
        new[0, s] = M[jb, cols][s] + gain[i, s]
        bb[i, 0, s] = jb[s]
        bh[i, 0, s] = prev_h[jb, cols][s]
        for b in range(nb + 1):
            nbb = min(b + 1, nb)
            val = M[b] - cost[nbb] + gain[i]
            upd = ~s & (val > new[nbb])
            new[nbb, upd] = val[upd]
            bb[i, nbb, upd] = b
            bh[i, nbb, upd] = prev_h[b, upd]
        best = new
    idx = np.zeros(n, np.int32)
    b, h = np.unravel_index(int(np.argmax(best)), best.shape)
    idx[-1] = h
    for i in range(n - 1, 0, -1):
        b, h = int(bb[i, b, h]), int(bh[i, b, h])
        idx[i - 1] = h
    return idx


def face_reward(ts, t, P, V, gates, cross, psi, cross_blind_m):
    """--objective face: the reward of every grid heading at every step, minus FACE_COST_PER_DEG for each degree off the bearing to the
    next crossing's opening (inside cross_blind_m of it: off its through axis, signed along the velocity); 0 where there is no
    bearing (no crossing ahead, or the opening under FACE_PLAN_MIN_M away in plan)."""
    reward = np.zeros((len(ts), len(psi)))
    for i, tt in enumerate(ts):
        k = min(int(round(tt / (t[1] - t[0]))), len(t) - 1)
        nxt = next((j for tc, j in cross if tc > t[k]), None)
        if nxt is None:
            continue
        g = gates[nxt]
        d = np.asarray(g["p"], float) - P[k]
        if np.linalg.norm(d) < cross_blind_m:
            ax = np.asarray(g["axis"], float)
            d = ax if float(ax @ V[k]) >= 0.0 else -ax
        elif math.hypot(d[0], d[1]) < FACE_PLAN_MIN_M:
            continue
        b = math.atan2(d[1], d[0])
        reward[i] = -FACE_COST_PER_DEG * np.degrees(np.abs(np.angle(np.exp(1j * (psi - b)))))
    return reward


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("table")
    ap.add_argument("out")
    ap.add_argument("--tilt-deg", type=float, required=True, help="the camera's up tilt on the body")
    ap.add_argument("--rate-dps", type=float, default=80.0, help="the planned yaw rate's ceiling")
    ap.add_argument("--accel-dps2", type=float, default=100.0,
                    help="the smoothed yaw acceleration's ceiling (the old tables peaked at 50)")
    ap.add_argument("--drag", type=float, nargs=3, default=[0.243, 0.243, 0.0], help="gen_traj's --drag")
    ap.add_argument("--drag-kq", type=float, default=0.0, help="isotropic quadratic drag coefficient (m^-1)")
    ap.add_argument("--coverage-json", help="write the planned heading's coverage of the next gate (see coverage()) here")
    ap.add_argument("--objective", choices=("view", "find", "face"), default="view",
                    help="view: the whole-ring score above (every table until 2026-11-22); find: what the detector can FIND "
                         "(find_dp: tools/traj/vis_gaps.py's rule), the gaps between frames with a findable gate kept short; "
                         "face: face the gate being flown through (the 0185 course law's heading; face_reward)")
    ap.add_argument("--find-rule", choices=("gsc", "v3"), default="gsc", help="--objective find: which detector's rule")
    ap.add_argument("--map", default=None, help="the course map the heading is planned against (default PQ1's survey, "
                    "course_map_pq1.json; make_tilt_tables.py --course passes the course's own)")
    ap.add_argument("--drone", default="gollum", help="whose camera calibration the heading is planned through (default %(default)s)")
    ap.add_argument("--launch-hold-s", type=float, default=0.0,
                    help="pin initial yaw to table start heading for this many seconds after t=0 (prevents violent launch yaw whips out of hover)")
    a = ap.parse_args()
    if a.map:
        a.map = os.path.abspath(a.map)

    if a.objective == "find":
        import vis_gaps                                  # its lens (--drone's, at the 960 tap) before anything imports camera_model
        vis_gaps.MAP_PATH, vis_gaps.DRONE = a.map, a.drone
        vis_gaps.setup()
    params.override({"AIGP_DRONE": a.drone}, f"yaw_se3: {a.drone}'s lens")
    import course_progress
    import map_fusion
    import yaw_plan

    rows = list(csv.DictReader(open(a.table)))
    cols = list(rows[0].keys())
    T = np.array([[float(r[k]) for k in cols] for r in rows])
    col = {k: i for i, k in enumerate(cols)}
    t = T[:, col["t"]]
    P = T[:, [col["pn"], col["pe"], col["pd"]]]
    V = T[:, [col["vn"], col["ve"], col["vd"]]]
    A = T[:, [col["an"], col["ae"], col["ad"]]]

    gates = map_fusion.load_map(a.map) if a.map else map_fusion.load_map()
    left, right, up, down = yaw_plan._fov_rad()
    mh, mv = math.radians(yaw_plan.HORIZ_MARGIN_DEG), math.radians(yaw_plan.VERT_MARGIN_DEG)
    lim_raw = np.tan([left, right, up, down])
    lim_in = np.tan([left - mh, right - mh, up - mv, down - mv])
    ct, st = math.cos(math.radians(a.tilt_deg)), math.sin(math.radians(a.tilt_deg))
    rmax = float(params.get("LOC_MAX_RANGE_M"))

    # each opening's outer ring: four corners, the gates standing upright
    rings = []
    for g in gates:
        u = np.cross(g["axis"], [0.0, 0.0, 1.0])
        u /= np.linalg.norm(u)
        h = yaw_plan.RING_HALF_M
        rings.append(np.array([g["p"] + h * (su * u + sv * np.array([0.0, 0.0, 1.0])) for su in (1, -1) for sv in (1, -1)]))
    rings = np.array(rings)                                  # gates x 4 x 3

    # the crossings in time order: the table through each opening's plane, inside the opening
    cross = []
    for j, g in enumerate(gates):
        s = (P - g["p"]) @ g["axis"]
        for i in np.nonzero(np.sign(s[:-1]) != np.sign(s[1:]))[0]:
            if np.linalg.norm(P[i] - g["p"]) < yaw_plan.OPEN_HALF_M * 1.5:
                cross.append((t[i], j))
    cross.sort()

    ts = np.arange(0.0, t[-1], DT_S)
    psi = np.radians(np.arange(-180.0, 180.0, STEP_DEG))
    n, m = len(ts), len(psi)
    D = np.array(a.drag)
    C = np.array([1.0, -1.0, -1.0])

    def views(i_tab, headings, pts=None):
        """(in frame with margin, cut by the edge) for every gate at these headings: gates x headings."""
        p, v, acc = P[i_tab], V[i_tab], A[i_tab]
        vz, az = C * v, C * acc
        fq = (a.drag_kq * float(np.linalg.norm(vz)) * vz) if a.drag_kq else 0.0
        alpha = az + G * np.array([0.0, 0.0, 1.0]) + D[0] * vz + fq
        beta = az + G * np.array([0.0, 0.0, 1.0]) + D[1] * vz + fq
        pz = -headings                                       # flatness.cpp's z-up heading
        yC = np.stack([-np.sin(pz), np.cos(pz), np.zeros_like(pz)], 1)
        xB = np.cross(yC, alpha)
        nx = np.linalg.norm(xB, axis=1, keepdims=True)
        xB = np.where(nx > 1e-9, xB / np.maximum(nx, 1e-9), np.stack([np.cos(pz), np.sin(pz), np.zeros_like(pz)], 1))
        yB = np.cross(beta, xB)
        ny = np.linalg.norm(yB, axis=1, keepdims=True)
        yB = np.where(ny > 1e-9, yB / np.maximum(ny, 1e-9), yC)
        zB = np.cross(xB, yB)
        d = C * ((rings if pts is None else pts) - p)                                  # gates x 4 x 3, z-up
        b = np.stack([d @ xB.T, -(d @ yB.T), -(d @ zB.T)], -1)   # gates x 4 x headings x 3, FRD
        cx = ct * b[..., 0] - st * b[..., 2]
        cy, cz = b[..., 1], st * b[..., 0] + ct * b[..., 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            x, y = cy / cx, cz / cx

        def inside(lim):
            return (cx > 0.0) & (x >= -lim[0]) & (x <= lim[1]) & (y >= -lim[2]) & (y <= lim[3])
        whole = inside(lim_in).all(1)
        raw = inside(lim_raw)
        return whole, raw.any(1) & ~raw.all(1)

    def score_at(i_tab, headings):
        p = P[i_tab]
        whole, cut = views(i_tab, headings)
        score = np.zeros(len(headings))
        n_cut = np.zeros(len(headings))
        nxt = next((j for tc, j in cross if tc > t[i_tab]), None)
        req = np.ones(len(headings), bool)
        for j, g in enumerate(gates):
            d = g["p"] - p
            r = float(np.linalg.norm(d))
            w = yaw_plan._range_w(r) * yaw_plan._ramp(abs(d @ g["axis"]) / r, math.cos(math.radians(yaw_plan.EDGE_ON_DEG)), 1.0)
            score += w * whole[j]
            if r <= rmax and not (j == nxt and r < yaw_plan.CROSS_BLIND_M):
                n_cut += cut[j]
            if j == nxt and yaw_plan.CROSS_BLIND_M <= r <= course_progress.PASS_RANGE_M:
                req = whole[j]
        if not req.any():
            req[:] = True                                    # no heading can: not a requirement here
        return score, n_cut, req

    reward = np.zeros((n, m))
    for i, tt in enumerate(ts if a.objective == "view" else []):
        k = min(int(round(tt / (t[1] - t[0]))), len(t) - 1)
        s, c, req = score_at(k, psi)
        reward[i] = s - PARTIAL_PENALTY * c - MISS_PENALTY * ~req - BLIND_PENALTY * (s <= 0.0)

    span = int(math.floor(a.rate_dps * DT_S / STEP_DEG))
    offs = np.arange(-span, span + 1)
    turn = TURN_PENALTY * np.abs(offs) * STEP_DEG
    psi0 = math.radians(float(rows[0]["psi"]))
    h0 = int(np.argmin(np.abs(np.angle(np.exp(1j * (psi - psi0))))))
    if a.objective == "face":
        reward = face_reward(ts, t, P, V, gates, cross, psi, yaw_plan.CROSS_BLIND_M)
    if a.objective == "find":
        idx = find_dp(a, ts, t, P, V, A, psi, h0, offs, turn, score_at, yaw_plan, rmax, cross, course_progress.PASS_RANGE_M)
    else:
        best = np.full(m, -np.inf)
        best[h0] = reward[0].max()
        back = np.zeros((n, m), np.int32)
        for i in range(1, n):
            cand = np.stack([np.roll(best, o) - turn[q] for q, o in enumerate(offs)])
            pick = np.argmax(cand, 0)
            best = cand[pick, np.arange(m)] + reward[i]
            back[i] = (np.arange(m) - offs[pick]) % m
        idx = np.zeros(n, np.int32)
        idx[-1] = int(np.argmax(best))
        for i in range(n - 1, 0, -1):
            idx[i - 1] = back[i][idx[i]]

    # smoothed on the DP's grid (the start pinned), then onto the table's own clock
    k_hold = max(1, int(round(max(0.0, a.launch_hold_s) / DT_S)) + 1) if a.launch_hold_s > 0.0 else 1
    k_hold = min(k_hold, n)
    if k_hold > 1:
        idx[:k_hold] = h0
    z = np.unwrap(psi[idx])
    z += psi0 - z[0]
    if k_hold > 1:
        z[:k_hold] = psi0
    D2 = (np.eye(n, k=-1)[1:-1] - 2.0 * np.eye(n)[1:-1] + np.eye(n, k=1)[1:-1]) / DT_S ** 2
    W = np.eye(n)
    for k_i in range(k_hold):
        W[k_i, k_i] = 1e6
    lam = 1e-6
    while True:
        x = np.linalg.solve(W + lam * D2.T @ D2, W @ z)
        if math.degrees(np.abs(D2 @ x).max()) <= a.accel_dps2:
            break
        lam *= 1.5
    dt = t[1] - t[0]
    new = np.interp(t, ts, x)
    new_d = np.interp(t, ts, np.gradient(x, DT_S))
    new_dd = np.interp(t, ts, np.gradient(np.gradient(x, DT_S), DT_S))

    def report(name, h, h_d, h_dd):
        miss = cut = blind = 0
        for i, tt in enumerate(ts):
            q = min(int(round(tt / dt)), len(t) - 1)
            s, c, req = score_at(q, np.array([h[q]]))
            miss += int(not req[0])
            cut += int(c[0] > 0)
            blind += int(s[0] <= 0.0)
        print(f"{name}: crossing's gate out of frame {miss * DT_S:5.2f} s, a ring cut by the edge {cut * DT_S:5.2f} s, "
              f"nothing in frame {blind * DT_S:5.2f} s, peak yaw rate {math.degrees(np.abs(h_d).max()):4.0f} deg/s, "
              f"accel {math.degrees(np.abs(h_dd).max()):4.0f} deg/s2")
    def coverage(h):
        """The share of the course with the NEXT gate wholly in view (outer ring inside the frame, yaw_plan's margins) while it is
        between CROSS_BLIND_M and PASS_RANGE_M (1.5 to 7 m) away, at heading h on the table's own flown body attitude. Unlike the
        `crossing's gate out of frame` above, a window no heading can cover counts as lost here. Time and distance (speed x dt)."""
        speed = np.linalg.norm(V, axis=1)
        w_t = v_t = w_d = v_d = c_t = c_d = 0.0
        centres = np.array([g["p"] for g in gates])[:, None, :]                  # gates x 1 x 3
        for tt in ts:
            q = min(int(round(tt / dt)), len(t) - 1)
            nxt = next((j for tc, j in cross if tc > t[q]), None)
            if nxt is None:
                continue
            r = float(np.linalg.norm(gates[nxt]["p"] - P[q]))
            if not (yaw_plan.CROSS_BLIND_M <= r <= course_progress.PASS_RANGE_M):
                continue
            seen = bool(views(q, np.array([h[q]]))[0][nxt, 0])
            w_t += DT_S
            w_d += speed[q] * DT_S
            v_t += DT_S * seen
            v_d += speed[q] * DT_S * seen
            ctr = bool(views(q, np.array([h[q]]), centres)[0][nxt, 0])        # its centre in frame (yaw_plan's margins): what a bearing needs
            c_t += DT_S * ctr
            c_d += speed[q] * DT_S * ctr
        return dict(tilt_deg=a.tilt_deg, window_s=w_t, in_view_s=v_t, window_m=w_d, in_view_m=v_d,
                    course_s=float(t[-1]), course_m=float(np.sum(speed[:-1] * np.diff(t))),
                    share_time=v_t / w_t if w_t else None, share_dist=v_d / w_d if w_d else None,
                    centre_share_time=c_t / w_t if w_t else None, centre_share_dist=c_d / w_d if w_d else None)
    report("the table's heading", T[:, col["psi"]], T[:, col["psi_d"]], T[:, col["psi_dd"]])
    report("this plan          ", new, new_d, new_dd)
    cov = coverage(new)
    print(f"next gate wholly in view at {cov['tilt_deg']:g} deg, {yaw_plan.CROSS_BLIND_M:g}-{course_progress.PASS_RANGE_M:g} m window: "
          f"{100 * cov['share_time']:.1f} % of its {cov['window_s']:.1f} s, {100 * cov['share_dist']:.1f} % of its {cov['window_m']:.0f} m "
          f"(centre in frame: {100 * cov['centre_share_time']:.1f} % / {100 * cov['centre_share_dist']:.1f} %)")
    if a.coverage_json:
        import json
        with open(a.coverage_json, "w") as f:
            json.dump(cov, f, indent=1)

    T[:, col["psi"]], T[:, col["psi_d"]], T[:, col["psi_dd"]] = new, new_d, new_dd
    out_cols = cols
    out_T = T
    if "qw" in col:
        # Changing psi invalidates pre-attached qw..c_ref; strip them so callers must run `gen_traj --reatt`
        # to rebuild consistent singularity-free 28-col quaternions and rates from the new yaw plan.
        keep = [i for i, k in enumerate(cols) if k not in ("qw", "qx", "qy", "qz", "wx", "wy", "wz", "c_ref")]
        out_cols = [cols[i] for i in keep]
        out_T = T[:, keep]
        print("note: stripped stale qw..c_ref columns after yaw change; run `gen_traj --reatt` to rebuild full attitude")
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(out_cols)
        for r in out_T:
            w.writerow([f"{x:.10g}" for x in r])
    print(f"{len(cross)} crossings; wrote {a.out}")


if __name__ == "__main__":
    main()
