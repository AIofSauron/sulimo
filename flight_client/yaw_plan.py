"""Where to point the camera at every station on the course (METHOD 6.7).

    python3 flight_client/yaw_plan.py --write     # writes pq1_yaw_plan.json
    python3 flight_client/yaw_plan.py             # prints the sections, writes nothing

The tracker's three existing yaw modes all look at one gate chosen by the course
order: the tangent a horizon ahead, the next opening, or the gate ahead until its
PnP is lost (`geo_tracker.py`). But a fix is a fix -- any mapped opening localises
the drone, and the gate we are about to fly through is often not the best thing to
look at. Between gates 9t and 9b, for instance, the whole course lies behind the
drone.

So: score every heading at every station by what it puts in frame, and solve for
the best rate-feasible yaw trajectory over the whole course at once.

WHAT THE SCORE IS. At a station, a candidate heading scores the SUM over all 11
openings of how usable each one is from there -- not the best single gate. That is
what lets the solver prefer a heading holding two distant gates over one holding a
single near one, and it is what would make flying backwards into 9t pay off. Each
opening contributes the product of four factors, all in [0, 1]:

  range       0 inside MIN_RANGE_M (DET_VERIFIED_ONLY withholds fixes there),
              ramping to 1 by GOOD_RANGE_M, flat, then tapering out by MAX_RANGE_M
  incidence   how far off the gate's own normal we are looking; a frame seen
              near edge-on gives a poor PnP, so this falls to 0 by EDGE_ON_DEG
  vertical    the whole 1.5 m opening inside the camera's vertical field, given
              the mount tilt and a level body, with VERT_MARGIN_DEG to spare
  horizontal  the whole opening inside the horizontal field at this heading, with
              the same margin, tapering over the last of it

THE ONE HARD CONSTRAINT is not about score at all. `CourseProgress` advances its
crossing cursor only if the opening was SEEN closing to `PASS_RANGE_M`, and it
clears the sighting on every confirmed crossing, so the sighting has to be fresh
(`course_progress.py:102-122`). A plan that looks away from the gate it is about to
fly through would stall the counter for the rest of the course. Every crossing
therefore gets its own opening pinned in frame from PASS_RANGE_M out to
CROSS_BLIND_M short of its station, as a mask on the solver, not a preference.

THE SOLVE is a dynamic program over (station, heading on a YAW_STEP_DEG grid),
maximising total score less a penalty on turning, with transitions limited to what
`GeoGains.yaw_rate_max` can deliver at V_REF_MPS. A flat cruise is the
conservative choice: the tracker's curvature governor only ever commands less
speed than cruise, which leaves more yaw per metre than this assumed.

THE SECOND PENALTY is BLIND_PENALTY, on a station whose chosen heading sees
nothing at all. Maximising a sum does not do this on its own: TURN_PENALTY made
coasting through dead ground cheaper than turning to hold one weak distant gate,
and 50 of 1130 stations saw nothing. Not one of them had to -- some heading
covers every station on the course, and a rate-feasible never-blind trajectory
exists at PLAN_RATE_DPS. It is a penalty rather than a mask for MISS_PENALTY's
reason: a genuinely uncoverable stretch should be reported, not refuse to solve.

Flown by geo_tracker's yaw_mode="plan" (`--course-yaw plan`, `aigp/traj/yaw.py`).
"""
import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import params                            # noqa: E402
if __name__ == "__main__":               # `--param AIGP_DRONE=NAME` must be applied before camera_model is imported (no default drone)
    params.apply_argv(sys.argv[1:], "yaw_plan --param")
import camera_model                      # noqa: E402
import course_path                       # noqa: E402
import course_progress                   # noqa: E402
import map_fusion                        # noqa: E402

OUT = os.path.join(HERE, "pq1_yaw_plan.json")
OUT_OCCL = os.path.join(HERE, "pq1_yaw_plan_occl.json")   # --occlusion; flown by --course-yaw plan_occl
OUT_STACK = os.path.join(HERE, "pq1_yaw_plan_stack.json")  # --stack-view; flown by --course-yaw plan_stack
# --stack-view with a look-back preset (--back-view): flown by --course-yaw plan_stack_<preset>
BACK_PRESETS = {
    # gate 8's exit, the 9t climb and crossing, the loop down, 9b and its exit, up to where gate 10's
    # run-in requirement starts to bind: the gate-8 -> 9t -> 9b -> 10 stretch. 9t and 9b are opted out
    # of the crossing rule (a no-op on the nominal spline: neither opening is ever in frame on its own
    # run-in, so neither is demanded -- see back_soft)
    "back9t": dict(after=("8", "9t", "9b"), optout=("7", "8", "9t", "9b")),
    # after EVERY crossing, up to where the next crossing's run-in requirement binds; no opt-outs
    "back_all": dict(after=(), optout="all"),
}

DS_M = 0.25                  # station spacing along the path
V_REF_MPS = 1.8              # the course preset; GeoGains.cruise itself defaults to 1.0
PLAN_RATE_DPS = 36.0         # what the plan may ask for. GeoGains.yaw_rate_max is 45, and the
                             # margin is deliberate: the tracker has to be able to catch up
                             # after a disturbance, not merely keep station. 30 (the rate Gollum
                             # flew on 0115) was not enough to turn around: crossing gate 5 the
                             # nose has to go from gate 7 ahead to gate 5 behind, 188 deg in
                             # 14 m, and at 30 it slews at the ceiling the whole way -- so what
                             # was in frame through the turn was gate 2 at 18 m and 54-61 deg
                             # off its normal, the worst views on the course. 36 completes the
                             # turn: nothing in that stretch is past 60 deg any more. 43.2, the
                             # next step up, buys 3 deg more and spends the whole margin.
YAW_STEP_DEG = 1.0           # NOT cosmetic: the DP's reachable rate is quantised to
                             # YAW_STEP_DEG / (DS_M / V_REF_MPS), so at 2.0 the only rates that
                             # exist are 14.4, 28.8 and 43.2 -- asking for 36 got 28.8 and asking
                             # for 30 got 28.8. At 1.0 the granularity is 7.2 and 36 is reachable.
                             # Costs 4x in the solve (twice the headings, twice the span).
TURN_PENALTY = 0.06          # score units per degree turned, for a smooth trajectory
MISS_PENALTY = 50.0          # for failing a crossing's in-frame requirement. Finite on
                             # purpose: an infeasible stretch should be reported, not turn
                             # the whole solve into -inf.
BLIND_PENALTY = 20.0         # for a station that sees nothing at all. Worth far less than a
                             # missed crossing and far more than any heading's score, so it
                             # never outranks the hard constraint and never loses to the turn
                             # penalty. Zero blind costs 4.4 % of total score (732.5 -> 700.3)
                             # and 0.05 gates of mean coverage, at the same 28.8 deg/s.
STACK_USABLE_W = 0.4         # --stack-view: a heading is "usable" at a station if some gate scores at least
                             # this there (heading and range and incidence all counted): 15 m head-on or 10 m
                             # at 45 deg. The handoff law's gate 10 at 14 m and 35 deg scores 0.31 -- in the
                             # frame, but with no accepted fix in the 0185 sim flights. A choice, not a
                             # measurement of the detector's acceptance.
STACK_BLIND_PENALTY = 60.0   # --stack-view: BLIND_PENALTY while that plan is solved. At 20 the window's pull
                             # toward a usable gate bought 1 m of seeing nothing at all just after it
                             # (s 117.75-118.5, 250.0-250.5), where the stored plan sees something at
                             # every station; at 60 the plan is never blind and still reaches 0.4 or
                             # more at every window station but 4.75 m (stack_view.py).
STACK_PENALTY = 10.0         # --stack-view: per station, for a heading no gate scores STACK_USABLE_W at. Under
                             # BLIND_PENALTY on purpose: seeing nothing is worse than seeing a weak gate.
STACK_PRE_M = 3.0            # --stack-view: the window opens this far before the 9t crossing ...
STACK_POST_M = 4.0           # ... and closes this far past the 9b crossing (the bend's exit)
BACK_PENALTY = 3.0           # --back-view: per station, for a heading in the FORWARD half (within 90 deg of the
                             # path's horizontal direction of travel) where some heading in the backward half holds
                             # a gate at BACK_USABLE_W or more. Above any one station's score difference (a station
                             # sums to 2.5 at most), under STACK_PENALTY: a usable gate ahead still beats nothing
                             # behind, because the penalty only applies where looking back would hold a usable one.
BACK_USABLE_W = 0.4          # --back-view: STACK_USABLE_W's bar, for the same reason
MIN_SECTION_M = 1.5          # shorter runs of a primary gate are absorbed into their neighbour

MIN_RANGE_M = 4.0            # DET_VERIFIED_ONLY withholds fixes inside about this. The v2
                             # localize filter's own floor is 2 m; 4 is the empirical one.
GOOD_RANGE_M = 6.0           # the range the weight peaks at, and the reference for the 1/r decay
EDGE_ON_DEG = 75.0           # incidence off the gate normal at which PnP is worthless
VERT_MARGIN_DEG = 5.0        # the pad-measured camera pitch has moved -16 to +3 deg
HORIZ_MARGIN_DEG = 10.0      # covers the nose's worst lag behind the reference, 11 deg measured
                             # on the toy course with the feed-forward in (test_geo_tracker 7)
RING_HALF_M = 2.69875 / 2    # the OUTER ring, not the opening: the detector fits the ring, and a
                             # ring clipped by the frame edge is exactly what it cannot verify
HOVER_NED = (0.0, 0.0, -1.35)
CROSS_BLIND_M = 1.5          # a gate's own fits end about here short of its plane
OPEN_HALF_M = 1.49860 / 2    # the opening: a ray through it is NOT blocked, a gate is a frame
OCCL_CLEAR = 0.5             # --occlusion: an opening with this share of its frame in view or less
                             # (the rest behind another gate's frame) weighs 0, ramping to 1 all clear


_FOV_CACHE = None


def _fov_rad():
    """Half-angles of the camera's field about the optical axis: left, right, up, down.

    Measured by unprojecting the image border, so it is the field the detector
    actually has. Two things a symmetric `atan(IMG_W / 2 / FX)` gets wrong, and both
    of them put gates in the plan that are not in the frame:

      the principal point is not the image centre (Gollum's cy is 512.6 against
      540), so the camera sees **2.1 deg further down than up**. Halving IMG_H is
      optimistic upward by 1.16 deg, 23 % of VERT_MARGIN_DEG -- four stations of
      the first never-blind plan (s 123.0, 185.5, 233.25, 252.25);

      distortion moves the edges another 0.12 deg (k1 0.064, k2 -0.250, k3 0.252),
      which is small but not nothing: it left one more station, s 233.25.

    Both measured 2026-09-20. cv2 is imported here rather than at module scope
    because the board only ever calls `load()`, which reads the written JSON and
    needs none of this.
    """
    global _FOV_CACHE
    if _FOV_CACHE is not None:
        return _FOV_CACHE
    import cv2
    import numpy as _np
    w, h = float(camera_model.IMG_W), float(camera_model.IMG_H)
    # OpenCV pixel centres are on the integers, so the sensor spans -0.5 to n-0.5
    border = _np.array([[[-0.5, camera_model.CY]], [[w - 0.5, camera_model.CY]],
                        [[camera_model.CX, -0.5]], [[camera_model.CX, h - 0.5]]], float)
    n = cv2.undistortPoints(border, camera_model.CAMERA_MATRIX,
                            camera_model.DIST_COEFFS).reshape(-1, 2)
    _FOV_CACHE = (abs(math.atan(n[0, 0])), abs(math.atan(n[1, 0])),
                  abs(math.atan(n[2, 1])), abs(math.atan(n[3, 1])))
    return _FOV_CACHE


def _ramp(x, lo, hi):
    return float(np.clip((x - lo) / (hi - lo), 0.0, 1.0))


def max_range_m():
    """The farthest gate the estimator will localize from -- the SAME number the flight
    path uses, so the plan cannot aim the nose at gates the filter then throws away."""
    import gate_localize_filter_v2 as glf
    return float(glf.LOC_MAX_RANGE_M)


def _range_w(r):
    """Quality, not presence. Falls as 1/r past GOOD_RANGE_M because that is how the error
    actually scales: a fixed angular corner error becomes a position error proportional to
    range, and a camera-pitch error d reads every fix range*d high (METHOD 5.4 -- gate 3's
    fixes at 24 m are what put runs 0091-0099 on the floor). Flat weighting here made the
    solver prefer distant clusters: 21.5 % of the first plan's sightings were beyond the
    filter's own limit and its median range was 15.2 m."""
    if r < MIN_RANGE_M or r > max_range_m():
        return 0.0
    if r <= GOOD_RANGE_M:
        return _ramp(r, MIN_RANGE_M, GOOD_RANGE_M)
    return GOOD_RANGE_M / r


def ring_clear(p, j, gates):
    """The share of gate j's frame that no nearer gate's frame hides from `p`, in [0, 1].

    Eight points round the middle of j's frame (the ring is what the detector fits), one
    ray to each. A ray is blocked where it meets another gate's plane between the two,
    inside that gate's outer ring and outside its opening -- through the opening it is
    seen, which is most of what a gate straight ahead does to the one behind it. The
    stand and the feet are not modelled.
    """
    c, ax = np.asarray(gates[j]["p"], float), np.asarray(gates[j]["axis"], float)
    u = np.cross(ax, [0.0, 0.0, 1.0]); u /= np.linalg.norm(u)
    v = np.cross(ax, u)
    r = 0.5 * (RING_HALF_M + OPEN_HALF_M)
    clear = 0
    for du, dv in ((1, 1), (1, -1), (-1, 1), (-1, -1), (1, 0), (-1, 0), (0, 1), (0, -1)):
        d = c + r * (du * u + dv * v) - p
        L = float(np.linalg.norm(d))
        d /= L
        for k, o in enumerate(gates):
            if k == j:
                continue
            co, ao = np.asarray(o["p"], float), np.asarray(o["axis"], float)
            den = float(d @ ao)
            if abs(den) < 1e-6:
                continue
            t = float((co - p) @ ao) / den
            if not 0.3 < t < L - 0.3:
                continue
            q = p + t * d - co
            uo = np.cross(ao, [0.0, 0.0, 1.0]); uo /= np.linalg.norm(uo)
            m = max(abs(float(q @ uo)), abs(float(q @ np.cross(ao, uo))))
            if OPEN_HALF_M <= m <= RING_HALF_M:
                break
        else:
            clear += 1
    return clear / 8.0


def gate_weights(p, gates, occlusion=False):
    """Per-opening (bearing, half-width, weight-before-heading) at one station.

    The weight is everything that does not depend on where the nose points:
    range, incidence on the gate's normal, and whether the opening sits inside the
    camera's vertical field with the body level at the mount's tilt.
    """
    _, _, up, down = _fov_rad()
    out = []
    for g in gates:
        d = g["p"] - p
        rng = float(np.linalg.norm(d))
        horiz = float(np.hypot(d[0], d[1]))
        if rng < 1e-6 or horiz < 1e-6:
            out.append((0.0, 0.0, 0.0, rng, 0.0))
            continue
        w_r = _range_w(rng)
        cos_inc = abs(float(d @ g["axis"]) / rng)
        inc_deg = math.degrees(math.acos(min(1.0, cos_inc)))
        w_i = _ramp(cos_inc, math.cos(math.radians(EDGE_ON_DEG)), 1.0)
        # up-positive elevation of the opening centre off the camera axis; D is down
        elev = math.atan2(p[2] - g["p"][2], horiz) - camera_model.CAMERA_TILT_RAD
        half_v = math.atan2(RING_HALF_M, rng)
        m = math.radians(VERT_MARGIN_DEG)
        w_v = 1.0 if -(down - m - half_v) <= elev <= (up - m - half_v) else 0.0
        w = w_r * w_i * w_v
        if occlusion and w > 0.0:
            w *= _ramp(ring_clear(p, len(out), gates), OCCL_CLEAR, 1.0)
        out.append((math.atan2(d[1], d[0]), math.atan2(RING_HALF_M, rng), w, rng, inc_deg))
    return out


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def heading_w(dbear, half_w):
    """How much of an opening's weight survives at this bearing error.

    `dbear` is the gate's bearing less the heading, so positive is clockwise of
    the nose -- the RIGHT of the image, which is the narrower half by 0.5 deg.
    """
    left, right, _, _ = _fov_rad()
    edge = (right if dbear >= 0.0 else left) - half_w
    inner = edge - math.radians(HORIZ_MARGIN_DEG)
    e = abs(dbear)
    if e >= edge:
        return 0.0
    if e <= inner:
        return 1.0
    return 1.0 - _ramp(e, inner, edge)


def build(path, gates, prog, occlusion=False, optout=()):
    """Score every (station, heading) and return the grids plus the hard mask.

    `optout`: crossing indices whose own-opening-in-frame requirement is dropped (--back-view)."""
    s = np.arange(0.0, path.s_end, DS_M)
    yaw = np.radians(np.arange(-180.0, 180.0, YAW_STEP_DEG))
    score = np.zeros((len(s), len(yaw)))
    per_gate = np.zeros((len(s), len(yaw), len(gates)))
    required = np.zeros((len(s), len(yaw)), bool)   # False only where a crossing demands a gate
    demanded = np.zeros(len(s), bool)

    for i, si in enumerate(s):
        p = path.at(si)[0]
        for j, (bear, half_w, w, _rng, _inc) in enumerate(gate_weights(p, gates, occlusion)):
            if w <= 0.0:
                continue
            contrib = w * np.array([heading_w(_wrap(bear - y), half_w) for y in yaw])
            per_gate[i, :, j] = contrib
            score[i] += contrib

    # The hard part: each crossing's own opening in frame on the run in to it. Only
    # where it CAN be seen at some heading -- inside MIN_RANGE_M the detector has
    # nothing to give whatever the nose does, so demanding it there is meaningless.
    required[:] = True
    demand_of = [None] * len(s)
    for k, o in enumerate(prog.opening_of):
        if k in optout:
            continue
        s_k = prog.s_cross[k]
        win = (s >= s_k - course_progress.PASS_RANGE_M) & (s <= s_k - CROSS_BLIND_M)
        seen = per_gate[:, :, o] > 0.0
        for i in np.nonzero(win)[0]:
            if seen[i].any():
                required[i] &= seen[i]
                demanded[i] = True
                demand_of[i] = o
    return s, yaw, score, per_gate, required, demanded, demand_of


def stack_soft(s, per_gate, prog, usable_w=None):
    """--stack-view: the stations of gate 9's descent where a heading is wanted that some gate scores
    `usable_w` or more at, as a (station, heading) bool of the headings that do NOT.

    Gate 9 is two frames stacked and the path goes through the top one, drops a few metres and comes
    back through the bottom one. From the 9t crossing to the 9b exit the drone is within MIN_RANGE_M of
    both, so what it navigates on is whatever ELSE is in frame; the handoff law puts the nose on gate
    10, 14 m away at 35 deg incidence, and the estimate coasts. The window runs STACK_PRE_M before the 9t
    crossing to STACK_POST_M past the 9b crossing. It is a penalty (STACK_PENALTY, under BLIND_PENALTY
    and MISS_PENALTY), not a mask: a mask here made the stations after the bend infeasible at the
    plan's turn rate and cost 1.25 m of seeing nothing at all, which is worse than a weak gate.
    """
    w = STACK_USABLE_W if usable_w is None else usable_w
    soft = np.zeros(per_gate.shape[:2], bool)
    for k9t, lg in enumerate(prog.lap_gate_of):
        if str(lg) != "9t":
            continue
        k9b = next(k for k in range(k9t + 1, prog.n_cross) if str(prog.lap_gate_of[k]) == "9b")
        win = (s >= prog.s_cross[k9t] - STACK_PRE_M) & (s <= prog.s_cross[k9b] + STACK_POST_M)
        for i in np.nonzero(win)[0]:
            soft[i] = ~(per_gate[i] >= w).any(axis=1)
    return soft


def crossings_of(prog, labels):
    """Crossing indices whose lap-gate label is in `labels` ("all": every crossing)."""
    if labels == "all":
        return list(range(prog.n_cross))
    want = {str(x) for x in labels}
    return [k for k in range(prog.n_cross) if str(prog.lap_gate_of[k]) in want]


def travel_heading(path, s):
    """The path's horizontal direction of travel at each station (rad, NED), NaN where the path is near
    vertical (the top and bottom of gate 9's loop: less than 0.2 m of horizontal travel per metre)."""
    out = np.full(len(s), np.nan)
    for i, si in enumerate(s):
        d = path.at(min(si + 0.5, path.s_end))[0] - path.at(max(si - 0.5, 0.0))[0]
        if math.hypot(d[0], d[1]) >= 0.2:
            out[i] = math.atan2(d[1], d[0])
    return out


def back_soft(s, yaw, per_gate, prog, path, after, required, usable_w=BACK_USABLE_W):
    """--back-view: the (station, heading) pairs that cost BACK_PENALTY -- a heading in the forward half of
    the direction of travel, at a station inside a look-back window where some heading in the BACKWARD half
    holds a gate at `usable_w` or more.

    A window opens at each crossing in `after` and runs to the first later station where some crossing's
    in-frame requirement binds (`required` not all True there): the next demanded gate's run-in. A crossing
    that is never demanded (9t and 9b: neither opening is in frame on its own run-in at any heading) does
    not close it. So the preference never fights the crossing rule. Where looking back holds nothing usable
    there is no penalty, so the nose is never sent backwards onto an empty field.

    Not a mask, for MISS_PENALTY's reason, and turning still costs TURN_PENALTY and is still bounded by
    PLAN_RATE_DPS: the solver decides how much of the window it can actually spend looking back.
    """
    vel = travel_heading(path, s)
    with np.errstate(invalid="ignore"):
        fwd = np.abs((yaw[None, :] - vel[:, None] + math.pi) % (2 * math.pi) - math.pi) < (math.pi / 2)
    usable = (per_gate >= usable_w).any(axis=2)                      # (station, heading)
    binds = ~required.all(axis=1)
    soft = np.zeros(per_gate.shape[:2], bool)
    for k in crossings_of(prog, after):
        i = int(np.searchsorted(s, prog.s_cross[k]))
        while i < len(s) and not binds[i]:
            if not np.isnan(vel[i]) and (usable[i] & ~fwd[i]).any():
                soft[i] = fwd[i]
            i += 1
    return soft


def solve(score, required, soft=None, blind_penalty=BLIND_PENALTY, back=None):
    """Dynamic program: the best rate-feasible heading trajectory over the course."""
    dt = DS_M / V_REF_MPS
    span = max(1, int(math.floor(PLAN_RATE_DPS * dt / YAW_STEP_DEG)))
    reward = score - MISS_PENALTY * (~required) - blind_penalty * (score <= 0.0)
    if soft is not None:
        reward = reward - STACK_PENALTY * soft
    if back is not None:
        reward = reward - BACK_PENALTY * back
    n, m = score.shape
    best = reward[0].copy()
    back = np.zeros((n, m), np.int32)
    offs = np.arange(-span, span + 1)
    turn = TURN_PENALTY * np.abs(offs) * YAW_STEP_DEG
    for i in range(1, n):
        cand = np.full((len(offs), m), -np.inf)
        for a, off in enumerate(offs):
            cand[a] = np.roll(best, off) - turn[a]
        pick = np.argmax(cand, axis=0)
        best = cand[pick, np.arange(m)] + reward[i]
        back[i] = (np.arange(m) - offs[pick]) % m
    idx = np.zeros(n, np.int32)
    idx[-1] = int(np.argmax(best))
    for i in range(n - 1, 0, -1):
        idx[i - 1] = back[i][idx[i]]
    return idx


def plan(hover_ned=HOVER_NED, occlusion=False, knots="nominal", stack_view=False, usable_w=None, back_view=None):
    race = course_path.race_path(knots)
    path = course_path.CoursePath(np.asarray(hover_ned, float), race)
    prog = path.progress()
    gates = map_fusion.load_map()
    bp = BACK_PRESETS[back_view] if back_view else None
    optout = set(crossings_of(prog, bp["optout"])) if bp else set()
    s, yaw, score, per_gate, required, demanded, demand_of = build(path, gates, prog, occlusion, optout)
    back = back_soft(s, yaw, per_gate, prog, path, bp["after"], required) if bp else None
    idx = solve(score, required, stack_soft(s, per_gate, prog, usable_w) if stack_view else None,
                (STACK_BLIND_PENALTY if stack_view else BLIND_PENALTY), back)
    missed = [float(s[i]) for i in range(len(s))
              if demanded[i] and not required[i, idx[i]]]

    psi = np.unwrap(yaw[idx])
    rows = []
    for i, si in enumerate(s):
        contrib = per_gate[i, idx[i], :]
        vis = [gates[j]["label"] for j in np.nonzero(contrib > 0.0)[0]]
        primary = gates[int(np.argmax(contrib))]["label"] if contrib.max() > 0 else None
        p = path.at(si)[0]
        rows.append(dict(s=round(float(si), 3), yaw_deg=round(math.degrees(psi[i]), 2),
                         primary=primary, visible=vis,
                         required=(gates[demand_of[i]]["label"]
                                   if demand_of[i] is not None else None),
                         score=round(float(contrib.sum()), 4),
                         p_ned=[round(float(x), 3) for x in p]))
    return path, gates, rows, missed


def sections(rows):
    """Runs of constant primary gate, for the page and for reading.

    The primary is only a label -- where two gates score almost the same it can
    flicker from station to station while the yaw itself stays smooth -- so runs
    shorter than MIN_SECTION_M are absorbed into the neighbour they adjoin.
    """
    out = []
    for r in rows:
        if out and out[-1]["primary"] == r["primary"]:
            out[-1]["s1"] = r["s"]
        else:
            out.append(dict(primary=r["primary"], s0=r["s"], s1=r["s"]))
    changed = True
    while changed and len(out) > 1:
        changed = False
        for i, x in enumerate(out):
            if x["s1"] - x["s0"] >= MIN_SECTION_M:
                continue
            nb = out[i - 1] if i else out[1]
            if i:
                nb["s1"] = x["s1"]
            else:
                nb["s0"] = x["s0"]
            out.pop(i)
            changed = True
            break
    for x in out:
        span = [r for r in rows if x["s0"] <= r["s"] <= x["s1"]]
        x["yaw0"], x["yaw1"] = span[0]["yaw_deg"], span[-1]["yaw_deg"]
        x["n"] = len(span)
        seen = {}
        for r in span:
            for lab in r["visible"]:
                seen[lab] = seen.get(lab, 0) + 1
        x["seen"] = [lab for lab, c in sorted(seen.items(), key=lambda kv: -kv[1])
                     if c >= len(span) / 2]
        x["blind"] = sum(1 for r in span if not r["visible"])
    return out


class Plan:
    """A yaw reference read off the stored plan, keyed on race-path arc length.

    The plan is generated on a CoursePath built from one hover point, but the
    tracker's `s` counts from whatever hover point *it* was built with, and the
    two approaches differ in length. Keying on `s - path.s_race0` removes that:
    the race spline is identical whatever the hover point (`course_path.py:18`).
    Outside the plan's span the nearest end is held.
    """

    def __init__(self, doc):
        self.s_race0 = float(doc["s_race0"])
        self.v_ref_mps = float(doc["v_ref_mps"])
        self.rate_dps = float(doc["plan_rate_dps"])
        self.knots = doc.get("knots", "nominal")     # the spline it was cut for (--course-knots)
        st = doc["stations"]
        self._s = np.array([r["s"] for r in st], float) - self.s_race0
        self._yaw = np.radians([r["yaw_deg"] for r in st])
        self._primary = [r["primary"] for r in st]

    def __call__(self, s_race):
        """Yaw reference (rad, unwrapped) at this arc length past the first gate knot."""
        return float(np.interp(float(s_race), self._s, self._yaw))

    def primary(self, s_race):
        i = int(np.clip(np.searchsorted(self._s, float(s_race)), 0, len(self._s) - 1))
        return self._primary[i]


def plan_path(plan_file, knots="nominal"):
    """The plan file of one yaw law on one spline: pq1_yaw_plan.json, pq1_yaw_plan_straight.json."""
    root, ext = os.path.splitext(os.path.join(HERE, plan_file))
    return root + ("" if knots == "nominal" else "_" + knots) + ext


def load(path=OUT):
    return Plan(json.load(open(path, encoding="utf-8")))


def _drone_file_name(path="~/.drone_name"):
    """The drone named in `path` (~/.drone_name, as camera_model reads it). None on a laptop."""
    try:
        with open(os.path.expanduser(path), encoding="utf-8") as f:
            return f.read().strip() or None
    except OSError:
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--write", action="store_true", help=f"write {os.path.basename(OUT)}")
    ap.add_argument("--hover-alt", type=float, default=-HOVER_NED[2])
    ap.add_argument("--occlusion", action="store_true",
                    help="score an opening by how much of its frame no nearer gate hides, and "
                         f"write {os.path.basename(OUT_OCCL)} instead (--course-yaw plan_occl)")
    ap.add_argument("--stack-view", action="store_true",
                    help="keep a usable gate in frame (STACK_USABLE_W) from just before the 9t crossing to "
                         f"past the 9b exit on both laps, and write {os.path.basename(OUT_STACK)} "
                         "instead (--course-yaw plan_stack)")
    ap.add_argument("--back-view", default=None, choices=sorted(BACK_PRESETS),
                    help="with --stack-view: prefer a heading in the backward half of the direction of travel "
                         "after the preset's crossings wherever looking back holds a usable gate (back_soft), and "
                         "write pq1_yaw_plan_stack_<preset>.json (--course-yaw plan_stack_<preset>)")
    ap.add_argument("--stack-usable-w", type=float, default=None, help=f"--stack-view: the score a gate must reach in the window (default {STACK_USABLE_W})")
    ap.add_argument("--out", default=None, help="write the plan here instead of the stored file "
                    "(an experiment's plan, e.g. the baseline to compare against)")
    ap.add_argument("--knots", default="nominal", choices=list(course_path.KNOTS),
                    help="the spline to plan on (--course-knots); any but nominal writes "
                         "pq1_yaw_<law>_<knots>.json")
    ap.add_argument("--any-drone", action="store_true",
                    help="write a plan for whatever calibration camera_model picked "
                         "(the drone camera_model resolved). Only for "
                         "experiments -- see the refusal below")
    params.add_cli(ap)                   # --param AIGP_DRONE=NAME: the drone, when this machine has no ~/.drone_name
    ap.add_argument("--drone-name-file", default="~/.drone_name",
                    help="the file that names this machine's drone (default ~/.drone_name)")
    a = ap.parse_args()

    # The plan BAKES IN a camera: _fov_rad reads camera_model.FX/FY, which fall back
    # to NOTHING when neither AIGP_DRONE nor ~/.drone_name names a drone (camera_model refuses at import).
    # A plan written that way is a different file: it would fly a bilbo field of view on
    # a gollum (nothing compares pq1_yaw_plan.json with the board's since the launcher
    # ./run, which md5-compared them before a `plan` run, was removed, 2026-12-08). Measured
    # 2026-09-20: with AIGP_DRONE=gollum the shipped plan regenerates byte-identically;
    # without it, a different file every time.
    if a.write and not a.any_drone:
        named = params.get("AIGP_DRONE", live=True) or _drone_file_name(a.drone_name_file)
        if not named:
            ap.error("no drone named: write the drone's name in ~/.drone_name (--drone-name-file), or set the "
                     "AIGP_DRONE parameter (--param AIGP_DRONE=NAME). The plan bakes in that drone's camera. --any-drone overrides.")
        if named != camera_model.DRONE:
            ap.error(f"AIGP_DRONE is {named!r} but camera_model loaded "
                     f"{camera_model.DRONE!r}: the plan would bake in the wrong camera")

    if a.back_view and not a.stack_view:
        ap.error("--back-view is a preset on top of --stack-view")
    base = OUT_STACK if a.stack_view else OUT_OCCL if a.occlusion else OUT
    if a.back_view:
        base = os.path.join(HERE, f"pq1_yaw_plan_stack_{a.back_view}.json")
    out = a.out or plan_path(base, a.knots)
    path, gates, rows, missed = plan((0.0, 0.0, -a.hover_alt), a.occlusion, a.knots, a.stack_view, a.stack_usable_w,
                                     a.back_view)
    secs = sections(rows)
    blind = [r for r in rows if r["primary"] is None]
    turn = max(abs(b["yaw_deg"] - x["yaw_deg"]) for x, b in zip(rows, rows[1:]))

    print(f"{len(rows)} stations over {rows[-1]['s']:.1f} m, {len(secs)} sections")
    print(f"nothing in frame at {len(blind)} stations "
          f"({100.0 * len(blind) / len(rows):.1f} %), "
          f"mean gates in frame {np.mean([len(r['visible']) for r in rows]):.2f}")
    print(f"worst step {turn:.2f} deg over {DS_M} m "
          f"= {turn / (DS_M / V_REF_MPS):.1f} deg/s (plan limit {PLAN_RATE_DPS}, "
          f"tracker {45.0})")
    print("every crossing's own gate held in frame on the run in" if not missed
          else f"MISSED the in-frame requirement at {len(missed)} stations: {missed[:8]}")
    print(f"\n{'s0':>7} {'s1':>7} {'gate':>5} {'yaw0':>7} {'yaw1':>7}  seen")
    for x in secs:
        print(f"{x['s0']:7.2f} {x['s1']:7.2f} {str(x['primary']):>5} "
              f"{x['yaw0']:7.1f} {x['yaw1']:7.1f}  {','.join(x['seen'])}"
              + (f"   ({x['blind']} blind)" if x["blind"] else ""))

    if a.write:
        doc = dict(_README=[
            "Yaw trajectory for the PQ1 course: the heading to hold at every station on",
            "CoursePath, chosen to keep as much of the map in frame as possible. Generated",
            "by flight_client/yaw_plan.py; see METHOD 6.7. `s` is arc length on CoursePath",
            "built from the hover point below, `yaw_deg` is unwrapped world heading (NED,",
            "0 = north), `primary` is the opening contributing most of the score there and",
            "`visible` every opening in frame. `s_race0` is where the race spline starts on",
            "that CoursePath: read the plan at `s - path.s_race0 + s_race0` so a different hover",
            "height does not slide the whole plan along the course. Flown by",
            "geo_tracker's yaw_mode=\"plan\" (--course-yaw plan)."],
            course="pq1_ohgp_x2laps", frame="world_ned",
            hover_ned=[0.0, 0.0, -a.hover_alt], v_ref_mps=V_REF_MPS,
            s_race0=round(float(path.s_race0), 4), s_end=round(float(path.s_end), 4),
            ds_m=DS_M, plan_rate_dps=PLAN_RATE_DPS, occlusion=bool(a.occlusion),
            camera=dict(drone=camera_model.drone_name(),
                        tilt_deg=camera_model.CAMERA_TILT_DEG,
                        hfov_deg=round(math.degrees(sum(_fov_rad()[:2])), 2),
                        vfov_deg=round(math.degrees(sum(_fov_rad()[2:])), 2),
                        # the halves are not equal: the principal point is not the
                        # image centre, and a reader that draws a symmetric field
                        # (a wedge on a plan view) needs all four
                        half_deg=dict(zip(("left", "right", "up", "down"),
                                          [round(math.degrees(x), 2) for x in _fov_rad()]))),
            sections=secs, stations=rows)
        if a.stack_view:
            doc["stack_view"] = dict(usable_w=STACK_USABLE_W if a.stack_usable_w is None else a.stack_usable_w, pre_m=STACK_PRE_M, post_m=STACK_POST_M)
        if a.back_view:
            bp = BACK_PRESETS[a.back_view]
            doc["back_view"] = dict(preset=a.back_view, after=list(bp["after"]) if bp["after"] != "all" else "all",
                                    optout=list(bp["optout"]), penalty=BACK_PENALTY, usable_w=BACK_USABLE_W)
        if a.knots != "nominal":          # the nominal plans stay byte-identical
            doc["knots"] = a.knots
        with open(out, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(doc, fh, indent=1, ensure_ascii=False)
            fh.write("\n")
        print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
