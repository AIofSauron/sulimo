"""Course progress: where we are on the PQ1 course, without a race counter.

VQ2's simulator sent `active_gate_index`. The drone has no equivalent, so the
client tracks its own progress (METHOD 6.3). The state is one scalar, `s`, the
arc length along `pq1_spline`, plus a cursor `k` over the 23 crossings.

`s` ADVANCES ON ALONG-TRACK SPEED and is corrected by a windowed projection,
rather than being set to the projection. That ordering is the design, not a
detail: measured over 8,860 ticks with 1 m of position error, a bare projection
put progress more than 5 m wrong 19 times and up to 8.5 m, while speed-advance
with a bounded correction stayed inside 1.6 m and never exceeded 5 m. The reason
is that the path doubles back on itself: a projection alone jumps from one arm to
the other as soon as position error approaches a couple of metres. Until the level
gate-6 bypass (2026-09-19) the tightest place was the via-descent loop, 1.64 m
across 6.71 m of arc; since then it is the gate-9 chicane, 2.40 m across 3 m, and
the level bypass crosses itself in plan view west of gate 6 at 22 m of arc.

`k` advances only on a CORROBORATED CROSSING -- the gate was seen, seen close,
and then the drone passed its plane and its station. It is never inferred from
`s` alone: on a two-lap course a silent auto-advance is how a lap gets skipped.
`s - s_cross[k]` is therefore a free running measure of how far the drone has
flown without confirming a gate, published as `overshoot_m`.

THE RULE (--course-progress, PROGRESS_RULES; 2026-10-14). `sequential`, the counter that
flew, tests crossing k alone: one crossing it cannot corroborate (no ranged fix of the gate
within PASS_RANGE_M -- on the 50 deg racing line gates 4, 5, 7 and 9b, whose last fixes
came 6-11 m out) freezes k for the rest of the flight, and every gate after it is passed
uncounted (rung 2: 3 of 23 counted with all 23 flown through), with the `next_gate` yaw
still aiming at the passed one. `resync` tests every crossing whose station progress has
passed, k first: the first one corroborated by the same three tests is counted, and the
crossings before it are settled as passed UNSEEN (`n_missed`, `missed`) -- progress `s`
itself, bounded by speed, says the drone went past their stations, and a later gate seen
close and passed says it is on the course. Only the crossed and the settled openings'
sightings are cleared (the sequential rule clears every opening at every crossing, which
also throws away the next gate's close sighting when two gates are close together). Its
`pass_time_s` (> 0) widens the corroborating range to the distance flown in that time at
the along-track speed: at 12 m/s a gate leaves an uptilted picture 8-11 m out. `crossing`
stays the cursor (the next crossing's index), so it counts counted + missed.
"""
import threading
from abc import ABC, abstractmethod

import numpy as np

from aigp.registry import PROGRESS_RULE_NAMES, Registry

BACK_M = 0.5              # how far behind progress the projection may look
FWD_MARGIN_M = 0.5        # slack ahead of what the speed alone explains
V_SLACK_MPS = 2.0         # tolerance on the along-track speed estimate
CROSS_MARGIN_M = 0.5      # how far past a station counts as through it
PLANE_MARGIN_M = 0.5      # how far past the gate plane counts as through it
PASS_RANGE_M = 7.0        # a sighting must have closed to this to corroborate
BLIND_S = 0.5             # unseen this long: progress is dead-reckoned

PROGRESS_RULES = Registry("course progress rule")
PROGRESS_RULES.__init_declared__(PROGRESS_RULE_NAMES)


class ProgressRule(ABC):
    """One --course-progress rule: which crossing a tick may count."""

    @abstractmethod
    def try_cross(self, cp, p_est, t, v_along):
        """Count what this tick corroborates (CourseProgress state, under its lock for the writes)."""


@PROGRESS_RULES.register("sequential", "the flown counter: crossing k, and only k, once corroborated")
class Sequential(ProgressRule):
    def try_cross(self, cp, p_est, t, v_along):
        cp._try_cross(p_est, t)


@PROGRESS_RULES.register("resync", "the first corroborated crossing whose station is passed; the ones before it missed")
class Resync(ProgressRule):
    def try_cross(self, cp, p_est, t, v_along):
        if cp.k >= cp.n_cross:
            return
        r_pass = max(PASS_RANGE_M, v_along * cp.pass_time_s)
        j = cp.k
        while j < cp.n_cross and cp.s >= cp.s_cross[j] + CROSS_MARGIN_M:
            o = cp.opening_of[j]
            r = cp._r_sight[o]
            if (r is not None and r <= r_pass
                    and float((p_est - cp.pos_of_open[o]) @ cp.axis_of_open[o]) >= PLANE_MARGIN_M):
                with cp._lk:
                    cp.missed.extend(range(cp.k, j))
                    cp.n_missed += j - cp.k
                    for i in range(cp.k, j + 1):
                        cp._r_sight[cp.opening_of[i]] = None
                    cp.k = j + 1
                    cp._t_cross = t
                    if cp.k >= cp.n_cross:
                        cp._t_finish = t
                return
            j += 1


class CourseProgress:
    """Owns `s` and `k`. Construct once; `advance` from the control thread and
    `note_sighting` from the vision thread."""

    def __init__(self, path, gates, rule="sequential", pass_time_s=0.0):
        self._lk = threading.Lock()
        # --course-progress: an unknown name raises here, at construction (PREFLIGHT)
        self.rule = PROGRESS_RULES.build(str(rule))
        self.rule_name = self.rule.NAME
        self.pass_time_s = float(pass_time_s)
        if self.pass_time_s < 0.0 or (self.pass_time_s > 0.0 and self.rule_name != "resync"):
            raise ValueError("course progress: pass_time_s %r is for the resync rule only, and not negative"
                             % (pass_time_s,))
        self.n_missed = 0
        self.missed = []                     # crossings settled as passed unseen (resync)
        self.path = path
        self.n_cross = len(gates)

        # Crossings -> stations, and crossings -> physical openings. Stations come
        # from the knots, never a literal table: adding the hover knot moves every
        # arc length, and a hardcoded number would rot silently.
        self.s_cross = [path.s_of_crossing(g["gate_id"]) for g in gates]
        self.lap_of = [int(g["lap"]) for g in gates]
        self.lap_gate_of = [g["lap_gate"] for g in gates]

        self.opening_of = []
        self.pos_of_open = []
        self.axis_of_open = []
        seen = {}
        for g in gates:
            key = tuple(round(float(v), 3) for v in g["opening_centre_ned"])
            if key not in seen:
                seen[key] = len(self.pos_of_open)
                axis = np.asarray(g["through_axis_ned"], float)
                self.pos_of_open.append(np.asarray(key, float))
                self.axis_of_open.append(axis / max(np.linalg.norm(axis), 1e-9))
            self.opening_of.append(seen[key])
        self.n_open = len(self.pos_of_open)

        # label -> opening index. map_fusion labels a sighting with the map's
        # lap_gate, which is what the board has in hand when a fix is accepted;
        # this counts by opening index. Both come from the same `gates` list, so
        # the two namings cannot drift.
        self.opening_of_label = {str(lg): self.opening_of[k]
                                 for k, lg in enumerate(self.lap_gate_of)}

        assert all(b > a for a, b in zip(self.s_cross, self.s_cross[1:])), \
            "crossing stations must increase"
        for k, g in enumerate(gates):
            assert np.allclose(path._baked_positions[g["gate_id"]],
                               g["opening_centre_ned"], atol=1e-6), \
                f"knots and map disagree at crossing {k}"

        self.s = 0.0
        self.k = 0
        self._t_sight = [None] * self.n_open
        self._r_sight = [None] * self.n_open
        self._t_cross = None
        self._t_finish = None

    # -- vision thread ----------------------------------------------------
    def note_sighting(self, opening, range_m, t):
        """Closest approach since the last crossing -- not the latest range. A
        gate seen at 3 m and then at 10 m on the way out has still been reached."""
        o = int(opening)
        with self._lk:
            self._t_sight[o] = float(t)
            r = self._r_sight[o]
            self._r_sight[o] = float(range_m) if r is None else min(r, float(range_m))

    # -- control thread ---------------------------------------------------
    def advance(self, p_est, v_est, dt, t):
        """Move progress one tick. Call only while flying."""
        p_est = np.asarray(p_est, float)
        tangent = self.path.unit_tangent(self.s)
        v_along = max(0.0, float(np.asarray(v_est, float) @ tangent))
        fwd = (v_along + V_SLACK_MPS) * dt + FWD_MARGIN_M
        s_proj = self.path.find_closest_s(p_est, self.s, window=max(BACK_M, fwd))
        with self._lk:
            # The bound, not the projection, is what keeps the loops apart.
            self.s = min(max(s_proj, self.s - BACK_M), self.s + fwd)
        self.rule.try_cross(self, p_est, t, v_along)

    def _try_cross(self, p_est, t):
        if self.k >= self.n_cross:
            return
        o = self.opening_of[self.k]
        if self._r_sight[o] is None or self._r_sight[o] > PASS_RANGE_M:
            return                                  # never seen close: not corroborated
        axis = self.axis_of_open[o]
        past_plane = float((p_est - self.pos_of_open[o]) @ axis) >= PLANE_MARGIN_M
        past_station = self.s >= self.s_cross[self.k] + CROSS_MARGIN_M
        if not (past_plane and past_station):
            return
        with self._lk:
            self.s = max(self.s, self.s_cross[self.k] + CROSS_MARGIN_M)
            self.k += 1
            self._t_cross = t
            # Corroboration for the next crossing must come from new sightings:
            # every opening is flown at least twice, so a retained range from the
            # previous lap would wave the next one through unseen.
            self._r_sight = [None] * self.n_open
            if self.k >= self.n_cross:
                self._t_finish = t

    # -- readers ----------------------------------------------------------
    def record(self, t, flying):
        with self._lk:
            s, k = self.s, self.k
            t_cross, t_fin = self._t_cross, self._t_finish
            blind = min((t - ts for ts in self._t_sight if ts is not None),
                        default=-1.0)          # -1 = nothing has ever been seen
        done = k >= self.n_cross
        kk = min(k, self.n_cross - 1)
        s_next = self.s_cross[kk]
        return {
            "s_m": s,
            "crossing": k,
            "opening": self.opening_of[kk],
            "lap": self.lap_of[kk],
            "lap_gate": self.lap_gate_of[kk],
            "s_next_gate_m": s_next,
            "d_next_gate_m": s_next - s,
            "overshoot_m": max(0.0, s - s_next),
            "finished": done,
            "crossed_t": t_cross,          # same clock as `t` passed to advance
            "finish_t": t_fin,
            "blind_s": blind,
            "confidence": ("preflight" if not flying
                           else "sighted" if 0.0 <= blind <= BLIND_S
                           else "dead_reckoned"),
        }
