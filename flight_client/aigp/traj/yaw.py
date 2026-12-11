"""Where the nose points: one class per law, and one composer that slews.

WHY THIS EXISTS. Runs 0120-0135 flew the levelled gate-6 bypass with the old
`handoff` yaw law, and in 0134/0135 the yaw reference FROZE 19 m before gate 6
and never moved again -- the drone crossed the gate travelling +89 deg with its
nose at -75 deg, backwards, and nothing in the log said so. Two defects, both
structural rather than numerical:

  1. the follow guard tested the error AGAINST THE QUANTITY IT THEN FROZE:

         if abs(wrap_pi(yaw_tgt - self.yaw_hold)) > yaw_follow_max:
             yaw_tgt = self.yaw_hold          # -> d_yaw == 0 forever

     Once it fired the condition stayed true by construction. Its stated job was
     "guard against chasing a tangent with no azimuth -- the vertical loops",
     and that degenerate case was ALREADY tested separately (|T_xy| > 0.01). So
     the guard is not needed for its own purpose: TangentYaw returns None there,
     the composer holds, and "hold" is never fed back into a test.

  2. `handoff` decided it was past a gate using a SIGNED along-axis distance,
     which the bypass satisfies ~19 m of arc early because the loop swings east
     of gate 6's plane long before reaching it. abs() is what the docstring
     always said ("within yaw_handoff_within_m of its plane").

A source returns None for "no opinion" and the composer holds. That is the only
way a source can stop the nose, and it cannot latch, because the decision does
not read the held value.
"""
import math
from abc import ABC, abstractmethod

import numpy as np

from aigp.mathx import clamp, wrap_pi
from aigp.registry import YAW_SOURCES


class YawCtx:
    """What every source may look at on one tick. Built once per step()."""
    __slots__ = ("path", "s", "closest", "p", "progress", "rec", "t", "fix_t")

    def __init__(self, path, s, closest, p, progress, rec, t, fix_t):
        self.path, self.s, self.closest, self.p = path, s, closest, p
        self.progress, self.rec, self.t, self.fix_t = progress, rec, t, fix_t


def tangent_target(path, s, horizon_m):
    """The path tangent `horizon_m` ahead, or None where it has no azimuth.

    None is the vertical-loop case the old follow guard was really for: a
    tangent pointing straight up or down has no heading to chase.
    """
    _, T, _ = path.at(min(s + horizon_m, path.s_end))
    if math.hypot(T[0], T[1]) <= 0.01:
        return None
    return math.atan2(T[1], T[0])


class YawSource(ABC):
    """A heading law. `target` returns radians, or None to hold."""

    #: the source's own slew ceiling, or None to take the tracker's
    rate_max = None
    #: the opening LABEL the nose is on, when the source knows one
    yaw_target = None
    #: the CROSSING INDEX the nose is on, when the source tracks one
    yaw_gate = None
    #: k_yaw_ff for this law: kyaw alone leaves the nose rate/kyaw behind a moving reference
    #: (0.7 deg per deg/s flown without it, 0.17 with). On the class so a new law cannot be
    #: forgotten in a list of names elsewhere. Safe on any source: YawReference.step clamps
    #: the step to rate_max*dt before it is fed forward.
    feed_forward = 0.0

    def reset(self):
        self.yaw_target = None
        self.yaw_gate = None

    def validate(self, path, progress):
        """Raise if this source cannot fly this path. Called at construction of
        the trajectory, which the board does at PREFLIGHT -- so a bad plan
        refuses on the pad rather than at COURSE entry with the drone hovering."""

    @abstractmethod
    def target(self, ctx):
        ...


@YAW_SOURCES.register("tangent", "the path tangent a horizon ahead")
class TangentYaw(YawSource):
    def __init__(self, horizon_m=3.0):
        self.horizon_m = float(horizon_m)

    def target(self, ctx):
        return tangent_target(ctx.path, ctx.s, self.horizon_m)


@YAW_SOURCES.register("next_gate", "the nose on the next opening, tangent once close")
class NextGateYaw(YawSource):
    def __init__(self, horizon_m=3.0, release_m=2.0):
        self.horizon_m = float(horizon_m)
        self.release_m = float(release_m)

    def target(self, ctx):
        rec, pr = ctx.rec, ctx.progress
        if rec is not None and pr is not None and not rec["finished"]:
            d = pr.pos_of_open[rec["opening"]][:2] - ctx.p[:2]
            if float(np.hypot(d[0], d[1])) > self.release_m:
                return math.atan2(d[1], d[0])
        return tangent_target(ctx.path, ctx.s, self.horizon_m)


@YAW_SOURCES.register("handoff", "the gate ahead until its PnP is lost, then the next")
class HandoffYaw(YawSource):
    """The bearing to the gate ahead, handed on once that gate has been seen and
    then gone quiet for `handoff_s` while the drone is near its plane.

    Two fixes against what flew 0120-0135. `within_m` is now a distance to the
    plane rather than a signed offset from it, so a path that swings past the
    plane early no longer counts as "arrived". And a handoff RELEASES if the
    gate is seen again before it is crossed -- `handed` was a one-way set, so a
    single dropped frame at the wrong moment sent the nose forward for good.
    """

    feed_forward = 1.0      # the rate fed forward, as plan: kyaw alone would trail a 45 deg/s reference by 45 deg

    def __init__(self, horizon_m=3.0, handoff_s=0.5, within_m=1.0, rate_dps=45.0):
        self.horizon_m = float(horizon_m)
        self.handoff_s = float(handoff_s)
        self.within_m = float(within_m)
        self.rate_max = math.radians(float(rate_dps))
        self.handed_at = {}

    def reset(self):
        super().reset()
        self.handed_at = {}

    def target(self, ctx):
        pr = ctx.progress
        if pr is None:
            return tangent_target(ctx.path, ctx.s, self.horizon_m)
        k = next((i for i, sc in enumerate(pr.s_cross) if sc > ctx.closest), None)
        if k is None:
            return tangent_target(ctx.path, ctx.s, self.horizon_m)
        o = pr.opening_of[k]
        # distance to the plane, NOT a signed offset from it: the levelled bypass
        # is east of gate 6's plane for ~19 m of arc before it reaches the gate.
        to_plane = abs(float((pr.pos_of_open[o] - ctx.p)[:2] @ pr.axis_of_open[o][:2]))
        seen = ctx.fix_t.get(str(pr.lap_gate_of[k]))
        if k in self.handed_at:
            # released by a fresh fix on the gate we handed away from
            if seen is not None and seen > self.handed_at[k]:
                del self.handed_at[k]
        elif (seen is not None and ctx.t - seen >= self.handoff_s
                and to_plane <= self.within_m):
            self.handed_at[k] = ctx.t
        if k in self.handed_at and k + 1 < pr.n_cross:
            k += 1
        self.yaw_gate = k
        d = pr.pos_of_open[pr.opening_of[k]][:2] - ctx.p[:2]
        return math.atan2(d[1], d[0])


@YAW_SOURCES.register("plan", "the precomputed yaw trajectory (METHOD 6.7)")
class PlanYaw(YawSource):
    """yaw_plan.Plan, keyed on the RACE station.

    Read at the reference station rather than the closest one, so the nose leads
    the drone by the same margin the position reference does.
    """

    feed_forward = 1.0
    #: the file the board loads for this law, beside yaw_plan.py
    plan_file = "pq1_yaw_plan.json"

    def __init__(self, plan=None):
        self.plan = plan

    def validate(self, path, progress):
        if self.plan is None:
            raise ValueError("--course-yaw plan needs a yaw plan: "
                             "python3 flight_client/yaw_plan.py --write")
        span = float(path.s_end) - float(getattr(path, "s_race0", 0.0))
        if self.plan._s[-1] + 1.0 < span:
            raise ValueError(
                f"yaw plan covers {self.plan._s[-1]:.1f} m of race path, but this one is "
                f"{span:.1f} m; regenerate it: python3 flight_client/yaw_plan.py --write")

    def target(self, ctx):
        if self.plan is None:
            # The board loads the plan at PREFLIGHT and installs it with
            # set_yaw_plan, so there is a window between constructing the tracker
            # and that call. Stepping in it used to be an AttributeError from
            # inside numpy; say what is actually wrong.
            raise RuntimeError(
                "yaw_mode 'plan' has no yaw plan: call set_yaw_plan(yaw_plan.load()) "
                "before stepping (start_sequence does this at PREFLIGHT)")
        s_race = ctx.s - float(getattr(ctx.path, "s_race0", 0.0))
        # the opening LABEL the plan is looking at, often not the gate ahead and
        # never a crossing index -- yaw_gate stays None for exactly that reason
        self.yaw_target = self.plan.primary(s_race)
        return float(self.plan(s_race))


@YAW_SOURCES.register("plan_occl", "the yaw plan scored with gate-on-gate occlusion (yaw_plan.py --occlusion)")
class PlanOcclYaw(PlanYaw):
    """PlanYaw on the plan that does not count an opening hidden behind another gate's
    frame. The same law; only the file differs."""
    plan_file = "pq1_yaw_plan_occl.json"


@YAW_SOURCES.register("plan_stack", "the yaw plan that keeps a usable gate in frame through gate 9's descent "
                                    "(yaw_plan.py --stack-view)")
class PlanStackYaw(PlanYaw):
    """PlanYaw on the plan whose solve is pulled toward a heading some gate scores 0.4 or more at, from
    just before the 9t crossing to 4 m past the 9b exit (both laps), and never leaves a station blind.
    The handoff law hands the nose to gate 10 at the 9t crossing, 14 m away at 35 deg, and the
    estimate coasts through the descent. The same law; only the file differs."""
    plan_file = "pq1_yaw_plan_stack.json"


@YAW_SOURCES.register("plan_stack_back9t", "plan_stack, free to face backwards from gate 7 to gate 10 "
                                           "(yaw_plan.py --stack-view --back-view back9t; a simulator candidate)")
class PlanStackBack9tYaw(PlanYaw):
    """PlanYaw on the stack plan solved with gates 7, 8, 9t and 9b opted out of the crossing rule (their own
    opening need not be in frame on the run-in) and a preference for the backward half of the direction of
    travel after the gate-8 crossing wherever looking back holds a usable gate (yaw_plan.back_soft). It flies
    gates 7, 8 and 9t nose-backwards. The same law; only the file differs."""
    plan_file = "pq1_yaw_plan_stack_back9t.json"


@YAW_SOURCES.register("plan_stack_back_all", "plan_stack with every crossing opted out of the crossing rule "
                                             "(yaw_plan.py --stack-view --back-view back_all; a simulator candidate)")
class PlanStackBackAllYaw(PlanYaw):
    """PlanYaw on the stack plan solved with no crossing's opening required in frame on its run-in, so the nose
    may face backwards anywhere the score says (no backward preference: forcing it measured worse). The same
    law; only the file differs."""
    plan_file = "pq1_yaw_plan_stack_back_all.json"


@YAW_SOURCES.register("plan_localize", "the yaw plan that looks wherever the position estimate is best "
                                       "(tools/localization_yaw/plan_localize.py; a simulator candidate, line50 only)")
class PlanLocalizeYaw(PlanYaw):
    """PlanYaw on the plan scored by the expected position information of the gates in frame, from the
    fitted detector model (flight_client/detector_model.py), on our stack's own flown attitude of the
    50 deg line (the simulator's rung 1) with the camera 25 deg up, inside geo_tracker's yaw limits. The same law; only the file differs. Its only spline is line50
    (pq1_yaw_plan_localize_line50.json): on any other the board finds no file and refuses at PREFLIGHT."""
    plan_file = "pq1_yaw_plan_localize.json"


class YawReference:
    """Holds the heading reference. Unwrapped inside, wrapped on the way out.

    Unwrapped so the reference's own rate is continuous across the branch cut
    (that rate is the k_yaw_ff feed-forward term). Wrapped on the way out
    because course.csv carried the raw accumulator: 0134 logged yaw_ref 285.2
    where the heading was -74.8, so a reference that had been frozen for eleven
    seconds read as a plausible number and nobody saw it.
    """

    def __init__(self, psi=0.0):
        self.psi = float(psi)          # unwrapped
        self.d_yaw = 0.0

    def reset(self, psi):
        self.psi = float(psi)
        self.d_yaw = 0.0

    @property
    def yaw_ref(self):
        """What to log and publish: a heading. wrap_pi's range is [-pi, pi)."""
        return wrap_pi(self.psi)

    def step(self, target, rate_max, dt, hold=False):
        """Slew toward `target` (None or hold=True -> stay put). Returns the
        unwrapped reference and the step actually taken, in radians."""
        if target is None or hold:
            self.d_yaw = 0.0
            return self.psi, 0.0
        step = rate_max * dt
        d = clamp(wrap_pi(target - self.psi), -step, step)
        self.psi += d
        self.d_yaw = d
        return self.psi, d
