"""yaw_plan --stack-view: the plan that keeps a usable gate in frame through gate 9's descent.

    python3 -m pytest flight_client/test_yaw_plan_stack.py -q
    python3 flight_client/test_yaw_plan_stack.py

Measured 2026-10-17 (Gollum's camera, nominal spline, DS_M 0.25): from the 9t crossing to 2 m past the
9b crossing (7.5 m of path, s 106.4-114.0 on lap 1, 238.52-246.11 on lap 2) the plain plan and the
handoff law both hold NO gate at weight 0.5 or more at any of the 29 stations (gate 10, 14 m away at
35 deg, scores 0.31); the stack plan holds one at all but 6 (1.5 m). Neither the plain plan nor the
stack plan has a station that sees nothing.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import params   # noqa: E402
params.override({"AIGP_DRONE": "gollum"}, "test_yaw_plan_stack")
import yaw_plan       # noqa: E402
import course_path    # noqa: E402
import map_fusion     # noqa: E402

KNOTS = course_path.race_path("nominal")
PATH = course_path.CoursePath(np.asarray((0.0, 0.0, -1.35), float), KNOTS)
PROG = PATH.progress()
GATES = map_fusion.load_map()


def _plan(stack):
    _p, _g, rows, missed = yaw_plan.plan(stack_view=stack)
    return rows, missed


def _best_weight(rows, lo, hi):
    """The best single gate's weight at each station of [lo, hi], at the plan's own heading."""
    out = []
    for r in rows:
        if not lo <= r["s"] <= hi:
            continue
        w = yaw_plan.gate_weights(PATH.at(r["s"])[0], GATES)
        yaw = np.radians(r["yaw_deg"])
        out.append(max((wt * yaw_plan.heading_w(yaw_plan._wrap(b - yaw), hw) if wt > 0 else 0.0)
                       for (b, hw, wt, _r, _i) in w))
    return np.array(out)


def _descents():
    k9t = [k for k, lg in enumerate(PROG.lap_gate_of) if str(lg) == "9t"]
    k9b = [k for k, lg in enumerate(PROG.lap_gate_of) if str(lg) == "9b"]
    return [(PROG.s_cross[t], PROG.s_cross[b] + 2.0) for t, b in zip(k9t, k9b)]


def test_the_descent_windows_are_where_the_numbers_say():
    d = _descents()
    assert len(d) == 2 and abs(d[0][0] - 106.4) < 0.1 and abs(d[1][0] - 238.52) < 0.1, d


def test_the_plain_plan_holds_nothing_usable_through_the_descent_and_the_stack_plan_does():
    plain, _ = _plan(False)
    stack, missed = _plan(True)
    for lo, hi in _descents():
        a = _best_weight(plain, lo, hi)
        b = _best_weight(stack, lo, hi)
        n_a, n_b = int((a < 0.5).sum()), int((b < 0.5).sum())
        assert len(a) == len(b) == 29, (len(a), len(b))
        assert n_a >= 28, f"plain plan: {n_a} of {len(a)} stations under 0.5 in {lo}-{hi}, expected 28 or more (29 measured)"
        assert n_b <= 8, f"stack plan: {n_b} of {len(b)} stations under 0.5 in {lo}-{hi}, expected 8 or fewer (6 measured; plain {n_a})"


def test_neither_plan_has_a_station_that_sees_nothing():
    for stack in (False, True):
        rows, _ = _plan(stack)
        blind = [r["s"] for r in rows if r["primary"] is None]
        assert not blind, f"stack_view={stack}: nothing in frame at s {blind}"


def test_the_stack_plan_keeps_every_crossing_but_a_metre_of_gate_ten_s_run_in():
    """STACK_BLIND_PENALTY (60) is above MISS_PENALTY (50): the plan gives up the first 1.0 m of
    gate 10's 5.5 m run-in (s 119.25-120.0, 251.5-252.0) to avoid 1 m of seeing nothing. Seen from
    120.0 m on, 6.2 m out, so the crossing counter's PASS_RANGE_M (7 m) is still met."""
    _rows, missed = _plan(True)
    assert missed == [119.25, 119.5, 119.75, 120.0, 251.5, 251.75, 252.0], missed


if __name__ == "__main__":
    fails = []
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            try:
                fn()
                print(f"PASS  {name}")
            except AssertionError as e:
                fails.append(name)
                print(f"FAIL  {name}: {e}")
    print("FAILURES:" if fails else "ALL PASS", ", ".join(fails))
    sys.exit(1 if fails else 0)
