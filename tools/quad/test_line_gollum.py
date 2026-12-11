"""The racing line timed for Gollum's simulator plant (tools/quad/line_gollum.py, gollum_timing.py) and what it wrote:
pq1_knots_line_gollum.json, line_gollum_speed.json, pq1_yaw_plan_localize_line_gollum.json. SIMULATOR ONLY.

    python3 -s -m pytest -q tools/quad/test_line_gollum.py      (the re-timing at both drag ends is most of it)
"""
import json
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
for _p in (HERE, os.path.join(REPO, "flight_client"), os.path.join(REPO, "onboard")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import gollum_timing as gt   # noqa: E402

TABLE = os.path.join(HERE, "line_gollum_speed.json")
PLAN = os.path.join(REPO, "flight_client", "pq1_yaw_plan_localize_line_gollum.json")


def test_the_drag_ends_by_the_numbers():
    """A level body at 10 m/s (body z straight down): the low end's linear 0.243 /s is 2.43 m/s^2 of drag, the high
    end's V5 quadratic 0.0493 /m 4.93; the vertical speed sees only dz 0.495."""
    zb = np.array([[0.0, 0.0, 1.0]])
    for (name, kl, kq), expect in zip(gt.DRAG_ENDS, (4.93, 2.43)):
        P = gt.params(drag=name)
        assert (P.drag_kl, P.drag_kq) == (kl, 0.0493 if kq is None else kq), name
        a = gt.drag_acc(np.array([[10.0, 0.0, 0.0]]), zb, P.drag_kq, P.drag_dz, P.drag_kl)
        assert a[0] == pytest.approx([expect, 0.0, 0.0], abs=1e-9), (name, a)
    a = gt.drag_acc(np.array([[0.0, 0.0, 2.0]]), zb, 0.0493, 0.495, 0.243)
    assert a[0] == pytest.approx([0.0, 0.0, 0.99], abs=1e-12)


def test_the_committed_table_is_the_slower_end_at_every_station():
    """Re-timed now at 45 deg / 21.25 m/s^2 on each end: 36.69 s (high) and 36.31 s (low) on the path, and the committed
    table is the smaller of their two speeds station by station (1037 stations from s -7.37, the approach from the
    hover point); its top speed 13.56 m/s is the high end's (the low end's 14.72 is cut to it)."""
    import line_gollum as lg
    bud = gt.Budget(tilt_deg=45.0, thrust_mps2=21.25)
    tabs, dur = {}, {}
    for name in gt.DRAG_NAMES:
        P, path, f, tr = lg.time_line(lg.LINE50, bud, drag=name)
        tabs[name], dur[name] = lg.speed_table(lg.LINE50, tr), f.duration
    assert dur["high"] == pytest.approx(36.69, abs=0.01) and dur["low"] == pytest.approx(36.31, abs=0.01), dur
    d = json.load(open(TABLE))
    s, v = np.array(d["s_race"]), np.array(d["v"])
    assert len(s) == 1037 and s[0] == pytest.approx(-7.37, abs=0.01)
    lo = np.minimum(tabs["high"]["v"], tabs["low"]["v"])
    assert np.max(np.abs(v - lo)) < 1e-4, f"the table against the slower end: {np.max(np.abs(v - lo))} m/s apart"
    assert v.max() == pytest.approx(13.56, abs=0.01) and max(tabs["low"]["v"]) == pytest.approx(14.72, abs=0.01)
    assert d["timing"]["drag_end"] == "both" and set(d["timing"]["ends"]) == {"high", "low"}


def test_the_knots_are_line50s_path():
    """Re-timed, not re-shaped: the knots are line50's, gate for gate (the CMA-ES from line50 found nothing better)."""
    a = json.load(open(os.path.join(REPO, "flight_client", "pq1_knots_line_gollum.json")))["knots"]
    b = json.load(open(os.path.join(HERE, "line50.json")))["knots"]
    assert a == b


def test_the_plan_loads_as_preflight_loads_it_and_covers_the_race():
    """plan_localize re-planned on the new line with a rung-1 flight's attitude (--flown-state, --limits stack): 367
    stations to s 251.46 m against the race's 251.77 at the 2 m stop, every crossing's counter P(miss) at most 0.05
    (the worst 0.0097)."""
    import course_path
    import yaw_plan
    from aigp.registry import YAW_SOURCES
    import geo_tracker   # noqa: F401  (registers the sources)
    plan = yaw_plan.load(PLAN)
    assert plan.knots == "line_gollum" and len(plan._s) == 367 and plan._s[-1] == pytest.approx(251.46, abs=0.01)
    cls = YAW_SOURCES.get("plan_localize")
    assert os.path.basename(yaw_plan.plan_path(cls.plan_file, "line_gollum")) == os.path.basename(PLAN)
    path = course_path.CoursePath(np.array([0.0, 0.0, -1.35]), course_path.race_path("line_gollum"), stop_past_m=2.0)
    assert path.race_span() == pytest.approx(251.772, abs=0.01)
    cls(plan).validate(path, path.progress())
    miss = json.load(open(PLAN))["objective"]["counter_p_miss"]
    assert len(miss) == 23 and max(miss) == pytest.approx(0.0097, abs=0.002)
