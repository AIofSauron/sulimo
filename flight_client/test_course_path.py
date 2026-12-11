"""CoursePath: the approach quintic joined to the race spline, one arc length.

    python3 -m pytest flight_client/test_course_path.py -q
    python3 flight_client/test_course_path.py          # same checks, no pytest

These are the course-level guards that used to live in test_pq1_path.py, moved
here when pq1_path.PQ1Path was deleted (it was a third copy of the spline facade,
serving only the retired r1_controller). The checks that tested the *adapter
surface* went with it; the ones that test the *course* are here. The remaining
CoursePath construction checks (race path has no spawn/hover knot, the race
tables do not depend on the hover point, the G2 join, a hintless projection is
refused) are in onboard/test_geo_tracker.py.
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import course_path   # noqa: E402

LAP_M = 132.104                      # the survey knots (2026-09-22): s(gate_11) - s(gate_0) = 132.110, s(gate_22) -
                                     # s(gate_11) = 132.098. The PDF knots' lap was 136.44 (the levelled bypass, 2026-09-19)
HOVER_NED = (0.0, 0.0, -1.35)        # the board's hover point, autonomy.yaml hover_alt

PATH = course_path.CoursePath(HOVER_NED, course_path.race_path())
with open(os.path.join(HERE, "course_map_pq1.json")) as _f:
    GATES = json.load(_f)["gates"]


def test_every_crossing_has_a_station():
    ids = sorted(PATH._s_of_gate_id)
    assert ids == list(range(len(GATES)))
    s = [PATH.s_of_crossing(k) for k in ids]
    assert all(b > a for a, b in zip(s, s[1:])), "stations must increase"


def test_knots_agree_with_the_map():
    """A knots/map divergence is a silent wrong-course bug; catch it here."""
    for g in GATES:
        knot = PATH._baked_positions[g["gate_id"]]
        assert np.allclose(knot, g["opening_centre_ned"], atol=1e-6), g["gate_id"]


def test_lap_copies_are_one_lap_apart():
    by_pos = {}
    for g in GATES:
        by_pos.setdefault(tuple(np.round(g["opening_centre_ned"], 3)),
                          []).append(g["gate_id"])
    assert len(by_pos) == 11, "23 crossings must collapse to 11 openings"
    for ids in by_pos.values():
        s = [PATH.s_of_crossing(k) for k in ids]
        for a, b in zip(s, s[1:]):
            assert abs((b - a) - LAP_M) < 0.1, ids


def test_find_closest_s_separates_the_laps():
    """The same world point, hinted at either lap, must resolve to that lap.
    This is what replaces pq1_path's global project_s: CoursePath.project
    refuses a hintless call outright (onboard/test_geo_tracker.py)."""
    p = PATH._baked_positions[0]
    for k in (0, 11, 22):
        s = PATH.s_of_crossing(k)
        assert abs(PATH.find_closest_s(p, s) - s) < 0.5, k


def test_nothing_close_lies_just_outside_the_projection_window():
    """find_closest_s searches +/- its window in arc length from a hint. What makes
    that safe is that no *other* stretch of the path comes spatially close just
    outside the window, where position error could carry the projection across.

    Measured on the race path, which is what CoursePath and CourseProgress fly:
    worst 2.40 m at 3.1 m of arc. Before the level gate-6 bypass (2026-09-19) the
    via-descent loop passed 1.64 m from itself across 6.71 m of arc and was the pair
    that set the 3 m window. The level bypass does cross itself in plan view west of
    gate 6 -- altitude is what the split-S was buying -- but 22 m apart in arc, which
    a hinted window never reaches.
    """
    p = course_path.race_path()
    window = course_path.CoursePath.find_closest_s.__defaults__[-1]
    pts, ss = p.pts[::4], p.s[::4]
    d = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
    ds = np.abs(ss[:, None] - ss[None, :])
    # just outside the window, never the lap wrap. 3x the window until 2026-09-22; the survey
    # knots bring the west loop's approach to gate 9's bottom opening within 1.99 m of the path
    # 8.9 m of arc earlier (s 97.0 <-> 105.9), which no 3 m hinted window reaches but the 3x
    # band did. 2x = 6 m is still twice the window; that pair now stands as the measured margin.
    band = (ds > window) & (ds <= 2.0 * window)
    m = np.where(band, d, np.inf)
    i, j = np.unravel_index(int(np.argmin(m)), m.shape)
    assert m[i, j] > 2.0, (
        f"{m[i, j]:.2f} m at {abs(ss[i] - ss[j]):.2f} m of arc (s {ss[i]:.1f} <-> "
        f"{ss[j]:.1f}): the {window} m window can jump it -- re-derive the window")


def test_path_surface_is_finite_and_continuous():
    s = np.linspace(0.0, PATH.total_length, 2000)
    pos = np.array([PATH.at(x)[0] for x in s])
    tan = np.array([PATH.unit_tangent(x) for x in s])
    assert np.isfinite(pos).all() and np.isfinite(tan).all()
    assert np.abs(np.linalg.norm(tan, axis=1) - 1.0).max() < 1e-9
    step = np.linalg.norm(np.diff(pos, axis=0), axis=1)
    assert step.max() < 3.0 * np.median(step), "position jumps between samples"
    for x in s[::37]:
        kap = PATH.kappa_max(x, min(x + 5.0, PATH.total_length))
        assert np.isfinite(kap) and kap >= 0.0


def test_project_clamps_a_hint_past_the_end():
    """A hint past the end left the search slice empty and argmin raised."""
    assert np.isfinite(PATH.find_closest_s(np.zeros(3), 1e6))


def test_the_stop_point_matches_what_flew():
    """An INDEPENDENT oracle: f5b1db3's arithmetic, written out, not a restatement
    of stop_at()'s body.

    That distinction caught a real change. The board built the path with the
    constructor's DEFAULT margin and only then clamped to the named gate:

        cp   = CoursePath(hover, race)                       # stop_past_m 2.0
        s_end = min(cp.s_end, cp.s_gate[name] + a.course_stop_past_m)

    so the margin past the LAST knot was always 2.0 however --course-stop-past-m was
    set, while a --gates N run used it. Folding them into one number moved the
    full-course stop from 282.2755 to 283.2755 -- the very end of the 3 m run-out,
    no margin left for the deceleration profile. The course profile sets
    course_stop_past_m 3 (runs/course.yaml; it was gate_hover.sh's --past-m 3
    default until 2026-09-20), so every full-course run would have taken it.
    Hence run_out_m, separate.
    """
    race = course_path.race_path()
    RUN_OUT = 2.0                      # f5b1db3's CoursePath default, what flew
    for gate in [None] + [f"gate_{i}" for i in range(23)]:
        for past in (2.0, 3.0):
            cp = course_path.CoursePath(HOVER_NED, race, stop_past_m=past,
                                        stop_after_gate=gate)
            want = min(cp.length, float(cp.s_knot[len(race.knots) - 1]) + RUN_OUT)
            if gate:
                want = min(want, cp.s_gate[gate] + past)
            assert abs(cp.s_end - want) < 1e-12, (gate, past, cp.s_end, want)
    # the specific number the change would have moved
    full = course_path.CoursePath(HOVER_NED, race, stop_past_m=3.0)
    # 282.2755 on the PDF knots; the survey knots (2026-09-22) end 8.66 m sooner
    assert abs(full.s_end - 273.6143) < 1e-3, f"full-course stop moved to {full.s_end:.4f} (survey 273.6143, PDF 282.2755)"
    assert full.s_end < full.length - 0.5, "the stop must leave run-out for the decel profile"


def test_race_span_follows_the_paths_own_stop():
    """The yaw-plan span check ran on a race-relative span of its own, computed
    BEFORE enter_course shortened the path, so it was always the looser of the two.
    race_span() must answer for the path as actually built."""
    race = course_path.race_path()
    full = course_path.CoursePath(HOVER_NED, race, stop_past_m=3.0)
    six = course_path.CoursePath(HOVER_NED, race, stop_past_m=3.0, stop_after_gate="gate_6")
    assert six.race_span() < full.race_span()
    assert abs(six.race_span() - (six.s_end - six.s_race0)) < 1e-12
    # an explicit None still means "no gate", which is why the default is a sentinel
    assert abs(six.race_span(None) - full.race_span()) < 1e-12


def test_an_unknown_stop_gate_is_refused_at_construction():
    race = course_path.race_path()
    try:
        course_path.CoursePath(HOVER_NED, race, stop_after_gate="gate_99")
    except ValueError as e:
        assert "gate_99" in str(e)
    else:
        raise AssertionError("an unknown stop gate must raise")


# (--course-knots straight and its pq1_knots_straight.json are not in this repository:
#  docs/history/provenance.md, 'Data files not read on a handoff course run'. The run-in test
#  that compared the two splines went with it, 2026-09-24.)


def test_an_unknown_knots_name_is_refused():
    try:
        course_path.race_path("straigth")
    except ValueError as e:
        assert "straigth" in str(e) and "nominal" in str(e)
    else:
        raise AssertionError("an unknown knots name must raise")


if __name__ == "__main__":
    fails = []
    for name, fn in sorted(globals().items()):
        if not name.startswith("test_"):
            continue
        try:
            fn()
            print(f"PASS  {name}")
        except AssertionError as e:
            fails.append(name)
            print(f"FAIL  {name}: {e}")
    print()
    if fails:
        print("FAILURES:", ", ".join(fails))
        sys.exit(1)
    print("ALL PASS")