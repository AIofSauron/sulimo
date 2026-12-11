#!/usr/bin/env python3
"""The course path's construction in C++ (native/control/course_build.cpp) against
course_path.CoursePath and course_progress.CourseProgress: what the ROS guidance node builds at
COURSE entry, from the race path's tables in the configuration bundle.

    python3 -s flight_client/test_course_build_native.py

The approach segment is the same quintic evaluated in another basis (Hermite here, Bernstein in
scipy), so this is the design's second tolerance tier, not bit identity: every table within
1e-9 absolute of the Python's (positions in metres over a ~300 m path; the measured differences
are printed), the integer tables and the stop station's choice exact. Hover points near and far,
on and off the first leg's axis, each stop gate, every knot set in the checkout.

Linux / WSL with native/build.sh control; skips where it is not built.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

try:
    import numpy as np
    import _control_native as n
    if not hasattr(n, "build_course"):
        raise ImportError("_control_native has no build_course: rebuild (native/build.sh control)")
    import course_path
    SKIP = None
except ImportError as e:
    SKIP = str(e)
    if "pytest" in sys.modules:
        import pytest
        pytest.skip(f"native module not built: {SKIP}", allow_module_level=True)

TOL = 1e-9


def race_tables(race):
    return dict(pts=race.pts, T=race.T, dT=race.dT, s=[float(x) for x in race.s], s_knot=[float(x) for x in race.s_knot],
                length=float(race.length),
                knots=[dict(name=str(k["name"]), gate_id=int(k["gate_id"]) if "gate_id" in k else -1,
                            pos_ned=k.get("pos_ned", [0.0, 0.0, 0.0])) for k in race.knots])


def test_build():
    gates = json.load(open(os.path.join(HERE, "course_map_pq1.json")))["gates"]
    worst = {}
    n_cases = 0
    for knots, fname in course_path.KNOTS.items():
        if not os.path.exists(os.path.join(HERE, fname)):
            continue                    # a knot set this checkout does not carry
        race = course_path.race_path(knots)
        rt = race_tables(race)
        gate_names = [k["name"] for k in race.knots if "gate_id" in k]
        p1 = np.asarray(race.pts[0], float)
        hovers = [np.array([0.0, 0.0, -1.35]), np.array([0.3, -0.2, -0.6]), np.array([-2.0, 1.5, -2.0]),
                  p1 + np.array([-0.6, 0.1, 0.05]), p1 + np.array([-8.0, -3.0, 0.4])]
        for hover in hovers:
            for stop in (None, gate_names[0], gate_names[1], gate_names[-1]):
                for past in (2.0, 0.5):
                    py = course_path.CoursePath(hover, race, stop_past_m=past, stop_after_gate=stop)
                    pr = py.progress()
                    cc = n.build_course(rt, hover, past, stop or "", gates)
                    n_cases += 1
                    for k in ("pts", "T", "dT", "s", "kappa"):
                        a, b = np.asarray(getattr(py, k), float), np.asarray(cc[k], float)
                        assert a.shape == b.shape, (k, a.shape, b.shape)
                        d = float(np.abs(a - b).max())
                        worst[k] = max(worst.get(k, 0.0), d)
                        assert d <= TOL * max(1.0, float(np.abs(a).max())), (knots, hover, k, d)
                    for k in ("length", "s_end", "s_race0"):
                        d = abs(float(getattr(py, k)) - cc[k])
                        worst[k] = max(worst.get(k, 0.0), d)
                        assert d <= TOL, (k, d)
                    d = float(np.abs(np.asarray(pr.s_cross) - np.asarray(cc["s_cross"])).max())
                    worst["s_cross"] = max(worst.get("s_cross", 0.0), d)
                    assert d <= TOL
                    assert [int(x) for x in pr.lap_of] == cc["lap_of"] and [int(x) for x in pr.opening_of] == cc["opening_of"]
                    assert [str(x) for x in pr.lap_gate_of] == cc["label_of"]
                    assert np.array_equal(np.asarray(pr.pos_of_open, float), np.asarray(cc["pos_of_open"], float))
                    assert np.array_equal(np.asarray(pr.axis_of_open, float), np.asarray(cc["axis_of_open"], float))
    # the refusals: the hover point on the first knot, a stop gate that is not one
    race = course_path.race_path("nominal")
    for bad in (lambda: n.build_course(race_tables(race), race.pts[0], 2.0, "", gates),
                lambda: n.build_course(race_tables(race), [0.0, 0.0, -1.0], 2.0, "gate_99", gates)):
        try:
            bad()
            raise AssertionError("not refused")
        except ValueError:
            pass
    return n_cases, worst


def main():
    if SKIP:
        print("SKIP", SKIP)
        return 0
    try:
        n_cases, worst = test_build()
        print(f"PASS test_build ({n_cases} paths; the largest differences: "
              + ", ".join(f"{k} {v:.1e}" for k, v in worst.items()) + ")")
        return 0
    except AssertionError as e:
        print("FAIL test_build", str(e)[:1500])
        return 1


if __name__ == "__main__":
    sys.exit(main())
