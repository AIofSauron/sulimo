"""--course-progress resync (course_progress.Resync) against the flown `sequential` counter.

    python3 -m pytest -q flight_client/test_course_progress_resync.py

A synthetic flight of the PQ1 course at 3 m/s on the true path (test_course_progress.fly's), the
drone seeing every opening within PASS_RANGE_M (7 m) -- except crossings 3 and 4 (gates 4 and 5 of
lap 1), which it never sees on lap 1, as on the 50 deg racing line (rung 2, 2026-10-14: gates 4, 5, 7 and 9b
had no ranged fix inside 7 m). The flight ends at the course's end, past all 23 crossings:

    sequential   k stalls at 3 for all of lap 1, then counts lap 1's crossings 3..11 as lap 2 passes
                 those openings again: k = 12 at the end, a lap behind (the flown counter)
    resync       k = 23: 21 counted, 2 settled unseen (n_missed 2, missed [3, 4])

and at no tick does either count (or settle) a crossing whose station the TRUE arc length has not
passed. With pass_time_s 1.0 at 12 m/s a gate last seen 10 m out corroborates (12 m bar);
at 0 it does not (7 m). The C++ counter (native/control/control_core.cpp try_cross_resync) gives
the same k, s and n_missed at every tick.
"""
import json
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "onboard"))

import course_path      # noqa: E402
import course_progress  # noqa: E402

PATH = course_path.CoursePath((0.0, 0.0, -1.35), course_path.race_path())
with open(os.path.join(HERE, "course_map_pq1.json")) as _f:
    GATES = json.load(_f)["gates"]
UNSEEN = (3, 4)


def fly(cps, unseen=UNSEEN, speed=3.0, dt=1.0 / 140.0, check=None):
    """Fly every counter in `cps` along the path; each sees every opening within 7 m except
    those of the `unseen` crossings while they are the nearest crossing ahead."""
    s_true, t = 0.0, 0.0
    ref = cps[0]
    while s_true < PATH.total_length - 0.5:
        s_true += speed * dt
        t += dt
        p, tangent, _ = PATH.at(s_true)
        # the unseen crossings' openings are never seen on lap 1 (until the drone reaches lap 2's gate 1)
        hidden = {ref.opening_of[j] for j in unseen} if s_true < ref.s_cross[11] else set()
        for o in range(ref.n_open):
            r = float(np.linalg.norm(p - ref.pos_of_open[o]))
            if r > course_progress.PASS_RANGE_M or o in hidden:
                continue
            for cp in cps:
                cp.note_sighting(o, r, t)
        for cp in cps:
            cp.advance(p, tangent * speed, dt, t)
            # never a crossing ahead of the drone: every counted (or settled) station is behind the TRUE s
            assert all(ref.s_cross[j] <= s_true for j in range(cp.k)), \
                (cp.rule_name if hasattr(cp, "rule_name") else "native", cp.k, s_true)
        if check is not None:
            check(t)
    return t


def test_registry_and_construction():
    assert course_progress.PROGRESS_RULES.names() == ("resync", "sequential")
    with pytest.raises(ValueError, match="unknown course progress rule 'skip'"):
        course_progress.CourseProgress(PATH, GATES, rule="skip")
    with pytest.raises(ValueError, match="pass_time_s"):
        course_progress.CourseProgress(PATH, GATES, rule="sequential", pass_time_s=1.0)


def test_sequential_stalls_resync_settles_the_unseen():
    seq = course_progress.CourseProgress(PATH, GATES)
    rs = course_progress.CourseProgress(PATH, GATES, rule="resync")
    fly([seq, rs])
    # the flown counter waits at crossing 3 for all of lap 1, then counts lap 1's crossings 3..11 as lap 2
    # flies past those openings again: 12 at the end, a lap behind the drone
    assert seq.k == 12 and seq.n_missed == 0, f"sequential counted {seq.k} (expected 12: a lap behind)"
    assert rs.k == 23 and rs.n_missed == 2 and rs.missed == [3, 4], \
        f"resync: k {rs.k} (23), missed {rs.missed} ([3, 4])"
    assert rs.record(1e9, flying=True)["finished"]


def test_resync_is_sequential_when_every_gate_is_seen():
    seq = course_progress.CourseProgress(PATH, GATES)
    rs = course_progress.CourseProgress(PATH, GATES, rule="resync")
    ks = []
    fly([seq, rs], unseen=(), check=lambda t: ks.append((seq.k, rs.k, seq.s == rs.s)))
    assert seq.k == rs.k == 23 and rs.n_missed == 0
    # tick for tick the same count and the same s: resync differs only where k could not count
    bad = [i for i, (a, b, same_s) in enumerate(ks) if a != b or not same_s]
    assert not bad, f"{len(bad)} ticks differ, first at {bad[0]}: {ks[bad[0]]}"


def test_pass_time_widens_the_corroborating_range():
    def at(rule, pass_time_s, seen_m, v):
        c = course_progress.CourseProgress(PATH, GATES, rule=rule, pass_time_s=pass_time_s)
        o = c.opening_of[0]
        c.note_sighting(o, seen_m, 1.0)
        c.s = c.s_cross[0] + 1.0
        c.rule.try_cross(c, c.pos_of_open[o] + c.axis_of_open[o] * 2.0, 1.0, v)
        return c.k
    assert at("resync", 0.0, 10.0, 12.0) == 0, "a gate last seen 10 m out counted with the 7 m bar"
    assert at("resync", 1.0, 10.0, 12.0) == 1, "12 m/s x 1 s = 12 m: a 10 m sighting must corroborate"
    assert at("resync", 1.0, 12.5, 12.0) == 0, "a 12.5 m sighting counted against a 12 m bar"
    assert at("resync", 1.0, 6.9, 0.0) == 1, "hovering: the 7 m floor must still hold"


def test_cpp_counter_agrees_tick_for_tick():
    try:
        from seqlib.native_ctl import NativeGeometricTracker
        import geo_tracker
    except ImportError as e:
        pytest.skip("native control not built: %s" % e)
    for rule, unseen in (("resync", UNSEEN), ("sequential", UNSEEN), ("resync", ())):
        py = course_progress.CourseProgress(PATH, GATES, rule=rule)
        trk = NativeGeometricTracker(PATH, geo_tracker.GeoGains(),
                                     progress=course_progress.CourseProgress(PATH, GATES, rule=rule))
        nat = trk.progress
        diffs = []

        def check(t):
            if (py.k, py.s, py.n_missed) != (nat.k, nat.s, nat.n_missed):
                diffs.append((t, py.k, nat.k, py.s, nat.s, py.n_missed, nat.n_missed))
        fly([py, nat], unseen=unseen, check=check)
        assert not diffs, (rule, unseen, len(diffs), diffs[:3])
        assert nat.k == py.k == (23 if rule == "resync" or not unseen else 12)


def test_resync_needs_the_plane_python_and_cpp():
    """Progress 1 m past gate 1's station and the gate seen at 4 m: 0.2 m short of the plane margin is
    not a crossing, 0.2 m past it is -- the same in the C++ counter (placed through its writable s)."""
    def counters():
        py = course_progress.CourseProgress(PATH, GATES, rule="resync")
        out = [("python", py, lambda s: setattr(py, "s", s))]
        try:
            from seqlib.native_ctl import NativeGeometricTracker
            import geo_tracker
            trk = NativeGeometricTracker(PATH, geo_tracker.GeoGains(),
                                         progress=course_progress.CourseProgress(PATH, GATES, rule="resync"))
            out.append(("c++", trk.progress, lambda s: setattr(trk._c.progress, "s", s)))
        except ImportError:
            pass
        return out
    for past_m, want in ((course_progress.PLANE_MARGIN_M - 0.2, 0), (course_progress.PLANE_MARGIN_M + 0.2, 1)):
        for name, cp, set_s in counters():
            o = cp.opening_of[0]
            cp.note_sighting(o, 4.0, 1.0)
            set_s(cp.s_cross[0] + 1.0)
            cp.advance(cp.pos_of_open[o] + cp.axis_of_open[o] * past_m, np.zeros(3), 1e-3, 1.0)
            assert cp.k == want, (name, past_m, cp.k, want)
