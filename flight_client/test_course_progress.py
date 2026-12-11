"""Course progress over a synthetic flight of the PQ1 course.

    python3 -m pytest flight_client/test_course_progress.py -q
    python3 flight_client/test_course_progress.py          # same checks, no pytest

The point of the harness is the loops: the path passes close to itself, so a
tracker that trusts the closest point jumps across as soon as position error
approaches a couple of metres. The worst such pair is measured in
test_course_path.test_nothing_close_lies_just_outside_the_projection_window --
2.40 m at 3.1 m of arc on the levelled gate-6 bypass, against 1.64 m at 6.71 m
on the split-S it replaced.

Flies the same CoursePath the board flies (2026-09-20; was pq1_path.PQ1Path,
deleted with the retired r1_controller it served).
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import course_path     # noqa: E402
import course_progress  # noqa: E402

HOVER_NED = (0.0, 0.0, -1.35)        # the board's hover point, autonomy.yaml hover_alt
PATH = course_path.CoursePath(HOVER_NED, course_path.race_path())
with open(os.path.join(HERE, "course_map_pq1.json")) as _f:
    GATES = json.load(_f)["gates"]


def fly(sigma_m=0.0, speed=3.0, dt=1.0 / 140.0, seed=0, bias_mps=0.0):
    """Walk the whole course at `speed`, with Gaussian position error and an
    optional drift ramp. Returns (tracker, worst |s_est - s_true|, s_history)."""
    rng = np.random.default_rng(seed)
    cp = course_progress.CourseProgress(PATH, GATES)
    s_true, t, worst, hist = 0.0, 0.0, 0.0, []
    while s_true < PATH.total_length - 0.5:
        s_true += speed * dt
        t += dt
        truth, tangent, _ = PATH.at(s_true)
        p = truth + rng.normal(0.0, sigma_m, 3) + bias_mps * t
        # The drone sees the opening it is approaching once it is close enough.
        if cp.k < cp.n_cross:
            o = cp.opening_of[cp.k]
            r = float(np.linalg.norm(truth - cp.pos_of_open[o]))
            if r <= course_progress.PASS_RANGE_M:
                cp.note_sighting(o, r, t)
        cp.advance(p, tangent * speed, dt, t)
        worst = max(worst, abs(cp.s - s_true))
        hist.append(cp.s)
    return cp, worst, np.array(hist)


def test_clean_flight_makes_every_crossing_in_order():
    cp, worst, _ = fly(sigma_m=0.0)
    assert cp.k == cp.n_cross == 23, f"reached crossing {cp.k} of {cp.n_cross}"
    assert worst < 2.0, f"worst arc-length error {worst:.2f} m"


def test_the_map_collapses_to_eleven_openings():
    cp = course_progress.CourseProgress(PATH, GATES)
    assert cp.n_open == 11 and cp.n_cross == 23
    # Each opening is flown twice, except opening 0 (start/finish) three times.
    counts = [cp.opening_of.count(o) for o in range(cp.n_open)]
    assert sorted(counts) == [2] * 10 + [3], counts


def test_progress_never_jumps_a_loop():
    """The bound is per-tick: nothing may advance faster than speed + slack."""
    # 3.0 passed on the PDF knots. On the survey knots (2026-09-22) sigma 3.0 with seed 1 stalls the
    # cursor at s 101.5 (worst error 135.77 m, k stuck at 10): the west loop's self-approach near
    # gate 9's bottom opening (1.99 m apart at 8.9 m of arc, test_course_path) is inside 3 m of
    # noise. 2.5 m passes on three seeds (worst 3.6-3.8 m); the flown estimate noise is 0.2-0.35 m.
    for sigma in (0.5, 1.0, 2.0, 2.5):
        _, worst, hist = fly(sigma_m=sigma, seed=1)
        step = np.diff(hist)
        cap = (3.0 + course_progress.V_SLACK_MPS) / 140.0 + course_progress.FWD_MARGIN_M
        big = step[step > cap + 1e-9]
        # Crossing anchors are allowed to pull progress forward; nothing else is.
        assert len(big) <= 23, f"sigma {sigma}: {len(big)} unbounded jumps"
        assert step.min() >= -course_progress.BACK_M - 1e-9, "progress ran backwards"
        assert worst < 8.0, f"sigma {sigma}: worst arc-length error {worst:.2f} m"


def test_crossings_advance_one_at_a_time():
    cp, _, _ = fly(sigma_m=1.0, seed=2)
    assert cp.k == cp.n_cross, f"only reached crossing {cp.k}"


def test_a_blind_run_stalls_the_cursor_and_reports_it():
    """No sightings at all: `s` must still advance (the controller needs a
    reference) but `k` must not, and the overshoot has to say so."""
    cp = course_progress.CourseProgress(PATH, GATES)
    dt, t = 1.0 / 140.0, 0.0
    for _ in range(4000):
        t += dt
        s = 3.0 * t
        p, tangent, _ = PATH.at(s)
        cp.advance(p, tangent * 3.0, dt, t)
    rec = cp.record(t, flying=True)
    assert cp.k == 0, "an unsighted gate must never be counted as crossed"
    assert rec["s_m"] > 20.0, "progress must keep moving for the controller"
    assert rec["overshoot_m"] > 10.0, "the stall has to be visible"
    assert rec["confidence"] == "dead_reckoned"


def test_opening_of_label_covers_every_map_label():
    """map_fusion labels a sighting with the map's lap_gate; the counter works in
    opening indices. Every label must map, and the two namings must agree."""
    cp = course_progress.CourseProgress(PATH, GATES)
    assert len(cp.opening_of_label) == cp.n_open == 11
    for k, lg in enumerate(cp.lap_gate_of):
        assert cp.opening_of_label[str(lg)] == cp.opening_of[k], (k, lg)
    # the labels are exactly the map's, as map_fusion.load_map spells them
    assert {str(g["lap_gate"]) for g in GATES} == set(cp.opening_of_label)


def test_the_tracker_feeds_the_counter_from_a_labelled_fix():
    """The board has a label and a range when a fix is accepted, nothing else.
    geo_tracker.note_sighting is the adapter, and it stamps with the tracker's own
    clock -- the one advance() and record() run on. Nothing fed this on the board
    before 2026-09-20, which is why `crossing` was 0 in every recorded flight."""
    import geo_tracker
    trk = geo_tracker.GeometricTracker(PATH, geo_tracker.GeoGains())
    o = trk.progress.opening_of_label["1"]
    assert trk.progress._r_sight[o] is None
    trk.note_sighting("1", 5.0)
    assert trk.progress._r_sight[o] == 5.0
    trk.note_sighting("1", 9.0)        # closest approach, not the latest range
    assert trk.progress._r_sight[o] == 5.0
    trk.note_sighting("1", 2.0)
    assert trk.progress._r_sight[o] == 2.0
    # junk must not reach the counter
    trk.note_sighting("1", float("nan"))
    trk.note_sighting("1", None)
    trk.note_sighting("no-such-gate", 1.0)
    assert trk.progress._r_sight[o] == 2.0


def test_a_fed_counter_crosses_where_a_blind_one_stalls():
    """The same flight, with and without the sightings the board now supplies."""
    blind = course_progress.CourseProgress(PATH, GATES)
    fed = course_progress.CourseProgress(PATH, GATES)
    dt, t = 1.0 / 140.0, 0.0
    for _ in range(9000):
        t += dt
        s = 3.0 * t
        if s >= PATH.total_length - 0.5:
            break
        p, tangent, _ = PATH.at(s)
        for cp in (blind, fed):
            if cp is fed and cp.k < cp.n_cross:
                o = cp.opening_of[cp.k]
                r = float(np.linalg.norm(p - cp.pos_of_open[o]))
                if r <= course_progress.PASS_RANGE_M:
                    cp.note_sighting(o, r, t)
            cp.advance(p, tangent * 3.0, dt, t)
    assert blind.k == 0, "unfed: no crossing may be counted"
    # Not "more than zero" -- the RIGHT number. The flight stops at s ~193 m of 283,
    # and every crossing station behind that point must be counted, and no other.
    behind = sum(1 for sc in fed.s_cross
                 if sc + course_progress.CROSS_MARGIN_M <= fed.s)
    assert fed.k == behind == 16, (
        f"counted {fed.k} crossings with {behind} stations behind s {fed.s:.1f} m")
    assert fed.record(t, flying=True)["confidence"] == "sighted"
    assert blind.record(t, flying=True)["confidence"] == "dead_reckoned"


def test_a_crossing_needs_all_three_conditions_and_the_plane_margin_is_exact():
    """The EXPECTED numbers, not "more than zero". _try_cross needs three things:
    the opening seen within PASS_RANGE_M, the drone PLANE_MARGIN_M past its plane,
    and progress CROSS_MARGIN_M past its station. Each is checked here on its own.

    The margin is not academic. Replaying run 0134 -- the furthest flight yet, s 79.5
    of an 81.5 m seven-gate stop -- gate 6 is seen at 3.96 m (bar 7.0) and the station
    is reached, but the run ends 0.47 m past the plane against a 0.50 m bar. It misses
    corroboration by three centimetres, so five crossings is the RIGHT answer for that
    flight, not six. A looser bar here would have counted a gate the drone had not
    cleared.
    """
    cp = course_progress.CourseProgress(PATH, GATES)
    o = cp.opening_of[0]
    axis, centre = cp.axis_of_open[o], cp.pos_of_open[o]
    station = cp.s_cross[0]

    def at(past_plane_m, sighted_m, s_over_station):
        c = course_progress.CourseProgress(PATH, GATES)
        if sighted_m is not None:
            c.note_sighting(o, sighted_m, 1.0)
        c.s = station + s_over_station          # place progress directly
        c._try_cross(centre + axis * past_plane_m, 1.0)
        return c.k

    m = course_progress.PLANE_MARGIN_M
    assert at(m - 0.03, 3.96, 1.0) == 0, "counted a gate 3 cm short of the plane margin (0134)"
    assert at(m + 0.01, 3.96, 1.0) == 1, "did not count a gate just past the plane margin"
    assert at(2.0, None, 1.0) == 0, "counted an opening that was never seen"
    assert at(2.0, course_progress.PASS_RANGE_M + 0.5, 1.0) == 0, "counted one seen only far away"
    assert at(2.0, 3.96, -1.0) == 0, "counted before the station was reached"
    assert at(2.0, 3.96, 1.0) == 1, "refused a crossing with all three conditions met"


def test_preflight_record_is_at_the_start_box():
    cp = course_progress.CourseProgress(PATH, GATES)
    rec = cp.record(0.0, flying=False)
    assert rec["s_m"] == 0.0 and rec["crossing"] == 0 and rec["lap"] == 0
    assert rec["confidence"] == "preflight" and not rec["finished"]


def test_finish_is_the_third_crossing_of_gate_one():
    cp, _, _ = fly(sigma_m=0.0)
    rec = cp.record(1e9, flying=True)
    assert rec["finished"] and rec["crossing"] == 23
    assert cp.opening_of[22] == cp.opening_of[0] == 0
    assert cp.lap_of[22] == 2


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
