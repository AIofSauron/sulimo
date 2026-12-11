"""yaw_plan: the course yaw trajectory and the two things that would break the course.

    python3 -m pytest flight_client/test_yaw_plan.py -q
    python3 flight_client/test_yaw_plan.py          # same checks, no pytest
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import camera_model   # noqa: E402
import map_fusion     # noqa: E402
import yaw_plan       # noqa: E402

PATH, GATES, ROWS, MISSED = yaw_plan.plan()
BY_LABEL = {g["label"]: g for g in GATES}
DT = yaw_plan.DS_M / yaw_plan.V_REF_MPS


def test_every_crossing_keeps_its_own_gate_in_frame():
    """CourseProgress advances `k` only on a fresh sighting of the gate it is
    approaching, closing to PASS_RANGE_M (course_progress.py:102-122). A plan that
    looked away there would stall the crossing counter for the rest of the course,
    which is exactly what Gollum's 0108-0116 did for other reasons."""
    assert not MISSED, f"{len(MISSED)} stations look away from the gate ahead: {MISSED[:8]}"


def test_the_plan_is_rate_feasible_with_margin():
    """The plan must be flyable by the tracker's yaw channel, and must leave it room
    to catch up after a disturbance rather than merely keep station.

    The bar is 20 % of `GeoGains.yaw_rate_max`, and the plan now sits exactly on it:
    36 deg/s is the rate at which the gate-5 turnaround completes (see PLAN_RATE_DPS),
    and the reachable rates either side are 32.4, which does not fix it, and 43.2,
    which leaves 1.8 deg/s.

    Measured cost of being on the bar, from `test_geo_tracker`'s closed-loop flight of
    this plan: the toy quad's worst nose lag behind the reference went 10.7 -> 11.1 deg,
    p95 5.0 -> 6.9. Worth knowing that the worst lag is bigger than HORIZ_MARGIN_DEG
    (10) and was already bigger at 30 deg/s -- that margin covers the TYPICAL lag, which
    is what p95 measures, not a worst-case excursion. test_geo_tracker bounds the lag at
    20 deg worst and 8 deg p95, both still met; nothing asserts it against
    HORIZ_MARGIN_DEG, and a plan that tripped that would show up as a gate the plan
    lists and the frame does not hold.
    """
    step = np.abs(np.diff([r["yaw_deg"] for r in ROWS]))
    worst = float(step.max()) / DT
    assert worst <= yaw_plan.PLAN_RATE_DPS + 1e-6, f"{worst:.1f} deg/s"
    assert worst <= 45.0 * 0.8 + 1e-6, f"{worst:.1f} deg/s leaves no margin under yaw_rate_max"


def test_the_listed_gates_really_are_in_frame():
    """Cross-check the score against plain geometry: at the chosen heading, every
    opening the plan calls visible must lie inside the camera's horizontal field
    with its whole ring, on the side of the axis it actually falls.

    The halves differ, so this must not be checked against IMG_W/2/FX: that is
    36.87 deg where the real edges are 37.12 left and 36.61 right, which is wider
    than the frame on the right and would pass a gate the camera cannot see.
    """
    left, right, _, _ = yaw_plan._fov_rad()
    for r in ROWS[::7]:
        p = np.asarray(r["p_ned"], float)
        for lab in r["visible"]:
            d = BY_LABEL[lab]["p"] - p
            bearing = math.degrees(math.atan2(d[1], d[0]))
            off = (bearing - r["yaw_deg"] + 180.0) % 360.0 - 180.0
            half_w = math.degrees(math.atan2(yaw_plan.RING_HALF_M, float(np.linalg.norm(d))))
            edge = math.degrees(right if off >= 0 else left) - half_w
            assert abs(off) < edge, (f"s {r['s']}: gate {lab} {off:+.1f} deg off, "
                                     f"{'right' if off >= 0 else 'left'} edge {edge:.1f}")


def test_the_vertical_field_is_not_treated_as_symmetric():
    """The principal point is not the image centre, so the camera sees further DOWN
    than UP -- 2.1 deg on Gollum. Measuring both halves off IMG_H/2 was optimistic
    upward by 1.16 deg and left four stations of the first 'never blind' plan
    (s 123.0, 185.5, 233.25, 252.25) blind in the real frame.

    Checks the asymmetry is modelled, then that every listed opening clears the
    real upper and lower edges with its whole ring.
    """
    _, _, up, down = yaw_plan._fov_rad()
    assert abs(up - down) > math.radians(0.5), (
        f"up {math.degrees(up):.2f} and down {math.degrees(down):.2f} are equal: "
        "the field is being measured off the image centre, not the principal point")
    m = math.radians(yaw_plan.VERT_MARGIN_DEG)
    for r in ROWS[::7]:
        p = np.asarray(r["p_ned"], float)
        for lab in r["visible"]:
            d = BY_LABEL[lab]["p"] - p
            rng = float(np.linalg.norm(d))
            elev = math.atan2(p[2] - BY_LABEL[lab]["p"][2], float(np.hypot(d[0], d[1])))
            elev -= camera_model.CAMERA_TILT_RAD
            half_v = math.atan2(yaw_plan.RING_HALF_M, rng)
            assert -(down - m - half_v) <= elev <= (up - m - half_v), (
                f"s {r['s']}: gate {lab} at {math.degrees(elev):+.1f} deg off the camera "
                f"axis, field {-math.degrees(down - m - half_v):+.1f} to "
                f"{math.degrees(up - m - half_v):+.1f}")


def test_the_course_is_never_blind():
    """BLIND_PENALTY's job. Some heading covers every station on this course, so a
    blind one is the solver preferring to coast rather than turn -- not geometry."""
    blind = [r for r in ROWS if not r["visible"]]
    assert not blind, (f"{len(blind)} of {len(ROWS)} stations see nothing, at s "
                       f"{[r['s'] for r in blind][:8]}")


def test_the_plan_spans_the_whole_path():
    assert ROWS[0]["s"] == 0.0
    assert ROWS[-1]["s"] >= PATH.s_end - 2 * yaw_plan.DS_M
    assert all(b["s"] > a["s"] for a, b in zip(ROWS, ROWS[1:]))


def test_yaw_is_unwrapped_so_it_can_be_interpolated():
    """Two laps means the nose turns through more than a full circle; a wrapped
    reference would interpolate the long way round between stations."""
    step = np.abs(np.diff([r["yaw_deg"] for r in ROWS]))
    assert step.max() < 180.0, "a wrap survived into the plan"


def test_sections_cover_the_plan_without_gaps():
    secs = yaw_plan.sections(ROWS)
    assert secs[0]["s0"] == ROWS[0]["s"] and secs[-1]["s1"] == ROWS[-1]["s"]
    for a, b in zip(secs, secs[1:]):
        assert abs(b["s0"] - a["s1"] - yaw_plan.DS_M) < 1e-6, (a["s1"], b["s0"])
        assert a["s1"] - a["s0"] >= yaw_plan.MIN_SECTION_M - 1e-9


# (test_the_plan_bakes_in_a_camera_and_says_so read the shipped pq1_yaw_plan.json; the
#  file is not in this repository -- `handoff` flew, docs/history/provenance.md -- so it went,
#  2026-09-24. --write's refusal below is the part of that contract the code still holds.)


def test_write_refuses_an_unnamed_drone():
    import subprocess
    p = subprocess.run([sys.executable, yaw_plan.__file__, "--write",
                        "--drone-name-file", os.path.join(HERE, "_no_such_home", ".drone_name")],
                       capture_output=True, text=True)
    assert p.returncode != 0, "writing a plan with no drone named must refuse"
    assert "no drone named" in p.stderr, p.stderr


# ---------------------------------------------------------------- occlusion ----
def test_a_gate_behind_another_gates_frame_is_hidden_and_through_its_opening_is_not():
    """Two gates on one axis, the far one 30 m behind the near one, seen from 6 m before
    the near one. At the near plane the far frame's +-1.05 m shrinks to +-0.175 m about
    0.833 x the viewpoint's offset. On the axis that is inside the OPENING (0.749): all
    of it seen. From 1.26 m off the axis it is 0.875-1.225 m, all of it inside the near
    gate's side frame (0.749-1.349): none of it seen."""
    gates = [dict(label="near", p=[6.0, 0.0, -1.394], axis=[1.0, 0.0, 0.0]),
             dict(label="far", p=[36.0, 0.0, -1.394], axis=[1.0, 0.0, 0.0])]
    on_axis = yaw_plan.ring_clear(np.array([0.0, 0.0, -1.394]), 1, gates)
    off_axis = yaw_plan.ring_clear(np.array([0.0, 1.26, -1.394]), 1, gates)
    assert on_axis == 1.0, f"through the opening the far gate is all in view, got {on_axis}"
    assert off_axis == 0.0, f"behind the side frame none of it is, got {off_axis}"
    assert yaw_plan.ring_clear(np.array([0.0, 1.6, -1.394]), 0, gates) == 1.0, "nothing is in front of the near gate"


def test_occlusion_is_off_unless_asked_for():
    """`plan` must stay the plan that was reviewed: gate_weights without the flag is unchanged."""
    gates = map_fusion.load_map()
    p = np.array([2.0, 1.0, -1.394])
    assert yaw_plan.gate_weights(p, gates) == yaw_plan.gate_weights(p, gates, occlusion=False)
    w0 = [w for _, _, w, _, _ in yaw_plan.gate_weights(p, gates)]
    w1 = [w for _, _, w, _, _ in yaw_plan.gate_weights(p, gates, occlusion=True)]
    assert all(b <= a + 1e-12 for a, b in zip(w0, w1)), "occlusion can only take weight away"


# (test_the_occlusion_plan_... read pq1_yaw_plan_occl.json against pq1_yaw_plan.json; neither
#  file is carried, 2026-09-24. The occlusion arithmetic is the two tests above.)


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