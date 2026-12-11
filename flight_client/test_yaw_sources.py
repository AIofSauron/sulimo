"""The yaw hierarchy, and the two defects that flew backwards through gate 6.

    python3 -m pytest flight_client/test_yaw_sources.py -q

Runs 0120-0135 flew the levelled bypass with the `handoff` law. In 0134 the yaw
reference froze at s 59.4 m and held 285.2 deg (= -74.8) for the last 20.1 m and
11.7 s of the flight; the drone crossed gate 6 travelling +89.4 deg with its nose
at -74.4 deg, 163.8 deg out. Same shape in 0135. These are the regression tests.
"""
import math
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import course_path                              # noqa: E402
import geo_tracker                              # noqa: E402
from aigp.mathx import wrap_pi                  # noqa: E402
from aigp.registry import PROFILE_NAMES, SIM_PROFILE_NAMES, WALK_PROFILE_NAMES, YAW_NAMES, YAW_SOURCES  # noqa: E402
from aigp.traj import yaw as yawmod             # noqa: E402

HOVER_NED = (0.0, 0.0, -1.35)
PATH = course_path.CoursePath(HOVER_NED, course_path.race_path())


def tracker(mode, **gains):
    return geo_tracker.GeometricTracker(PATH, geo_tracker.GeoGains(yaw_mode=mode, **gains))


# --------------------------------------------------------------- registry ---
def test_declared_names_are_the_registered_ones():
    """aigp/names.py prints the DECLARED list so the shell can read it without
    numpy; the classes register against the same list. They must agree."""
    assert set(YAW_SOURCES.names()) == set(YAW_NAMES)


def test_an_unknown_mode_raises_at_construction():
    """Not on the first tick of COURSE with the drone hovering."""
    with pytest.raises(ValueError) as e:
        tracker("bogus")
    assert "bogus" in str(e.value) and "handoff" in str(e.value)


def test_plan_without_a_plan_refuses():
    trk = tracker("plan")
    with pytest.raises(ValueError):
        trk.yaw_source.validate(PATH, trk.progress)


# ------------------------------------------------------------- the latch ---
def test_a_large_swing_does_not_freeze_the_reference():
    """The COMPOSER cannot latch: a 150 deg step is walked, not pinned.

    Not the end-to-end regression test, and it should not be read as one --
    YawReference did not exist before this branch, and the latch lived in
    geo_tracker.step. A guard reintroduced around the composer's step() passes
    this. What catches that is the closed-loop pair below,
    test_the_nose_actually_follows_the_path_in_tangent_mode and
    test_next_gate_points_the_nose_at_the_next_opening: with the old guard put
    back, both fail (mean nose error 38 deg against a 15 deg bar) and this one
    does not.
    """
    ref = yawmod.YawReference(psi=0.0)
    target = math.radians(150.0)
    rate, dt = math.radians(45.0), 0.02
    for _ in range(400):
        ref.step(target, rate, dt)
    assert abs(wrap_pi(ref.psi - target)) < 1e-6, "the reference never arrived"


def test_hold_is_only_ever_a_source_saying_none():
    ref = yawmod.YawReference(psi=0.3)
    psi, d = ref.step(None, math.radians(45.0), 0.02)
    assert psi == 0.3 and d == 0.0
    # ...and it recovers the very next tick, which a latch would not
    psi, d = ref.step(1.0, math.radians(45.0), 0.02)
    assert d > 0.0


def test_a_vertical_tangent_holds_but_does_not_latch():
    """The guard's real job. TangentYaw says None where the tangent has no
    azimuth; the reference holds, and moves again as soon as one exists."""
    class UpPath:
        s_end = 10.0

        def at(self, s):
            return None, (np.array([0.0, 0.0, 1.0]) if s < 5.0
                          else np.array([1.0, 0.0, 0.0])), None

    src = yawmod.TangentYaw(horizon_m=0.0)
    up = UpPath()
    assert src.target(yawmod.YawCtx(up, 1.0, 1.0, np.zeros(3), None, None, 0.0, {})) is None
    assert src.target(yawmod.YawCtx(up, 6.0, 6.0, np.zeros(3), None, None, 0.0, {})) == 0.0


# ------------------------------------------------------------- handoff -----
def _handoff_ctx(trk, p, t, fix_t):
    return yawmod.YawCtx(path=PATH, s=0.0, closest=0.0, p=np.asarray(p, float),
                         progress=trk.progress, rec=None, t=t, fix_t=fix_t)


def test_handoff_needs_to_be_NEAR_the_plane_not_merely_past_it():
    """0134's defect. to_plane was a SIGNED along-axis distance, so the levelled
    bypass -- which swings east of gate 6's plane ~19 m of arc before reaching it
    -- satisfied `<= within_m` the whole way, and the nose was handed to gate 7
    while a 20 m loop still lay ahead."""
    trk = tracker("handoff")
    src = trk.yaw_source
    pr = trk.progress
    o = pr.opening_of[0]
    axis, centre = pr.axis_of_open[o], pr.pos_of_open[o]
    far_past = centre + axis * 8.0            # 8 m beyond the plane, signed -8
    assert abs(float((centre - far_past)[:2] @ axis[:2])) > src.within_m
    fix_t = {str(pr.lap_gate_of[0]): 0.0}
    y_far = src.target(_handoff_ctx(trk, far_past, 5.0, fix_t))   # seen, then quiet 5 s
    assert 0 not in src.handed_at, "handed off from 8 m away from the plane"
    # and the RETURNED BEARING must still be gate 0's -- setting the flag right and
    # then pointing at the wrong gate would pass a flag-only assertion
    want = math.atan2(*(pr.pos_of_open[o][:2] - far_past[:2])[::-1])
    assert abs(wrap_pi(y_far - want)) < 1e-9, "not pointing at the gate it has not passed"
    near = centre + axis * 0.5
    y_near = src.target(_handoff_ctx(trk, near, 5.0, fix_t))
    assert 0 in src.handed_at, "did not hand off when actually at the plane"
    nxt = pr.pos_of_open[pr.opening_of[1]]
    want2 = math.atan2(*(nxt[:2] - near[:2])[::-1])
    assert abs(wrap_pi(y_near - want2)) < 1e-9, "handed off but not onto the NEXT gate"


def test_a_handoff_releases_when_the_gate_is_seen_again():
    """`handed` was a one-way set: one dropped frame at the wrong moment sent the
    nose forward permanently, even if the gate came straight back."""
    trk = tracker("handoff")
    src, pr = trk.yaw_source, trk.progress
    lab = str(pr.lap_gate_of[0])
    at_plane = pr.pos_of_open[pr.opening_of[0]] + pr.axis_of_open[pr.opening_of[0]] * 0.2
    src.target(_handoff_ctx(trk, at_plane, 5.0, {lab: 0.0}))
    assert 0 in src.handed_at
    y = src.target(_handoff_ctx(trk, at_plane, 6.0, {lab: 5.5}))   # seen again
    assert 0 not in src.handed_at, "a fresh fix must take the nose back"
    back = pr.pos_of_open[pr.opening_of[0]]
    want = math.atan2(*(back[:2] - at_plane[:2])[::-1])
    assert abs(wrap_pi(y - want)) < 1e-9, "released the flag but kept pointing forward"


def test_handoff_slews_at_its_own_rate():
    # 20 until 991ca50b, 60 for an hour that evening, 45 since 373c56f (2026-09-20 pm); this assert
    # was left at 20 for a while and failed on oop-refactor -- it follows the default now
    assert tracker("handoff").yaw_source.rate_max == pytest.approx(math.radians(45.0))
    assert tracker("tangent").yaw_source.rate_max is None


def test_the_feed_forward_is_the_sources_and_the_board_reads_it():
    """A reference slewing on kyaw alone trails by rate/kyaw, so every law that turns the nose
    fast carries the feed-forward ON ITS CLASS: a list of names in start_sequence left
    plan_occl without it the moment it was registered."""
    ff = {n: YAW_SOURCES.get(n).feed_forward for n in YAW_NAMES}
    assert ff == {"handoff": 1.0, "plan": 1.0, "plan_occl": 1.0, "plan_stack": 1.0, "plan_stack_back9t": 1.0, "plan_stack_back_all": 1.0, "plan_localize": 1.0, "tangent": 0.0,
                  "next_gate": 0.0}, ff
    src = open(os.path.join(os.path.dirname(__file__), "..", "onboard", "start_sequence.py"),
               encoding="utf-8").read()
    assert "k_yaw_ff=YAW_SOURCES.get(a.course_yaw).feed_forward" in src
    assert 'a.course_yaw in ("plan", "handoff")' not in src


# ----------------------------------------------------------- honest log ----
def test_yaw_ref_is_published_wrapped():
    """0134's course.csv carried the raw unwrapped accumulator: yaw_ref 285.2
    where the heading was -74.8. A frozen reference read as a plausible number,
    which is why nobody caught it for sixteen flights."""
    ref = yawmod.YawReference(psi=0.0)
    for _ in range(2000):
        ref.step(ref.psi + 1.0, math.radians(45.0), 0.02)
    assert ref.psi > 4.0, "the accumulator must stay unwrapped (the rate is its derivative)"
    assert -math.pi <= ref.yaw_ref < math.pi, "but what is published is a heading"


def test_the_tracker_publishes_a_heading():
    trk = tracker("tangent")
    trk.reset(PATH.at(0.0)[0], 3.0)
    out = trk.step(0.02, PATH.at(0.0)[0], np.zeros(3), 0.0, 0.0, 3.0, np.zeros(3))
    assert -math.pi <= out["yaw_ref"] < math.pi


def test_the_nose_actually_follows_the_path_in_tangent_mode():
    """The EXPECTED behaviour, not "unchanged from before" -- before was wrong.

    `tangent` asks the nose to point along the path a horizon ahead. The old
    follow guard froze the reference whenever the target swung more than 100 deg
    away, which is precisely where the path turns most, and the freeze was
    permanent. Measured over the whole two-lap course (2026-09-20):

        old law   mean error 35.25 deg, p90 173.20, longest freeze 29.06 s
        this law  mean error  3.92 deg, p90   0.12, longest freeze  0.08 s

    A p90 of 173 deg means the nose pointed backwards along its own path for
    more than a tenth of the flight. The bars below are set well clear of the
    new numbers and far under the old ones, so this fails loudly if the guard
    ever comes back.
    """
    trk = tracker("tangent", cruise=1.8)
    p0, _, _ = PATH.at(0.0)
    trk.reset(p0, 0.0)
    dt, p, v, yaw = 0.02, np.asarray(p0, float).copy(), np.zeros(3), 0.0
    errs, worst_frozen, held, prev = [], 0.0, 0.0, None
    for _ in range(7000):
        out = trk.step(dt, p, v, 0.0, 0.0, yaw, np.zeros(3))
        p = np.asarray(out["x_d"], float).copy()
        v = np.asarray(out["v_d"], float).copy()
        yaw = float(wrap_pi(out["yaw_ref"]))
        _, T, _ = PATH.at(min(out["s"] + 3.0, PATH.s_end))
        if math.hypot(T[0], T[1]) > 0.01:
            errs.append(abs(math.degrees(wrap_pi(yaw - math.atan2(T[1], T[0])))))
        if prev is not None:
            held = held + dt if abs(wrap_pi(yaw - prev)) < 1e-12 else 0.0
            worst_frozen = max(worst_frozen, held)
        prev = yaw
        if out["done"]:
            break
    e = np.array(errs)
    assert len(e) > 5000, f"the flight did not run: {len(e)} ticks"
    assert e.mean() < 10.0, f"mean nose-vs-tangent error {e.mean():.2f} deg (old law: 35.25)"
    assert np.percentile(e, 90) < 30.0, (
        f"p90 nose-vs-tangent error {np.percentile(e, 90):.2f} deg (old law: 173.20 -- "
        f"the nose pointed backwards along the path for a tenth of the flight)")
    assert worst_frozen < 2.0, (
        f"the yaw reference froze for {worst_frozen:.2f} s (old law: 29.06)")


def test_next_gate_points_the_nose_at_the_next_opening():
    """The one mode with no coverage at all before 2026-09-20. It is not what we
    fly, but it is selectable, and an unexercised selectable mode is how the
    handoff defect lived through sixteen flights.

    Measured over the two-lap course: mean 5.72 deg, p90 0.94 deg off the bearing
    to the next opening while outside yaw_gate_release_m, 20 of 23 crossings
    counted. The max is a transient -- at the bypass reversal the target flips and
    the reference slews at yaw_rate_max, so it is behind for a few seconds by
    design -- which is why this bounds the mean and the p90, not the max.
    """
    trk = tracker("next_gate", cruise=1.8)
    pr = trk.progress
    p0, _, _ = PATH.at(0.0)
    trk.reset(p0, 0.0)
    dt, p, v, yaw = 0.02, np.asarray(p0, float).copy(), np.zeros(3), 0.0
    errs = []
    for _ in range(7000):
        if pr.k < pr.n_cross:                      # feed it, so `rec` has an opening
            o = pr.opening_of[pr.k]
            r = float(np.linalg.norm(p - pr.pos_of_open[o]))
            if r <= 7.0:
                pr.note_sighting(o, r, trk.t)
        out = trk.step(dt, p, v, 0.0, 0.0, yaw, np.zeros(3))
        p = np.asarray(out["x_d"], float).copy()
        v = np.asarray(out["v_d"], float).copy()
        yaw = float(wrap_pi(out["yaw_ref"]))
        rec = pr.record(trk.t, flying=True)
        if not rec["finished"]:
            d = pr.pos_of_open[rec["opening"]][:2] - p[:2]
            if float(np.hypot(d[0], d[1])) > 2.0:
                errs.append(abs(math.degrees(wrap_pi(yaw - math.atan2(d[1], d[0])))))
        if out["done"]:
            break
    e = np.array(errs)
    assert len(e) > 3000, f"the flight did not run: {len(e)} samples"
    assert pr.k >= 18, f"only {pr.k} of {pr.n_cross} crossings counted"
    assert e.mean() < 15.0, f"mean nose-vs-next-opening {e.mean():.2f} deg"
    assert np.percentile(e, 90) < 30.0, f"p90 {np.percentile(e, 90):.2f} deg"


def test_no_hardcoded_yaw_list_survives_outside_the_registry():
    """The 0120-0135 trap: the launcher's loader refused `plan` while the board
    accepted it, so the yaml could not ask for the law that had just merged.
    The parser (onboard/seqlib/args.py) reads aigp.registry.YAW_NAMES and may not carry its
    own list. The launcher ./run was held to the same rule here until it was removed (2026-12-08).
    """
    repo = os.path.dirname(HERE)
    literal = '("tangent", "next_gate", "handoff", "plan")'
    args = os.path.join(repo, "onboard", "seqlib", "args.py")
    text = open(args, encoding="utf-8", errors="replace").read()
    assert "YAW_NAMES" in text, "onboard/seqlib/args.py does not read the registry"
    # the only literal left is the import-failure fallback
    assert text.count(literal) <= 1, "onboard/seqlib/args.py still carries a hardcoded yaw list"


def test_every_declared_profile_has_its_file():
    """Every profile name the registry declares has a runs/<name>.yaml, and runs/ holds no other."""
    repo = os.path.dirname(HERE)
    on_disk = sorted(f[:-5] for f in os.listdir(os.path.join(repo, "runs")) if f.endswith(".yaml"))
    declared = sorted(PROFILE_NAMES + SIM_PROFILE_NAMES + WALK_PROFILE_NAMES)
    assert on_disk == declared, f"runs/ holds {on_disk}, the registry declares {declared}"
