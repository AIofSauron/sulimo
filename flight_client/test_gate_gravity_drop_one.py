"""gate_gravity_pose.drop_one_solution (DET_V3_GRAVITY_DROP_ONE): four corners, ONE of them wrong, and the vertical.

The scene is the one test_gate_gravity_pose.py uses: a gate seen through Gollum's pinhole with a vertical plane and a
known pose. Four corners are kept (the two lower ones of each square, what a gate clipped across its top leaves), one of
them is moved by a stated number of pixels, and the search must say which corner is the odd one out and give the pose
of the other three -- or refuse. The numbers asserted are the ones this search gave when it was written; a failure
prints the old and the new.

Run: python flight_client/test_gate_gravity_drop_one.py   (or pytest)
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import gate_corners_v2 as gc2                # noqa: E402
import gate_gravity_pose as ggp              # noqa: E402
from test_gate_gravity_pose import K, INNER, OUTER, scene    # noqa: E402

BAR, FACTOR = 2.5, 3.0
LOWER = (2, 3, 6, 7)                         # inner BR, inner BL, outer BR, outer BL


def search(uv8, down, idx=LOWER):
    mask = np.zeros(8, bool)
    mask[list(idx)] = True
    return ggp.drop_one_solution(uv8, mask, INNER, OUTER, K, None, down, gc2._make_solution, BAR, FACTOR)


def moved(uv8, k, dx, dy):
    uv = uv8.copy()
    uv[k] += (dx, dy)
    return uv


def test_one_wrong_corner_is_named_and_the_other_three_give_the_range():
    for rng_m, psi, roll, pitch, k, dx, dy in [(6.0, 20.0, 0.0, 0.0, 3, -90.0, 40.0), (4.0, -30.0, 10.0, 5.0, 7, 60.0, 0.0),
                                               (8.0, 10.0, -20.0, 10.0, 2, 0.0, -50.0), (5.0, 0.0, 0.0, 0.0, 6, 25.0, -25.0)]:
        uv8, down, t, R = scene(rng_m, psi, roll, pitch)
        sol, got, off, n_pass = search(moved(uv8, k, dx, dy), down)
        tag = (rng_m, psi, roll, pitch, k, dx, dy)
        assert sol is not None, "refused (n_pass %d, left out %d, %.1f px off) on %r" % (n_pass, got, off, tag)
        assert got == k and n_pass == 1, "left out corner %d (n_pass %d), the wrong one is %d, on %r" % (got, n_pass, k, tag)
        true_r = float(np.linalg.norm(t))
        assert abs(sol.range_m - true_r) < 0.01 * true_r, "range %.3f against %.3f on %r" % (sol.range_m, true_r, tag)
        assert abs(off - float(np.hypot(dx, dy))) < 0.5, "the wrong corner is %.1f px off, the search says %.1f" % (np.hypot(dx, dy), off)


def test_a_corner_moved_along_its_squares_diagonal_is_absorbed_and_refused():
    """Outer BR 35 px further down the diagonal of a front-on gate: the pose of the three corners that leave out inner BR
    absorbs it (a different range), so two subsets fit and none is the odd one out -- a refusal, not a wrong range."""
    uv8, down, t, R = scene(5.0, 0.0, 0.0, 0.0)
    sol, k, off, n_pass = search(moved(uv8, 6, 25.0, 25.0), down)
    assert sol is None and n_pass == 2, "expected a refusal with 2 subsets fitting, got n_pass %d, solution %r" % (n_pass, sol)


def test_four_good_corners_have_no_odd_one_out():
    uv8, down, t, R = scene(6.0, 20.0, 10.0, 5.0)
    sol, k, off, n_pass = search(uv8, down)
    assert sol is None and n_pass == 4, "four consistent corners: every one-fewer subset fits (4), got n_pass %d" % n_pass


def test_two_wrong_corners_are_refused():
    uv8, down, t, R = scene(6.0, 20.0, 0.0, 0.0)
    uv = moved(moved(uv8, 3, -90.0, 40.0), 6, 50.0, -30.0)
    sol, k, off, n_pass = search(uv, down)
    assert sol is None and n_pass == 0, "two bad corners leave no subset of three that agrees, got n_pass %d" % n_pass


def test_a_small_error_is_not_called_an_outlier():
    """Outer BR 6 px straight down: exactly one subset of three fits the 2.5 px bar (the one without it) but the corner is
    only 6.0 px from where that pose puts it, under FACTOR * BAR = 7.5, so it is not named an outlier: a refusal. At 8 px
    (the same direction) it is accepted."""
    uv8, down, t, R = scene(6.0, 20.0, 0.0, 0.0)
    sol, k, off, n_pass = search(moved(uv8, 6, 0.0, 6.0), down)
    assert sol is None and n_pass == 1 and 5.5 < off < 6.5, "6 px: expected a refusal with one fitting subset and the corner "         "6.0 px off, got n_pass %d, off %.2f, solution %r" % (n_pass, off, sol)
    sol, k, off, n_pass = search(moved(uv8, 6, 0.0, 8.0), down)
    assert sol is not None and k == 6 and 7.5 < off < 8.5, "8 px: expected corner 6 named, got k %d off %.2f n_pass %d" % (k, off, n_pass)


def test_three_corners_are_not_enough_to_search():
    uv8, down, t, R = scene(6.0, 20.0, 0.0, 0.0)
    sol, k, off, n_pass = search(uv8, down, idx=(2, 3, 6))
    assert sol is None and n_pass == 0, "three corners cannot lose one and keep three: n_pass %d" % n_pass


class _Obs:
    def __init__(self, bbox, trusted, gravity=False, area=1.0):
        import types
        self.bbox_used, self.range_trusted, self.area_px, self.method = bbox, trusted, area, "v2+test"
        self._v2_gc = types.SimpleNamespace(pose=types.SimpleNamespace(gravity=gravity), cand=None)


def test_a_gravity_pose_does_not_retire_the_bearing_row_of_its_blob():
    """0185 frame 2838: a stacked pair's merged blob goes out bearing-only (V1pV2 publishes it) and the lower gate inside
    it gets a gravity pose. `_v2_cap` rule 1 retires a bearing-only row on a blob that has a range-trusted one; for a
    GRAVITY pose it must not (containment against V1pV2), for any other pose it still does."""
    import types
    import gate_detector as gd
    for gravity, want in ((False, 1), (True, 2)):
        big = _Obs((808, 0, 960, 429), False, area=10.0)
        inner = _Obs((805, 155, 960, 429), True, gravity=gravity, area=5.0)
        out = gd.GateDetector._v2_cap(types.SimpleNamespace(), [big, inner])
        assert len(out) == want, "gravity=%s: %d rows published, expected %d (the bearing row %s)" % (
            gravity, len(out), want, "kept" if want == 2 else "retired by the ranged one")


def _native():
    try:
        import _gate_v2_native as n
        return n if hasattr(n, "gravity_drop_one") else None
    except ImportError:
        return None


def test_native_search_gives_the_python_numbers():
    """C++ gravity_drop_one (corners_pose.cpp) against drop_one_solution on the same corners: the same corner left out, the
    same range to 1e-4, and the same refusals. Skipped without the built module."""
    nat = _native()
    if nat is None:
        print("SKIP test_native_search_gives_the_python_numbers: _gate_v2_native with gravity_drop_one is not built here")
        return
    cases = [(6.0, 20.0, 0.0, 0.0, 3, -90.0, 40.0), (4.0, -30.0, 10.0, 5.0, 7, 60.0, 0.0), (8.0, 10.0, -20.0, 10.0, 2, 0.0, -50.0),
             (5.0, 0.0, 0.0, 0.0, 6, 4.0, 0.0), (5.0, 0.0, 0.0, 0.0, 6, 25.0, 25.0), (6.0, 20.0, 10.0, 5.0, -1, 0.0, 0.0), (6.0, 20.0, 0.0, 0.0, -2, 0.0, 0.0)]
    for rng_m, psi, roll, pitch, k, dx, dy in cases:
        uv8, down, t, R = scene(rng_m, psi, roll, pitch)
        if k >= 0:
            uv8 = moved(uv8, k, dx, dy)
        elif k == -2:
            uv8 = moved(moved(uv8, 3, -90.0, 40.0), 6, 50.0, -30.0)
        mask = np.zeros(8, bool)
        mask[list(LOWER)] = True
        py = ggp.drop_one_solution(uv8, mask, INNER, OUTER, K, None, down, gc2._make_solution, BAR, FACTOR)
        cx = nat.gravity_drop_one(np.ascontiguousarray(uv8, np.float64), [bool(b) for b in mask], INNER, OUTER, K, None, down, BAR, FACTOR)
        tag = (rng_m, psi, roll, pitch, k, dx, dy)
        sol, kp, offp, npass = py
        rv, tv, rng_c, reproj_c, n_c, facing_c, kc, offc, npass_c = cx
        assert npass == npass_c, "n_pass Python %d C++ %d on %r" % (npass, npass_c, tag)
        assert (sol is None) == (rv is None), "Python %r, C++ %r on %r" % (None if sol is None else sol.range_m, rv, tag)
        if sol is None:
            continue
        assert kp == kc, "left out Python %d C++ %d on %r" % (kp, kc, tag)
        assert abs(rng_c - sol.range_m) < 1e-4 * sol.range_m, "range C++ %.6f Python %.6f on %r" % (rng_c, sol.range_m, tag)
        assert abs(offc - offp) < 0.05, "off C++ %.3f Python %.3f on %r" % (offc, offp, tag)


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("PASS", name)
            except AssertionError as e:
                fails += 1
                print("FAIL", name, e)
    sys.exit(1 if fails else 0)
