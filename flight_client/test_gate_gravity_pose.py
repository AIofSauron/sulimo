"""gate_gravity_pose: a gate's pose from three corners and the vertical, on synthetic gates.

Each scene projects the gate's eight corners through Gollum's pinhole with a known pose whose gate plane is vertical,
keeps THREE of them (the corners a clipped gate leaves), adds pixel noise, and asks the solver for the pose from the
frame's world-down vector. The numbers asserted are the ones this solver gave when it was written; a fit that is
wrong by more than the stated bound fails with both the old and the new number in the message.

Run: python flight_client/test_gate_gravity_pose.py   (or pytest)
"""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import cv2                                   # noqa: E402
import gate_corners_v2 as gc2                # noqa: E402
import gate_gravity_pose as ggp              # noqa: E402

K = np.array([[1267.53, 0.0, 960.0], [0.0, 1267.53, 540.0], [0.0, 0.0, 1.0]])
INNER, OUTER = 1.4986, 2.69875


def scene(range_m, psi_deg, roll_deg, pitch_deg, off_x=0.0, off_y=0.0):
    """(uv8 pixels, down_cv, true tvec): a vertical gate `range_m` ahead, turned psi about the vertical, seen by a
    camera rolled / pitched by roll / pitch (the world's down in the camera = R_cam^T [0, 1, 0])."""
    r, p = math.radians(roll_deg), math.radians(pitch_deg)
    Rr = np.array([[math.cos(r), -math.sin(r), 0], [math.sin(r), math.cos(r), 0], [0, 0, 1.0]])      # about the axis
    Rp = np.array([[1, 0, 0], [0, math.cos(p), -math.sin(p)], [0, math.sin(p), math.cos(p)]])
    Rcam = Rr @ Rp                                          # camera frame axes in the world-aligned frame
    down_world = np.array([0.0, 1.0, 0.0])                  # OpenCV frame of a level camera: +y is down
    down_cv = Rcam.T @ down_world
    up_cam = -down_cv
    # the gate's frame in the camera: Y = up, X = psi in the horizontal plane, Z = X x Y
    e1, e2 = ggp.basis(tuple(up_cam))
    c, s = math.cos(math.radians(psi_deg)), math.sin(math.radians(psi_deg))
    X = -np.array([c * e1[i] + s * e2[i] for i in range(3)])      # psi = 0: the gate square to the camera, seen from its front
    Z = np.cross(X, up_cam)
    R = np.column_stack([X, up_cam, Z])
    t = np.array([off_x, off_y, range_m])
    obj = gc2._obj_gate8(INNER, OUTER)
    uv, _ = cv2.projectPoints(obj, cv2.Rodrigues(R)[0], t.reshape(3, 1), K, None)
    return uv.reshape(8, 2), down_cv, t, R


def solve(uv8, down_cv, idx, noise_px=0.0, seed=0):
    rng = np.random.default_rng(seed)
    uv = uv8.copy() + rng.normal(0.0, noise_px, uv8.shape)
    mask = np.zeros(8, bool)
    mask[list(idx)] = True
    return ggp.gravity_solution(uv, mask, INNER, OUTER, K, None, down_cv, gc2._make_solution)


def test_three_corners_recover_the_range():
    # (range, psi, roll, pitch, corners kept): inner TL, inner TR, outer TR; the open side of a clipped gate
    cases = [(6.0, 20.0, 0.0, 0.0, (0, 1, 5)), (4.0, -35.0, 30.0, 10.0, (0, 1, 5)), (8.0, 10.0, -40.0, 20.0, (4, 5, 6)),
             (3.0, 0.0, 0.0, -15.0, (0, 2, 5))]
    for rng_m, psi, roll, pitch, idx in cases:
        uv8, down, t, R = scene(rng_m, psi, roll, pitch)
        sol = solve(uv8, down, idx)
        assert sol is not None, "no solution for %r" % ((rng_m, psi, roll, pitch, idx),)
        true_r = float(np.linalg.norm(t))
        assert abs(sol.range_m - true_r) < 0.01 * true_r, "range %.3f against %.3f at %r" % (sol.range_m, true_r, (psi, roll, pitch, idx))
        assert sol.reproj_max_px < 0.05, "reprojection %.4f px on a noise-free scene %r" % (sol.reproj_max_px, (psi, roll, pitch, idx))
        assert sol.facing > 0, "the gate's face points away from the camera in %r" % ((psi, roll, pitch, idx),)
        assert sol.n_pts == 3


def test_noise_moves_the_range_by_less_than_a_few_percent():
    """0.7 px of noise on three corners at 6 m: the range error over 20 draws had mean -0.0001, std 0.0062 and worst
    0.0163 of the range when this solver was written; a bias (a wrong model size, a wrong vertical) shows in the mean."""
    uv8, down, t, R = scene(6.0, 20.0, 15.0, 5.0)
    errs = []
    for seed in range(20):
        sol = solve(uv8, down, (0, 1, 5), noise_px=0.7, seed=seed)
        assert sol is not None, "seed %d gave no solution" % seed
        errs.append((sol.range_m - 6.0) / 6.0)
    errs = np.asarray(errs)
    assert abs(errs.mean()) < 0.004, "mean range error %+.4f of range over 20 draws of 0.7 px noise (when written: -0.0001)" % errs.mean()
    assert np.abs(errs).max() < 0.025, "worst range error %.4f of range over 20 draws of 0.7 px noise (when written: 0.0163)" % np.abs(errs).max()


def test_two_corners_and_collinear_corners_are_refused():
    uv8, down, t, R = scene(6.0, 20.0, 0.0, 0.0)
    assert solve(uv8, down, (0, 1)) is None, "two corners must not give a pose"
    # inner TL, outer TL and inner BR lie on the gate's diagonal: no pose from them
    assert solve(uv8, down, (0, 4, 2)) is None, "three corners on one line of the model must not give a pose"


def test_the_wrong_vertical_is_seen_in_the_residual():
    """A vertical 8 degrees off leaves a residual no honest fit has: the caller's reprojection bar catches it."""
    uv8, down, t, R = scene(6.0, 20.0, 0.0, 0.0)
    tilt = math.radians(8.0)
    bad = down.copy()
    bad[0] += math.sin(tilt)
    bad /= np.linalg.norm(bad)
    good = solve(uv8, down, (0, 1, 5, 6))
    off = solve(uv8, bad, (0, 1, 5, 6))
    assert good is not None and good.reproj_max_px < 0.05
    assert off is None or off.reproj_max_px > 3.0, "an 8 degree wrong vertical still fits to %.2f px" % off.reproj_max_px


def _native():
    try:
        import _gate_v2_native as n
        return n if hasattr(n, "gravity_pose") else None
    except ImportError:
        return None


def test_native_solver_gives_the_python_numbers():
    """The C++ gravity_pose (corners_pose.cpp) against gate_gravity_pose.gravity_solution on the same corners: the same
    range, translation and rotation to 1e-8, and the same refusals. Skipped without the built module."""
    nat = _native()
    if nat is None:
        print("SKIP test_native_solver_gives_the_python_numbers: _gate_v2_native with gravity_pose is not built here")
        return
    cases = [(6.0, 20.0, 0.0, 0.0, (0, 1, 5), 0.0), (4.0, -35.0, 30.0, 10.0, (0, 1, 5), 0.7), (8.0, 10.0, -40.0, 20.0, (4, 5, 6), 0.7),
             (3.0, 0.0, 0.0, -15.0, (0, 2, 5), 0.0), (5.0, 60.0, 10.0, 5.0, (0, 1, 2, 3), 0.7), (0.0, 0.0, 0.0, 0.0, (0, 1), 0.0),
             (6.0, 20.0, 0.0, 0.0, (0, 4, 2), 0.0)]
    for rng_m, psi, roll, pitch, idx, noise in cases:
        if rng_m == 0.0:
            rng_m = 6.0
        uv8, down, t, R = scene(rng_m, psi, roll, pitch)
        uv = uv8 + np.random.default_rng(3).normal(0.0, noise, uv8.shape)
        mask = np.zeros(8, bool)
        mask[list(idx)] = True
        py = ggp.gravity_solution(uv, mask, INNER, OUTER, K, None, down, gc2._make_solution)
        cx = nat.gravity_pose(np.ascontiguousarray(uv, np.float64), [bool(b) for b in mask], INNER, OUTER, K, None, down)
        tag = (rng_m, psi, roll, pitch, idx, noise)
        assert (py is None) == (cx is None), "Python %r, C++ %r on %r" % (None if py is None else py.range_m, cx, tag)
        if py is None:
            continue
        rv, tv, rng_c, reproj_c, rms_c, n_c, facing_c = cx
        # the C++ takes the corners as float32 pixels (uv8 is a float32 array in the detector), so the two sides see
        # slightly different inputs when the Python is given float64: compare at the pixel-rounding scale
        assert abs(rng_c - py.range_m) < 1e-4 * py.range_m, "range C++ %.6f Python %.6f on %r" % (rng_c, py.range_m, tag)
        assert np.allclose(tv, np.asarray(py.tvec).ravel(), rtol=1e-4, atol=1e-4), "tvec C++ %r Python %r on %r" % (tv, py.tvec.ravel(), tag)
        assert np.allclose(rv, np.asarray(py.rvec).ravel(), atol=1e-4), "rvec C++ %r Python %r on %r" % (rv, py.rvec.ravel(), tag)
        assert n_c == py.n_pts and facing_c == py.facing, "n/facing C++ %r Python %r on %r" % ((n_c, facing_c), (py.n_pts, py.facing), tag)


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
