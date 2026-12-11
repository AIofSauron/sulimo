"""--gate-upright (gate_upright.py): the detector's "the gate stands upright" test, levelled.

    python3 -m pytest -q flight_client/test_gate_upright.py

The numbers below are the geometry, worked by hand:

* level (roll = pitch = 0) the world's down in the body is (0, 0, 1) EXACTLY, so `level` reads the
  body test's own number, bit for bit, for any normal;
* a gate seen dead ahead from a body pitched 40 deg nose-down has its normal at sin 40 = 0.643 off
  the body's horizontal -- the flown test refuses it (bar 0.45) -- and at 0 off the world's;
* with the 25 deg up mount and the body level, the flown CAMERA-frame test reads sin 25 = 0.423 for a
  gate dead ahead (0.027 under the bar), the levelled one 0;
* a gate rendered as an upright gate looks from a body pitched -30 deg (its normal 30 deg off the
  optical axis toward image-down) is NOT trusted by the flown v2 corner stage (|n_cv.y| 0.500) and IS
  by the levelled one (0.00x), in the Python reference and the C++ alike, with the same reasons.
"""
import math
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import params   # noqa: E402
# the C++ core's CPU budget off (tools/replay/run.py BUDGETS_OFF): a 30 ms budget spent on a loaded
# machine skips the candidate and the comparison would be of the budget, not the test
params.override({"DET_V2_BUDGET_MS": 0.0}, "test_gate_upright: budgets off")
import gate_upright as gu   # noqa: E402


def _rot_level(roll, pitch):
    cr, sr, cp, sp = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    return ry @ rx


def test_registry_and_unknown_name():
    assert gu.GATE_UPRIGHT.names() == ("body", "level")
    assert gu.build("body").upright(0.3, -0.7, 0.4) is None          # the flown test ignores the attitude
    with pytest.raises(ValueError, match="unknown gate upright test 'levelled'"):
        gu.build("levelled")


def test_level_attitude_is_the_body_test_bit_for_bit():
    up = gu.build("level").upright(0.0, 0.0, math.radians(-2.2))
    assert up.down_body == (-0.0, 0.0, 1.0) or up.down_body == (0.0, 0.0, 1.0)
    rng = np.random.default_rng(7)
    for _ in range(2000):
        n = rng.normal(size=3)
        n /= np.linalg.norm(n)
        assert gu.tilt_body(n, up) == gu.tilt_body(n, None) == abs(float(n[2]))


def test_down_is_rot_level_third_row():
    for roll, pitch in ((0.3, -0.7), (-0.9, 0.2), (0.0, -0.87)):
        up = gu.Upright.from_rp(roll, pitch, 0.0)
        assert np.allclose(up.down_body, _rot_level(roll, pitch)[2], atol=1e-15)


def test_pitched_40_nose_down_gate_dead_ahead():
    pitch = math.radians(-40.0)                 # FRD/NED: nose-down is negative
    # the gate's normal, horizontal in the world, toward the drone (-north), in the body
    R = _rot_level(0.0, pitch)                  # body -> world (yaw 0)
    n_b = R.T @ np.array([-1.0, 0.0, 0.0])
    up = gu.build("level").upright(0.0, pitch, 0.0)
    assert abs(gu.tilt_body(n_b, None) - math.sin(math.radians(40.0))) < 1e-12     # 0.643: refused as flown
    assert gu.tilt_body(n_b, None) > 0.45
    assert gu.tilt_body(n_b, up) < 1e-12                                            # 0: upright in the world
    # 50 deg of bank on top of it: still upright in the world (0), and the body's own z now reads
    # sin 40 cos 50 = 0.413 -- the bank spreads the tilt into the body's y, so this one passes as flown
    R2 = _rot_level(math.radians(50.0), pitch)
    n_b2 = R2.T @ np.array([-1.0, 0.0, 0.0])
    up2 = gu.Upright.from_rp(math.radians(50.0), pitch, 0.0)
    assert gu.tilt_body(n_b2, up2) < 1e-12
    assert abs(gu.tilt_body(n_b2, None) - math.sin(math.radians(40.0)) * math.cos(math.radians(50.0))) < 1e-12


def test_camera_frame_test_with_the_25_deg_mount():
    tilt = math.radians(25.0)
    up = gu.Upright.from_rp(0.0, 0.0, tilt)
    # a gate dead ahead, normal toward the drone, in the body; into the OpenCV camera (right, down, fwd)
    n_b = np.array([-1.0, 0.0, 0.0])
    ct, st = math.cos(tilt), math.sin(tilt)
    cam = np.array([ct * n_b[0] - st * n_b[2], n_b[1], st * n_b[0] + ct * n_b[2]])   # inverse of _camera_to_body
    n_cv = np.array([cam[1], cam[2], cam[0]])
    assert abs(gu.tilt_cv(n_cv, None) - math.sin(tilt)) < 1e-12          # 0.4226, the flown number
    assert gu.tilt_cv(n_cv, up) < 1e-12


# ------------------------------------------------- the v2 corner stage, Python and C++ --
def _v2_scene(a_deg, Z=7.0):
    """test_gate_corners_v2's renderer: the gate Z m down the optical axis, its plane turned a_deg
    about its own horizontal axis -- an upright gate seen from a body pitched -a_deg (camera tilt 0)."""
    import test_gate_corners_v2 as T
    if T._why is not None:
        pytest.skip(T._why)
    R = T._rx(math.radians(a_deg)) @ T._R0
    t = np.array([0.0, 0.0, float(Z)])
    return T, T.render(R, t)


def test_v2_corner_stage_python_reference():
    T, img = _v2_scene(30.0)
    import gate_corners_v2 as gc
    cand = T.build_candidate(img)
    flown = gc.extract_corners(img, cand, T.K, T.DIST)
    lev = gc.extract_corners(img, cand, T.K, T.DIST, upright=gu.Upright.from_rp(0.0, math.radians(-30.0), 0.0))
    wrong = gc.extract_corners(img, cand, T.K, T.DIST, upright=gu.Upright.from_rp(0.0, math.radians(30.0), 0.0))
    assert flown.pose is not None and abs(abs(float(flown.pose.normal_cam[1])) - 0.5) < 0.02, flown.reasons
    assert not flown.pose_trusted and any("|normal_cam.y| 0.5" in r for r in flown.reasons), flown.reasons
    assert lev.pose_trusted, lev.reasons
    # the wrong sign of pitch puts the normal 60 deg off the vertical plane: sin 60 = 0.866
    assert not wrong.pose_trusted and any("|normal_cam.down| 0.8" in r for r in wrong.reasons), wrong.reasons


def test_v2_corner_stage_cpp_agrees():
    T, img = _v2_scene(30.0)
    pytest.importorskip("_gate_v2_native")
    pytest.importorskip("gate_segment_v2")
    import gate_corners_v2 as gc
    import gate_v2_native as v2n
    py_det = v2n._PY.get("detect_gates_v2", gc.detect_gates_v2)
    core = v2n.core(K=T.K, dist=T.DIST, img_w=img.shape[1], img_h=img.shape[0])
    for pitch_deg in (None, -30.0, 30.0):
        up = None if pitch_deg is None else gu.Upright.from_rp(0.0, math.radians(pitch_deg), 0.0)
        a = py_det(img, T.K, T.DIST, upright=up) if up is not None else py_det(img, T.K, T.DIST)
        tuples, _ = core.detect_gates_v2(v2n._img(img), None, True, None if up is None else up.as_tuple())
        b = [v2n._gc(t) for t in tuples]
        assert len(a) == len(b) == 1, (pitch_deg, len(a), len(b))
        # the C++ solves this pose its own (flown, later) way -- a 4-point square re-solved over both
        # squares, where the frozen Python takes the 8-point subset -- so the reasons differ in their
        # wording before the trust test; the trust decision and the tilt test's own line must not
        assert a[0].pose_trusted == b[0].pose_trusted == (pitch_deg == -30.0), (pitch_deg, a[0].reasons, b[0].reasons)
        label = {None: "|normal_cam.y| 0.50", 30.0: "|normal_cam.down| 0.86"}.get(pitch_deg)
        for g in (a[0], b[0]):
            if label is None:
                assert not any("|normal_cam" in r for r in g.reasons), g.reasons
            else:
                assert any(label in r for r in g.reasons), (label, g.reasons)
