"""DET_RS_CORRECT: the rolling-shutter correction (rolling_shutter.py, its C++ twin
native/detector_v2/rolling_shutter.cpp, the observation glue gate_detector.rs_correct_observations,
the parent's onboard/seqlib/motion_hint.py).

THE TRUTH is the Blender ground truth of run 0185's path (rolling_shutter_fixture_0185_blender.npz beside this
file; it was tools/learned/rolling_shutter/correction_fixture_0185_blender.npz, made by make_correction_fixture.py
from the reference script rolling_shutter_pnp_check.py, both at the tag archive/pq2-full-research): every gate view at 1x / 10x / 20x, the true rolling-shutter corners
at 1920x1080 (9.8 ms readout), the gate's true pose at t_cap, the true camera rate and velocity, the
reference's "realistic" gyro and velocity, and the reference's own fits. Views at 3-30 m, as the
reference's tables. The flight's solver is the one it flies: gate_corners_v2._leave_one_out, then the
correction on the corners that fit used.

THE REFERENCE'S NUMBERS (diagnostics/2026-10-13_rolling_shutter_pnp/, position error |t_est - t_true|, median / p95, m):
    20x  plain 0.183 / 1.17   gyro_vel (true rate, velocity) 0.019 / 0.169   gyro_vel_real 0.032 / 0.254
    10x  plain 0.090 / 0.613  gyro_vel 0.0062 / 0.050                          gyro_vel_real 0.0107 / 0.067
    1x   plain 0.0089 / 0.066 gyro_vel 0.0001 / 0.001                          gyro_vel_real 0.0034 / 0.012
This module's correction, measured when it was written (2026-10-13): 20x 0.020 / 0.192 (true),
0.037 / 0.254 (realistic); 10x 0.0062 / 0.051, 0.0111 / 0.067; 1x 0.0001 / 0.0010, 0.0034 / 0.0122.
It keeps the corners the first fit kept (it runs after the detector), where the reference re-runs the
leave-one-out on corrected corners: that is the 20x p95 difference (0.192 against 0.169).
"""
import math
import os
import subprocess
import sys

import numpy as np
import pytest

import rolling_shutter as rs          # numpy only: reads no parameter

# Every test below reads gate_corners_v2 (DET_V2_NATIVE at its import) or gate_detector and
# camera_model (DET_CALIB_FRAME_W, the calibration, ...). Other test modules override those keys
# before their own first import (test_frame_driver_native, test_detector_frame_native: the 960 tap,
# --native both), and params refuses an override after a module has read the key. So in the shared
# suite process this module runs as ONE test that runs the rest in a fresh interpreter: whatever
# order pytest collects the files in, nothing here has imported anything before them.
_CHILD = getattr(sys, "rs_test_in_child", False)   # set by the parent's `python -c` before pytest imports this file
if _CHILD:
    import gate_corners_v2 as g2

HERE = os.path.dirname(os.path.abspath(__file__))
FIXTURE = os.path.join(HERE, "rolling_shutter_fixture_0185_blender.npz")


@pytest.fixture(scope="module")
def F():
    if not os.path.exists(FIXTURE):
        pytest.skip("the Blender fixture is not in this checkout")
    return dict(np.load(FIXTURE))


def _cam(F, scale=1.0):
    K = F["K"].copy()
    K[0, 0] *= scale
    K[1, 1] *= scale
    K[0, 2] *= scale
    K[1, 2] *= scale
    return g2._Cam(K, F["dist"], int(round(int(F["width"]) * scale)), int(round(int(F["height"]) * scale)))


def _views(F, k):
    return [i for i in range(len(F["k"])) if F["k"][i] == k and 3.0 <= np.linalg.norm(F["t_true"][i]) <= 30.0]


def _errors(F, k, motion="true", scale=1.0, readout_s=None, pose_delta=None):
    """Position error (m) of the flight's fit before and after the correction, per view."""
    cam = _cam(F, scale)
    cfg = g2.CornerConfig()
    O = g2._obj_gate8(cfg.inner_m, cfg.outer_m)
    R = float(F["readout_s"]) if readout_s is None else readout_s
    pd = rs.pose_delta if pose_delta is None else pose_delta
    before, after = [], []
    for i in _views(F, k):
        uv, mask = F["uv"][i].astype(float) * scale, F["mask"][i]
        sol, _dem = g2._leave_one_out(np.where(mask[:, None], uv, np.nan), mask, cfg, cam.K, cam.dist)
        if sol is None:
            continue
        u = sol.used_mask
        w = F["w_true"][i] if motion == "true" else F["w_real"][i]
        v = F["v_true"][i] if motion == "true" else F["v_real"][i]
        Rd, td = pd(O[u], uv[u], sol.rvec, sol.tvec, cam, w, v, R)
        t = rs.apply_rigid(Rd, td, sol.tvec.reshape(3))
        before.append(np.linalg.norm(sol.tvec.reshape(3) - F["t_true"][i]))
        after.append(np.linalg.norm(t - F["t_true"][i]))
    return np.array(before), np.array(after)


def _mp(e):
    return float(np.median(e)), float(np.percentile(e, 95))


# --------------------------------------------------------------------------- the truth
def test_20x_true_motion_against_blender_truth(F):
    b, a = _errors(F, 20.0, "true")
    bm, bp = _mp(b)
    am, ap = _mp(a)
    assert len(a) >= 385, "20x views fitted: %d (389 when written)" % len(a)
    # the uncorrected fit is the reference's `plain`, so the fixture and the solver are the reference's
    assert abs(bp - 1.1696) < 0.02 and abs(bm - 0.1834) < 0.005, "plain %.4f / %.4f (reference 0.1834 / 1.1696)" % (bm, bp)
    assert ap < 0.21 and am < 0.025, ("20x corrected median / p95 %.4f / %.4f m: written 0.0203 / 0.1920, the reference "
                                      "script's gyro_vel 0.0193 / 0.1691, uncorrected %.4f / %.4f" % (am, ap, bm, bp))


def test_20x_realistic_gyro_against_blender_truth(F):
    b, a = _errors(F, 20.0, "real")
    am, ap = _mp(a)
    assert ap < 0.28 and am < 0.042, ("20x corrected with the realistic gyro and 0.5 m/s velocity error: %.4f / %.4f m "
                                      "(written 0.0370 / 0.2544; reference gyro_vel_real 0.0319 / 0.2538; uncorrected "
                                      "%.4f / %.4f)" % (am, ap) + _mp(b))


def test_10x_realistic_gyro_against_blender_truth(F):
    b, a = _errors(F, 10.0, "real")
    am, ap = _mp(a)
    assert ap < 0.075 and am < 0.013, ("10x corrected, realistic gyro: %.4f / %.4f m (written 0.0111 / 0.0670; reference "
                                       "0.0107 / 0.0670; uncorrected %.4f / %.4f)" % ((am, ap) + _mp(b)))


def test_1x_is_not_made_worse(F):
    b, a = _errors(F, 1.0, "real")
    bm, bp = _mp(b)
    am, ap = _mp(a)
    assert ap < 0.015 and ap < bp, ("1x (0185's own speed), realistic gyro: corrected %.4f / %.4f m against uncorrected "
                                    "%.4f / %.4f (written 0.0034 / 0.0122 against 0.0089 / 0.0665)" % (am, ap, bm, bp))


def test_at_the_960_tap_as_the_detector_scales_it(F):
    """K scaled as camera_model does (fx, fy, cx, cy x 0.5), the corners with it: the same answer
    to within the half-pixel convention, and the same accuracy."""
    b, a = _errors(F, 20.0, "true", scale=0.5)
    _b1, a1 = _errors(F, 20.0, "true", scale=1.0)
    am, ap = _mp(a)
    assert ap < 0.21 and am < 0.025, "20x at the 960 tap: %.4f / %.4f m (1920: %.4f / %.4f)" % ((am, ap) + _mp(a1))


# --------------------------------------------------------------------------- break it on purpose
def test_flipped_row_direction_is_worse_than_no_correction(F):
    """The readout's sign flipped (bottom row first): the correction doubles the shear instead of
    removing it. This is the test that fails if the sign in row_dt is wrong."""
    b, a = _errors(F, 20.0, "true", readout_s=-float(F["readout_s"]))
    bm, bp = _mp(b)
    am, ap = _mp(a)
    assert ap > 1.5 * bp and am > 1.5 * bm, ("20x with the row direction flipped: %.4f / %.4f m against uncorrected "
                                             "%.4f / %.4f -- a flip must be worse than nothing" % (am, ap, bm, bp))


def test_row_origin_at_the_top_row_is_wrong(F, monkeypatch):
    """t_cap put on the TOP row instead of the middle one: every corner's time is off by R/2, i.e.
    the whole gate is turned by omega R / 2 -- several times the correct answer's error."""
    right_m, right_p = _mp(_errors(F, 20.0, "true")[1])
    monkeypatch.setattr(rs, "row_dt", lambda v, h, r: ((float(v) + 0.5) / float(h)) * float(r))
    am, ap = _mp(_errors(F, 20.0, "true")[1])
    assert am > 4.0 * right_m and ap > 1.5 * right_p, ("20x with t_cap on the top row: %.4f / %.4f m against %.4f / %.4f "
                                                       "with the middle row" % (am, ap, right_m, right_p))


def test_zero_motion_is_identity(F):
    cam = _cam(F)
    cfg = g2.CornerConfig()
    O = g2._obj_gate8(cfg.inner_m, cfg.outer_m)
    worst = 0.0
    for i in _views(F, 20.0)[:60]:
        uv, mask = F["uv"][i].astype(float), F["mask"][i]
        sol, _ = g2._leave_one_out(np.where(mask[:, None], uv, np.nan), mask, cfg, cam.K, cam.dist)
        if sol is None:
            continue
        u = sol.used_mask
        Rd, td = rs.pose_delta(O[u], uv[u], sol.rvec, sol.tvec, cam, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 9.8e-3)
        worst = max(worst, float(np.max(np.abs(Rd - np.eye(3)))), float(np.max(np.abs(td))))
    assert worst < 1e-9, "no motion moved a pose by %.3g (rad or m)" % worst


# --------------------------------------------------------------------------- the model's pieces
def test_row_dt_middle_row_is_t_cap():
    assert rs.row_dt(539.5, 1080, 9.8e-3) == 0.0
    assert rs.row_dt(269.5, 540, 9.8e-3) == 0.0
    assert math.isclose(rs.row_dt(-0.5, 1080, 9.8e-3), -4.9e-3)       # the top edge of the frame
    assert math.isclose(rs.row_dt(1079.5, 1080, 9.8e-3), 4.9e-3)      # the bottom edge, later
    # the same physical row at the tap and at full size (the tap is a 2:1 resize)
    assert math.isclose(rs.row_dt(100.0, 540, 9.8e-3), rs.row_dt(200.5, 1080, 9.8e-3))


def test_body_to_cv_inverts_the_detectors_conversion():
    import gate_detector as gd
    rng = np.random.default_rng(3)
    for _ in range(20):
        v = rng.normal(size=3)
        back = gd._camera_to_body(gd._cv_cam_to_module_cam(rs.body_to_cv(v, gd.CAMERA_TILT)))
        assert np.allclose(back, v, atol=1e-14)


def test_point_motion_turns_a_bearing_by_omega_dt():
    """A yaw rate about the camera's vertical axis (OpenCV y) turns a point at the bottom row by
    omega x R / 2 -- the analytic answer."""
    K = np.array([[600.0, 0, 480.0], [0, 600.0, 270.0], [0, 0, 1.0]])
    cam = g2._Cam(K, None, 960, 540)
    w = (0.0, 10.0, 0.0)
    _dR, q = rs.point_motion((0.0, 0.0, 10.0), (480.0, 539.5), cam, w, (0.0, 0.0, 0.0), 9.8e-3)
    ang = math.atan2(q[0], q[2])
    assert math.isclose(ang, 10.0 * 4.9e-3, rel_tol=1e-9), ang


# --------------------------------------------------------------------------- Python against C++
def test_cpp_equals_python_bit_for_bit(F):
    n = pytest.importorskip("_gate_v2_native")
    if not hasattr(n, "rs_pose_delta"):
        pytest.skip("_gate_v2_native was built before rolling_shutter.cpp")
    cam = _cam(F)
    K, dist = cam.K, None if cam.dist is None else cam.dist.reshape(-1)
    W, H = cam.w, cam.h
    cfg = g2.CornerConfig()
    O = g2._obj_gate8(cfg.inner_m, cfg.outer_m)
    n_same = n_all = 0
    worst = 0.0
    for i in _views(F, 20.0) + _views(F, 1.0)[:100]:
        uv, mask = F["uv"][i].astype(float), F["mask"][i]
        sol, _ = g2._leave_one_out(np.where(mask[:, None], uv, np.nan), mask, cfg, K, cam.dist)
        if sol is None:
            continue
        u = sol.used_mask
        w, v = F["w_real"][i], F["v_real"][i]
        a = rs.pose_delta(O[u], uv[u], sol.rvec, sol.tvec, cam, w, v, 9.8e-3)
        b = n.rs_pose_delta(O[u], uv[u], sol.rvec.ravel(), sol.tvec.ravel(), K, dist, W, H, w, v, 9.8e-3, 2)
        n_all += 1
        n_same += int(np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]))
        worst = max(worst, float(np.max(np.abs(a[0] - b[0]))), float(np.max(np.abs(a[1] - b[1]))))
        pa = rs.correct_pixels(uv[u], cam, w, v, 9.8e-3, depth=np.full(int(u.sum()), 7.0))
        pb = n.rs_pixels(uv[u], K, dist, W, H, w, v, 9.8e-3, np.full(int(u.sum()), 7.0))
        assert np.array_equal(pa, pb)
        qa = rs.point_motion(sol.tvec.ravel(), uv[u].mean(0), cam, w, v, 9.8e-3)
        qb = n.rs_point(sol.tvec.ravel(), uv[u].mean(0), K, dist, W, H, w, v, 9.8e-3)
        assert np.array_equal(qa[0], qb[0]) and np.array_equal(qa[1], qb[1])
    # bit for bit where both link the same OpenCV (WSL: system python3 and cv2 4.5.4); a different
    # cv2 wheel in the Python changes the polish's last digits, never more than this
    import cv2
    if n_same != n_all:
        assert worst < 1e-9, "C++ against Python: %d of %d differ, worst %.3g (cv2 %s)" % (
            n_all - n_same, n_all, worst, cv2.__version__)
    assert n_all > 400


# --------------------------------------------------------------------------- the observation glue
class _Obs(object):
    pass


def _v2_obs(F, i):
    """A v2-shaped observation of fixture view i at the 960 tap, built as _v2_observation builds it."""
    import gate_detector as gd
    cfg = g2.CornerConfig()
    K = np.asarray(gd.CAMERA_MATRIX, float)
    uv = F["uv"][i].astype(float) * (K[0, 0] / F["K"][0, 0])
    mask = F["mask"][i]
    sol, _ = g2._leave_one_out(np.where(mask[:, None], uv, np.nan), mask, cfg, K, gd._dist())
    gc = _Obs()
    gc.pose, gc.uv8 = sol, np.where(mask[:, None], uv, np.nan).astype(np.float32)
    o = gd.GateObservation(range_m=float(np.linalg.norm(sol.tvec)), bearing_az_rad=0.0, bearing_el_rad=0.0,
                           pos_body_xyz=gd._camera_pos_to_body(gd._cv_cam_to_module_cam(sol.tvec.reshape(3))),
                           bbox_used=(0, 0, 1, 1), method="v2+pnp+trusted+outer",
                           normal_body_xyz=gd._camera_to_body(gd._cv_cam_to_module_cam(sol.normal_cam)))
    o._v2_gc = gc
    return o, sol


def test_observation_glue_moves_the_pose_the_kernel_says(F):
    import gate_detector as gd
    i = _views(F, 20.0)[5]
    o, sol = _v2_obs(F, i)
    hint = rs.MotionHint(0.0, (0.3, -2.0, 0.5), (25.0, 1.0, -0.5))
    shape = (int(gd.IMG_H), int(gd.IMG_W), 3)
    p0 = o.pos_body_xyz.copy()
    assert gd.rs_correct_observations([o], hint, shape) == 1
    lever = gd.CAM_OFFSET_BODY if gd._CAM_OFFSET_ACTIVE else np.zeros(3)
    w_cv, v_cv = rs.camera_motion(hint, gd.CAMERA_TILT, lever)
    cam = g2._Cam(np.asarray(gd.CAMERA_MATRIX, float), gd._dist(), shape[1], shape[0])
    u = sol.used_mask
    Rd, td = rs.pose_delta(g2._obj_gate8(1.4986, 2.69875)[u], np.asarray(o._v2_gc.uv8, float)[u], sol.rvec, sol.tvec,
                           cam, w_cv, v_cv, float(gd.params.get("DET_RS_READOUT_MS")) * 1e-3)
    want = gd._camera_pos_to_body(gd._cv_cam_to_module_cam(rs.apply_rigid(Rd, td, sol.tvec.reshape(3))))
    assert np.allclose(o.pos_body_xyz, want, atol=1e-9), (o.pos_body_xyz, want)
    assert np.linalg.norm(o.pos_body_xyz - p0) > 0.01           # it did move
    assert math.isclose(o.range_m, float(np.linalg.norm(want)))


def test_learned_net_sighting_gets_the_same_pose_correction(F):
    """--gate-detector learned: the net's sightings are v2's GateCorners and pose under the tag
    gate_net.NET_METHOD ('v2+net+pnp...'). The vision worker corrects whatever observe_all returns,
    the learned mode's list included; each net sighting must move exactly as its 'v2+pnp' twin does
    (the posed correction), not as one point at its centre row -- which is what the tag got before
    the integration fix (2026-10-13: _rs_pose_of matched 'v2+pnp' only; under this hint the net's
    sighting moved 0.016-0.029 m where its v2 twin moved 0.11-0.61 m, fixture views 5/12/20)."""
    import gate_detector as gd
    import gate_net
    i = _views(F, 20.0)[5]
    hint = rs.MotionHint(0.0, (0.3, -2.0, 0.5), (25.0, 1.0, -0.5))
    shape = (int(gd.IMG_H), int(gd.IMG_W), 3)
    o_v2, _sol = _v2_obs(F, i)
    o_net, _sol2 = _v2_obs(F, i)
    o_net.method = gate_net.NET_METHOD + o_v2.method[len("v2+"):]
    assert o_net.method == "v2+net+pnp+trusted+outer", o_net.method
    p0 = o_net.pos_body_xyz.copy()
    assert gd.rs_correct_observations([o_v2], hint, shape) == 1
    n_pose = gd.VIS_OBSERVE_STATS.get("rs_pose", 0)
    n_point = gd.VIS_OBSERVE_STATS.get("rs_point", 0)
    assert gd.rs_correct_observations([o_net], hint, shape) == 1
    assert gd.VIS_OBSERVE_STATS.get("rs_pose", 0) == n_pose + 1, "the net's sighting did not take the posed path"
    assert gd.VIS_OBSERVE_STATS.get("rs_point", 0) == n_point, "the net's sighting was moved as a point"
    assert np.array_equal(o_net.pos_body_xyz, o_v2.pos_body_xyz), (o_net.pos_body_xyz, o_v2.pos_body_xyz)
    assert np.array_equal(o_net.normal_body_xyz, o_v2.normal_body_xyz)
    assert o_net.range_m == o_v2.range_m
    assert np.linalg.norm(o_net.pos_body_xyz - p0) > 0.01           # it did move


def test_switch_off_returns_the_list_untouched(F):
    import gate_detector as gd
    o, _sol = _v2_obs(F, _views(F, 20.0)[5])
    p0 = o.pos_body_xyz.copy()
    det = gd.GateDetector.__new__(gd.GateDetector)
    obs = [o]
    assert not gd.rs_enabled()                                   # the default
    assert det.rs_correct(obs, rs.MotionHint(0.0, (1.0, 1.0, 1.0), (20.0, 0, 0)), (540, 960, 3)) is obs
    assert np.array_equal(o.pos_body_xyz, p0)


def test_v1_square_glue_picks_the_observations_twin(F):
    """A v1 '+solvepnp' observation keeps no pose; the glue re-solves the IPPE twins and must take the
    one whose normal is the observation's, then move it like the v2 path would."""
    import gate_detector as gd
    i = _views(F, 20.0)[12]
    K = np.asarray(gd.CAMERA_MATRIX, float)
    uv = F["uv"][i].astype(float) * (K[0, 0] / F["K"][0, 0])
    if not F["mask"][i][4:8].all():
        pytest.skip("view without the whole outer square")
    corners = uv[4:8]
    pose = gd.estimate_pose_solvepnp(corners)
    o = gd.GateObservation(range_m=float(np.linalg.norm(pose["pos_cam"])), bearing_az_rad=0.0, bearing_el_rad=0.0,
                           pos_body_xyz=gd._camera_pos_to_body(pose["pos_cam"]), bbox_used=(0, 0, 1, 1),
                           method="hsv+edges+solvepnp", normal_body_xyz=gd._camera_to_body(pose["normal_cam"]),
                           corners_px=corners)
    obj, uvp, rv, tv = gd._rs_pose_of(o, K, gd._dist())
    n_seed = np.asarray(rs.body_to_cv(o.normal_body_xyz, gd.CAMERA_TILT))
    import cv2
    R, _ = cv2.Rodrigues(rv.reshape(3, 1))
    assert float(R[:, 2] @ n_seed) > 0.999, "the seed's normal is not the observation's"
    assert np.allclose(tv, rs.body_to_cv(o.pos_body_xyz - (gd.CAM_OFFSET_BODY if gd._CAM_OFFSET_ACTIVE else 0.0),
                                         gd.CAMERA_TILT), atol=1e-6)


# --------------------------------------------------------------------------- the parent's hint
class _E(object):
    pass


class _Est(object):
    """est.pose() and est.e.{wb, gyro_scale, gyro_map} under est.lock, as both estimator wrappers."""

    def __init__(self, v_world, eul, wb):
        import threading
        self.lock = threading.Lock()
        self.e = _E()
        self.e.wb, self.e.gyro_scale, self.e.gyro_map = np.asarray(wb, float), np.ones(3), None
        self._p = (np.zeros(3), np.asarray(v_world, float), np.asarray(eul, float), 0.1)

    def pose(self):
        return self._p


def test_motion_hint_rate_and_velocity_at_t_cap():
    """A body yawing at 2 rad/s and flying 20 m/s north: the hint's rate is the gyro less the bias,
    and the velocity is rotated into the body at t_cap, not now (40 ms later, 4.6 deg of yaw on)."""
    import sys
    sys.path.insert(0, os.path.join(HERE, "..", "onboard"))
    from seqlib.motion_hint import MotionHintSource
    bias = np.array([0.01, -0.02, 0.03])
    src = MotionHintSource(9.8e-3)
    rate = np.array([0.0, 0.0, 2.0])
    for k in range(200):
        src.on_imu(k * 0.005, rate + bias)
    t_now = 199 * 0.005
    t_cap = t_now - 0.040
    yaw_now = 0.3
    est = _Est((20.0, 0.0, 0.0), (0.0, 0.0, yaw_now), bias)
    h = src.hint(t_cap, est)
    assert np.allclose(h[1], rate, atol=1e-12), h[1]
    yaw_cap = yaw_now - 2.0 * 0.040
    want = np.array([20.0 * math.cos(yaw_cap), -20.0 * math.sin(yaw_cap), 0.0])
    assert np.allclose(h[2], want, atol=1e-9), (h[2], want)
    # the same frame read with the attitude NOW would be off by the 4.6 deg the body turned since
    wrong = np.array([20.0 * math.cos(yaw_now), -20.0 * math.sin(yaw_now), 0.0])
    assert np.linalg.norm(want - wrong) > 1.5
    # a frame the ring does not cover gets no hint
    assert src.hint(-1.0, est) is None
    assert src.hint(t_now + 1.0, est) is None


# --------------------------------------------------------------------------- the suite process
if not _CHILD:
    _N_TESTS = sum(1 for _k in list(globals()) if _k.startswith("test_"))
    for _k in [k for k in list(globals()) if k.startswith("test_")]:
        del globals()[_k]

    def test_rolling_shutter_in_its_own_interpreter():
        """The tests above, in a fresh interpreter (see the note at the imports): all must pass."""
        # the child knows it is the child by a mark on its own sys module, not an environment variable
        code = ("import sys; sys.rs_test_in_child = True; import pytest; "
                "sys.exit(pytest.main(['-q', '-p', 'no:cacheprovider', '-rs', %r]))" % os.path.abspath(__file__))
        p = subprocess.run([sys.executable, "-s", "-c", code], cwd=HERE, capture_output=True, text=True, timeout=3600)
        tail = p.stdout[-3000:] + p.stderr[-1000:]
        assert p.returncode == 0, tail
        assert ("%d passed" % _N_TESTS) in p.stdout, "expected all %d to pass, not skip: %s" % (_N_TESTS, tail)
