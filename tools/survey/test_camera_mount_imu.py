#!/usr/bin/env python3
"""Synthetic checks for camera_mount_imu.py. No video, no hardware.

    python3 tools/survey/test_camera_mount_imu.py

A board fixed in the world is photographed from several drone attitudes by a camera with
a known mount (tilt, yaw, roll). Its corners are projected with Bilbo's intrinsics, noised
at 0.2 px and solved with solvePnP, 30 frames per hold averaged; the accelerometer reading is the exact gravity plus a
0.1 deg error. The fit must recover the mount, and must refuse data that cannot pin it.
Exits non-zero on any failure.
"""
import math
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import camera_mount_imu as cm  # noqa: E402

K = np.array([[1270.7, 0.0, 975.9], [0.0, 1267.1, 497.0], [0.0, 0.0, 1.0]])
RNG = np.random.default_rng(7)
FAILURES = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILURES.append(name)


def board_points():
    xs = (np.arange(6) - 2.5) * 0.036
    ys = (np.arange(4) - 1.5) * 0.036
    return np.array([[x, y, 0.0] for y in ys for x in xs])


def simulate(mount, attitudes, board_tilt_deg=7.0, px_noise=0.2, acc_err_deg=0.1, frames=30):
    """-> (g_body list, R_cv<-board list). World frame is level FRD; attitudes are
    (yaw, pitch nose-up, roll right-down) degrees."""
    r_body_cv = cm.mount_rotation(*mount)
    # Board 1 m ahead on a wall, x east, y down, then leaned back by board_tilt_deg.
    r_world_board = cm.rot_axis("y", board_tilt_deg) @ np.array(
        [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    centre = np.array([1.0, 0.0, 0.0])
    obj = board_points()
    g_body, r_cv_board = [], []
    for yaw, pitch, roll in attitudes:
        r_world_body = cm.rot_axis("z", yaw) @ cm.rot_axis("y", pitch) @ cm.rot_axis("x", roll)
        r_cv_world = r_body_cv.T @ r_world_body.T
        r_true = r_cv_world @ r_world_board
        t_true = r_cv_world @ centre
        clean, _ = cv2.projectPoints(obj, cv2.Rodrigues(r_true)[0], t_true, K, None)
        solved = []
        for _ in range(frames):   # a hold is ~1 s of video, averaged like the script does
            img = clean.reshape(-1, 2) + RNG.normal(0, px_noise, (len(obj), 2))
            ok, rvec, _ = cv2.solvePnP(obj, img, K, None, cv2.Rodrigues(r_true)[0],
                                       t_true.reshape(3, 1), True, cv2.SOLVEPNP_ITERATIVE)
            assert ok
            solved.append(cv2.Rodrigues(rvec)[0])
        r_cv_board.append(cm.chordal_mean(solved))
        g = r_world_body.T @ np.array([0.0, 0.0, 1.0])
        g = cm.rot_axis("x", RNG.normal(0, acc_err_deg)) @ cm.rot_axis("y", RNG.normal(0, acc_err_deg)) @ g
        # Through the board-frame accelerometer and back, as the script reads it.
        g_body.append(cm.gravity_body(np.array([-g[0], g[1], g[2]]) * cm.ACC_1G))
    return g_body, r_cv_board


def test_convention():
    # mount_rotation must agree with gate_detector._camera_to_body.
    tilt = 12.0
    fwd_mod = cm.M_MOD_CV @ np.array([0.0, 0.0, 1.0])
    body = cm.mount_rotation(tilt) @ np.array([0.0, 0.0, 1.0])
    ct, st = math.cos(math.radians(tilt)), math.sin(math.radians(tilt))
    x, y, z = fwd_mod
    expect = np.array([ct * x + st * z, y, -st * x + ct * z])
    check("mount_rotation matches _camera_to_body", np.allclose(body, expect), f"{body} vs {expect}")
    back = cm.mount_angles(cm.mount_rotation(3.0, 1.0, -0.5))
    check("mount_angles inverts mount_rotation", np.allclose(back, (3.0, 1.0, -0.5)), str(back))


GOOD = [(0, 0, 0), (0, 20, 0), (0, -20, 0), (0, 0, 20), (0, 0, -20),
        (5, 15, 15), (-5, -15, 15), (8, 15, -15), (-8, -15, -15), (0, 10, 5)]


def test_exact_without_noise():
    for mount in [(3.0, 1.0, -0.5), (0.0, 0.0, 0.0), (20.0, -2.0, 1.0)]:
        g, r = simulate(mount, GOOD, px_noise=0.0, acc_err_deg=0.0, frames=1)
        fit = cm.fit_mount(g, r)
        got = np.array((fit["tilt_deg"], fit["yaw_deg"], fit["roll_deg"]))
        check(f"exact without noise {mount}", np.all(np.abs(got - mount) < 0.01), str(got.round(4)))


def test_recovers_mount_with_noise():
    # Noise as described in the module docstring; the tilt must land within 3 sigma of
    # truth, and sigma must be small enough for the script to accept it.
    for mount in [(3.0, 1.0, -0.5), (0.0, 0.0, 0.0), (20.0, -2.0, 1.0)]:
        g, r = simulate(mount, GOOD)
        fit = cm.fit_mount(g, r)
        err = abs(fit["tilt_deg"] - mount[0])
        check(f"recovers tilt {mount[0]} with noise",
              err < 3 * fit["tilt_sigma_deg"] and fit["tilt_sigma_deg"] < cm.MAX_TILT_SIGMA_DEG,
              f"got {fit['tilt_deg']:+.2f} +/- {fit['tilt_sigma_deg']:.2f}, "
              f"rms {fit['rms_residual_deg']:.2f}")


def test_board_on_floor():
    # Board lying flat 1 m ahead and below: its normal is vertical, g_board sits on the
    # board's own z axis.
    g, r = simulate((3.0, 1.0, -0.5), GOOD, board_tilt_deg=90.0)
    fit = cm.fit_mount(g, r)
    check("board on the floor", abs(fit["tilt_deg"] - 3.0) < 3 * fit["tilt_sigma_deg"]
          and fit["tilt_sigma_deg"] < cm.MAX_TILT_SIGMA_DEG,
          f"got {fit['tilt_deg']:+.2f} +/- {fit['tilt_sigma_deg']:.2f}")


def test_level_only_refused():
    g, r = simulate((3.0, 1.0, -0.5), [(0, 0, 0)] * 6)
    fit = cm.fit_mount(g, r)
    check("level-only holds leave tilt unconstrained",
          not fit["tilt_sigma_deg"] < cm.MAX_TILT_SIGMA_DEG, f"sigma {fit['tilt_sigma_deg']}")


def test_pitch_only_refused():
    g, r = simulate((3.0, 1.0, -0.5), [(0, p, 0) for p in (-20, -10, 0, 10, 20)])
    fit = cm.fit_mount(g, r)
    check("pitch-only holds leave tilt unconstrained",
          not fit["tilt_sigma_deg"] < cm.MAX_TILT_SIGMA_DEG, f"sigma {fit['tilt_sigma_deg']}")


def test_moving_board_flagged():
    g, r = simulate((3.0, 1.0, -0.5), GOOD)
    r = [cm.rot_axis("x", 15.0 * (k % 3)) @ rk for k, rk in enumerate(r)]
    fit = cm.fit_mount(g, r)
    check("a board that moves between holds is flagged",
          fit["rms_residual_deg"] > cm.MAX_RMS_RESIDUAL_DEG, f"rms {fit['rms_residual_deg']:.2f}")


if __name__ == "__main__":
    test_convention()
    test_exact_without_noise()
    test_recovers_mount_with_noise()
    test_board_on_floor()
    test_level_only_refused()
    test_pitch_only_refused()
    test_moving_board_flagged()
    if FAILURES:
        sys.exit(f"{len(FAILURES)} failure(s)")
    print("all passed")
