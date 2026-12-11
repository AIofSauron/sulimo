#!/usr/bin/env python3
"""camera_tilt_survey.py against rendered videos: the ChArUco board held at known
angles, with a hand's jitter and a sideways turn, in front of a camera pitched by a
known amount. Checks the sign convention end to end, the hold finder, the
sideways-turn correction, --airframe-pitch, and the refusals (reversed signs, wrong
count, wrong resolution). No hardware, no recordings.

    python tools/survey/test_camera_tilt_survey.py
"""
import contextlib
import io
import json
import math
import os
import sys
import tempfile

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

if not hasattr(cv2.aruco, "CharucoBoard"):        # the class API arrived in OpenCV 4.7, which calibrate_camera.py needs too
    print(f"SKIP camera_tilt_survey: OpenCV {cv2.__version__} has no cv2.aruco.CharucoBoard; 4.7 or later is needed")
    sys.exit(0)

import camera_tilt_survey as cts

fails = []


def chk(cond, label, extra=""):
    print(("PASS " if cond else "FAIL ") + label + (f"  {extra}" if extra else ""))
    if not cond:
        fails.append(label)


# Bilbo's camera at half resolution, without distortion. Its principal point is well
# off centre, as the real one is.
W, H, FPS = 960, 540, 30
K = np.array([[635.36, 0.0, 487.97],
              [0.0, 633.57, 248.49],
              [0.0, 0.0, 1.0]])
BOARD = cts.build_board(cts.SQUARES_X, cts.SQUARES_Y, cts.SQUARE_LENGTH_METERS,
                        cts.MARKER_LENGTH_METERS, cts.ARUCO_DICT)
SQUARE_PX, MARGIN_PX = 200, 100
BOARD_IMG = BOARD.generateImage((cts.SQUARES_X * SQUARE_PX + 2 * MARGIN_PX,
                                 cts.SQUARES_Y * SQUARE_PX + 2 * MARGIN_PX),
                                marginSize=MARGIN_PX)
PX_PER_M = SQUARE_PX / cts.SQUARE_LENGTH_METERS
# Rendered at 3x and area-averaged down. A plain bilinear warp aliases the square
# edges, which costs the corner fit about 0.4 deg RMS of PnP tilt per frame; this
# brings it to 0.1 deg with no bias.
SS = 3


def render(camera_pitch_deg, angle_deg, yaw_deg, roll_deg=0.0, centre=(0.06, 0.03, 0.5)):
    """One frame: the board at angle_deg from vertical (top away positive), turned
    yaw_deg about the vertical and roll_deg in its own plane, its centre at `centre`
    in the OpenCV camera frame (m), seen by a camera pitched up camera_pitch_deg."""
    a, yaw, roll, t = map(math.radians, (angle_deg, yaw_deg, roll_deg, camera_pitch_deg))
    # Board axes in the world (x forward, y right, z down): u along the image rows,
    # v down its columns. Upright and facing the camera, u = right and v = down;
    # leaning back by a takes the top away, v = (-sin a, 0, cos a).
    u = np.array([0.0, 1.0, 0.0])
    v = np.array([-math.sin(a), 0.0, math.cos(a)])
    u, v = (math.cos(roll) * u + math.sin(roll) * v,
            -math.sin(roll) * u + math.cos(roll) * v)
    turn = np.array([[math.cos(yaw), -math.sin(yaw), 0.0],
                     [math.sin(yaw), math.cos(yaw), 0.0],
                     [0.0, 0.0, 1.0]])
    u, v = turn @ u, turn @ v
    # World -> OpenCV camera pitched up t: the rows are the camera's right, down and
    # optical axes in the world. The optical axis (cos t, 0, -sin t) points up.
    R_cw = np.array([[0.0, 1.0, 0.0],
                     [math.sin(t), 0.0, math.cos(t)],
                     [math.cos(t), 0.0, -math.sin(t)]])
    h, w = BOARD_IMG.shape
    src = np.float32([[-0.5, -0.5], [w - 0.5, -0.5], [w - 0.5, h - 0.5], [-0.5, h - 0.5]])
    dst = []
    for sx, sy in src:
        p = np.asarray(centre) + R_cw @ (((sx + 0.5 - w / 2) * u
                                          + (sy + 0.5 - h / 2) * v) / PX_PER_M)
        ix, iy = K[0, 0] * p[0] / p[2] + K[0, 2], K[1, 1] * p[1] / p[2] + K[1, 2]
        dst.append([SS * (ix + 0.5) - 0.5, SS * (iy + 0.5) - 0.5])   # pixel centres at SS x
    M = cv2.getPerspectiveTransform(src, np.float32(dst))
    big = cv2.warpPerspective(BOARD_IMG, M, (W * SS, H * SS), borderValue=90)
    gray = cv2.resize(big, (W, H), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def write_video(path, camera_pitch_deg, angles, yaw_deg, roll_deg=0.0, seed=0):
    """Each angle held 1.5 s with a hand's jitter, 0.6 s moves between them."""
    rng = np.random.default_rng(seed)
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), FPS, (W, H))
    if not out.isOpened():
        sys.exit(f"cannot write {path}")
    hold, move = int(1.5 * FPS), int(0.6 * FPS)
    for k, angle in enumerate(angles):
        for i in range(move if k else 0):
            s = (i + 1) / (move + 1)
            s = s * s * (3 - 2 * s)
            out.write(render(camera_pitch_deg, angles[k - 1] + (angle - angles[k - 1]) * s,
                             yaw_deg, roll_deg))
        for _ in range(hold):
            out.write(render(camera_pitch_deg, angle + rng.normal(0, 0.25),
                             yaw_deg + rng.normal(0, 0.3), roll_deg))
    out.release()


def run(video, calib, *args):
    """camera_tilt_survey.main on a video: (its return value, or the SystemExit
    message, and what it printed)."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        try:
            result = cts.main([video, "--calib", calib, *args])
        except SystemExit as exc:
            result = exc.code
    return result, buf.getvalue()


def near(result, want, tol=0.2):
    return isinstance(result, float) and abs(result - want) < tol


with tempfile.TemporaryDirectory() as tmp:
    calib = os.path.join(tmp, "camera_intrinsics.json")
    with open(calib, "w") as fh:
        json.dump({"camera_matrix": K.tolist(), "distortion_coefficients": [[0.0] * 5],
                   "image_width": W, "image_height": H}, fh)

    # Camera 8 deg up; the board turned 4 deg sideways and rolled 3 deg in its plane.
    angles = ["0", "-10", "25", "-25", "-15"]
    up = os.path.join(tmp, "up8.avi")
    write_video(up, 8.0, [float(a) for a in angles], yaw_deg=4.0, roll_deg=3.0)

    result, out = run(up, calib)
    chk(result is None and "5 holds" in out, "without --angles: lists the 5 holds", out.strip()[-120:])

    result, out = run(up, calib, "--angles", *angles)
    chk(near(result, 8.0), "camera 8 deg up measures +8", f"got {result}")
    chk("slope should be +1" in out and "WARNING" not in out, "fit slope near +1, no warning")

    result, _ = run(up, calib, "--angles=" + ",".join(angles))
    chk(near(result, 8.0), "comma-separated --angles", f"got {result}")

    result, _ = run(up, calib, "--angles", *angles, "--airframe-pitch", "3")
    chk(near(result, 5.0), "airframe 3 deg nose up: camera_tilt_deg 5", f"got {result}")

    # Camera 6 deg down, a different set of angles and turn.
    down = os.path.join(tmp, "down6.avi")
    write_video(down, -6.0, [5.0, 20.0, -20.0], yaw_deg=-3.0, seed=1)
    result, _ = run(down, calib, "--angles", "5", "20", "-20")
    chk(near(result, -6.0), "camera 6 deg down measures -6", f"got {result}")

    # A 25 deg sideways turn: beta - angle alone is ~2 deg high here; the exact
    # relation must still recover the pitch.
    turned = os.path.join(tmp, "turned.avi")
    write_video(turned, 10.0, [30.0, 15.0], yaw_deg=25.0, seed=2)
    normals, fps = cts.scan_video(turned, BOARD, K, np.zeros((1, 5)), (W, H))
    tilt = cts.apparent_tilt_deg(normals)
    holds = cts.find_holds(tilt, fps)
    chk(len(holds) == 2, "turned board: 2 holds", f"got {holds}")
    if len(holds) == 2:
        naive = np.mean([cts.median_tilt(tilt, s, e) - a for (s, e), a in zip(holds, (30, 15))])
        exact = np.mean([cts.hold_pitch_deg(normals[s:e], a) for (s, e), a in zip(holds, (30, 15))])
        chk(abs(naive - 10.0) > 1.0, "a 25 deg turn biases beta - angle", f"beta - angle = {naive:.2f}")
        chk(abs(exact - 10.0) < 0.2, "the turn correction recovers +10", f"got {exact:.2f}")

    # Refusals.
    result, _ = run(up, calib, "--angles", *[str(-float(a)) for a in angles])
    chk(isinstance(result, str) and "reversed" in result, "reversed signs are refused", str(result)[:80])

    result, _ = run(up, calib, "--angles", *angles[:4])
    chk(isinstance(result, str) and "5 holds" in result, "wrong angle count is refused", str(result)[:80])

    wrong = os.path.join(tmp, "wrong_size.json")
    with open(wrong, "w") as fh:
        json.dump({"camera_matrix": K.tolist(), "image_width": 1920, "image_height": 1080}, fh)
    result, _ = run(up, wrong, "--angles", *angles)
    chk(isinstance(result, str) and "1920x1080" in result, "resolution mismatch is refused", str(result)[:80])

print(f"\n{'ALL PASS' if not fails else f'{len(fails)} FAILED: ' + ', '.join(fails)}")
sys.exit(1 if fails else 0)
