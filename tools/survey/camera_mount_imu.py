#!/usr/bin/env python3
"""Camera mount tilt (camera_tilt_deg) from one sysid_logger run: a ChArUco board fixed in
place, the drone held still at several attitudes, the FC accelerometer as the level.

    python3 tools/survey/camera_mount_imu.py ../flightlogs/bilbo/<run>_mount_tilt --drone bilbo
    python3 tools/survey/camera_mount_imu.py RUN --drone bilbo --write

WHY GRAVITY: solvePnP on the board gives the board's orientation relative to the camera and
nothing about where level is. A hand-held board at an unrecorded angle leaves two unknowns
(board angle, mount tilt) per frame and one equation; a protractor rig supplies the board
angle but has to be set and read exactly. Here the board only has to stay put, at any
angle, and the accelerometer supplies level for every hold.

THE FIT: at each still hold i, PnP gives R_cv<-board,i and the accelerometer gives the
gravity direction g_b,i in the body frame (FRD). The board does not move, so gravity in the
board frame is one constant g_board:

    R_board<-cv,i . R_cv<-body . g_b,i = g_board      for every hold i

Least squares over R_cv<-body (3 dof) and g_board (2 dof) gives the mount: tilt about body
y (positive up, gate_detector._camera_to_body's convention), plus the mount's yaw and its
roll about the optical axis. Tilt is unobservable from pitch alone (a rotation about body y
commutes with pitching), yaw from roll alone, and nothing from level holds; the fit's
covariance says so and the script refuses rather than print an unconstrained number.

THE RECORDING (props off): tape the board flat and rigid to a wall or lay it on the floor,
about 1 m away. Start `~/target/sysid_logger.py --duration 60 --name mount_tilt` (IMU on,
camera on, both the default). Hold the drone with the whole board in frame and pause about
2 s at each of: level, nose up ~20 deg, nose down ~20 deg, rolled left and right ~20 deg,
and three or four combinations. Move slowly between holds; a hold only counts where the
gyro is quiet AND the board pose is steady in the image.

Reads csv/fc_imu.csv and csv/camera_frame.csv (what sync-drone.sh DRONE pull exports),
else flight.aigplog, and camera.mkv. Intrinsics come from
calibration/<drone>/camera_intrinsics.json; --write patches camera_tilt_deg there and
leaves everything else in the file alone.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys

import cv2
import numpy as np
from scipy.optimize import least_squares

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "tools"))
sys.path.insert(0, os.path.join(REPO, "onboard"))
from imu_calibrate import ACC_1G, GYRO_LSB_PER_DPS, load_imu  # noqa: E402

CALIB_ROOT = os.path.join(REPO, "calibration")
MIN_CORNERS = 12
MAX_REPROJ_PX = 1.0
STILL_GYRO_DPS = 2.0         # gyro norm below this ...
STILL_ACC_FRAC = 0.02        # ... and |acc| within 2 % of 1 g
MIN_HOLD_S = 0.5
POSE_STEADY_DEG = 0.5        # board rotation within a hold stays within this of its mean
MIN_HOLD_FRAMES = 5
MAX_TILT_SIGMA_DEG = 1.0     # refuse when the fit cannot pin the tilt better than this
MAX_RMS_RESIDUAL_DEG = 1.0   # refuse when the holds disagree (board moved, bad sync)

# OpenCV camera axes (x right, y down, z forward) written in the module camera frame
# (x forward, y right, z down): module = M_MOD_CV . cv.
M_MOD_CV = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


# --------------------------------------------------------------------------------------
# Geometry
# --------------------------------------------------------------------------------------
def rot_axis(axis, deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def mount_rotation(tilt_deg, yaw_deg=0.0, roll_deg=0.0):
    """R_body<-cv for a camera tilted up by tilt_deg (gate_detector._camera_to_body),
    yawed right by yaw_deg and rolled right-side-down by roll_deg about its optical axis."""
    # _camera_to_body is the rotation about body y by +tilt: forward -> (cos, 0, -sin), up.
    r_body_mod = rot_axis("z", yaw_deg) @ rot_axis("y", tilt_deg) @ rot_axis("x", roll_deg)
    return r_body_mod @ M_MOD_CV


def mount_angles(r_body_cv):
    """Inverse of mount_rotation: (tilt_deg, yaw_deg, roll_deg)."""
    r = r_body_cv @ M_MOD_CV.T                 # R_body<-mod, columns fwd, right, down
    fwd = r[:, 0]
    tilt = math.degrees(math.atan2(-fwd[2], math.hypot(fwd[0], fwd[1])))
    yaw = math.degrees(math.atan2(fwd[1], fwd[0]))
    roll = math.degrees(math.atan2(r[2, 1], r[2, 2]))
    return tilt, yaw, roll


def gravity_body(acc_board):
    """Mean accelerometer (board frame x fwd, y left, z up; +1 g on +z at rest) -> unit
    gravity direction (down) in FRD."""
    f = np.asarray(acc_board, dtype=float)
    g = np.array([-f[0], f[1], f[2]])
    return g / np.linalg.norm(g)


def _rotvec_to_R(v):
    return cv2.Rodrigues(np.asarray(v, dtype=float).reshape(3, 1))[0]


def chordal_mean(rotations):
    u, _, vt = np.linalg.svd(np.sum(rotations, axis=0))
    r = u @ vt
    if np.linalg.det(r) < 0:
        u[:, -1] *= -1
        r = u @ vt
    return r


def fit_mount(g_body, r_cv_board, tilt0_deg=0.0):
    """Joint fit of R_body<-cv and g_board. g_body[i]: unit gravity in FRD;
    r_cv_board[i]: PnP rotation board -> OpenCV camera. Returns a dict with the mount
    angles, their 1-sigma from the fit covariance, g_board and per-hold residuals (deg)."""
    g_body = np.asarray(g_body, dtype=float)
    r_board_cv = [np.asarray(r, dtype=float).T for r in r_cv_board]
    r0 = mount_rotation(tilt0_deg)

    def g_board_of(r_body_cv, i):
        return r_board_cv[i] @ r_body_cv.T @ g_body[i]

    mean0 = np.mean([g_board_of(r0, i) for i in range(len(g_body))], axis=0)
    mean0 /= np.linalg.norm(mean0)
    # g_board as a step in the tangent plane at the starting guess: no pole, whether the
    # board is on a wall or on the floor.
    e1 = np.cross(mean0, [1.0, 0.0, 0.0] if abs(mean0[0]) < 0.9 else [0.0, 1.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(mean0, e1)

    def g_board_at(x):
        v = mean0 + x[3] * e1 + x[4] * e2
        return v / np.linalg.norm(v)

    def residuals(x):
        r = r0 @ _rotvec_to_R(x[:3])
        gb = g_board_at(x)
        return np.concatenate([g_board_of(r, i) - gb for i in range(len(g_body))])

    sol = least_squares(residuals, np.zeros(5), xtol=1e-12, ftol=1e-12)
    r_fit = r0 @ _rotvec_to_R(sol.x[:3])
    tilt, yaw, roll = mount_angles(r_fit)
    g_board = g_board_at(sol.x)

    res = sol.fun.reshape(-1, 3)
    res_deg = np.degrees(np.linalg.norm(res, axis=1))
    dof = max(2 * len(res) - 5, 1)     # unit vectors: two free components per hold
    sigma2 = float(np.sum(res ** 2)) / dof

    # Angle sigmas: propagate the parameter covariance through mount_angles numerically.
    def angles_of(x):
        return np.array(mount_angles(r0 @ _rotvec_to_R(x[:3])))
    jac_a = np.zeros((3, 5))
    h = 1e-6
    for k in range(3):
        dx = np.zeros(5)
        dx[k] = h
        jac_a[:, k] = (angles_of(sol.x + dx) - angles_of(sol.x - dx)) / (2 * h)
    jtj = sol.jac.T @ sol.jac
    # A floor on the noise so a perfect synthetic fit still reports unobservable axes.
    sigma2_eff = max(sigma2, math.radians(0.05) ** 2)
    cond_ok = np.linalg.cond(jtj) < 1e12
    if cond_ok:
        cov = np.linalg.inv(jtj) * sigma2_eff
        ang_sigma = np.sqrt(np.clip(np.diag(jac_a @ cov @ jac_a.T), 0, None))
    else:
        ang_sigma = np.full(3, np.inf)

    return {
        "tilt_deg": tilt, "yaw_deg": yaw, "roll_deg": roll,
        "tilt_sigma_deg": float(ang_sigma[0]), "yaw_sigma_deg": float(ang_sigma[1]),
        "roll_sigma_deg": float(ang_sigma[2]),
        "g_board": g_board, "residual_deg": res_deg,
        "rms_residual_deg": float(math.sqrt(np.mean(res_deg ** 2))),
        "r_body_cv": r_fit,
    }


def attitude_span(g_body):
    """(pitch span, roll span) in degrees over the holds, from the gravity directions."""
    g = np.asarray(g_body)
    pitch = np.degrees(np.arctan2(-g[:, 0], g[:, 2]))   # nose up: gravity toward -x
    roll = np.degrees(np.arctan2(g[:, 1], g[:, 2]))     # right side down: toward +y
    return float(np.ptp(pitch)), float(np.ptp(roll)), pitch, roll


# --------------------------------------------------------------------------------------
# ChArUco on either OpenCV API (4.7+ CharucoDetector, or the 4.5 functions)
# --------------------------------------------------------------------------------------
class BoardSolver:
    def __init__(self, board_cfg, K, dist):
        a = cv2.aruco
        self.K, self.dist = K, dist
        dictionary = a.getPredefinedDictionary(getattr(a, board_cfg["aruco_dict"]))
        size = (int(board_cfg["squares_x"]), int(board_cfg["squares_y"]))
        sq, mk = float(board_cfg["square_length_meters"]), float(board_cfg["marker_length_meters"])
        self.new_api = hasattr(a, "CharucoDetector")
        if self.new_api:
            self.board = a.CharucoBoard(size, sq, mk, dictionary)
            self.detector = a.CharucoDetector(self.board)
        else:
            self.board = a.CharucoBoard_create(size[0], size[1], sq, mk, dictionary)
            self.dictionary = dictionary

    def solve(self, gray):
        """-> (R_cv<-board, tvec, n_corners, reproj_px) or None."""
        a = cv2.aruco
        if self.new_api:
            corners, ids, _, _ = self.detector.detectBoard(gray)
            if corners is None or len(corners) < MIN_CORNERS:
                return None
            obj, img = self.board.matchImagePoints(corners, ids)
        else:
            mc, mids, _ = a.detectMarkers(gray, self.dictionary)
            if mids is None or len(mids) < 4:
                return None
            n, corners, ids = a.interpolateCornersCharuco(
                mc, mids, gray, self.board, cameraMatrix=self.K, distCoeffs=self.dist)
            if not n or n < MIN_CORNERS:
                return None
            obj = self.board.chessboardCorners[ids.ravel()]
            img = corners
        obj = np.asarray(obj, dtype=float).reshape(-1, 3)
        img = np.asarray(img, dtype=float).reshape(-1, 2)
        ok, rvec, tvec = cv2.solvePnP(obj, img, self.K, self.dist, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            return None
        proj, _ = cv2.projectPoints(obj, rvec, tvec, self.K, self.dist)
        err = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img) ** 2, axis=1))))
        if err > MAX_REPROJ_PX:
            return None
        return cv2.Rodrigues(rvec)[0], tvec.ravel(), len(obj), err


# --------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------
def load_camera_frames(run):
    """-> (t_s[n], file_frame[n]) for every frame in camera.mkv."""
    csv_path = os.path.join(run, "csv", "camera_frame.csv")
    if os.path.exists(csv_path):
        rows = list(csv.DictReader(open(csv_path, newline="")))
        t = np.array([float(r["t_mono_s"]) for r in rows])
        frame = np.array([int(r["frame"]) for r in rows])
    else:
        from topic_log import iter_records
        t, frame = [], []
        for rec in iter_records(os.path.join(run, "flight.aigplog"), on_truncated="stop"):
            if rec["type"] == "data" and rec["topic"] == "camera_frame":
                row = dict(zip(rec["fields"], rec["values"]))
                t.append(rec["timestamp_ns"] / 1e9)
                frame.append(int(row["frame"]))
        t, frame = np.array(t), np.array(frame)
    first = 0
    meta = os.path.join(run, "meta.yaml")
    if os.path.exists(meta):
        m = re.search(r"^\s*video_first_frame:\s*(\d+)", open(meta).read(), re.M)
        if m:
            first = int(m.group(1))
    return t, frame - first


def still_spans(t, acc, gyro):
    """Contiguous IMU spans at rest, as (t0, t1, mean acc counts)."""
    gyro_dps = np.linalg.norm(gyro, axis=1) / GYRO_LSB_PER_DPS
    acc_g = np.linalg.norm(acc, axis=1) / ACC_1G
    still = (gyro_dps < STILL_GYRO_DPS) & (np.abs(acc_g - 1.0) < STILL_ACC_FRAC)
    spans, start = [], None
    for i, s in enumerate(np.append(still, False)):
        if s and start is None:
            start = i
        elif not s and start is not None:
            if t[i - 1] - t[start] >= MIN_HOLD_S:
                spans.append((start, i))
            start = None
    return spans


def solve_poses(run, solver, wanted):
    """Decode camera.mkv once; PnP on every file frame in `wanted`. -> {frame: R}."""
    cap = cv2.VideoCapture(os.path.join(run, "camera.mkv"))
    if not cap.isOpened():
        sys.exit(f"{run}: cannot open camera.mkv")
    poses, idx, last = {}, 0, max(wanted) if wanted else -1
    while idx <= last:
        ok, img = cap.read()
        if not ok:
            break
        if idx in wanted:
            out = solver.solve(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
            if out is not None:
                poses[idx] = out[0]
        idx += 1
    cap.release()
    return poses


def split_steady(frames, poses):
    """Split a run of frames wherever the board rotation jumps; keep steady pieces."""
    pieces, cur = [], []
    for f in frames:
        if f not in poses:
            continue
        if cur:
            ref = chordal_mean([poses[c] for c in cur])
            ang = math.degrees(np.linalg.norm(cv2.Rodrigues(ref.T @ poses[f])[0]))
            if ang > POSE_STEADY_DEG:
                if len(cur) >= MIN_HOLD_FRAMES:
                    pieces.append(cur)
                cur = []
        cur.append(f)
    if len(cur) >= MIN_HOLD_FRAMES:
        pieces.append(cur)
    return pieces


def collect_holds(run, solver):
    t_imu, acc, gyro = load_imu(run)
    t_cam, file_frame = load_camera_frames(run)
    spans = still_spans(t_imu, acc, gyro)
    frames_per_span = []
    for i0, i1 in spans:
        sel = (t_cam >= t_imu[i0]) & (t_cam <= t_imu[i1 - 1])
        frames_per_span.append(sorted(int(f) for f in file_frame[sel] if f >= 0))
    wanted = set(f for fs in frames_per_span for f in fs)
    print(f"{len(spans)} still IMU span(s), {len(wanted)} camera frames inside them; solving PnP")
    poses = solve_poses(run, solver, wanted)
    frame_t = dict(zip(file_frame.tolist(), t_cam.tolist()))

    holds = []
    for (i0, i1), fs in zip(spans, frames_per_span):
        for piece in split_steady(fs, poses):
            ta, tb = frame_t[piece[0]], frame_t[piece[-1]]
            sel = (t_imu >= ta) & (t_imu <= tb)
            if not np.any(sel):
                continue
            holds.append({
                "t0": ta, "t1": tb, "frames": (piece[0], piece[-1]), "n": len(piece),
                "g_body": gravity_body(acc[sel].mean(axis=0)),
                "r_cv_board": chordal_mean([poses[f] for f in piece]),
            })
    return holds


def calib_path(drone):
    return os.path.join(CALIB_ROOT, drone, "camera_intrinsics.json")


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run", help="sysid_logger run directory (camera.mkv + IMU)")
    ap.add_argument("--drone", help="calibration/<drone>/camera_intrinsics.json (required unless --calib-json)")
    ap.add_argument("--calib-json", help="intrinsics file, overrides --drone")
    ap.add_argument("--write", action="store_true",
                    help="patch camera_tilt_deg into the intrinsics file")
    args = ap.parse_args(argv)

    drone = (args.drone or "").strip().lower()      # a drone is always named: no default (CLAUDE.md, 2026-11-17)
    path = args.calib_json or (calib_path(drone) if drone else None)
    if not path:
        ap.error("name the drone with --drone, or pass --calib-json")
    cal = json.load(open(path))
    K = np.asarray(cal["camera_matrix"], dtype=float).reshape(3, 3)
    dist = np.asarray(cal.get("distortion_coefficients") or [0] * 5, dtype=float).reshape(1, -1)
    solver = BoardSolver(cal["board"], K, dist)
    print(f"intrinsics {path} (camera_tilt_deg now {cal.get('camera_tilt_deg')})")

    holds = collect_holds(args.run, solver)
    print(f"\n{'hold':>4} {'frames':>11} {'n':>3} {'pitch':>7} {'roll':>7}")
    if holds:
        _, _, pitch, roll = attitude_span([h["g_body"] for h in holds])
        for k, h in enumerate(holds):
            print(f"{k:>4} {h['frames'][0]:>5}-{h['frames'][1]:<5} {h['n']:>3} "
                  f"{pitch[k]:>+7.1f} {roll[k]:>+7.1f}")
    if len(holds) < 3:
        sys.exit(f"\n{len(holds)} steady hold(s) with the board in view; need at least 3 "
                 f"at different attitudes (see the recording procedure in --help)")

    g_body = [h["g_body"] for h in holds]
    p_span, r_span, _, _ = attitude_span(g_body)
    fit = fit_mount(g_body, [h["r_cv_board"] for h in holds])

    print(f"\nattitude span over the holds: pitch {p_span:.1f} deg, roll {r_span:.1f} deg")
    print("per-hold residual deg: " + " ".join(f"{r:.2f}" for r in fit["residual_deg"]))
    print(f"rms residual {fit['rms_residual_deg']:.2f} deg")
    print(f"\ncamera_tilt_deg = {fit['tilt_deg']:+.2f} +/- {fit['tilt_sigma_deg']:.2f}  (up positive)")
    print(f"mount yaw       = {fit['yaw_deg']:+.2f} +/- {fit['yaw_sigma_deg']:.2f}  (right positive)")
    print(f"mount roll      = {fit['roll_deg']:+.2f} +/- {fit['roll_sigma_deg']:.2f}  (right side down positive)")
    gb = fit["g_board"]
    print(f"board: its normal is {math.degrees(math.asin(np.clip(abs(gb[2]), 0, 1))):.1f} deg "
          f"from horizontal (0 = on a wall, 90 = on the floor)")

    problems = []
    if not fit["tilt_sigma_deg"] < MAX_TILT_SIGMA_DEG:
        problems.append(f"tilt is not constrained (sigma {fit['tilt_sigma_deg']:.2f} deg): the "
                        f"holds need both pitch and roll variety, ~20 deg each way")
    if fit["rms_residual_deg"] > MAX_RMS_RESIDUAL_DEG:
        problems.append(f"holds disagree by {fit['rms_residual_deg']:.2f} deg rms: the board "
                        f"moved during the run, or it was hand-held")
    if problems:
        sys.exit("\nNOT USABLE:\n  " + "\n  ".join(problems))

    if args.write:
        cal["camera_tilt_deg"] = round(fit["tilt_deg"], 2)
        with open(path, "w") as fh:
            json.dump(cal, fh, indent=4)
        print(f"\nwrote camera_tilt_deg = {cal['camera_tilt_deg']} to {path}")


if __name__ == "__main__":
    main()
