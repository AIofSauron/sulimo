"""Quaternion / rotation helpers: the repo's locked convention, in one place.

Hamilton order (w, x, y, z); `quat_to_rot` returns the BODY->WORLD matrix.
World is NED. These bodies are byte-identical to the ones they came from --
ekf.py held them until 2026-09-20, and eskf15.py imported them from there with
a note that a second copy would be a latent divergence. That note still stands;
this module is the one copy.

ekf.py was the Round-2 / VQ2 estimator (odometry + drift KF + landmark map).
Its ESKF class had no consumer once the sim client went, and its module-level
import from eskf15.py against eskf15.py's deferred import back was the repo's
only import cycle. Moving these seven functions out let the rest of it go.
"""
import numpy as np

G_NED = np.array([0.0, 0.0, 9.81])       # gravity, NED (down positive)


def quat_to_rot(q):
    qw, qx, qy, qz = q
    return np.array([
        [1 - 2*(qy*qy + qz*qz),  2*(qx*qy - qz*qw),      2*(qx*qz + qy*qw)    ],
        [2*(qx*qy + qz*qw),      1 - 2*(qx*qx + qz*qz),  2*(qy*qz - qx*qw)    ],
        [2*(qx*qz - qy*qw),      2*(qy*qz + qx*qw),      1 - 2*(qx*qx + qy*qy)],
    ])


def quat_normalize(q):
    n = np.linalg.norm(q)
    return q / n if n > 1e-12 else np.array([1.0, 0.0, 0.0, 0.0])


def quat_mul(q1, q2):
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ])


def quat_from_rotvec(rv):
    angle = np.linalg.norm(rv)
    if angle < 1e-8:
        return quat_normalize(np.array([1.0, rv[0]/2.0, rv[1]/2.0, rv[2]/2.0]))
    axis = rv / angle
    half = angle / 2.0
    return np.array([np.cos(half), *(axis * np.sin(half))])


def quat_to_euler(q):
    """Standard aerospace ZYX (yaw-pitch-roll) extraction -> (roll, pitch, yaw)."""
    qw, qx, qy, qz = q
    roll = np.arctan2(2*(qw*qx + qy*qz), 1 - 2*(qx*qx + qy*qy))
    sinp = 2*(qw*qy - qz*qx)
    pitch = np.arcsin(np.clip(sinp, -1.0, 1.0))
    yaw = np.arctan2(2*(qw*qz + qx*qy), 1 - 2*(qy*qy + qz*qz))
    return float(roll), float(pitch), float(yaw)


def euler_to_quat(roll, pitch, yaw):
    cr, sr = np.cos(roll/2), np.sin(roll/2)
    cp, sp = np.cos(pitch/2), np.sin(pitch/2)
    cy, sy = np.cos(yaw/2), np.sin(yaw/2)
    return np.array([
        cr*cp*cy + sr*sp*sy,
        sr*cp*cy - cr*sp*sy,
        cr*sp*cy + sr*cp*sy,
        cr*cp*sy - sr*sp*cy,
    ])


def skew(v):
    return np.array([
        [0.0, -v[2], v[1]],
        [v[2], 0.0, -v[0]],
        [-v[1], v[0], 0.0],
    ])
