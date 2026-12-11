"""Rolling-shutter correction of a gate sighting: each corner put back at the frame's capture time
before the pose is solved again (DET_RS_CORRECT, default off; docs/architecture/vision.md
"Rolling shutter").

WHY. Gollum's IMX477 reads its 1080 rows over DET_RS_READOUT_MS (9.8 ms, measured from run 0185's
own footage: gate-post lean against the gyro yaw rate, 95 % CI 7.6-11.4 ms; not a hardware
measurement). A row lower in the image is exposed later. At 0185's 1.5 m/s that shears a gate by a
pixel or two; at 10-20x the speed the flight's PnP on the sheared corners is 0.09/0.61 m (median/p95)
off at 10x and 0.18/1.17 m at 20x, gate normals 10-18 deg (p95), and the reprojection gates still
accept 98 % (Blender truth of 0185's path, tools/learned/rolling_shutter/rolling_shutter_pnp_check.py).
Correcting each corner with the gyro and the estimator's velocity brings it to 0.011/0.067 m (10x)
and 0.032/0.25 m (20x) in that script.

THE MODEL (the reference script's `gyro_vel_real`, which this module reproduces):
  * row v of an image H rows tall is exposed at  t_v = t_cap + ((v + 0.5) / H - 0.5) * R
    (`row_dt`). t_cap is the MIDDLE row's exposure time: the fix's stamp (camera stamp + cam_dt),
    whose cam_dt (-22 ms) was measured by gyro against optical flow over the whole picture, i.e. its
    mean row. That the readout is centred on t_cap is an ASSUMPTION (the 0185 measurement could not
    place the window in time; only its length). Rows are counted from the top of the picture the
    detector is given, top read first: positive R means lower rows later (the sign the 0185 lean
    fit found). Pixel centres: at 1080 rows v = 539.5 is t_cap; at the 960 tap (540 rows) 269.5.
  * the camera turns at omega and its centre moves at v (OpenCV camera frame, constant over the
    frame). A corner seen at row time t_v along the ray f (undistorted, z = 1) at depth lam is, in the
    camera at t_cap,   P = lam * exp(omega t_v) f + v t_v,   with t_v taken relative to t_cap and
    lam = Y_z / (exp(omega t_v) f)_z from a pose of the gate (Y = R X + t).
  * the corrected corners are P projected through the same lens; the pose is solved again on them.

WHERE IT RUNS. On the detector's observations, after the detector has made them
(gate_detector.GateDetector._rs_correct, called from observe_all with the frame's `motion`
argument), so one routine covers every arm that publishes a pose with its corners -- v1's
solvePnP on the outer or inner square, v2's subset PnP (the V3 chroma / cref / union arms and a
learned-corner GateCorners go through it too) -- and every bearing. Which sightings are published,
trusted, demoted or capped is decided before it and is not revisited, except the far bound, which
runs again on the corrected ranges.

THE SOLVE is a DELTA: the corrected pose is the observation's own pose moved by
  polish(corrected corners, seed) (-) polish(observed corners, seed)
with gate_corners_v2._polish (SOLVEPNP_ITERATIVE restarted until it stops improving), so whatever
solver made the pose (IPPE with a twin choice, leave-one-out, the C++ complete-blob path) keeps its
own answer and only the rolling-shutter part moves it. With no motion the delta is exactly zero.
Two passes, as the reference: the depth of the first from the observation's pose, of the second
from the first's answer.

A sighting without corners (bearing-only, the partial fit, the near-field constructions) is moved
rigidly, as one point at the row time of its centre.

The C++ twin is native/detector_v2/rolling_shutter.cpp (`_gate_v2_native.rs_pose_delta`,
`rs_point`, `rs_pixels`); test_rolling_shutter.py holds the two equal.
"""
import dataclasses
import math

import numpy as np


@dataclasses.dataclass(frozen=True)
class MotionHint:
    """The airframe's motion at a frame's capture time, as the parent knows it.

    BODY frame (forward, right, down), the estimator's: the detector turns it into its own camera
    frame with its own mount tilt and lever arm (`camera_motion`), so the hint does not depend on
    which camera model the worker holds.
      omega_body   rad/s, bias-corrected, the mean over the frame's readout window
      v_body       m/s, the CG's velocity at t_cap (world velocity rotated into the body at t_cap)
    """
    t_cap: float
    omega_body: tuple
    v_body: tuple
    source: str = ""

    def as_tuple(self):
        return (float(self.t_cap), tuple(float(x) for x in self.omega_body),
                tuple(float(x) for x in self.v_body), str(self.source))

    @classmethod
    def from_tuple(cls, t):
        if t is None:
            return None
        if isinstance(t, cls):
            return t
        return cls(float(t[0]), tuple(float(x) for x in t[1]), tuple(float(x) for x in t[2]),
                   str(t[3]) if len(t) > 3 else "")


def row_dt(v_px, img_h, readout_s):
    """Exposure time of image row v relative to t_cap (the middle row), seconds."""
    return ((float(v_px) + 0.5) / float(img_h) - 0.5) * float(readout_s)


def body_to_cv(vec_body, tilt_rad):
    """A body-frame (fwd, right, down) vector into the OpenCV camera frame (right, down, optical
    axis): the inverse of gate_detector._camera_to_body, then the module-to-OpenCV remap (the
    inverse of _cv_cam_to_module_cam)."""
    ct, st = math.cos(tilt_rad), math.sin(tilt_rad)
    x, y, z = (float(c) for c in vec_body)
    mx, my, mz = ct * x - st * z, y, st * x + ct * z      # module camera (fwd, right, down)
    return (my, mz, mx)


def camera_motion(hint, tilt_rad, lever_body):
    """(omega_cv, v_cv): the camera's angular rate and its CENTRE's velocity in the OpenCV camera
    frame. The centre moves at v_body + omega x lever (the lens is 0.12 m ahead of the CG)."""
    w = [float(c) for c in hint.omega_body]
    vb = [float(c) for c in hint.v_body]
    r = [float(c) for c in lever_body]
    vc = (vb[0] + (w[1] * r[2] - w[2] * r[1]),
          vb[1] + (w[2] * r[0] - w[0] * r[2]),
          vb[2] + (w[0] * r[1] - w[1] * r[0]))
    return body_to_cv(w, tilt_rad), body_to_cv(vc, tilt_rad)


def _rot(omega_cv, dt):
    """exp([omega dt]x), by cv2.Rodrigues (the C++ calls cv::Rodrigues: the same arithmetic)."""
    import cv2
    R, _ = cv2.Rodrigues(np.array([[omega_cv[0] * dt], [omega_cv[1] * dt], [omega_cv[2] * dt]], np.float64))
    return R


def _rays(cam, uv):
    """Observed pixels -> undistorted normalised rays (x, y), one per point (gate_corners_v2._Cam)."""
    ideal = cam.undistort(uv)
    K = cam.K
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    return [((float(p[0]) - cx) / fx, (float(p[1]) - cy) / fy) for p in ideal]


def row_rotations(uv, cam, omega_cv, readout_s):
    """Per corner: (rays [(x, y)] undistorted and normalised, dts [s], dRs [3x3] = exp(omega dt))."""
    uv = np.asarray(uv, np.float64).reshape(-1, 2)
    rays = _rays(cam, uv)
    dts = [row_dt(uv[j, 1], cam.h, readout_s) for j in range(uv.shape[0])]
    return rays, dts, [_rot(omega_cv, dt) for dt in dts]


def project_moved(cam, rays, dts, dRs, v_cv, depth=None):
    """P_j = lam_j dR_j f_j + v dt_j (rotation only without `depth`), through the lens: (N, 2)
    observed pixels. Scalar arithmetic in a fixed order, so the C++ twin is bit for bit."""
    K = cam.K
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    ideal = np.empty((len(rays), 2))
    for j in range(len(rays)):
        R, dt = dRs[j], dts[j]
        x, y = rays[j]
        p0 = float(R[0, 0]) * x + float(R[0, 1]) * y + float(R[0, 2])
        p1 = float(R[1, 0]) * x + float(R[1, 1]) * y + float(R[1, 2])
        p2 = float(R[2, 0]) * x + float(R[2, 1]) * y + float(R[2, 2])
        if depth is not None:
            lam = float(depth[j])
            p0 = lam * p0 + float(v_cv[0]) * dt
            p1 = lam * p1 + float(v_cv[1]) * dt
            p2 = lam * p2 + float(v_cv[2]) * dt
        ideal[j, 0] = fx * (p0 / p2) + cx
        ideal[j, 1] = fy * (p1 / p2) + cy
    return cam.redistort(ideal)


def correct_pixels(uv, cam, omega_cv, v_cv, readout_s, depth=None):
    """The corners `uv` (N x 2, observed, distorted pixels of `cam`) as the camera at t_cap would
    have seen them. `depth` (N,): each corner's lam; None = rotation only (no translation term)."""
    rays, dts, dRs = row_rotations(uv, cam, omega_cv, readout_s)
    return project_moved(cam, rays, dts, dRs, v_cv, depth)


def _depths(obj, rvec, tvec, dRs, rays):
    """lam_j = Y_z / (dR_j f_j)_z with Y = R X + t (the reference's depth from a pose)."""
    import cv2
    R, _ = cv2.Rodrigues(np.asarray(rvec, np.float64).reshape(3, 1))
    t = np.asarray(tvec, np.float64).reshape(3)
    out = []
    for j in range(len(rays)):
        X = obj[j]
        yz = (float(R[2, 0]) * float(X[0]) + float(R[2, 1]) * float(X[1]) + float(R[2, 2]) * float(X[2])) + float(t[2])
        x, y = rays[j]
        D = dRs[j]
        fz = float(D[2, 0]) * x + float(D[2, 1]) * y + float(D[2, 2])
        out.append(yz / fz)
    return out


def _compose_delta(rv_b, tv_b, rv_c, tv_c):
    """(R_d, t_d) with  pose_c = (R_d R_b, R_d t_b + t_d): the camera-frame rigid motion that takes
    the polished-observed pose to the polished-corrected one."""
    import cv2
    Rb, _ = cv2.Rodrigues(np.asarray(rv_b, np.float64).reshape(3, 1))
    Rc, _ = cv2.Rodrigues(np.asarray(rv_c, np.float64).reshape(3, 1))
    tb = [float(c) for c in np.asarray(tv_b, np.float64).reshape(3)]
    tc = [float(c) for c in np.asarray(tv_c, np.float64).reshape(3)]
    Rd = np.empty((3, 3))
    for i in range(3):
        for k in range(3):
            Rd[i, k] = (float(Rc[i, 0]) * float(Rb[k, 0]) + float(Rc[i, 1]) * float(Rb[k, 1])
                        + float(Rc[i, 2]) * float(Rb[k, 2]))
    td = np.array([tc[i] - (float(Rd[i, 0]) * tb[0] + float(Rd[i, 1]) * tb[1] + float(Rd[i, 2]) * tb[2])
                   for i in range(3)])
    return Rd, td


def pose_delta(obj, uv, rvec, tvec, cam, omega_cv, v_cv, readout_s, passes=2):
    """The rolling-shutter correction of one posed gate: (R_d, t_d), the rigid motion (OpenCV camera
    frame) to apply to the observation's pose -- position p -> R_d p + t_d, normal n -> R_d n.

    obj (N, 3) the object points the pose was fitted on, uv (N, 2) their observed corners, (rvec,
    tvec) the observation's pose. Identity when nothing moved or a polish fails."""
    import gate_corners_v2 as g2
    obj = np.asarray(obj, np.float64).reshape(-1, 3)
    uv = np.asarray(uv, np.float64).reshape(-1, 2)
    rv0 = np.asarray(rvec, np.float64).reshape(3, 1)
    tv0 = np.asarray(tvec, np.float64).reshape(3, 1)
    K, dist = cam.K, cam.dist
    rays, dts, dRs = row_rotations(uv, cam, omega_cv, readout_s)
    # the base: the same corners through the same undistort / redistort with no motion, so the
    # lens round trip (<= 3e-4 px at the frame's corners, Gollum's calibration) cancels in the delta
    eye = [np.eye(3)] * len(rays)
    uv_rt = project_moved(cam, rays, dts, eye, (0.0, 0.0, 0.0), None)
    rv_b, tv_b = g2._polish(obj, uv_rt, rv0, tv0, K, dist)
    rv, tv = rv0, tv0
    for _ in range(int(passes)):
        lam = _depths(obj, rv, tv, dRs, rays)
        uv_c = project_moved(cam, rays, dts, dRs, v_cv, depth=lam)
        if not np.all(np.isfinite(uv_c)):
            break
        rv, tv = g2._polish(obj, uv_c, rv, tv, K, dist)
    return _compose_delta(rv_b, tv_b, rv, tv)


def point_motion(p_cv, center_uv, cam, omega_cv, v_cv, readout_s):
    """A sighting with no corners, moved as one point at the row of `center_uv` (or, None, of
    p_cv's own projection): (dR, p') with p' = dR p + v dt. Returns (I, p) when the row is unknown."""
    p = [float(c) for c in p_cv]
    if center_uv is not None and all(math.isfinite(float(c)) for c in center_uv):
        v_row = float(center_uv[1])
    elif p[2] > 0.0:
        K = cam.K
        ideal = np.array([[float(K[0, 0]) * (p[0] / p[2]) + float(K[0, 2]),
                           float(K[1, 1]) * (p[1] / p[2]) + float(K[1, 2])]])
        v_row = float(cam.redistort(ideal)[0, 1])
    else:
        return np.eye(3), np.array(p)
    dt = row_dt(v_row, cam.h, readout_s)
    R = _rot(omega_cv, dt)
    q = np.array([(float(R[i, 0]) * p[0] + float(R[i, 1]) * p[1] + float(R[i, 2]) * p[2]) + float(v_cv[i]) * dt
                  for i in range(3)])
    return R, q


def apply_rigid(Rd, td, p):
    """R_d p + t_d (td None: a direction, rotation only), fixed order."""
    p = [float(c) for c in p]
    out = []
    for i in range(3):
        s = float(Rd[i, 0]) * p[0] + float(Rd[i, 1]) * p[1] + float(Rd[i, 2]) * p[2]
        out.append(s if td is None else s + float(td[i]))
    return np.array(out)
