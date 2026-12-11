#!/usr/bin/env python3
"""camera_measure.py -- a gate's distance and orientation from its corner pixels, through one drone's own camera.

Why this exists: a gate's range is (focal length x gate size / size in pixels), its bearing is the pixel's offset from the principal
point, and its orientation is how the corners foreshorten. So the camera's intrinsics fix every distance and orientation in a
map: a focal length 1 % long reads every range 1 % long (sideways offsets are unchanged, so a whole map grows by less, about 0.65 % on the
PQ1 course). A walk's sightings are therefore re-solved here from the pixels the
detector logged (`walk_sight`), through the calibration the drone itself ran on (`walk_camera`):

    * a map says which calibration made it, by file and sha256, and a walk can be solved again through a better one, with no new walk;
    * each fix gets a covariance from its own geometry: pixel noise through the projection's Jacobian, the distortion included.
      So a far gate's range is trusted less than its bearing by exactly what the camera can see, with no range model tuned by hand.

The model is the flight detector's (flight_client/gate_detector.py), checked against it in test_walk.py: the same corners
(gate_corners_v2's eight slots, or the classical 4-corner square), the same cv2 projection and distortion, K scaled to the
working frame as flight_client/camera_model.py scales it, and body = Ry(tilt) * camera + the lever arm.

    Camera.from_file(path).scaled(960)                         a calibration, at the tap's pixels
    solve(cam, uv, obj, ...)                                   one sighting
    measure_rows(walk_sight_dataframe, cam)                    a run's

Needs numpy, cv2 and pandas.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np

GATE_OUTER_HALF_M = 2.69875 / 2.0     # gate_detector.GATE_HALF_SIZE_M, 106.25 in taped (calibration/README.md)
GATE_INNER_HALF_M = 1.49860 / 2.0     # gate_detector.GATE_INNER_HALF_M, 59 in
GATE_DEPTH_HALF_M = 0.05              # map_fusion.GATE_DEPTH_HALF_M: from the printed face to the gate's mid-plane


def _square(h):
    """Object frame: x right and y up as the camera sees it, so +z points at the camera. TL, TR, BR, BL."""
    return np.array([[-h, h, 0.0], [h, h, 0.0], [h, -h, 0.0], [-h, -h, 0.0]])


OBJ_INNER, OBJ_OUTER = _square(GATE_INNER_HALF_M), _square(GATE_OUTER_HALF_M)
OBJ_SLOTS = np.vstack([OBJ_INNER, OBJ_OUTER])     # gate_corners_v2's slot order: 0-3 the inner opening, 4-7 the outer border

# OpenCV's camera frame (right, down, forward) -> the flight code's (forward, right, down): gate_detector._cv_cam_to_module_cam
_CV_TO_MODULE = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
_LM = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 200, 1e-10)


class CameraError(ValueError):
    """A calibration a map must not be measured through."""


def ry(a):
    """The body <- camera tilt rotation, gate_detector._camera_to_body's."""
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


@dataclass(frozen=True)
class Camera:
    """One drone's camera, at the pixels of a frame `width` wide."""

    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    dist: np.ndarray
    tilt_rad: float               # the mount's tilt against the IMU, up-positive
    offset_body: np.ndarray       # the lever arm, body FRD, m
    source: str = ""
    sha256: str = ""
    native_width: int = 0

    @classmethod
    def from_json(cls, text, source=""):
        """calibrate_camera.py's JSON. Raises CameraError where flight's loader would have fallen back."""
        try:
            c = json.loads(text)
            k = np.asarray(c["camera_matrix"], float).reshape(3, 3)
            w, h = int(c["image_width"]), int(c["image_height"])
            dist = np.asarray(c.get("distortion_coefficients") or [], float).ravel()
            tilt, off = c["camera_tilt_deg"], c["camera_offset_body_m"]
        except (KeyError, TypeError, ValueError) as e:
            raise CameraError(f"{source or 'calibration'}: not a usable camera calibration ({e!r})") from e
        if not (k[0, 0] > 0 and k[1, 1] > 0 and w > 0 and h > 0):
            raise CameraError(f"{source}: its focal lengths or image size are not positive")
        if not np.any(dist):
            raise CameraError(f"{source}: no lens distortion, so not a measured camera")
        return cls(float(k[0, 0]), float(k[1, 1]), float(k[0, 2]), float(k[1, 2]), w, h, dist, math.radians(float(tilt)),
                   np.asarray(off, float).reshape(3), str(source), hashlib.sha256(text.encode("utf-8")).hexdigest(), w)

    @classmethod
    def from_file(cls, path):
        return cls.from_json(Path(path).read_text(encoding="utf-8"), str(path))

    def scaled(self, width):
        """At frames `width` wide: camera_model's rule (fx, fy, cx, cy scale, the distortion does not; it is on normalised coordinates)."""
        if not width or width == self.width:
            return self
        s = float(width) / self.width
        return replace(self, fx=self.fx * s, fy=self.fy * s, cx=self.cx * s, cy=self.cy * s, width=int(round(self.width * s)),
                       height=int(round(self.height * s)))

    @property
    def K(self):
        return np.array([[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]])

    @property
    def body_from_cv(self):
        return ry(self.tilt_rad) @ _CV_TO_MODULE


def solve(cam, uv, obj, conf=None, hint_normal_body=None, sigma_px=1.0, mid_plane=True):
    """One gate from N >= 4 corners: `uv` (N, 2) distorted pixels, `obj` (N, 3) their places on the gate's face.

    Returns None when the view does not determine a pose, else pos_body (m, the gate's centre, FRD, its mid-plane by default so that a
    gate seen from both sides lands in one place), normal_body (toward the camera), cov_body (3 x 3, m^2, from the pixels alone),
    sig_yaw (rad, the normal's yaw), reproj_px (rms), n.

    A planar target has two poses, and when the gate is far the pixels hardly tell them apart. The one that fits best is taken; among
    those that fit equally (within twice the best, or 0.5 px), the one nearest `hint_normal_body`, the detector's, which has seen the frame."""
    uv = np.asarray(uv, float).reshape(-1, 2)
    obj = np.asarray(obj, float).reshape(-1, 3)
    n = len(uv)
    if n < 4:
        return None
    K, dist, rot = cam.K, cam.dist, cam.body_from_cv
    # Starts: IPPE's two branches and SQPnP's. IPPE alone stalls up to 1.3 m off on a gate seen with no camera pitch or roll at all, an
    # upright gate from a level camera, on OpenCV 4.5 and 4.13 alike, and no polish recovers it; with SQPnP's start, none of ~1000 such views did.
    sols = []
    for flag in (cv2.SOLVEPNP_IPPE, cv2.SOLVEPNP_SQPNP):
        try:
            ok, rs, ts, _ = cv2.solvePnPGeneric(obj, uv, K, dist, flags=flag)
        except cv2.error:
            continue
        if ok:
            sols += [(r, t) for r, t in zip(rs, ts) if np.isfinite(r).all() and np.isfinite(t).all()]
    if not sols:
        return None
    # each start polished, then judged by how well it fits; the hint only breaks a tie between branches the pixels cannot tell apart
    fits = []
    for r0, t0 in sols:
        try:
            ok, r1, t1 = cv2.solvePnP(obj, uv, K, dist, r0.copy(), t0.copy(), useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
            rv_, tv_ = cv2.solvePnPRefineLM(obj, uv, K, dist, r1 if ok else r0.copy(), t1 if ok else t0.copy(), criteria=_LM)
        except cv2.error:
            continue
        if not (np.isfinite(rv_).all() and np.isfinite(tv_).all()) or float(np.ravel(tv_)[2]) <= 0.0:
            continue
        pj, _ = cv2.projectPoints(obj, rv_, tv_, K, dist)
        fits.append((float(np.sqrt(((uv - pj.reshape(-1, 2)) ** 2).sum(axis=1).mean())), rv_, tv_))
    if not fits:
        return None
    least = min(f[0] for f in fits)
    tied = [f for f in fits if f[0] <= max(2.0 * least, 0.5)]
    hint = None
    if hint_normal_body is not None and np.linalg.norm(hint_normal_body) > 0.5:
        hint = np.asarray(hint_normal_body, float) / np.linalg.norm(hint_normal_body)

    def pick(f):
        nb = rot @ cv2.Rodrigues(f[1])[0][:, 2]
        return abs(float(nb @ hint)) if hint is not None else -f[0]

    _, rv, tv = max(tied, key=pick)
    proj, jac = cv2.projectPoints(obj, rv, tv, K, dist)
    res = uv - proj.reshape(-1, 2)
    rms = float(np.sqrt((res ** 2).sum(axis=1).mean()))

    # the covariance of (rvec, tvec), from the fit's own residual when that is worse than the pixel noise
    s = max(float(sigma_px), math.sqrt(float((res ** 2).sum()) / max(2 * n - 6, 1)))
    w = np.ones(n) if conf is None else np.where(np.asarray(conf, float).reshape(-1) >= 2.0, 1.0, 1.0 / 1.5)
    j6 = jac[:, :6] * np.repeat(w, 2)[:, None] / s
    a = j6.T @ j6
    d = np.sqrt(np.maximum(np.diag(a), 1e-30))       # rvec and tvec have different units: condition on the scaled matrix
    try:
        if np.linalg.cond(a / d[:, None] / d[None, :]) > 1e10:
            return None
        c = np.linalg.inv(a)
    except np.linalg.LinAlgError:
        return None

    r_ = cv2.Rodrigues(rv)[0]
    t = np.asarray(tv, float).reshape(3)
    n_body = rot @ r_[:, 2]
    pos = rot @ t + cam.offset_body
    if mid_plane:
        # to the mid-plane: along the normal away from the camera (map_fusion.to_mid_plane)
        away = n_body if float(n_body @ (pos - cam.offset_body)) > 0.0 else -n_body
        pos = pos + GATE_DEPTH_HALF_M * away

    def yaw_of(v):
        q = rot @ cv2.Rodrigues(v)[0][:, 2]
        return math.atan2(q[1], q[0])

    h = 1e-6
    dyaw = np.zeros(3)
    for i in range(3):
        e = np.zeros(3)
        e[i] = h
        dy = yaw_of(rv.ravel() + e) - yaw_of(rv.ravel() - e)
        dyaw[i] = ((dy + math.pi) % (2.0 * math.pi) - math.pi) / (2.0 * h)
    return dict(pos_body=pos, normal_body=n_body, cov_body=rot @ c[3:, 3:] @ rot.T, sig_yaw=math.sqrt(max(float(dyaw @ c[:3, :3] @ dyaw), 0.0)),
                reproj_px=rms, n=n)


_UV = [c for i in range(8) for c in (f"u{i}", f"v{i}")]
_VIS = [f"vis{i}" for i in range(8)]
_C4 = [c for i in range(4) for c in (f"c{i}u", f"c{i}v")]
COV = ("cxx", "cxy", "cxz", "cyy", "cyz", "czz")


def _points(uv8, vis8, c4, method):
    """(pixels, object points, confidence) of one logged sighting, or None when it has no usable corners."""
    ok = np.isfinite(uv8).all(axis=1) & (vis8 > 0)
    if ok.sum() >= 4:
        return uv8[ok], OBJ_SLOTS[ok], vis8[ok]
    m = str(method)
    if np.isfinite(c4).all() and m.endswith("solvepnp"):
        # the classical cascade's two square fits: `...+solvepnp` the outer border, `...+inner-solvepnp` the opening (gate_detector.observe_all).
        # Its other methods (chamfer, near-field, partial) are not proven to be a whole square, and a wrong square is a wrong range.
        return c4, (OBJ_INNER if m.endswith("inner-solvepnp") else OBJ_OUTER), np.full(4, 2.0)
    return None


def measure_rows(w, cam, sigma_px=1.0):
    """`walk_sight` rows -> one row per sighting with the solved fix: zx, zy, zz (body, m), r, nx, ny, nz, the 3 x 3 covariance in six
    columns, sig_yaw, cam_reproj_px, n_corners, solved (False: no usable corners). Columns px..nz and method pass through."""
    import pandas as pd                 # here: `solve` runs on a board's python, which has none

    uv = w[_UV].to_numpy(float).reshape(-1, 8, 2)
    vis = w[_VIS].to_numpy(float)
    c4 = w[_C4].to_numpy(float).reshape(-1, 4, 2)
    hints = w[["nx", "ny", "nz"]].to_numpy(float)
    meth = w["method"].astype(str).to_numpy()
    n = len(w)
    z, nn, cov = np.full((n, 3), np.nan), np.full((n, 3), np.nan), np.full((n, 6), np.nan)
    sy, rp, cnt = np.full(n, np.nan), np.full(n, np.nan), np.zeros(n, int)
    for i in range(n):
        pts = _points(uv[i], vis[i], c4[i], meth[i])
        if pts is None:
            continue
        r = solve(cam, pts[0], pts[1], conf=pts[2], hint_normal_body=hints[i], sigma_px=sigma_px)
        if r is None:
            continue
        z[i], nn[i], sy[i], rp[i], cnt[i] = r["pos_body"], r["normal_body"], r["sig_yaw"], r["reproj_px"], r["n"]
        c = r["cov_body"]
        cov[i] = c[0, 0], c[0, 1], c[0, 2], c[1, 1], c[1, 2], c[2, 2]
    out = pd.DataFrame({"zx": z[:, 0], "zy": z[:, 1], "zz": z[:, 2], "r": np.linalg.norm(z, axis=1), "cam_nx": nn[:, 0], "cam_ny": nn[:, 1],
                        "cam_nz": nn[:, 2], "sig_yaw": sy, "cam_reproj_px": rp, "n_corners": cnt, "solved": cnt >= 4})
    for k, name in enumerate(COV):
        out[name] = cov[:, k]
    return out


def agreement(w, m):
    """The re-solved fixes against the detector's own on the board: the check that both went through the same camera.
    Medians of the range difference (fraction) and the angle between the normals (deg), over the solved rows."""
    ok = m.solved.to_numpy(bool)
    if not ok.any():
        return dict(n=0, range_frac=float("nan"), normal_deg=float("nan"))
    p = w.loc[ok, ["px", "py", "pz"]].to_numpy(float)
    q = m.loc[ok, ["zx", "zy", "zz"]].to_numpy(float)
    rp, rq = np.linalg.norm(p, axis=1), np.linalg.norm(q, axis=1)
    a = w.loc[ok, ["nx", "ny", "nz"]].to_numpy(float)
    b = m.loc[ok, ["cam_nx", "cam_ny", "cam_nz"]].to_numpy(float)
    has = np.linalg.norm(a, axis=1) > 0.5
    ang = np.degrees(np.arccos(np.clip(np.abs((a[has] * b[has]).sum(axis=1)), 0.0, 1.0))) if has.any() else np.array([np.nan])
    # the re-solve is at the gate's mid-plane and the board's fix on its face
    return dict(n=int(ok.sum()), range_frac=float(np.median((rq - GATE_DEPTH_HALF_M - rp) / rp)), normal_deg=float(np.median(ang)))
