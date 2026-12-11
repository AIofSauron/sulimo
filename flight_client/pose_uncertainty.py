"""A measured pose covariance for every gate fix (2026-10-16, branch pose-uncertainty-in-fusion).

Until now the map fusion weighted a fix by a fixed model (`map_fusion.Noise`: 3 % of range along the ray, 2 % across, a
0.5 m map term) or, for some fits, by one range sigma the detector derived. A fix of the stacked gate 9b read 9-17 %
long and nothing in its weight said so. This module gives each fix the covariance of its OWN corners:

  corner noise  ->  8 x 2 pixel covariance  ->  first-order propagation through the PnP Jacobian
  ->  6-DoF pose covariance (rotation vector, translation; OpenCV camera frame)
  ->  the gate centre's position covariance in the body frame (3 x 3) and the normal's sigma (rad)

THE PROPAGATION. For the fitted pose x = (rvec, tvec) and corners u_i with pixel covariance S_u, the reprojection
Jacobian J = d proj / d x gives the Gauss-Newton / Cramer-Rao covariance  Sigma_x = (J^T S_u^-1 J + Pi)^-1  (Hartley and
Zisserman, ch. 5 and A5; Vakhitov et al. CVPR 2021 for points and lines; Collins and Bartoli 2014 for the planar case).
Pi is a weak prior (1 rad, a few metres) that makes an unobserved direction (three corners, a gate seen edge-on) a LARGE
variance instead of a singular matrix. A fit whose own residual exceeds its model is inflated by the (shrunk) Birge ratio.

THE POSE. The covariance is evaluated at a pose re-fitted from the observation's own corners, seeded with the published
position and normal (Gauss-Newton, a handful of iterations): the published pose is not replaced, and the gap between the two
(`fit_gap_m`) is reported. Nothing here is read from or written to module state: the camera, the gate geometry and the
corner noise model are explicit arguments / members, and every model is a class behind a registry.

WHAT IS NOT HERE: a covariance for a fit with no corners (a partial fit from its fitted lines, a bearing-only blob). The
partial fit's range sigma is the detector's own (`GateObservation.range_sigma_m`, the line-conditioning sigma of the
v3-partial-range-conditioning branch); `partial_cov` turns it into a 3 x 3 with a transverse term from the pixel noise.
"""
import json
import math
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NOISE_FILE = os.path.join(HERE, "corner_noise_pq2.json")

N_SLOTS = 8                      # gate_corners_v2's slots: 0-3 the INNER opening TL, TR, BR, BL; 4-7 the OUTER border
INNER, OUTER = slice(0, 4), slice(4, 8)


# ================================================================== geometry =
@dataclass(frozen=True)
class GateGeometry:
    """The gate's two concentric squares, half sides in metres (the gate_detector constants: 106.25 in outer, 59 in opening)."""
    outer_half_m: float
    inner_half_m: float

    def obj8(self):
        """(8, 3) object points in the gate's own frame (x right, y up, z toward the camera), slot order of uv8."""
        o, i = self.outer_half_m, self.inner_half_m
        sq = lambda h: [[-h, h, 0.0], [h, h, 0.0], [h, -h, 0.0], [-h, -h, 0.0]]     # noqa: E731
        return np.array(sq(i) + sq(o), float)

    @classmethod
    def from_detector(cls):
        import gate_detector as gd
        return cls(float(gd.GATE_HALF_SIZE_M), float(gd.GATE_INNER_HALF_M))


@dataclass(frozen=True)
class CameraGeometry:
    """What the corner pixels need to become a pose: K and the distortion at the pixels' working width, the body -> camera
    mounting tilt (rad, up-positive, rotation about body y), the camera's lever arm from the body origin (body fwd/right/down)."""
    K: np.ndarray
    dist: np.ndarray
    tilt_rad: float
    offset_body_m: np.ndarray
    frame_scale: float = 1.0             # working width / the calibration's native width (0.5 at the 960 tap)

    def cam_to_body(self):
        """3 x 3, module camera frame (fwd, right, down) -> body: gate_detector._camera_to_body's matrix."""
        ct, st = math.cos(self.tilt_rad), math.sin(self.tilt_rad)
        return np.array([[ct, 0.0, st], [0.0, 1.0, 0.0], [-st, 0.0, ct]])

    @classmethod
    def from_detector(cls):
        import gate_detector as gd
        return cls(K=np.array(gd.CAMERA_MATRIX, float), dist=np.asarray(gd.DIST_COEFFS, float).reshape(-1),
                   tilt_rad=float(gd.CAMERA_TILT), offset_body_m=np.asarray(gd.CAM_OFFSET_BODY, float).reshape(3),
                   frame_scale=float(gd.FRAME_SCALE))


# the module camera frame (fwd, right, down) <-> OpenCV's (right, down, fwd)
_MOD_TO_CV = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])


# ============================================================ corner noise ==
@dataclass(frozen=True)
class CornerFeatures:
    """What the noise models read about one fit. Pixel sizes are at the calibration's NATIVE width (1920)."""
    present: np.ndarray                  # (8,) bool
    size_px: float                       # the gate's apparent side, native px (outer if present, else the opening / concentric_k)
    conf8: object = None                 # (8,) the net's keypoint scores, or None (a classical corner has none)
    reproj_px: float = float("nan")      # the fit's own residual, native px
    blur_px: float = float("nan")        # motion blur length across the image, native px (nan: not known)
    kind: str = "classical"              # 'classical' | 'net' | 'v2'


class CornerNoise(ABC):
    """sigma (native px, one number per slot) of each present corner's image error."""
    name = None

    @abstractmethod
    def sigma_px(self, f):
        """(8,) native px; only the present slots are read."""

    def common_mode_px(self, f):
        """The 1-sigma translation shared by every corner of the fit (native px): 0 unless the model has the term."""
        return 0.0


class FixedCornerNoise(CornerNoise):
    """One sigma for every corner: the null model (and the Monte-Carlo tests')."""
    name = "fixed"

    def __init__(self, sigma_px=1.0, common_mode_px=0.0):
        self.s, self.cm = float(sigma_px), float(common_mode_px)

    def sigma_px(self, f):
        return np.full(N_SLOTS, self.s)

    def common_mode_px(self, f):
        return self.cm


class ClassicalCornerNoise(CornerNoise):
    """The classical / v2 line-intersection corners: sigma^2 = floor^2 + (a * size)^2 + (b * blur)^2 + (c * residual)^2,
    all native px. The coefficients are measured (corner_noise_pq2.json, tools/pose_unc/); the residual term is the fit's own
    reprojection error, so a loose blob reads as the loose fit it is."""
    name = "classical"

    def __init__(self, floor_px, size_frac=0.0, blur_gain=0.0, resid_gain=0.0, common_mode_px=0.0,
                 inner_scale=1.0, inner_only_scale=1.0):
        self.floor, self.a, self.b, self.c = float(floor_px), float(size_frac), float(blur_gain), float(resid_gain)
        self.cm, self.inner = float(common_mode_px), float(inner_scale)
        self.inner_only = float(inner_only_scale)          # a fit of the opening's four corners ALONE: a short baseline, a wider sigma

    def sigma_px(self, f):
        blur = 0.0 if not np.isfinite(f.blur_px) else f.blur_px
        res = 0.0 if not np.isfinite(f.reproj_px) else f.reproj_px
        s = math.sqrt(self.floor ** 2 + (self.a * f.size_px) ** 2 + (self.b * blur) ** 2 + (self.c * res) ** 2)
        out = np.full(N_SLOTS, s)
        out[INNER] *= self.inner
        if not np.any(f.present[OUTER]):
            out *= self.inner_only
        return out

    def common_mode_px(self, f):
        return self.cm


class NetCornerNoise(CornerNoise):
    """The learned net's corners: sigma^2 = floor^2 + (a * size)^2 + (g * (1 - conf))^2 + (c * residual)^2 native px, conf the RTMO
    keypoint score of that corner (it orders the corners of one fit), residual the fit's own reprojection error (it sets the level:
    on 0185 the score carries no information about the CORE error, only about gross ones). A corner without a score reads
    conf = `conf_missing`."""
    name = "net"

    def __init__(self, floor_px, size_frac=0.0, conf_gain_px=0.0, conf_missing=0.5, common_mode_px=0.0, inner_scale=1.0,
                 resid_gain=0.0):
        self.floor, self.a, self.g, self.c = float(floor_px), float(size_frac), float(conf_gain_px), float(resid_gain)
        self.conf_missing, self.cm, self.inner = float(conf_missing), float(common_mode_px), float(inner_scale)

    def sigma_px(self, f):
        conf = np.full(N_SLOTS, self.conf_missing) if f.conf8 is None else np.asarray(f.conf8, float)
        conf = np.where(np.isfinite(conf), np.clip(conf, 0.0, 1.0), self.conf_missing)
        res = 0.0 if not np.isfinite(f.reproj_px) else f.reproj_px
        s = np.sqrt(self.floor ** 2 + (self.a * f.size_px) ** 2 + (self.g * (1.0 - conf)) ** 2 + (self.c * res) ** 2)
        s = np.array(s, float)
        s[INNER] *= self.inner
        return s

    def common_mode_px(self, f):
        return self.cm


NOISE_MODELS = {c.name: c for c in (FixedCornerNoise, ClassicalCornerNoise, NetCornerNoise)}


@dataclass(frozen=True)
class PartialNoise:
    """A partial fit (no corners; the opening's four fitted lines) has the detector's own random range sigma
    (GateObservation.partial_range_sigma_m, the v3-partial-range-conditioning branch's 16-draw propagation of a line-end error);
    what that does not carry is the fit's SYSTEMATIC range error, which on 9b at 4.5-8 m reads 9-19 % long: `bias_frac` of the range, added
    in quadrature. `across_px` is the opening centre's pixel error (native px) and `normal_sigma_deg` the normal's tilt sigma."""
    across_px: float
    bias_frac: float
    normal_sigma_deg: float
    model: str = "partial"


@dataclass(frozen=True)
class BearingNoise:
    """A BEARING-ONLY row that has no PnP range behind it (hsv+centroid, nf-pair, nf-corner, bbox, corners+mixed: the blob's centre is
    the centre of what is VISIBLE, not the gate's, once the gate fills or leaves the picture). Measured on 19 rung-4 simulator flights
    against exact truth (tools/pose_unc/bearing_rows.py, README section "Bearing rows"): lateral error rms 0.62 m (inside 3 m, 5 920 rows
    of the fusion's own gate, two flight sets agreeing to 0.01 m), within-pass variance 0.31 m^2 and a pass-shared part 0.05 m^2 over a
    median 16 rows a pass. Rows of one pass are not independent, so a sigma that is honest per row (0.56 m) is overconfident for the
    pass: near_sigma_m = sqrt(0.31 + 0.05 x 16) = 1.05 m makes the pass's sum as uncertain as it is. `range_frac` of the nominal range is
    added in quadrature (the far, small blob), `along_sigma_m` is the ray's (a bearing has no range)."""
    near_sigma_m: float = 1.05
    range_frac: float = 0.06
    along_sigma_m: float = 50.0
    model: str = "bearing"


def noise_from_dict(d):
    """{'model': name, ...its constructor's keywords} -> a CornerNoise. An unknown model raises (construction = PREFLIGHT)."""
    d = dict(d)
    name = d.pop("model", None)
    if name == "partial":
        d.pop("_note", None)
        return PartialNoise(**d)
    if name == "bearing":
        d.pop("_note", None)
        return BearingNoise(**d)
    if name not in NOISE_MODELS:
        raise ValueError("corner noise model %r: one of %s" % (name, sorted(NOISE_MODELS)))
    d.pop("_note", None)
    return NOISE_MODELS[name](**d)


def load_noise_file(path=NOISE_FILE):
    """corner_noise_pq2.json: {'classical': {...}, 'net': {...}, 'provenance': ...} -> {kind: CornerNoise}."""
    with open(path, encoding="utf-8") as fh:
        j = json.load(fh)
    return {k: noise_from_dict(v) for k, v in j.items() if isinstance(v, dict) and "model" in v}


# =========================================================== the covariance ==
@dataclass
class PoseCov:
    """One fix's measured covariance. `pos_cov_body` is the gate centre's position covariance in the BODY frame (the frame of
    Sighting.pos_body), `normal_sigma` the 1-sigma tilt of the gate normal (rad). `cov6` is the OpenCV-camera-frame
    (rvec, tvec) covariance it came from."""
    pos_cov_body: np.ndarray
    normal_sigma: float
    cov6: np.ndarray
    sigma_range_m: float                 # along the camera ray
    sigma_across_m: float                # the larger transverse axis
    n_pts: int
    rms_px: float                        # the re-fit's weighted RMS residual in sigma units (1 = the model's noise)
    inflate: float                       # the Birge factor the covariance was multiplied by
    fit_gap_m: float                     # |re-fitted position - published position|
    cond: float                          # sqrt(max / min eigenvalue) of the position covariance
    reason: str = "ok"


def _projection_jacobian(obj, rvec, tvec, K, dist):
    import cv2
    proj, J = cv2.projectPoints(obj, rvec, tvec, K, dist)
    return proj.reshape(-1, 2), np.asarray(J, float)[:, :6]


def _rodrigues_jac(rv):
    """(9, 3): d vec(R) / d rvec, vec row-major."""
    import cv2
    return np.asarray(cv2.Rodrigues(np.asarray(rv, float).reshape(3, 1))[1], float).T


def _rvec_of(R):
    import cv2
    return cv2.Rodrigues(np.asarray(R, float))[0].reshape(3)


def seed_pose(obj, img, pos_cv, normal_cv, K, dist):
    """(rvec, tvec): t from the published position; the rotation has the published normal as its local z, and the one free angle
    about it (the gate's in-plane rotation) from a scan over 5-degree steps for the lowest reprojection error at that t."""
    import cv2
    n = np.asarray(normal_cv, float)
    n = n / np.linalg.norm(n)
    a = np.cross(n, [0.0, 1.0, 0.0])
    if np.linalg.norm(a) < 1e-6:
        a = np.cross(n, [1.0, 0.0, 0.0])
    a /= np.linalg.norm(a)
    b = np.cross(n, a)
    t = np.asarray(pos_cv, float).reshape(3, 1)
    best, best_e = None, float("inf")
    for deg in range(0, 360, 5):
        al = math.radians(deg)
        y = math.cos(al) * a + math.sin(al) * b
        x = np.cross(y, n)
        R = np.column_stack([x, y, n])
        rv = _rvec_of(R).reshape(3, 1)
        proj, _ = cv2.projectPoints(obj, rv, t, K, dist)
        e = float(np.sum((proj.reshape(-1, 2) - img) ** 2))
        if np.isfinite(e) and e < best_e:
            best, best_e = rv, e
    return (np.zeros(3) if best is None else best.reshape(3)), t.reshape(3)


def polish_pose(obj, img, sig, rvec, tvec, K, dist, cm_var=0.0, iters=20):
    """Weighted Gauss-Newton / Levenberg-Marquardt from (rvec, tvec); the measurement covariance is diag(sig^2) per coordinate
    plus `cm_var` shared by every corner's x (and y). Returns rvec, tvec, S_inv (the 2N x 2N information), r (residual)."""
    n = len(obj)
    S = np.diag(np.repeat(np.asarray(sig, float) ** 2, 2))
    if cm_var > 0.0:
        S = S + cm_var * np.kron(np.ones((n, n)), np.eye(2))
    Si = np.linalg.inv(S)
    rv, tv = np.asarray(rvec, float).reshape(3, 1).copy(), np.asarray(tvec, float).reshape(3, 1).copy()
    lam = 1e-3
    proj, J = _projection_jacobian(obj, rv, tv, K, dist)
    r = (img - proj).reshape(-1)
    c = float(r @ Si @ r)
    for _ in range(iters):
        A = J.T @ Si @ J
        g = J.T @ Si @ r
        step = np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-12), g)
        rv2, tv2 = rv + step[:3].reshape(3, 1), tv + step[3:].reshape(3, 1)
        if tv2[2, 0] <= 0.1:
            lam *= 10.0
            continue
        proj2, J2 = _projection_jacobian(obj, rv2, tv2, K, dist)
        r2 = (img - proj2).reshape(-1)
        c2 = float(r2 @ Si @ r2)
        if c2 < c:
            rv, tv, J, r, c = rv2, tv2, J2, r2, c2
            lam = max(lam * 0.3, 1e-9)
            if float(np.max(np.abs(step))) < 1e-12:
                break
        else:
            lam *= 10.0
            if lam > 1e8:
                break
    # the damped steps stop where the COST stops falling (a comparison good to sqrt(eps) in the flat directions); the covariance is
    # evaluated at the end point, so finish with undamped Gauss-Newton steps taken on the gradient, which are good to eps: they
    # make the end point the minimiser itself (and the same one in the C++ twin, pose_cov.cpp). Only near the optimum.
    for _ in range(10):
        A = J.T @ Si @ J
        g = J.T @ Si @ r
        try:
            step = np.linalg.solve(A, g)
        except np.linalg.LinAlgError:
            break
        if not np.all(np.isfinite(step)) or float(np.max(np.abs(step))) > 1e-3:
            break
        rv2, tv2 = rv + step[:3].reshape(3, 1), tv + step[3:].reshape(3, 1)
        if tv2[2, 0] <= 0.1:
            break
        proj2, J2 = _projection_jacobian(obj, rv2, tv2, K, dist)
        rv, tv, J, r = rv2, tv2, J2, (img - proj2).reshape(-1)
        if float(np.max(np.abs(step))) < 1e-13:
            break
    return rv.reshape(3), tv.reshape(3), Si, r, J


def pose_covariance(J, Si, range_m, prior_rot_rad=1.0, prior_t_m=None):
    """(J^T Si J + Pi)^-1 in the (rvec, tvec) order; Pi the weak prior of the module docstring."""
    pt = max(5.0, 2.0 * range_m) if prior_t_m is None else float(prior_t_m)
    Pi = np.diag([1.0 / prior_rot_rad ** 2] * 3 + [1.0 / pt ** 2] * 3)
    A = J.T @ Si @ J + Pi
    return np.linalg.inv(A)


class PoseUncertainty:
    """The annotator: an observation's corners -> PoseCov. `noise` maps a kind ('classical', 'net', 'v2') to its CornerNoise
    (load_noise_file()); a kind without one gets no covariance (the fusion then uses its fixed model)."""

    def __init__(self, camera, geometry, noise, birge_prior_dof=4.0, min_corners=3, max_gap_frac=0.35):
        self.cam, self.geom = camera, geometry
        noise = dict(noise)
        self.partial = noise.pop("partial", None)
        self.bearing = noise.pop("bearing", None)
        self.noise = noise
        self.obj8 = geometry.obj8()
        self.birge_prior_dof, self.min_corners, self.max_gap_frac = float(birge_prior_dof), int(min_corners), float(max_gap_frac)

    # ---- the observation -> corners
    def _corners(self, o):
        """(slots (n,), pixels (n,2) working px) of the observation's corners, or (None, None)."""
        uv8 = getattr(o, "uv8", None)
        if uv8 is not None:
            uv8 = np.asarray(uv8, float).reshape(N_SLOTS, 2)
            ok = np.all(np.isfinite(uv8), axis=1)
            if ok.sum() >= self.min_corners:
                return np.flatnonzero(ok), uv8[ok]
        c4 = getattr(o, "corners_px", None)
        if c4 is not None:
            c4 = np.asarray(c4, float).reshape(4, 2)
            m = str(getattr(o, "method", ""))
            sl = np.arange(0, 4) if "+inner-solvepnp" in m else np.arange(4, 8)
            if np.all(np.isfinite(c4)):
                return sl, c4
        return None, None

    def _kind(self, o):
        m = str(getattr(o, "method", ""))
        if m.startswith("v2+net") or getattr(o, "corner_conf8", None) is not None:
            return "net"
        return "v2" if m.startswith("v2") else "classical"

    def _features(self, o, slots, kind):
        fs = self.cam.frame_scale
        present = np.zeros(N_SLOTS, bool)
        present[slots] = True
        uv = getattr(o, "uv8", None)
        pts = None
        if uv is not None:
            u = np.asarray(uv, float).reshape(N_SLOTS, 2)
            for lo, hi in ((4, 8), (0, 4)):
                if np.all(np.isfinite(u[lo:hi])):
                    q = u[lo:hi]
                    side = float(np.mean([np.linalg.norm(q[i] - q[(i + 1) % 4]) for i in range(4)]))
                    pts = side if lo == 4 else side / (self.geom.inner_half_m / self.geom.outer_half_m)
                    break
        if pts is None:
            c4 = getattr(o, "corners_px", None)
            if c4 is not None:
                q = np.asarray(c4, float).reshape(4, 2)
                side = float(np.mean([np.linalg.norm(q[i] - q[(i + 1) % 4]) for i in range(4)]))
                pts = side if "+inner-solvepnp" not in str(getattr(o, "method", "")) else side / (self.geom.inner_half_m / self.geom.outer_half_m)
        if pts is None:
            pts = float(math.sqrt(max(float(getattr(o, "area_px", 0.0) or 0.0), 1.0)))
        rp = getattr(o, "reproj_error_px", None)
        return CornerFeatures(present=present, size_px=pts / fs, conf8=getattr(o, "corner_conf8", None),
                              reproj_px=float("nan") if rp is None else float(rp) / fs,
                              blur_px=float(getattr(o, "blur_px", float("nan"))), kind=kind)

    def for_observation(self, o):
        """PoseCov of a ranged observation with corners, else None.

        Two hooks for other estimators of the same gate (external_pose_cov is written by the gate-9 stack stage,
        gate_nine_stage.py; corner_sigma_scale8 by no detector today):
          o.external_pose_cov = (pos_cov_body 3x3, normal_sigma_rad): a pose estimated jointly elsewhere (the rigid stacked-gate-9
              model) brings its own covariance, and it is passed through as it is (reason "external").
          o.corner_sigma_scale8 = 8 factors on the per-corner sigma, slot order of GateGeometry.obj8: an amodal (extrapolated,
              out-of-frame) corner gets a factor above 1, a corner that must not count gets inf (it is dropped)."""
        if not getattr(o, "range_trusted", False):
            return self._bearing_cov(o)
        if getattr(o, "normal_body_xyz", None) is None:
            return None
        ext = getattr(o, "external_pose_cov", None)
        if ext is not None:
            C = np.asarray(ext[0], float).reshape(3, 3)
            w = np.linalg.eigvalsh(0.5 * (C + C.T))
            return PoseCov(pos_cov_body=0.5 * (C + C.T), normal_sigma=float(ext[1]), cov6=np.full((6, 6), np.nan),
                           sigma_range_m=float("nan"), sigma_across_m=float("nan"), n_pts=0, rms_px=float("nan"), inflate=1.0,
                           fit_gap_m=0.0, cond=math.sqrt(max(w[-1], 1e-30) / max(w[0], 1e-30)), reason="external")
        slots, img = self._corners(o)
        scale8 = getattr(o, "corner_sigma_scale8", None)
        if scale8 is not None and slots is not None:
            sc = np.asarray(scale8, float).reshape(N_SLOTS)
            keep = np.isfinite(sc[slots]) & (sc[slots] > 0)
            slots, img = slots[keep], img[keep]
            if len(slots) < self.min_corners:
                slots = None
        if slots is None:
            return self._partial_cov(o)
        kind = self._kind(o)
        model = self.noise.get(kind)
        if model is None:
            return None
        f = self._features(o, slots, kind)
        fs = self.cam.frame_scale
        sig = model.sigma_px(f)[slots] * fs
        if scale8 is not None:
            sig = sig * np.asarray(scale8, float).reshape(N_SLOTS)[slots]
        cm = (model.common_mode_px(f) * fs) ** 2
        # published pose -> OpenCV camera frame
        c2b = self.cam.cam_to_body()
        pos_mod = c2b.T @ (np.asarray(o.pos_body_xyz, float) - self.cam.offset_body_m)
        nrm_mod = c2b.T @ np.asarray(o.normal_body_xyz, float)
        pos_cv, nrm_cv = _MOD_TO_CV @ pos_mod, _MOD_TO_CV @ nrm_mod
        if pos_cv[2] <= 0.1:
            return None
        obj = self.obj8[slots]
        dist = self.cam.dist
        rv0, tv0 = seed_pose(obj, img, pos_cv, nrm_cv, self.cam.K, dist)
        rv, tv, Si, r, J = polish_pose(obj, img, sig, rv0, tv0, self.cam.K, dist, cm_var=cm)
        rng = float(np.linalg.norm(tv))
        gap = float(np.linalg.norm(tv - pos_cv))
        if gap > self.max_gap_frac * rng:
            return PoseCov(np.full((3, 3), np.nan), float("nan"), np.full((6, 6), np.nan), float("nan"), float("nan"),
                           len(slots), float("nan"), 1.0, gap, float("nan"), reason="refit_gap")
        n = len(slots)
        chi2 = float(r @ Si @ r)
        dof = max(2 * n - 6, 0)
        infl = max(1.0, (chi2 + self.birge_prior_dof) / (dof + self.birge_prior_dof))
        cov6 = pose_covariance(J, Si, rng) * infl
        return self._to_body(cov6, rv, tv, n, math.sqrt(chi2 / max(2 * n, 1)), infl, gap)

    def _bearing_cov(self, o):
        """A bearing-only row with no PnP range behind it: an isotropic across-the-ray sigma (BearingNoise) and the bearing's own huge
        along-the-ray sigma. None for a bearing that carries a PnP length (a demoted fit: the fixed model's 0.6 m already covers its
        0.35 m rms) or with no BearingNoise."""
        m = str(getattr(o, "method", ""))
        if self.bearing is None or "solvepnp" in m or "+pnp" in m:
            return None
        pos = getattr(o, "pos_body_xyz", None)
        if pos is None or not np.all(np.isfinite(pos)):
            return None
        pc = np.asarray(pos, float) - self.cam.offset_body_m
        r = float(np.linalg.norm(pc))
        if r < 1e-6:
            return None
        u = pc / r
        s = math.hypot(self.bearing.near_sigma_m, self.bearing.range_frac * r)
        C = s * s * (np.eye(3) - np.outer(u, u)) + self.bearing.along_sigma_m ** 2 * np.outer(u, u)
        return PoseCov(pos_cov_body=C, normal_sigma=float("nan"), cov6=np.full((6, 6), np.nan), sigma_range_m=self.bearing.along_sigma_m,
                       sigma_across_m=s, n_pts=0, rms_px=float("nan"), inflate=1.0, fit_gap_m=0.0, cond=self.bearing.along_sigma_m / s,
                       reason="ok")

    def _partial_cov(self, o):
        """A partial fit's covariance from the detector's own range sigma (PartialNoise); None for anything else."""
        ps = getattr(o, "partial_range_sigma_m", None)
        if self.partial is None or "partial" not in str(getattr(o, "method", "")) or ps is None or not np.isfinite(ps):
            return None
        pc = np.asarray(o.pos_body_xyz, float) - self.cam.offset_body_m
        r = float(np.linalg.norm(pc))
        if r < 1e-6:
            return None
        s_r = math.hypot(float(ps), self.partial.bias_frac * r)
        C = partial_cov(o.pos_body_xyz, s_r, self.partial.across_px * self.cam.frame_scale, self.cam.K[0, 0], self.cam.offset_body_m)
        u = pc / r
        s_across = r * self.partial.across_px * self.cam.frame_scale / float(self.cam.K[0, 0])
        w = np.linalg.eigvalsh(C)
        return PoseCov(pos_cov_body=C, normal_sigma=math.radians(self.partial.normal_sigma_deg), cov6=np.full((6, 6), np.nan),
                       sigma_range_m=s_r, sigma_across_m=s_across, n_pts=0, rms_px=float("nan"), inflate=1.0, fit_gap_m=0.0,
                       cond=math.sqrt(max(w[-1], 1e-30) / max(w[0], 1e-30)), reason="ok")

    def _to_body(self, cov6, rv, tv, n, rms, infl, gap):
        c2b = self.cam.cam_to_body()
        M = c2b @ _MOD_TO_CV.T                               # OpenCV camera -> module camera -> body
        Ct = M @ cov6[3:6, 3:6] @ M.T
        Ct = 0.5 * (Ct + Ct.T)
        # the gate normal is column 2 of R(rvec); its first-order dependence on rvec is the Rodrigues Jacobian's rows 2, 5, 8
        # (cv2 returns d vec(R) / d rvec transposed; vec is row-major)
        Jn = _rodrigues_jac(rv)[[2, 5, 8], :]
        Cn = Jn @ cov6[:3, :3] @ Jn.T
        sig_n = math.sqrt(max(float(np.trace(Cn)) / 2.0, 0.0))
        u = (M @ tv)
        u = u / np.linalg.norm(u)
        s_range = math.sqrt(max(float(u @ Ct @ u), 0.0))
        Pt = Ct - np.outer(u, u) * (u @ Ct @ u)
        ev = np.linalg.eigvalsh(0.5 * (Pt + Pt.T))
        s_across = math.sqrt(max(float(ev[-1]), 0.0))
        w = np.linalg.eigvalsh(Ct)
        return PoseCov(pos_cov_body=Ct, normal_sigma=sig_n, cov6=cov6, sigma_range_m=s_range, sigma_across_m=s_across,
                       n_pts=n, rms_px=rms, inflate=infl, fit_gap_m=gap,
                       cond=math.sqrt(max(w[-1], 1e-30) / max(w[0], 1e-30)))


def native_config(unc):
    """The dictionary native/detector_v2's `pose_cov_config_from` reads (the C++ annotator, pose_cov.cpp): this annotator's camera and
    gate geometry, its noise models and its partial model, as plain numbers. A noise kind that is not classical or net (the fixed
    model) has no C++ twin and raises here, at construction (PREFLIGHT)."""
    cam, geo = unc.cam, unc.geom
    d = dict(K=np.asarray(cam.K, float).reshape(9).tolist(), dist=np.asarray(cam.dist, float).reshape(-1).tolist(),
             tilt_rad=float(cam.tilt_rad), offset_body_m=np.asarray(cam.offset_body_m, float).reshape(3).tolist(),
             frame_scale=float(cam.frame_scale), outer_half_m=float(geo.outer_half_m), inner_half_m=float(geo.inner_half_m),
             birge_prior_dof=float(unc.birge_prior_dof), min_corners=int(unc.min_corners), max_gap_frac=float(unc.max_gap_frac))
    for kind, m in unc.noise.items():
        if isinstance(m, ClassicalCornerNoise):
            d[kind] = dict(net=False, floor_px=m.floor, size_frac=m.a, blur_gain=m.b, resid_gain=m.c, common_mode_px=m.cm,
                           inner_scale=m.inner, inner_only_scale=m.inner_only)
        elif isinstance(m, NetCornerNoise):
            d[kind] = dict(net=True, floor_px=m.floor, size_frac=m.a, conf_gain_px=m.g, conf_missing=m.conf_missing,
                           resid_gain=m.c, common_mode_px=m.cm, inner_scale=m.inner)
        else:
            raise ValueError("corner noise kind %r (%s) has no C++ twin: classical and net only" % (kind, type(m).__name__))
    if unc.bearing is not None:
        d["bearing"] = dict(near_sigma_m=unc.bearing.near_sigma_m, range_frac=unc.bearing.range_frac, along_sigma_m=unc.bearing.along_sigma_m)
    if unc.partial is not None:
        d["partial"] = dict(across_px=unc.partial.across_px, bias_frac=unc.partial.bias_frac, normal_sigma_deg=unc.partial.normal_sigma_deg)
    return d


def from_noise_file(path):
    """The board's annotator: the detector's own geometry (gate_detector's constants at its working width) and `path`'s noise."""
    return PoseUncertainty(CameraGeometry.from_detector(), GateGeometry.from_detector(), load_noise_file(path))


def partial_cov(pos_body, range_sigma_m, across_sigma_px, K_fx, cam_offset_body):
    """3 x 3 body-frame covariance of a fit with no corners: along the camera ray the detector's own range sigma, across it the
    pixel noise of the opening's centre at that range (r * sigma_px / fx). The ray is from the camera (the lever arm taken off)."""
    pc = np.asarray(pos_body, float) - np.asarray(cam_offset_body, float)
    r = float(np.linalg.norm(pc))
    u = pc / max(r, 1e-9)
    s_t = r * float(across_sigma_px) / float(K_fx)
    return np.eye(3) * s_t ** 2 + np.outer(u, u) * (float(range_sigma_m) ** 2 - s_t ** 2)
