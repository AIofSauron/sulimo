"""Corner-centric gate corner extraction (v2), opt-in, no detector changes.

WHY THIS MODULE EXISTS. Measured on session 0044 against human-verified
labels, the classical path in `gate_detector.py` throws corners away for
POLICY reasons, not because the image lacks them:

  * 59 % of the misses are blobs whose bbox touches the frame border -- the
    quad path is skipped entirely for those;
  * 31 % are merged blobs whose hull is not square, so `solvePnP` rejects the
    fit at 12-29 px and the CORNERS go out with the POSE;
  * the whole-quad edge refiner (`gate_detector.refine_quad_edges`, :1665)
    aborts the whole square when ONE edge cannot be measured;
  * `approxPolyDP` must return exactly 4 vertices or the contour is refused.

The principle here is the inverse: CORNERS ARE THE PRODUCT. A square-level
test may DEMOTE a corner (vis 2 -> 1) or flag it in `reasons`, never delete
it. A 2-corner gate is a valid result. The pose is QA, not a gate.

WHAT IS PORTED, AND FROM WHERE. Flight code cannot import `tools/learned`,
so every algorithm below is a numpy+cv2 port with its origin cited:

  fit_quad / quad_candidates   tools/learned/label/multigate_seeder.py:552,576
  solve_square (IPPE_SQUARE)   tools/learned/label/geometry.py:317
  obj_gate8 / obj_square       tools/learned/label/geometry.py:135, :112
  solve_subset                 tools/learned/label/geometry.py:486
  has_general_position_quad    tools/learned/label/geometry.py:457
  refine_corner_edges          tools/learned/label/cotracker_runner.py:755
  _edge_crossings_from_corner  tools/learned/label/cotracker_runner.py:658
  _fit_line_tls / _line_intersect
                               flight_client/gate_detector.py:1480, :1500
                               (same function, tools/.../cotracker_runner.py:632)
  pnp_check (leave-one-out)    tools/learned/label/propagate_cli.py:450
  undistort_px / _redistort_px flight_client/gate_detector.py:181, :1645
                               (re-derived here bound to the CALLER's K/dist
                               rather than the detector's module globals, so
                               this module never imports gate_detector)

DECISIONS cited: D-01 (the 8-slot keypoint order, inner opening first),
D-14 (the two squares are modelled concentric), D-20 (refine in the ideal
image, put the corner back in the observed one), D-38 (the IPPE_SQUARE
singularity at fronto-parallel: the DLT rescue below is why a fronto gate
still solves), D-48/D-97 (the LM fit absorbs ~64 % of one bad corner, so
leave-one-out, not worst-residual, finds it), D-84/D-96 (per-corner edge
refinement: a square with 1-3 corners is still refinable).

SLOT ORDER (D-01, `config/gate.yaml`), DIFFERENT FROM `gate_detector`:

    0..3  INNER opening TL, TR, BR, BL     (1.4986 m)
    4..7  OUTER border  TL, TR, BR, BL     (2.69875 m)

`gate_detector._PNP8_OBJ_8` (:1872) is OUTER-first; anything crossing between
the two must reorder. This module is self-consistent end to end.
"""

from __future__ import annotations

import dataclasses
import itertools
import math

import cv2
import numpy as np

import params


__all__ = [
    "GateCorners", "CornerConfig", "SubsetSolution",
    "extract_corners", "detect_gates_v2",
    "INNER_IDX", "OUTER_IDX", "SLOT_NAMES",
]

INNER_IDX = (0, 1, 2, 3)
OUTER_IDX = (4, 5, 6, 7)
_TL, _TR, _BR, _BL = 0, 1, 2, 3
SLOT_NAMES = ("inner TL", "inner TR", "inner BR", "inner BL",
              "outer TL", "outer TR", "outer BR", "outer BL")

# --- refiner constants, verbatim from cotracker_runner.py:608-616 ----------
_REF_HALF_W_PX = 8.0        # profile half-width across the edge, at least
_REF_HALF_W_FRAC = 0.02     # ... and this much of the edge, up to
_REF_HALF_W_MAX = 24.0      # ... this, so a near gate's coarse line is caught
_REF_STEP_PX = 0.5          # sample spacing along the profile
_REF_SAMPLES = 32           # profiles per edge (arms get clipped, so be dense)
_REF_MIN_CONTRAST = 25.0    # red-dominance units between the two plateaus
_REF_MIN_PTS = 8            # edge crossings needed for a line
_REF_RESID_PX = 1.5         # outlier bar on the line fit
_REF_MIN_ARM_PX = 10.0      # an edge shorter than this has no plateaus
_REF_ARM_FALLBACK_LO = 0.06  # the clipped-edge lower bound, see _edge_crossings
_MIN_SIN = 0.15             # near-parallel lines do not intersect (~8.6 deg)

# --- line-method constants -------------------------------------------------
_GAP_PX = 2.0               # a bigger step between consecutive boundary points
                            # means points were removed (border / split seam)
_LINE_MIN_PTS = 6           # points needed to trust one TLS segment
_MERGE_ANG_DEG = 8.0        # collinear-merge tolerance
_MERGE_OFF_PX = 2.0
_EDGE_INLIER_PX = 2.5       # a segment this far off the edge's longest run is
_EDGE_INLIER_DEG = 12.0     # not on that edge (a leg, a reflection, a neighbour)
_COS_ALONG = math.cos(math.radians(25.0))   # 'parallel to the frame edge'
_LINE_MIN_RUN_ABS = 24.0    # a contact with the frame border shorter than
                            # this is a corner grazing it, not a cut
_CONCENTRIC_K = 1.4986 / 2.69875     # config/gate.yaml:concentric_k
_RING_FRAC = 0.5 * (1.0 - _CONCENTRIC_K)   # ring thickness / outer side


# ==========================================================================
# Public dataclasses
# ==========================================================================

@dataclasses.dataclass
class CornerConfig:
    inner_m: float = 1.4986
    outer_m: float = 2.69875
    border_margin_px: float = 3.0
    min_quad_area_px: float = 100.0
    line_min_run_px: float = 12.0
    line_eps_px: float = 3.0
    refine: bool = True
    refine_arm_frac: tuple = (0.20, 0.80)
    refine_max_shift_frac: float = 0.04
    trusted_reproj_px: float = 4.0  # on the MAX residual (D-23). 2.0 until 2026-09-19: it sat on
                                    # the median of a clean 8 m fit (Gollum 0077: 1.8-2.3 px max on
                                    # gate 1 from the pad) and withheld half the good fits; 3.0
                                    # until 2026-09-20 pm. The 2-3 px band ranges as well as 1-2 px
                                    # (p90 0.18 vs 0.13 m against the classical's fix on the same
                                    # frame, 2189 fits), 3-4 px is 16 fits at 0.57 m, past 4 px the
                                    # errors are metres (GATE_DETECTOR_V2.md "the trust bar"). 4.0
                                    # admits that 3-4 px band, asked for 2026-09-20 pm: its cost
                                    # is those fits at 3x the range error, unmeasured in flight.
                                    # The same number in VerdictConfig.reproj_trusted_px and
                                    # gate_v2_core.hpp (test_gate_v2_native_defaults holds them equal)
    demote_reproj_px: float = 3.0
    max_normal_tilt_z: float = 0.45
    derive_missing_square: bool = True
    # DET_V3_GRAVITY_POSE (gate_gravity_pose.py; off): with the frame's Upright, a pose from THREE refiner-confirmed
    # corners and the world's vertical where the flown path finds none (fewer than four corners). The native module
    # takes it through config()'s `corners` dict only when on, so off the dict is what it was.
    gravity_pose: bool = False
    gravity_reproj_px: float = 2.5
    # DET_V3_GRAVITY_DROP_ONE (off): with the frame's Upright and FOUR or more refiner-confirmed corners whose own pose is
    # not trustable (one corner the refiner snapped onto another gate's edge or a post drags the fit past its bar and
    # the leave-one-out demotes all of them), the gravity pose of each one-corner-fewer subset: the single subset that
    # fits the bar, with the corner it leaves out disagreeing by more than gravity_drop_factor bars, is the pose.
    gravity_drop_one: bool = False
    gravity_drop_factor: float = 3.0


@dataclasses.dataclass
class SubsetSolution:
    """A pose fitted to ANY >= 4 of the eight corners (geometry.py:486)."""
    rvec: np.ndarray
    tvec: np.ndarray
    R: np.ndarray
    normal_cam: np.ndarray          # R[:, 2], the gate's +Z in the camera frame
    range_m: float                  # |tvec|, NOT tvec[2]
    reproj_max_px: float            # the MAX residual, not the RMS (D-23)
    rms_px: float
    n_pts: int
    used_mask: np.ndarray           # (8,) bool
    residuals_px: np.ndarray        # (8,) NaN where the corner was not in the fit
    facing: float                   # +1 when the gate's face points at the camera
    gravity: bool = False           # DET_V3_GRAVITY_POSE: solved from three or more corners and the vertical


@dataclasses.dataclass
class GateCorners:
    uv8: np.ndarray                 # (8,2) float32 DISTORTED pixels, NaN absent
    vis8: np.ndarray                # (8,) 0 absent / 1 unconfirmed / 2 confirmed
    src8: list                      # 'quad'|'line'|'derived'|'none' (+'+refined')
    pose: object                    # SubsetSolution or None
    pose_trusted: bool
    demoted: list
    reasons: list
    cand: object


# ==========================================================================
# Camera helpers -- undistort/redistort bound to the CALLER's K and dist
# (gate_detector.py:181 and :1645, which read the detector's module globals)
# ==========================================================================

class _Cam(object):
    def __init__(self, K, dist, w, h):
        self.K = np.asarray(K, dtype=np.float64).reshape(3, 3)
        d = None if dist is None else np.asarray(dist, np.float64).reshape(1, -1)
        self.dist = d if (d is not None and np.any(d)) else None
        self.w, self.h = int(w), int(h)

    def undistort(self, pts):
        """Observed pixels -> IDEAL-PINHOLE pixels, same K. Identity with no
        distortion. Points far outside the frame are returned unchanged: the
        model is only fitted inside the image (gate_detector.py:189-193)."""
        p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
        if self.dist is None:
            return p
        inside = ((p[:, 0] >= -self.w) & (p[:, 0] <= 2 * self.w)
                  & (p[:, 1] >= -self.h) & (p[:, 1] <= 2 * self.h))
        if not inside.any():
            return p
        out = p.copy()
        und = cv2.undistortPoints(p[inside].reshape(-1, 1, 2), self.K,
                                  self.dist, P=self.K)
        out[inside] = und.reshape(-1, 2)
        return out

    def redistort(self, pts):
        """Ideal-pinhole pixels -> observed pixels (gate_detector.py:1645)."""
        p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
        if self.dist is None:
            return p
        xn = (p[:, 0] - self.K[0, 2]) / self.K[0, 0]
        yn = (p[:, 1] - self.K[1, 2]) / self.K[1, 1]
        obj = np.stack([xn, yn, np.ones_like(xn)], axis=1)
        proj, _ = cv2.projectPoints(obj, np.zeros(3), np.zeros(3),
                                    self.K, self.dist)
        return proj.reshape(-1, 2)


def _project(obj, rvec, tvec, K, dist):
    obj = np.asarray(obj, dtype=np.float64).reshape(-1, 3)
    uv, _ = cv2.projectPoints(obj,
                              np.asarray(rvec, np.float64).reshape(3, 1),
                              np.asarray(tvec, np.float64).reshape(3, 1),
                              K, dist)
    return uv.reshape(-1, 2)


def _residuals(obj, uv, rvec, tvec, K, dist):
    uv = np.asarray(uv, dtype=np.float64).reshape(-1, 2)
    return np.linalg.norm(_project(obj, rvec, tvec, K, dist) - uv, axis=1)


# ==========================================================================
# Object models (geometry.py:112 and :135)
# ==========================================================================

def _obj_square(size_m):
    """(4,3) square of edge `size_m`, TL,TR,BR,BL, +Y up, +Z toward the camera.

    This is the order cv2.SOLVEPNP_IPPE_SQUARE requires, so the array goes to
    solvePnPGeneric unchanged (geometry.py:112-132)."""
    h = float(size_m) / 2.0
    return np.array([[-h, +h, 0.0], [+h, +h, 0.0],
                     [+h, -h, 0.0], [-h, -h, 0.0]], dtype=np.float64)


def _obj_gate8(inner_m, outer_m):
    """(8,3) INNER square first, then OUTER -- D-01 (geometry.py:135)."""
    return np.vstack([_obj_square(inner_m), _obj_square(outer_m)])


# ==========================================================================
# PnP: square (IPPE), subset (SQPNP/ITERATIVE), leave-one-out demotion
# ==========================================================================

def _polish(obj, uv, rvec, tvec, K, dist, max_passes=4):
    """LM restarted from its own output until it stops improving.

    geometry.py:285-314. The detector runs a SINGLE pass (:1834); one pass does
    not converge from a degenerate IPPE seed -- measured 8.3e2 -> 3.3e-3 ->
    5.9e-9 px over three passes on the 180-degree family (D-38)."""
    rvec = np.asarray(rvec, np.float64).reshape(3, 1)
    tvec = np.asarray(tvec, np.float64).reshape(3, 1)
    err = float(np.max(_residuals(obj, uv, rvec, tvec, K, dist)))
    for _ in range(int(max_passes)):
        before = err
        try:
            ok, rv, tv = cv2.solvePnP(obj, uv, K, dist,
                                      rvec=rvec.copy(), tvec=tvec.copy(),
                                      useExtrinsicGuess=True,
                                      flags=cv2.SOLVEPNP_ITERATIVE)
        except cv2.error:
            break
        if not ok:
            break
        after = float(np.max(_residuals(obj, uv, rv, tv, K, dist)))
        if not (np.isfinite(after) and after < before):
            break
        rvec = np.asarray(rv, np.float64).reshape(3, 1)
        tvec = np.asarray(tv, np.float64).reshape(3, 1)
        err = after
        if not (after < before * 0.9):
            break
    return rvec, tvec


def _pose_trustable(pose, independent, upright, cfg):
    """True when extract_corners' own trust test (below, `trusted`) would pass `pose` for want of nothing:
    a pose within the reprojection bar over four or more independent points, normal within the tilt bar."""
    if pose is None:
        return False
    import gate_upright as _gu
    return bool(pose.reproj_max_px <= cfg.trusted_reproj_px and pose.n_pts >= 4
                and int((pose.used_mask & independent).sum()) >= 4
                and _gu.tilt_cv(pose.normal_cam, upright) <= cfg.max_normal_tilt_z)


def _make_solution(obj, uv, rvec, tvec, K, dist, mask8=None):
    rvec = np.asarray(rvec, np.float64).reshape(3, 1)
    tvec = np.asarray(tvec, np.float64).reshape(3, 1)
    R, _ = cv2.Rodrigues(rvec)
    normal = R[:, 2].copy()
    r = _residuals(obj, uv, rvec, tvec, K, dist)
    t = tvec.reshape(3)
    if mask8 is None:
        mask8 = np.zeros(8, dtype=bool)
    mask8 = np.asarray(mask8, bool).reshape(8)
    res8 = np.full(8, np.nan, dtype=np.float64)
    if mask8.any() and int(mask8.sum()) == len(r):
        res8[mask8] = r
    return SubsetSolution(
        rvec=rvec, tvec=tvec, R=R, normal_cam=normal,
        range_m=float(np.linalg.norm(t)),
        reproj_max_px=float(np.max(r)),
        rms_px=float(np.sqrt(np.mean(r ** 2))),
        n_pts=int(len(r)), used_mask=mask8.copy(),
        residuals_px=res8,
        facing=float(np.sign(-float(normal @ t))))


def _solve_square(uv4, size_m, K, dist, fallback_px=1.0):
    """Both IPPE_SQUARE poses of a square from its TL,TR,BR,BL corners.

    geometry.py:317. Returns a list sorted by reproj ascending, empty on
    failure. BOTH planar solutions are kept (D-22). D-38: at EXACTLY
    fronto-parallel -- trace(R) = -1, which every gate whose plane is parallel
    to the image plane hits -- IPPE's closed-form rotation extraction is
    singular and returns 1e2..1e3 px of error with a perfect translation. LM
    usually walks it back; when it does not, one from-scratch DLT-seeded
    ITERATIVE solve is ADDED (never substituted) as a third candidate."""
    obj = _obj_square(size_m)
    uv = np.asarray(uv4, np.float64).reshape(4, 2)
    if not np.all(np.isfinite(uv)):
        return []
    try:
        ok, rvecs, tvecs, _e = cv2.solvePnPGeneric(
            obj, uv, K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    except cv2.error:
        return []
    sols = []
    if ok and len(rvecs):
        for rv, tv in zip(rvecs, tvecs):
            rv, tv = _polish(obj, uv, rv, tv, K, dist)
            s = _make_solution(obj, uv, rv, tv, K, dist)
            if np.isfinite(s.reproj_max_px):
                sols.append(s)
    sols.sort(key=lambda s: s.reproj_max_px)
    if not sols or sols[0].reproj_max_px > float(fallback_px):
        try:
            ok, rv, tv = cv2.solvePnP(obj, uv, K, dist,
                                      flags=cv2.SOLVEPNP_ITERATIVE)
        except cv2.error:
            ok = False
        if ok:
            rv, tv = _polish(obj, uv, rv, tv, K, dist)
            s = _make_solution(obj, uv, rv, tv, K, dist)
            if np.isfinite(s.reproj_max_px) and (
                    not sols or s.reproj_max_px < sols[0].reproj_max_px):
                sols.append(s)
                sols.sort(key=lambda s: s.reproj_max_px)
    return sols


def _triangle_area2(a, b, c):
    return abs((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]))


def _has_general_position_quad(obj, tol=1e-9):
    """4 points with no three collinear? geometry.py:457.

    For the concentric-squares object every collinear triple lies on a
    DIAGONAL, so the only sets refused are "all four on one diagonal" and
    "three on a diagonal plus one" -- a gate seen through a corner-to-corner
    slit, from which no pose can be recovered."""
    p = np.asarray(obj, np.float64).reshape(-1, 3)[:, :2]
    if p.shape[0] < 4:
        return False
    scale = max(1e-12, float(np.max(np.abs(p))))
    eps = tol * scale * scale
    for quad in itertools.combinations(range(p.shape[0]), 4):
        if all(_triangle_area2(p[a], p[b], p[c]) > eps
               for a, b, c in itertools.combinations(quad, 3)):
            return True
    return False


def _solve_points(obj, pts, K, dist, init=None):
    """SQPNP + (seeded) ITERATIVE + DLT, each polished, lowest max wins.

    geometry.py:486 collapsed to the three candidates it tries."""
    cands = []
    for flag, seed in ((cv2.SOLVEPNP_SQPNP, None),
                       (cv2.SOLVEPNP_ITERATIVE, init),
                       (cv2.SOLVEPNP_ITERATIVE, None)):
        try:
            if seed is not None:
                ok, rv, tv = cv2.solvePnP(
                    obj, pts, K, dist,
                    rvec=np.asarray(seed.rvec, np.float64).reshape(3, 1).copy(),
                    tvec=np.asarray(seed.tvec, np.float64).reshape(3, 1).copy(),
                    useExtrinsicGuess=True, flags=flag)
            else:
                ok, rv, tv = cv2.solvePnP(obj, pts, K, dist, flags=flag)
        except cv2.error:
            continue
        if ok:
            cands.append((rv, tv))
    best = None
    for rv, tv in cands:
        rv = np.asarray(rv, np.float64).reshape(3, 1)
        tv = np.asarray(tv, np.float64).reshape(3, 1)
        if not (np.all(np.isfinite(rv)) and np.all(np.isfinite(tv))):
            continue
        rv, tv = _polish(obj, pts, rv, tv, K, dist)
        r = _residuals(obj, pts, rv, tv, K, dist)
        mx = float(np.max(r))
        if not np.isfinite(mx):
            continue
        if best is None or mx < best[0]:
            best = (mx, rv, tv, r)
    return best


def _leave_one_out(uv8, mask8, cfg, K, dist, init=None, min_points=4):
    """(pose, demoted_slots) over ANY >= 4 of the eight corners.

    The subset solve is `geometry.solve_subset` (:486) and THE CLIPPED NEAR
    GATE is what it is for: the outer TL/TR have left the frame, so neither
    square has four corners, yet inner BL/BR plus outer BL/BR are four
    measured points of one rigid object with a known geometry. Mixing the two
    squares also breaks the planar two-fold ambiguity, because the second
    pose does not reproject the OTHER square's corners at the right scale.
    A set with no four points in general position is refused, never guessed
    at (`_has_general_position_quad`).

    The elimination around it is `propagate_cli.pnp_check` (:450).

    D-48/D-97: the LM fit spreads one bad corner's error over its neighbours
    (~64 % absorbed), so the LARGEST residual of the full solve is NOT reliably
    the bad corner -- on the test clip's corrupted frame the worst-residual
    rule threw out two good corners and kept the moved one. Removing each
    corner in turn and keeping the removal that leaves the smallest max
    residual finds it. Demoted corners are never REMOVED from uv8; they drop
    to vis 1 and are listed."""
    uv = np.asarray(uv8, np.float64).reshape(8, 2)
    m = np.asarray(mask8, bool).reshape(8) & np.all(np.isfinite(uv), axis=1)
    active = [int(k) for k in np.nonzero(m)[0]]
    demoted = []
    if len(active) < int(min_points):
        return None, demoted
    obj8 = _obj_gate8(cfg.inner_m, cfg.outer_m)
    if not _has_general_position_quad(obj8[active]):
        return None, demoted
    best = _solve_points(obj8[active], uv[active], K, dist, init)
    if best is None:
        return None, demoted
    _mx, rv, tv, resid = best
    thr = float(cfg.demote_reproj_px)
    while float(resid.max()) > thr and len(active) > int(min_points):
        pick = None
        seed = _make_solution(obj8[active], uv[active], rv, tv, K, dist)
        for j in range(len(active)):
            trial = active[:j] + active[j + 1:]
            if not _has_general_position_quad(obj8[trial]):
                continue
            r = _solve_points(obj8[trial], uv[trial], K, dist, seed)
            if r is None:
                continue
            if pick is None or r[0] < pick[0]:
                pick = (r[0], j, r)
        if pick is None:
            break
        _m2, j, (_mx, rv, tv, resid) = pick
        demoted.append(active[j])
        active.pop(j)
    for j, k in enumerate(active):
        if resid[j] > thr:
            demoted.append(k)
    m2 = np.zeros(8, dtype=bool)
    m2[active] = True
    sol = _make_solution(obj8[active], uv[active], rv, tv, K, dist, mask8=m2)
    return sol, sorted(set(demoted))


# ==========================================================================
# Coarse quad: the three methods (multigate_seeder.quad_candidates, :576)
# ==========================================================================

def _order_quad_tl_tr_br_bl(pts):
    """TL smallest (u+v), BR largest (u+v), TR largest (u-v), BL smallest.
    gate_detector.py:1407; None when one vertex wins twice."""
    p = np.asarray(pts, np.float64).reshape(4, 2)
    return _pick_tl_tr_br_bl(p)


def _pick_tl_tr_br_bl(p):
    s = p.sum(axis=1)
    d = p[:, 0] - p[:, 1]
    idx = (int(np.argmin(s)), int(np.argmax(d)),
           int(np.argmax(s)), int(np.argmin(d)))
    if len(set(idx)) != 4:
        return None
    return p[list(idx)]


def _hull_extreme_quad(hull):
    """The 4 extreme points of a hull by the sum/difference rule
    (multigate_seeder.py:530). The fallback when approxPolyDP will not reduce
    a blurred or partly occluded ring to 4 vertices: no epsilon turns a
    rounded corner into a vertex, but the hull's extremes still bracket the
    square."""
    p = np.asarray(hull, np.float64).reshape(-1, 2)
    if len(p) < 4:
        return None
    return _pick_tl_tr_br_bl(p)


def _quad_from_contour(contour, min_area):
    """gate_detector.quad_corners_from_contour (:1423): hull, the widening
    epsilon ladder, a CONVEX 4-gon, then the TL,TR,BR,BL order."""
    area = float(cv2.contourArea(contour))
    if area < float(min_area):
        return None
    peri = float(cv2.arcLength(contour, True))
    if peri <= 0:
        return None
    hull = cv2.convexHull(contour)
    for eps_frac in (0.02, 0.03, 0.05, 0.08, 0.12, 0.18):
        approx = cv2.approxPolyDP(hull, eps_frac * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            quad = _order_quad_tl_tr_br_bl(approx.reshape(-1, 2))
            if quad is not None:
                return quad
    return None


def _quad_candidates(pts, min_area):
    """Every coarse quad worth trying, best guess first (multigate_seeder:576).

    THREE, and the third matters. The polygon fit is right whenever the shape
    really is a quadrilateral and wrong in exactly the case this module exists
    for: an opening with a gate behind it is a RECTANGLE MINUS A BITE, whose
    hull replaces the bitten corner with a diagonal -- measured on 0078/1002
    the BR corner came out 113 px and 31 px of reprojection wrong, and no
    choice of hull VERTICES can fix it because the true corner has to be
    EXTRAPOLATED. `minAreaRect` is the smallest rotated rectangle CONTAINING
    the contour, so it keeps the bitten corner; a rectangle is a poor model of
    a strongly skewed gate, which is precisely when the polygon fit is good,
    so the two cover each other and nothing has to decide which case it is in
    -- the PnP residual does."""
    cont = np.asarray(pts, np.float32).reshape(-1, 1, 2)
    out, seen = [], []

    def add(q, tag):
        if q is None:
            return
        q = np.asarray(q, np.float64).reshape(4, 2)
        if not np.all(np.isfinite(q)):
            return
        for prev in seen:
            if np.max(np.abs(prev - q)) < 0.5:
                return
        seen.append(q)
        out.append((tag, q))

    add(_quad_from_contour(cont, min_area), "approx")
    try:
        box = cv2.boxPoints(cv2.minAreaRect(cont))
        add(_order_quad_tl_tr_br_bl(np.asarray(box, np.float64)), "minrect")
    except cv2.error:
        pass
    try:
        add(_hull_extreme_quad(cv2.convexHull(cont).reshape(-1, 2)), "extremes")
    except cv2.error:
        pass
    return out


# ==========================================================================
# Line method: free boundary runs -> straight segments -> 4 edges -> corners
# ==========================================================================

def _fit_line_tls(pts):
    """TLS line -> (point, unit_dir), None when degenerate.

    gate_detector.py:1480. TLS, not y=mx+b: a gate edge can be vertical.

    The principal direction is taken from the 2x2 SCATTER MATRIX, not from
    `np.linalg.svd(p - c)` as the two originals write it. Numerically it is
    the same answer; in cost it is not. `svd` of an (N,2) array without
    `full_matrices=False` builds the full (N,N) left factor, and a gate edge
    here is one to two thousand contour points: measured on the 4 m clipped
    frame, the 18 line fits of one `extract_corners` call spent 28 ms inside
    `svd` alone, more than everything else in the module put together. The
    scatter matrix is O(N) and its `eigh` is a fixed 2x2.
    """
    p = np.asarray(pts, np.float64).reshape(-1, 2)
    if len(p) < 2:
        return None
    c = p.mean(axis=0)
    q = p - c
    w, v = np.linalg.eigh(q.T @ q)                   # ascending eigenvalues
    if not np.isfinite(w[1]) or w[1] < 1e-18:
        return None
    d = v[:, 1]
    n = float(np.linalg.norm(d))
    if n < 1e-9:
        return None
    return c, d / n


def _line_intersect(l1, l2, min_sin=_MIN_SIN):
    """gate_detector.py:1500 / cotracker_runner.py:648."""
    (p1, d1), (p2, d2) = l1, l2
    cross = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(cross) < min_sin:
        return None
    dp = p2 - p1
    t = (dp[0] * d2[1] - dp[1] * d2[0]) / cross
    return p1 + t * d1


def _split_runs(pts, gap_px=_GAP_PX):
    """Ordered CHAIN_APPROX_NONE boundary -> list of contiguous runs.

    The contract's `outer_pts` already has border and split-seam points
    REMOVED, and a CHAIN_APPROX_NONE chain steps at most sqrt(2) px, so a
    consecutive step larger than `gap_px` is exactly where points were taken
    out. The boundary is cyclic, so the split is cyclic too."""
    p = np.asarray(pts, np.float64).reshape(-1, 2)
    n = len(p)
    if n < 2:
        return [p] if n else []
    step = np.linalg.norm(np.roll(p, -1, axis=0) - p, axis=1)   # step[i]: i->i+1
    gaps = np.nonzero(step > float(gap_px))[0]
    if len(gaps) == 0:
        return [p]                                   # a closed, unbroken ring
    runs = []
    for a, b in zip(gaps, np.roll(gaps, -1)):
        i0 = (int(a) + 1) % n
        i1 = int(b)                                  # inclusive
        if i1 >= i0:
            run = p[i0:i1 + 1]
        else:
            run = np.vstack([p[i0:], p[:i1 + 1]])
        if len(run) >= 2:
            runs.append(run)
    return runs


def _polyline_segments(run, eps_px, min_len_px):
    """approxPolyDP one run into straight segments -> [[pts, line], ...].

    approxPolyDP returns a SUBSET of its input points, so the vertices can be
    matched back to indices and each segment keeps ALL its member points for
    the TLS fit -- which is the point: averaging tens of contour points beats
    any single contour vertex (gate_detector.py:1455-1470)."""
    r = np.asarray(run, np.float64).reshape(-1, 2)
    if len(r) < _LINE_MIN_PTS:
        return []
    ap = cv2.approxPolyDP(r.astype(np.float32).reshape(-1, 1, 2),
                          float(eps_px), False).reshape(-1, 2)
    idx, j = [], 0
    for v in ap:
        k = j + int(np.argmin(((r[j:] - v) ** 2).sum(axis=1)))
        idx.append(k)
        j = k
    idx = sorted(set(idx))
    if len(idx) < 2:
        return []
    segs = []
    for a, b in zip(idx[:-1], idx[1:]):
        pts = r[a:b + 1]
        if len(pts) < _LINE_MIN_PTS:
            continue
        if float(np.linalg.norm(pts[-1] - pts[0])) < float(min_len_px):
            continue
        ln = _fit_line_tls(pts)
        if ln is None:
            continue
        segs.append([pts, ln])
    return segs


def _merge_collinear(segs):
    """Fold consecutive near-collinear segments back into one line fit."""
    out = []
    for pts, ln in segs:
        if out:
            p0, d0 = out[-1][1]
            ang = math.degrees(math.acos(min(1.0, abs(float(ln[1] @ d0)))))
            off = abs(float((ln[0] - p0) @ np.array([d0[1], -d0[0]])))
            if ang < _MERGE_ANG_DEG and off < _MERGE_OFF_PX:
                merged = np.vstack([out[-1][0], pts])
                nl = _fit_line_tls(merged)
                if nl is not None:
                    out[-1] = [merged, nl]
                    continue
        out.append([pts, ln])
    return out


def _dominant_angle(segs):
    """The square's roll, as the length-weighted circular mean of the segment
    directions taken MOD 90 deg (angle*4 makes that a plain circular mean)."""
    acc = 0j
    for pts, (_p, d) in segs:
        w = float(np.linalg.norm(pts[-1] - pts[0]))
        th = math.atan2(float(d[1]), float(d[0]))
        acc += w * complex(math.cos(4 * th), math.sin(4 * th))
    if abs(acc) < 1e-12:
        return 0.0
    return math.atan2(acc.imag, acc.real) / 4.0


def _assign_edge(seg, centre, phi):
    """Which of top(0)/right(1)/bottom(2)/left(3) this segment is.

    ORIENTATION picks the axis -- in the square's own rotated frame a top or
    bottom edge is horizontal and a left or right edge vertical -- and the
    SIDE of the centre picks the sign. Orientation alone cannot tell top from
    bottom; the midpoint alone misreads a short segment sitting near a corner,
    which is the common case on a clipped ring."""
    pts, (_p, d) = seg
    mid = 0.5 * (pts[0] + pts[-1])
    c, s = math.cos(-phi), math.sin(-phi)
    R = np.array([[c, -s], [s, c]])
    v = R @ (mid - centre)
    dr = R @ d
    if abs(dr[0]) >= abs(dr[1]):                     # horizontal in that frame
        return 0 if v[1] < 0 else 2                  # y grows DOWN: top / bottom
    return 1 if v[0] > 0 else 3                      # right / left


def _border_dist(seg, e, w_img, h_img):
    """Median distance from a segment to frame border `e` (0=t,1=r,2=b,3=l)."""
    q = seg[0]
    v = (q[:, 1], (w_img - 1.0) - q[:, 0], (h_img - 1.0) - q[:, 1], q[:, 0])[e]
    return float(np.median(v))


def _cut_sides(pts_all, w_img, h_img, margin, side_px):
    """Which sides of this square are cut by the field of view?

    THE PHANTOM TOP EDGE. A clipped square has no edge on the clipped side,
    but its MASK still ends there, and the boundary chain runs along the
    image border. `_assign_edge` files that run under "top" quite correctly
    -- it IS the topmost run -- and fitting it puts the square's top edge on
    the frame, so the two corners that depend on it land on the image
    boundary instead of on the gate.

    Measured on 0044's approach, frames 1200-1262, where the near gate fills
    the frame and is cut off at the top on all 63: inner and outer TL/TR came
    out at y = 13-15 every frame while the gate's real top was metres above
    the camera. Four phantom corners per frame, which the refiner then
    refused ("edges not measurable"), the leave-one-out spent its budget
    demoting, and the pose was fitted through -- 27.6 px median reprojection,
    never trusted, no fix inside ~4 m.

    Distance alone cannot recognise them: the blob's top row is ragged, so
    the surviving run sat 13-17 px inside the frame, far enough in to look
    like an edge. What identifies the cut is the CONTACT: the square's
    unfiltered boundary touches that border along a long stretch of it. So
    the test is run over `outer_all_pts` / the raw opening points, BEFORE the
    border margin strips them, and a side is called cut when its contact with
    the border spans a quarter of the square. Everything in that bucket is
    then the FOV, not a gate edge, and the side simply has no line.

    `gate_detector` names the same hazard in the line-fit section it never
    got to use (:1466-1472): "Edges lying ALONG the frame border are not gate
    edges at all (they are the FOV cutting the ring), so they are detected
    and rejected -- fitting them would drag the quad onto the image
    boundary."

    Returns [top, right, bottom, left] to match the edge bucket order.
    """
    out = [False, False, False, False]
    if pts_all is None or len(pts_all) == 0:
        return out
    q = np.asarray(pts_all, np.float64).reshape(-1, 2)
    lim = float(margin) + 1.0
    need = max(float(_LINE_MIN_RUN_ABS), 0.25 * float(side_px))
    tests = ((0, q[:, 1] <= lim, 0),                       # top    -> span in x
             (1, q[:, 0] >= (w_img - 1.0) - lim, 1),       # right  -> span in y
             (2, q[:, 1] >= (h_img - 1.0) - lim, 0),       # bottom -> span in x
             (3, q[:, 0] <= lim, 1))                       # left   -> span in y
    for e, sel, ax in tests:
        v = q[sel][:, ax]
        if len(v) >= _LINE_MIN_PTS and float(v.max() - v.min()) >= need:
            out[e] = True
    return out


def _fit_edge_from_segments(group, cam):
    """Several straight runs assigned to one edge -> one line, outliers dropped.

    A CLIPPED GATE'S BOUNDARY IS NOT ONLY THE GATE. The gate stands on legs,
    it reflects in the floor, and at 700+ px of side those sit right against
    the bottom corners; `_assign_edge` puts such a stub in the bottom or side
    bucket quite reasonably, and a plain TLS over the union then tilts the
    edge by a few degrees, which walks the corner tens of pixels. Measured on
    300 frames spread over 0044, that was 15 outer corners at a 37 px median
    -- almost all of the clipped bucket's remaining misses.

    So the LONGEST run seeds the edge (a gate edge is longer than anything
    stuck to it) and a run whose points sit off that seed, or whose direction
    disagrees with it, is not on this edge and is dropped. Returns
    (line, n_dropped); the seed alone if nothing else agrees.
    """
    order = sorted(group, key=lambda g: -float(np.linalg.norm(g[0][-1] - g[0][0])))
    und = [cam.undistort(g[0]) for g in order]
    lns = [_fit_line_tls(u) for u in und]
    length = [float(np.linalg.norm(u[-1] - u[0])) for u in und]
    cos_lim = math.cos(math.radians(_EDGE_INLIER_DEG))

    def support(i):
        """Total run length agreeing with run `i`'s line."""
        if lns[i] is None:
            return -1.0, None
        p0, d0 = lns[i]
        nrm = np.array([d0[1], -d0[0]])
        keep, tot = [], 0.0
        for j, u in enumerate(und):
            off = float(np.median(np.abs((u - p0) @ nrm)))
            ok = off <= _EDGE_INLIER_PX
            if ok and lns[j] is not None:
                ok = abs(float(lns[j][1] @ d0)) >= cos_lim
            if ok:
                keep.append(u)
                tot += length[j]
        return tot, keep

    # THE LONGEST RUN IS NOT ALWAYS THE EDGE. The seed used to be simply the
    # longest run in the bucket, on the reasoning that a gate edge is longer
    # than anything stuck to it. On the approach that stops being true: the
    # gate stands on two wide black plates whose top edges run 300+ px each,
    # while the panel's own bottom edge is CHOPPED BY THOSE PLATES into
    # shorter pieces. Measured on 0044 frames 1200-1262, the bottom edge came
    # out 1-3 degrees off the opening's, which over a 1100 px edge is 20-40 px
    # at the corners and was most of the four-point fit's 17 px residual.
    #
    # The several pieces of the real edge all agree with each other, though,
    # and the plate agrees with nothing. So each of the longest few runs is
    # tried as the seed and the one with the most run length agreeing with it
    # wins -- a two-line RANSAC over runs rather than points.
    best = None
    for i in range(min(4, len(und))):
        tot, keep = support(i)
        if keep and (best is None or tot > best[0]):
            best = (tot, keep)
    if best is None:
        return None, 0
    keep = best[1]
    return _fit_line_tls(np.vstack(keep)), len(und) - len(keep)


def _line_corners(pts_free, centre, cam, cfg, half_side_px, w_img, h_img,
                  cut=(False, False, False, False)):
    """Free boundary points -> {corner index: xy} for whatever is recoverable.

    Runs -> approxPolyDP -> TLS segments -> up to 4 edges -> adjacent-pair
    intersections. Lines are fitted in the IDEAL image and the intersection is
    redistorted (D-20: fit where the edges are actually straight, put the
    corner back where the pixels are). Every step degrades: 1, 2 or 3 visible
    sides give 0, 1 or 2 corners and that is a RESULT, not a failure."""
    info = {"n_runs": 0, "n_segs": 0, "edges": [], "edges_inner": [],
            "corners": {}, "corners_inner": {}, "why": [], "two_rails": 0,
            "dirs": np.full((4, 2), np.nan)}
    p = np.asarray(pts_free, np.float64).reshape(-1, 2)
    if len(p) < _LINE_MIN_PTS:
        info["why"].append("too few free points (%d)" % len(p))
        return info
    runs = _split_runs(p)
    info["n_runs"] = len(runs)
    segs = []
    for run in runs:
        segs.extend(_merge_collinear(
            _polyline_segments(run, cfg.line_eps_px, cfg.line_min_run_px)))
    info["n_segs"] = len(segs)
    if not segs:
        info["why"].append("no straight run >= %.0f px" % cfg.line_min_run_px)
        return info
    phi = _dominant_angle(segs)
    buckets = {0: [], 1: [], 2: [], 3: []}
    for seg in segs:
        buckets[_assign_edge(seg, centre, phi)].append(seg)
    # A CLIPPED RING'S BOUNDARY IS BOTH OF ITS SQUARES. Once the top bar
    # leaves the frame the ring is a U, and ONE external contour traces the
    # outer border and then comes back around the opening -- there is no
    # child contour to separate them, so `outer_pts` carries both squares'
    # edges. Measured on 0044 frame 3993 (a 769 px gate, top clipped): the
    # line method fitted its "outer" left edge to the OPENING's left edge and
    # put outer BL at (673, 428), which is the label's INNER BL, 150 px from
    # the outer corner it claims to be.
    #
    # The two rails are parallel and a ring's thickness apart, so they
    # separate by distance along the edge's outward normal: the OUTER square
    # is the outermost rail of each bucket, the opening the innermost. Both
    # are extracted here, and the caller takes the opening's only when there
    # is no hole contour and the two rails really are distinct -- otherwise
    # an unclipped square, whose bucket holds one rail, would be handed its
    # own edges twice.
    # A CUT SIDE HAS NO EDGE, AND IT STOLE THE OPPOSITE SIDE'S.
    # `_assign_edge` files a segment by where it lies relative to the visible
    # blob's CENTROID, and a ring cut at the top is a U whose centroid sits
    # well below the square's true centre. Measured on 0044 frame 1233 (the
    # near gate at 1116 px, top clipped, no opening contour): the opening's
    # bottom edge ran at y = 380 while the centroid was at y = 400, so the
    # OPENING'S BOTTOM WAS FILED UNDER "top" -- and the only thing left in
    # the bottom bucket was the panel's bottom, which the inner square then
    # took as its own. Inner BL came out 160 px low, on the outer square's
    # edge. The four-point fit that followed mixed one square's bottom with
    # the other's and sat at 157 px.
    #
    # When one side of a pair is cut the other holds every edge of that
    # orientation -- a U cut at the top has no horizontal edge that is not a
    # bottom rail -- so the bucket is MOVED rather than dropped, minus the
    # fragments lying along the cut itself (the mask's ragged last rows,
    # which survive the border margin by 13-17 px). Both sides of a pair cut
    # means that orientation is unmeasurable and the bucket really does go.
    for e in range(4):
        if not cut[e] or not buckets[e]:
            continue
        opp = (e + 2) % 4
        n = len(buckets[e])
        if cut[opp]:
            info["why"].append("edge %d: cut by the frame, and so is the "
                               "opposite side -> %d run(s) dropped" % (e, n))
        else:
            # Only a run ALONG the cut is the cut. A run that merely starts
            # near the border and heads away from it is a side edge running
            # off frame -- on 0044 frame 1246 the panel's whole left edge sat
            # in the top bucket, and a distance-only rule threw it away, so
            # outer BL came off the opening's rail 163 px inside the gate.
            near = max(_LINE_MIN_RUN_ABS, 0.08 * 2.0 * half_side_px)
            par = np.array([1.0, 0.0]) if e in (0, 2) else np.array([0.0, 1.0])
            move = []
            for gseg in buckets[e]:
                v = gseg[0][-1] - gseg[0][0]
                ln = float(np.linalg.norm(v))
                along = ln > 1e-9 and abs(float((v / ln) @ par)) >= _COS_ALONG
                if not (along and _border_dist(gseg, e, w_img, h_img) < near):
                    move.append(gseg)
            buckets[opp].extend(move)
            info["why"].append(
                "edge %d: cut by the frame -> no edge here; %d of %d run(s) "
                "moved to edge %d, %d dropped along the cut"
                % (e, len(move), n, opp, n - len(move)))
        buckets[e] = []

    ux = np.array([math.cos(phi), math.sin(phi)])     # the square's local +x
    uy = np.array([-math.sin(phi), math.cos(phi)])    # its local +y (y down)
    outward = (-uy, ux, uy, -ux)                      # top, right, bottom, left
    band = max(4.0, 0.06 * max(1.0, 2.0 * half_side_px))
    lines, lines_in, n_split = {}, {}, 0
    for e, group in buckets.items():
        if not group:
            continue

        d = np.array([float((0.5 * (g[0][0] + g[0][-1]) - centre) @ outward[e])
                      for g in group])
        hi = float(d.max())
        out_grp = [g for g, dd in zip(group, d) if dd >= hi - band]
        ln, n_drop = _fit_edge_from_segments(out_grp, cam)
        if ln is not None:
            lines[e] = ln
        # THE SECOND RAIL IS WHERE THE GATE SAYS IT IS.
        # Taking the INNERMOST segment of the bucket assumed the bucket held
        # nothing but the ring's two rails. On the near gate it holds a great
        # deal else -- the far gate seen through the opening, the floor, the
        # stands -- and the innermost of that is not the opening. Measured on
        # 0044 frame 1204 (an 844 px gate, top clipped, no opening contour):
        # the "inner" left rail came out 321 px in and the right 405, so the
        # opening was reconstructed 42 px wide instead of 469, and the
        # four-point fit sat at 134 px and claimed 2.77 m.
        #
        # The ring's thickness is not a free parameter: it is
        # (outer - inner)/2 = 0.6 m of a 2.69875 m square, so the opening's
        # rail lies _RING_FRAC of the outer side inside the outer rail, and
        # the rail nearest THAT is the opening's. Nothing near it means this
        # side shows one rail, which is a result -- the opening simply has no
        # edge here.
        want = hi - _RING_FRAC * max(1.0, 2.0 * half_side_px)
        tol = max(band, 0.4 * _RING_FRAC * max(1.0, 2.0 * half_side_px))
        near = [(abs(dd - want), float(dd)) for dd in d if abs(dd - want) <= tol]
        if near:
            pick = min(near)[1]
            in_grp = [g for g, dd in zip(group, d) if abs(dd - pick) <= band]
            if in_grp and len(in_grp) < len(group):   # distinct from the outer
                n_split += 1
                li, _n = _fit_edge_from_segments(in_grp, cam)
                if li is not None:
                    lines_in[e] = li
        if n_drop or near:
            info["why"].append("edge %d: %d run(s), %d off the outer rail, "
                               "inner rail %s (ring thickness %.0f px)"
                               % (e, len(group), len(group) - len(out_grp),
                                  "%.0f px in" % (hi - pick) if near else "none",
                                  _RING_FRAC * 2.0 * half_side_px))
    info["two_rails"] = n_split
    info["edges"] = sorted(lines.keys())
    info["edges_inner"] = sorted(lines_in.keys())
    cph, sph = math.cos(-phi), math.sin(-phi)
    Rm = np.array([[cph, -sph], [sph, cph]])
    # An edge that yielded no CORNER (its neighbour is off frame) still says
    # which way it runs, and that is exactly what the per-corner refiner
    # needs from a square down to two corners. Hand the fitted directions
    # back, in DISTORTED coordinates and in the TL->TR, TR->BR, BR->BL,
    # BL->TL sense `_square_edges` uses.
    for e, (p0, d0) in lines.items():
        a = cam.redistort((p0 - 20.0 * d0).reshape(1, 2)).reshape(2)
        b = cam.redistort((p0 + 20.0 * d0).reshape(1, 2)).reshape(2)
        v = b - a
        n = float(np.linalg.norm(v))
        if n < 1e-9:
            continue
        v = v / n
        want = (ux, uy, -ux, -uy)[e]
        info["dirs"][e] = v if float(v @ want) >= 0.0 else -v
    # adjacent edge pairs -> corners.  0=top 1=right 2=bottom 3=left
    pairs = ((_TL, 0, 3), (_TR, 0, 1), (_BR, 2, 1), (_BL, 2, 3))
    c_ideal = cam.undistort(np.asarray(centre, np.float64).reshape(1, 2)).reshape(2)
    tol = 0.45 * max(1.0, float(half_side_px))
    for which, src_lines, key in (("corners", lines, "corners"),
                                  ("corners_inner", lines_in, "corners_inner")):
        info[key] = _corners_from_lines(src_lines, pairs, cam, Rm, c_ideal, tol,
                                        w_img, h_img, cfg, info)
    return info


def _corners_from_lines(lines, pairs, cam, Rm, c_ideal, tol, w_img, h_img,
                        cfg, info):
    out = {}
    for slot, ea, eb in pairs:
        if ea not in lines or eb not in lines:
            continue
        q = _line_intersect(lines[ea], lines[eb], _MIN_SIN)
        if q is None:
            info["why"].append("corner %d: its two edges are near-parallel" % slot)
            continue
        d = cam.redistort(np.asarray(q, np.float64).reshape(1, 2)).reshape(2)
        if not np.all(np.isfinite(d)):
            continue
        # the corner must lie on the side of the centre its name says
        v = Rm @ (np.asarray(q, np.float64) - c_ideal)
        want_x = -1.0 if slot in (_TL, _BL) else 1.0
        want_y = -1.0 if slot in (_TL, _TR) else 1.0
        if v[0] * want_x < -tol or v[1] * want_y < -tol:
            info["why"].append("corner %d: intersection on the wrong side of "
                               "the centre" % slot)
            continue
        # A corner extrapolated off the image is a real corner of a real
        # gate, but it is not a PIXEL any keypoint consumer can use, and the
        # labels mark it absent (v == 0) for exactly that reason -- 0044
        # frame 1976 put an outer TL at y = -14. Same rule the derived
        # corners already obey, applied to the measured ones.
        if not _inside_frame(d, w_img, h_img, cfg.border_margin_px):
            info["why"].append("corner %d: its edges meet off the image "
                               "(%.0f, %.0f) -> absent" % (slot, d[0], d[1]))
            continue
        out[slot] = d
    return out


# ==========================================================================
# Per-corner edge refinement (cotracker_runner.py:658-820, D-96)
# ==========================================================================

def red_dominance_f32(img_bgr):
    """R - max(G, B) as float32 -- the signal the detector's refiner works in
    (gate_detector.red_dominance_f32, :1659).

    Bit-identical to the original, which splits the frame into three planes
    and promotes two of them; this subtracts straight into CV_32F from
    channel views. Measured on a 1080p frame: 11.0 ms the original way,
    6.5 ms this way, and it runs once per candidate."""
    return cv2.subtract(img_bgr[:, :, 2],
                        cv2.max(img_bgr[:, :, 0], img_bgr[:, :, 1]),
                        dtype=cv2.CV_32F)


def _edge_crossings(dom, origin, lo, hi, corner, d, n_red, arm_px, arm_frac):
    """Half-contrast crossings of ONE edge leaving `corner` along unit `d`.

    cotracker_runner.py:658. Profiles run from the red side to the other side;
    a crossing is where the signed profile drops through the half level,
    nearest the profile centre. Two passes: the second re-centres each profile
    on the first crossing so both plateaus are measured the same distance from
    the edge. Samples are spread over the VISIBLE part of the arm, not over
    the nominal arm, which is what lets an edge cut by the frame border still
    yield its full quota of crossings from the part that is there.

    `lo`/`hi` bound the region `dom` actually covers (the original always had
    the full frame; here `dom` may be a crop around the candidate, so the
    bound is passed in rather than assumed)."""
    arm_px = float(arm_px)
    if not np.isfinite(arm_px) or arm_px <= 0.0:
        return None
    # HOW FAR OFF THE COARSE LINE MAY BE. The profile only sees the edge if
    # the edge is inside the window, so a fixed 8 px window silently refuses
    # every corner whose coarse estimate is worse than that -- and on the
    # approach the coarse estimate is worst, because the mask has picked up
    # the gate's stands and the floor. Measured on 0044 frames 1200-1262
    # (the near gate at 800-1600 px): coarse corners 10-80 px off the edge,
    # and the refiner reporting "edges not measurable" on most of them.
    # The window scales with the edge instead, which leaves small and medium
    # gates on the 8 px it was tuned at and gives the near gate room; 24 px
    # is well inside the ring's 0.22 * side thickness, so the window can
    # never reach the square's other rail.
    half_w = float(min(_REF_HALF_W_MAX,
                       max(_REF_HALF_W_PX, _REF_HALF_W_FRAC * arm_px)))
    n_out = -n_red
    t_hi = float(arm_frac[1]) * arm_px
    for end in (corner + half_w * n_out, corner - half_w * n_out):
        for axis in (0, 1):
            if abs(d[axis]) < 1e-9:
                if end[axis] < lo[axis] or end[axis] > hi[axis]:
                    return None
                continue
            t_exit = ((hi[axis] if d[axis] > 0.0 else lo[axis]) - end[axis]) / d[axis]
            t_hi = min(t_hi, t_exit)
    t_lo = float(arm_frac[0]) * arm_px
    if t_hi - t_lo < _REF_MIN_ARM_PX:
        # THE CORNER END OF AN ARM IS NOT A LINE. A real gate's corners are
        # radiused (gate_detector.py:1722 says the same of its own refiner),
        # so sampling from 6 % of the edge -- 26 px in from a 440 px corner --
        # fits the curve as well as the straight, and the intersection of two
        # such lines walks. Measured on 0044's first 150 labelled frames
        # against the v1 labels: arms 0.06-0.55 give an outer corner error of
        # 2.77 px median, arms 0.20-0.80 give 0.62 px (inner 0.56 -> 0.20).
        # 0.20-0.80 is exactly the span v1's whole-quad refiner samples
        # (`refine_quad_edges`, ts = linspace(0.2, 0.8), :1768).
        #
        # But a CLIPPED edge may have only a stub in frame, and 60 % of a stub
        # is nothing. So the corner end is given back, reluctantly, rather
        # than refusing the corner: a slightly bent line beats no line.
        t_lo = float(_REF_ARM_FALLBACK_LO) * arm_px
        if t_hi - t_lo < _REF_MIN_ARM_PX:
            return None
    ts = np.linspace(t_lo, t_hi, _REF_SAMPLES)
    base = corner[None, :] + ts[:, None] * d[None, :]
    step = max(_REF_STEP_PX, half_w / 16.0)
    offs = np.arange(-half_w, half_w + 1e-6, step)
    n_in = max(2, int(round(0.5 * half_w / step)))
    rows = np.arange(len(ts))
    shift = np.zeros(len(ts))
    valid = np.ones(len(ts), dtype=bool)
    for _pass in range(2):
        centres = base + shift[:, None] * n_out[None, :]
        pts = centres[:, None, :] + offs[None, :, None] * n_out[None, None, :]
        inside = ((pts[..., 0].min(axis=1) >= lo[0]) & (pts[..., 1].min(axis=1) >= lo[1])
                  & (pts[..., 0].max(axis=1) <= hi[0]) & (pts[..., 1].max(axis=1) <= hi[1]))
        valid = valid & inside & np.isfinite(shift)
        if valid.sum() < _REF_MIN_PTS:
            return None
        safe = np.where(valid[:, None, None], pts, corner[None, None, :])
        prof = cv2.remap(dom, (safe[..., 0] - origin[0]).astype(np.float32),
                         (safe[..., 1] - origin[1]).astype(np.float32),
                         cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        si = np.sort(prof[:, :n_in], axis=1)                 # red side
        so = np.sort(prof[:, -n_in:], axis=1)                # the other side
        red = 0.5 * (si[:, (n_in - 1) // 2] + si[:, n_in // 2])
        other = 0.5 * (so[:, (n_in - 1) // 2] + so[:, n_in // 2])
        contrast = red - other
        half = 0.5 * (red + other)
        sp = prof - half[:, None]
        cross = (sp[:, :-1] > 0.0) & (sp[:, 1:] <= 0.0)
        cost = np.where(cross, np.abs(offs[:-1])[None, :], np.inf)
        j = np.argmin(cost, axis=1)
        found = valid & np.isfinite(cost[rows, j]) & (contrast >= _REF_MIN_CONTRAST)
        if found.sum() < _REF_MIN_PTS:
            return None
        s0 = sp[rows, j]
        s1 = sp[rows, np.minimum(j + 1, sp.shape[1] - 1)]
        f = np.where(found, s0 / np.where(s0 - s1 != 0.0, s0 - s1, 1.0), 0.0)
        shift = np.where(found, shift + offs[j] + f * _REF_STEP_PX, np.nan)
        valid = found
    return base[valid] + shift[valid, None] * n_out[None, :]


def _fit_edge_line(edge_pts, cam):
    """TLS line through the crossings in the IDEAL image, outliers dropped
    (cotracker_runner._fit_edge_line, :736)."""
    e = cam.undistort(edge_pts)
    ln = _fit_line_tls(e)
    if ln is None:
        return None
    p0, dirn = ln
    resid = np.abs((e - p0) @ np.array([dirn[1], -dirn[0]]))
    keep = resid <= _REF_RESID_PX
    if keep.sum() < _REF_MIN_PTS:
        return None
    if keep.sum() < len(e):
        ln = _fit_line_tls(e[keep])
    return ln


def _refine_corner_edges(corner_xy, edge_dirs, red_normals, arm_px, cam, cfg,
                         dom, origin, lo, hi):
    """ONE corner from its two red edges -> (xy, (line_a, line_b)) or None.

    cotracker_runner.refine_corner_edges (:755), D-96. `edge_dirs` are the two
    unit vectors FROM the corner along its edges; `red_normals` the unit
    normals pointing at the RING pixels; `arm_px` how far along each edge the
    profiles may be laid. This NEVER aborts a square -- it is one call per
    corner, so a corner whose edges cannot be measured simply keeps its coarse
    value while its neighbours are still refined."""
    c = np.asarray(corner_xy, np.float64).reshape(2)
    if not np.all(np.isfinite(c)):
        return None
    dirs = [np.asarray(d, np.float64).reshape(2) for d in edge_dirs]
    nrm = [np.asarray(n, np.float64).reshape(2) for n in red_normals]
    arms = [float(a) for a in arm_px]
    for d, n, a in zip(dirs, nrm, arms):
        if (not np.all(np.isfinite(d)) or not np.all(np.isfinite(n))
                or not np.isfinite(a)
                or np.linalg.norm(d) < 1e-9 or np.linalg.norm(n) < 1e-9):
            return None
    dirs = [d / np.linalg.norm(d) for d in dirs]
    nrm = [n / np.linalg.norm(n) for n in nrm]
    lines = []
    for d, n, arm in zip(dirs, nrm, arms):
        pts = _edge_crossings(dom, origin, lo, hi, c, d, n, arm,
                              cfg.refine_arm_frac)
        if pts is None:
            return None
        ln = _fit_edge_line(pts, cam)
        if ln is None:
            return None
        lines.append(ln)
    p = _line_intersect(lines[0], lines[1], _MIN_SIN)
    if p is None or not np.all(np.isfinite(p)):
        return None
    p = cam.redistort(np.asarray(p, np.float64).reshape(1, 2)).reshape(2)
    if not np.all(np.isfinite(p)):
        return None
    return p, (lines[0], lines[1])


def _square_edges(quad):
    """(4,2) unit directions and (4,) lengths of edges i -> i+1, NaN where an
    endpoint is absent (cotracker_runner.py:822)."""
    q = np.asarray(quad, np.float64).reshape(4, 2)
    e = np.roll(q, -1, axis=0) - q
    lens = np.linalg.norm(e, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        dirs = e / lens[:, None]
    bad = ~np.isfinite(lens) | (lens < 1e-9)
    dirs[bad] = np.nan
    lens[bad] = np.nan
    return dirs, lens


def _fill_edges(dirs, lens, other_dirs, other_lens, scale, fallback_len):
    """Unknown edges from the CONCENTRIC other square (its edges are parallel,
    its lengths scale by inner/outer), then from the candidate's own size
    estimate (cotracker_runner._fill_edges, :828, with `edge_mem` -- the
    across-frames memory -- replaced by the single-frame fallback, since this
    module is stateless)."""
    dirs, lens = dirs.copy(), lens.copy()
    for i in range(4):
        if not np.all(np.isfinite(dirs[i])) and other_dirs is not None:
            if np.all(np.isfinite(other_dirs[i])):
                dirs[i] = other_dirs[i]
                if not np.isfinite(lens[i]) and np.isfinite(other_lens[i]):
                    lens[i] = other_lens[i] * scale
        if not np.isfinite(lens[i]) and np.isfinite(fallback_len):
            lens[i] = fallback_len
    return dirs, lens


def _orient_normal(mask, p, n, step=3.0):
    """Point `n` at the RING pixels, using the candidate's own mask.

    The geometric rule (the interior of a TL,TR,BR,BL quad is on the
    right-hand side of every edge, so n_in = (-dy, dx); negate for the
    opening) is right whenever the quad really is wound that way. The mask is
    the measurement, so it gets the last word."""
    if mask is None:
        return n
    h, w = mask.shape[:2]

    def score(sign):
        tot = 0
        for k in (1.0, 2.0, 3.0):
            q = p + sign * k * step * n
            x, y = int(round(q[0])), int(round(q[1]))
            if 0 <= x < w and 0 <= y < h and mask[y, x]:
                tot += 1
        return tot

    a, b = score(+1.0), score(-1.0)
    return -n if b > a else n


# ==========================================================================
# The refinement context: one red-dominance crop per candidate, shared by
# the coarse-quad ranking and the final per-corner pass, with a memo so a
# corner two quad candidates agree on is only measured once.
# ==========================================================================

class _RefineCtx(object):
    def __init__(self, img_bgr, cam, cfg, mask, bbox, side_outer):
        self.cam, self.cfg, self.mask = cam, cfg, mask
        self.ok = False
        self._memo = {}
        h_img, w_img = img_bgr.shape[:2]
        self.w, self.h = w_img, h_img
        bx, by, bw, bh = bbox
        # The arms run INWARD along the edges, between corners that are
        # already inside the candidate's bbox; the only outward reach is the
        # profile half-width and the re-centring of its second pass. The
        # margin also has to cover a minAreaRect candidate ballooning off a
        # merged blob, which is what the ranking below exists to throw out --
        # measured on 0044 those balloon 30-60 px.
        pad = 0.15 * max(side_outer, bw, bh) + 16.0
        x0 = int(max(0, math.floor(bx - pad)))
        y0 = int(max(0, math.floor(by - pad)))
        x1 = int(min(w_img, math.ceil(bx + bw + pad)))
        y1 = int(min(h_img, math.ceil(by + bh + pad)))
        if x1 - x0 < 8 or y1 - y0 < 8:
            return
        self.dom = red_dominance_f32(img_bgr[y0:y1, x0:x1])
        self.origin = np.array([x0, y0], dtype=np.float64)
        self.lo = np.array([x0, y0], dtype=np.float64)
        self.hi = np.array([x1 - 1.0, y1 - 1.0], dtype=np.float64)
        self.ok = True

    def corner(self, c, d_next, d_prev, arm_next, arm_prev, red_inside):
        """Refine ONE corner whose square runs ... -> prev -> c -> next -> ...

        `d_next` is the unit direction of the edge LEAVING the corner and
        `d_prev` of the edge ARRIVING at it (both in the TL->TR->BR->BL
        sense). Returns (xy, (line_a, line_b)) or None; never raises."""
        if not self.ok:
            return None
        c = np.asarray(c, np.float64).reshape(2)
        d_next = np.asarray(d_next, np.float64).reshape(2)
        d_prev = np.asarray(d_prev, np.float64).reshape(2)
        if not (np.all(np.isfinite(c)) and np.all(np.isfinite(d_next))
                and np.all(np.isfinite(d_prev))
                and np.isfinite(arm_next) and np.isfinite(arm_prev)):
            return None
        key = (round(float(c[0]), 1), round(float(c[1]), 1),
               round(math.atan2(d_next[1], d_next[0]), 3),
               round(math.atan2(d_prev[1], d_prev[0]), 3),
               round(float(arm_next), 0), round(float(arm_prev), 0),
               bool(red_inside))
        if key in self._memo:
            return self._memo[key]
        d_a, d_b = d_next, -d_prev
        # interior of a TL,TR,BR,BL quad in y-DOWN coordinates is on the
        # right-hand side of every edge: n_in = (-dy, dx)
        n_a = np.array([-d_next[1], d_next[0]])
        n_b = np.array([-d_prev[1], d_prev[0]])
        if not red_inside:
            n_a, n_b = -n_a, -n_b
        n_a = _orient_normal(self.mask, c + 0.25 * float(arm_next) * d_a, n_a)
        n_b = _orient_normal(self.mask, c + 0.25 * float(arm_prev) * d_b, n_b)
        try:
            res = _refine_corner_edges(c, (d_a, d_b), (n_a, n_b),
                                       (arm_next, arm_prev), self.cam, self.cfg,
                                       self.dom, self.origin, self.lo, self.hi)
        except cv2.error:
            res = None
        self._memo[key] = res
        return res


def _refine_quad(ctx, quad, red_inside, cfg):
    """Every corner of one coarse quad onto the image's own edges.

    Returns (quad_out, refined_mask(4,), max_shift_px). A corner the image
    cannot confirm keeps its coarse value -- the quad is never discarded
    whole, which is the difference from `gate_detector.refine_quad_edges`
    (:1665) and from `multigate_seeder.refine` (:614), both of which throw the
    refinement away if any one corner misbehaves."""
    q = np.asarray(quad, np.float64).reshape(4, 2)
    out = q.copy()
    mask = np.zeros(4, dtype=bool)
    if ctx is None or not ctx.ok:
        return out, mask, float("nan")
    dirs, lens = _square_edges(q)
    good = lens[np.isfinite(lens)]
    if not len(good):
        return out, mask, float("nan")
    limit = max(8.0, float(cfg.refine_max_shift_frac) * float(np.mean(good)))
    worst = 0.0
    for j in range(4):
        jp = (j - 1) % 4
        if not (np.all(np.isfinite(dirs[j])) and np.all(np.isfinite(dirs[jp]))):
            continue
        res = ctx.corner(q[j], dirs[j], dirs[jp], lens[j], lens[jp], red_inside)
        if res is None:
            continue
        p = res[0]
        shift = float(np.linalg.norm(p - q[j]))
        if not np.isfinite(shift) or shift > limit:
            continue
        out[j] = p
        mask[j] = True
        worst = max(worst, shift)
    return out, mask, (worst if mask.any() else float("nan"))


def _rank_quad_candidates(cands, size_m, K, dist, ctx, red_inside, cfg):
    """The three coarse quads -> the one the IMAGE supports, already refined.

    WHY THE PnP RESIDUAL ALONE CANNOT DO THIS. `cv2.minAreaRect` returns a
    RECTANGLE, and a rectangle is the projection of a square for some pose,
    so IPPE_SQUARE fits it at ~0 px whatever the blob underneath looks like.
    Ranking coarse quads by that residual therefore hands every merged blob
    to minAreaRect: measured on 0044's first 150 labelled frames, 71 of 600
    outer corners (12 %) came back from a ballooned rectangle 28 px out
    (median), the refiner then found no edge where it was pointed, and the
    corner was kept coarse -- the single largest hole in v2's outer recall.
    The gate's legs and its floor reflection are what balloon it, and they
    attach at the bottom corners, which is why the misses were nearly all
    outer BL.

    `multigate_seeder.quad_candidates` (:576) says as much in its own
    docstring: the caller "refines each onto the image's own edges and lets
    the pose residual choose". Refining FIRST is what makes the residual mean
    something, and the count of corners the image could confirm is a stronger
    signal still -- a ballooned rectangle confirms none of them. So the sort
    key is (corners NOT confirmed, residual), and among candidates that tie,
    the earliest in the seeder's own order wins, which prefers the polygon
    fit whenever it is as good as the others.

    Returns (name, quad, refined_mask, solutions, residual) or None.
    """
    scored = []
    for rank, (name, q) in enumerate(cands):
        if ctx is not None and cfg.refine:
            rq, rmask, _sh = _refine_quad(ctx, q, red_inside, cfg)
        else:
            rq = np.asarray(q, np.float64).reshape(4, 2)
            rmask = np.zeros(4, dtype=bool)
        sols = _solve_square(rq, size_m, K, dist)
        if not sols:
            continue
        scored.append((4 - int(rmask.sum()), sols[0].reproj_max_px, rank,
                       name, rq, rmask, sols))
    if not scored:
        return None
    best = min(scored, key=lambda x: (x[0], x[1]))
    tol = max(0.5, 1.25 * best[1])
    tied = [x for x in scored if x[0] == best[0] and x[1] <= tol] or [best]
    pick = min(tied, key=lambda x: x[2])
    return pick[3], pick[4], pick[5], pick[6], pick[1]


# ==========================================================================
# The public entry points
# ==========================================================================

def _near_border(pts, w, h, margin):
    p = np.asarray(pts, np.float64).reshape(-1, 2)
    if not len(p):
        return True
    return bool(np.any((p[:, 0] < margin) | (p[:, 1] < margin)
                       | (p[:, 0] > w - 1 - margin) | (p[:, 1] > h - 1 - margin)))


def _inside_frame(p, w, h, margin):
    return bool(margin <= p[0] <= w - 1 - margin
                and margin <= p[1] <= h - 1 - margin)


def _pick_twin(sols, other_uv, other_slots, obj_other, K, dist):
    """Which of the two planar poses to project the OTHER square through.

    A single square is two-fold ambiguous (D-22) and the wrong twin puts the
    concentric square in the wrong place. When the other square has ANY
    measured corner the twins are scored against them, which settles it;
    otherwise the lower-residual pose wins, with `facing > 0` (the gate seen
    from the front) breaking a near-tie."""
    if not sols:
        return None, "none"
    have = [(s, k) for k, s in enumerate(other_slots)
            if np.all(np.isfinite(other_uv[s]))]
    if have:
        best, berr = None, np.inf
        for sol in sols:
            proj = _project(obj_other, sol.rvec, sol.tvec, K, dist)
            err = float(np.mean([np.linalg.norm(proj[k] - other_uv[s])
                                 for s, k in have]))
            if err < berr:
                best, berr = sol, err
        return best, ("agrees with %d measured corner(s) at %.2f px"
                      % (len(have), berr))
    best = sols[0]
    for sol in sols:
        if (sol.facing > 0
                and sol.reproj_max_px < 1.5 * max(1e-6, sols[0].reproj_max_px)):
            best = sol
            break
    return best, "lowest residual %.2f px" % best.reproj_max_px


def _as_pts(a):
    if a is None:
        return None
    a = np.asarray(a, np.float64).reshape(-1, 2)
    return a if len(a) else None


def extract_corners(img_bgr, cand, K, dist, cfg=None, upright=None):
    """One GateCandidate -> GateCorners. The plan is in the module docstring.
    `upright` (gate_upright.Upright, --gate-upright level): the trust test's normal against the
    world's vertical at the frame's capture; None = the camera's own y, as flown.

    Nothing here can delete a corner it has measured: the square-level tests
    only choose BETWEEN coarse quads, the refiner is per corner, and the
    subset PnP only demotes (vis 2 -> 1)."""
    cfg = cfg or CornerConfig()
    h_img, w_img = img_bgr.shape[:2]
    cam = _Cam(K, dist, w_img, h_img)
    Kf, df = cam.K, cam.dist

    uv8 = np.full((8, 2), np.nan, dtype=np.float32)
    vis8 = np.zeros(8, dtype=int)
    src8 = ["none"] * 8
    reasons = []
    margin = float(cfg.border_margin_px)

    mask = getattr(cand, "mask", None)
    outer_all = _as_pts(getattr(cand, "outer_all_pts", None))
    outer_free = _as_pts(getattr(cand, "outer_pts", None))
    if outer_free is None:
        outer_free = np.empty((0, 2))
    else:
        keep = ((outer_free[:, 0] >= margin) & (outer_free[:, 1] >= margin)
                & (outer_free[:, 0] <= w_img - 1 - margin)
                & (outer_free[:, 1] <= h_img - 1 - margin))
        outer_free = outer_free[keep]      # the contract's own margin is 2 px
    hole_all = _as_pts(getattr(cand, "hole_pts", None))
    if hole_all is not None:
        keep = ((hole_all[:, 0] >= margin) & (hole_all[:, 1] >= margin)
                & (hole_all[:, 0] <= w_img - 1 - margin)
                & (hole_all[:, 1] <= h_img - 1 - margin))
        hole_free = hole_all[keep]
    else:
        hole_free = np.empty((0, 2))

    bbox = getattr(cand, "bbox", None)
    if bbox is not None:
        # (x0, y0, x1, y1), exclusive max -- `gate_segment_v2` builds it that
        # way (:685, and its `touches` reads `bbox[2] - 1 >= img_w - 1 - m`).
        # NOT cv2.boundingRect's (x, y, w, h): reading it that way put the
        # bbox centre 279 px off the gate on 0044 frame 2620 and inflated the
        # refiner's crop to most of the frame.
        bx, by, bx1, by1 = [float(v) for v in bbox]
        bw, bh = bx1 - bx, by1 - by
    else:
        src = outer_all if outer_all is not None else outer_free
        if len(src):
            bx, by = float(src[:, 0].min()), float(src[:, 1].min())
            bw = float(src[:, 0].max()) - bx
            bh = float(src[:, 1].max()) - by
        else:
            bx = by = 0.0
            bw, bh = float(w_img), float(h_img)
    bbox_centre = np.array([bx + 0.5 * bw, by + 0.5 * bh])
    if hole_all is not None:
        centre = hole_all.mean(axis=0)
    else:
        # No opening contour: the bbox centre is a poor stand-in once the blob
        # is clipped or still carries a neighbour (0044 frame 3993's candidate
        # is 1314 px wide for a gate 579 px of which is in frame, so its bbox
        # centre falls off the gate entirely and `_assign_edge` scrambles).
        # The ring's own centre of mass is much closer to the square's centre.
        centre = bbox_centre
        if mask is not None:
            m = cv2.moments(mask, binaryImage=True)
            if m["m00"] > 0:
                centre = np.array([m["m10"] / m["m00"], m["m01"] / m["m00"]])

    side_outer = float(getattr(cand, "est_outer_side_px", 0.0) or 0.0)
    if not (side_outer > 0):
        side_outer = float(max(bw, bh))
    merged_junk = bool(getattr(cand, "merged_junk", False))

    squares = (
        ("outer", OUTER_IDX, cfg.outer_m, outer_all, outer_free, side_outer),
        ("inner", INNER_IDX, cfg.inner_m, hole_all, hole_free,
         side_outer * _CONCENTRIC_K),
    )
    sq_sols = {"outer": [], "inner": []}
    line_dirs = {"outer": np.full((4, 2), np.nan),
                 "inner": np.full((4, 2), np.nan)}
    outer_line_info = None
    ctx = _RefineCtx(img_bgr, cam, cfg, mask, (bx, by, bw, bh), side_outer) \
        if cfg.refine else None
    if cfg.refine and not ctx.ok:
        reasons.append("refine: crop too small, no refinement this candidate")

    # ---------------- 1. coarse corners, per square ----------------------
    for tag, slots, size_m, pts_all, pts_free, side_px in squares:
        if pts_all is None or len(pts_all) < 8:
            reasons.append("%s: no usable boundary (%d pts) -> no coarse corners"
                           % (tag, 0 if pts_all is None else len(pts_all)))
            continue
        clipped = _near_border(pts_all, w_img, h_img, margin)
        cut = _cut_sides(pts_all, w_img, h_img, margin, side_px)
        if any(cut):
            reasons.append("%s: cut by the frame on %s -> those sides have no "
                           "edge and their corners stay absent"
                           % (tag, [("top", "right", "bottom", "left")[e]
                                    for e in range(4) if cut[e]]))
        forced = (tag == "outer" and merged_junk)
        filled = False
        if not clipped and not forced:
            cands = _quad_candidates(pts_all, cfg.min_quad_area_px)
            best = _rank_quad_candidates(cands, size_m, Kf, df, ctx,
                                         tag == "outer", cfg)
            if best is not None:
                name, q, rmask, sols, mx = best
                for k, s in enumerate(slots):
                    uv8[s] = q[k]
                    vis8[s] = 2 if rmask[k] else 1
                    src8[s] = "quad+refined" if rmask[k] else "quad"
                sq_sols[tag] = sols
                filled = True
                reasons.append("%s: unclipped, %d quad candidate(s), '%s' won "
                               "with %d/4 corners confirmed on the image and "
                               "%.2f px IPPE residual"
                               % (tag, len(cands), name, int(rmask.sum()), mx))
                if int(rmask.sum()) < 4:
                    reasons.append("%s: %s not confirmed by the refiner -> kept "
                                   "coarse, vis 1"
                                   % (tag, [SLOT_NAMES[slots[k]]
                                            for k in range(4) if not rmask[k]]))
            else:
                reasons.append("%s: unclipped but all %d quad candidate(s) failed "
                               "PnP -> line method" % (tag, len(cands)))
        else:
            reasons.append("%s: %s -> line method"
                           % (tag, "merged_junk" if forced
                              else "boundary within %.0f px of a frame edge" % margin))
        if not filled:
            info = _line_corners(pts_free, centre, cam, cfg, 0.5 * side_px,
                                 w_img, h_img, cut)
            line_dirs[tag] = info["dirs"]
            if tag == "outer":
                outer_line_info = info
            got = []
            for k, slot in enumerate(slots):
                if k in info["corners"]:
                    uv8[slot] = info["corners"][k]
                    vis8[slot] = 1
                    src8[slot] = "line"
                    got.append(SLOT_NAMES[slot])
            reasons.append(
                "%s line: %d run(s), %d segment(s), edges %s -> %s"
                % (tag, info["n_runs"], info["n_segs"],
                   [("top", "right", "bottom", "left")[e] for e in info["edges"]],
                   got or "no corner"))
            for why in info["why"]:
                reasons.append("%s line: %s" % (tag, why))
            if len(got) == 4:
                sq_sols[tag] = _solve_square(uv8[list(slots)], size_m, Kf, df)

    # ------- 1b. the opening off the outer contour, when it has no own -----
    # A clipped ring is ONE contour around both squares (see `_line_corners`),
    # so the opening still has a boundary even though `findContours` gives it
    # no child and `hole_pts` is None. The inner rail of each edge bucket is
    # that boundary. Taken only when there was no hole contour AND at least
    # two buckets really did hold two rails a ring's thickness apart, so an
    # unclipped square -- one rail per bucket -- can never be handed its own
    # edges a second time as its opening.
    if (hole_all is None and outer_line_info is not None
            and outer_line_info.get("two_rails", 0) >= 2):
        got_in = []
        for k, slot in enumerate(INNER_IDX):
            if vis8[slot] != 0 or k not in outer_line_info["corners_inner"]:
                continue
            uv8[slot] = outer_line_info["corners_inner"][k]
            vis8[slot] = 1
            src8[slot] = "line"
            got_in.append(SLOT_NAMES[slot])
        reasons.append("inner: no hole contour, but the outer contour holds a "
                       "second rail on %d edge(s) -> %s"
                       % (outer_line_info["two_rails"], got_in or "no corner"))
        if len(got_in) == 4:
            sq_sols["inner"] = _solve_square(uv8[list(INNER_IDX)], cfg.inner_m,
                                             Kf, df)

    # ---------------- 2. derive the missing square -----------------------
    if cfg.derive_missing_square:
        for tag_m, slots_m, size_m, tag_s in (
                ("outer", OUTER_IDX, cfg.outer_m, "inner"),
                ("inner", INNER_IDX, cfg.inner_m, "outer")):
            missing = [s for s in slots_m if vis8[s] == 0]
            # An UNCONFIRMED corner (vis 1: the refiner found no edge where
            # this corner claims to be) is a candidate for the override
            # below, so there is work to do even when all four slots are
            # filled -- which is exactly the merged-blob case, since a merged
            # boundary fits four edges perfectly happily.
            unconf = [s for s in slots_m
                      if vis8[s] == 1 and not src8[s].endswith("+refined")]
            if (not missing and not unconf) or not sq_sols[tag_s]:
                continue
            obj_m = _obj_square(size_m)
            sol, why = _pick_twin(sq_sols[tag_s], uv8, list(slots_m), obj_m, Kf, df)
            if sol is None:
                continue
            proj = _project(obj_m, sol.rvec, sol.tvec, Kf, df)
            done, off, over = [], [], []
            # THE MODEL OVERRULES A CORNER THE IMAGE WOULD NOT CONFIRM.
            # Two measured failures on 0044's first 150 labelled frames, both
            # of them a boundary that is not only this gate -- the legs it
            # stands on, its reflection in the floor, the gate behind it:
            #   * 13 outer corners from the LINE method on `merged_junk`
            #     candidates, a median 60 px out (p90 170 px), because a
            #     merged boundary fits four edges perfectly happily;
            #   * 23 outer corners from a coarse QUAD that no candidate could
            #     confirm, a median 16 px out.
            # Both are corners the per-corner refiner declined -- it found no
            # half-contrast crossing where they claim to be -- while the
            # concentric square was confirmed on all four. A rigid model
            # fitted to four confirmed corners is the better witness than an
            # unconfirmed one, so the projection REPLACES it (vis stays 1,
            # src becomes 'derived', the swap is logged, nothing is deleted)
            # and the refiner gets another attempt from the new position.
            # Guarded on the source square being fully confirmed and its own
            # fit trustworthy, so a poor pose cannot overwrite measurements.
            src_conf = all(vis8[x] == 2 for x in (INNER_IDX if tag_s == "inner"
                                                  else OUTER_IDX))
            if src_conf and sol.reproj_max_px <= cfg.trusted_reproj_px:
                side_m = side_outer * (_CONCENTRIC_K if tag_m == "inner" else 1.0)
                far = max(3.0, 0.02 * max(1.0, side_m))
                for k, s in enumerate(slots_m):
                    if vis8[s] != 1 or src8[s].endswith("+refined"):
                        continue
                    if float(np.linalg.norm(uv8[s] - proj[k])) <= far:
                        continue
                    if not _inside_frame(proj[k], w_img, h_img, margin):
                        continue
                    uv8[s] = proj[k]
                    src8[s] = "derived"
                    over.append(SLOT_NAMES[s])
            for k, s in enumerate(slots_m):
                if vis8[s] != 0:
                    continue                          # never overwrite a measurement
                if _inside_frame(proj[k], w_img, h_img, margin):
                    uv8[s] = proj[k]
                    vis8[s] = 1
                    src8[s] = "derived"
                    done.append(SLOT_NAMES[s])
                else:
                    off.append(SLOT_NAMES[s])
            reasons.append("%s: derived %s through the %s pose (%s)%s%s"
                           % (tag_m, done or "nothing", tag_s, why,
                              ("; %s project off frame -> absent" % off) if off else "",
                              ("; %s were unconfirmed and disagreed with the "
                               "model -> overruled by it" % over) if over else ""))

    # ---------------- 3. per-corner edge refinement ----------------------
    if cfg.refine and ctx is not None and ctx.ok:
        _refine_all(ctx, uv8, vis8, src8, reasons, cfg, side_outer, line_dirs)

    # ---------------- 4. subset PnP as QA, then leave-one-out ------------
    pose, demoted = None, []
    present = np.array([vis8[k] >= 1 and bool(np.all(np.isfinite(uv8[k])))
                        for k in range(8)], dtype=bool)
    # A POSE MUST NOT BE FITTED TO ITS OWN OUTPUT. A corner whose src is
    # exactly 'derived' WAS the projection of the other square through a pose;
    # feeding it back into the subset solve is circular, and the residual it
    # returns is not evidence of anything. Measured on 0078 frame 1603: a
    # 188 px blob with no opening contour fitted its outer square at 10.96 px,
    # derived all four inner corners through that fit, the leave-one-out then
    # dropped all four MEASURED corners as the worst offenders, and what
    # remained was four derived corners reproducing the pose that made them --
    # 0.00 px max, `pose_trusted` True, and a 20 m range with a normal 50 deg
    # off. A 'derived+refined' corner is NOT in this class: the refiner
    # relocated it onto the image's own half-contrast crossings, so it is a
    # measurement again, which is the whole point of refining derived corners.
    independent = np.array([present[k] and src8[k] != "derived"
                            for k in range(8)], dtype=bool)
    circular = bool(present.any() and int(independent.sum()) < 4)
    fit_mask = present if circular else independent
    if circular:
        reasons.append("pose: only %d of %d corner(s) are independent of the "
                       "concentric model -> the fit cannot be trusted"
                       % (int(independent.sum()), int(present.sum())))
    elif int(independent.sum()) < int(present.sum()):
        reasons.append("pose: %d unrefined derived corner(s) held out of the "
                       "fit (they are model output, not measurements)"
                       % (int(present.sum()) - int(independent.sum())))
    # THE REFINER'S VERDICT IS EVIDENCE, AND THE FIT MUST NOT OVERRULE IT
    # WITH A CORNER THE REFINER REFUSED. A corner at vis 2 was relocated onto
    # the image's own half-contrast crossings; one still at vis 1 is a coarse
    # guess off the mask, and on a near gate the mask has swallowed the
    # stands and the floor. Measured on 0044 frame 1246 (a 1309 px gate,
    # top clipped): inner BL/BR and outer BR refined cleanly, outer BL was
    # "edges not measurable" and sat 163 px inside the panel's real corner --
    # and the four-point fit through it came out at 40.7 px, whereupon the
    # leave-one-out demoted all four, throwing away three good measurements
    # on the strength of the one bad one.
    #
    # So the fit prefers the confirmed corners whenever four of them exist,
    # and when it has to include an unconfirmed corner, only unconfirmed
    # corners may be demoted by the result. Three confirmed corners and no
    # trusted pose is an honest answer; three confirmed corners silently
    # downgraded to coarse is not.
    confirmed = np.array([present[k] and vis8[k] == 2 for k in range(8)],
                         dtype=bool)
    conf_fit = fit_mask & confirmed
    conf_only = bool(int(conf_fit.sum()) >= 4
                     and int(conf_fit.sum()) < int(fit_mask.sum()))
    if conf_only:
        reasons.append("pose: %d refiner-confirmed corner(s) available -> the "
                       "%d unconfirmed one(s) are held out of the fit"
                       % (int(conf_fit.sum()),
                          int(fit_mask.sum()) - int(conf_fit.sum())))
        fit_mask = conf_fit
    idx = set(int(k) for k in np.nonzero(fit_mask)[0])
    init = (sq_sols["outer"][0] if sq_sols["outer"]
            else (sq_sols["inner"][0] if sq_sols["inner"] else None))
    if len(idx) < 4:
        reasons.append("pose: %d corner(s) < 4 -> no pose, corners kept" % len(idx))
    elif idx == set(OUTER_IDX) and sq_sols["outer"]:
        sol, why = _pick_twin(sq_sols["outer"], uv8, list(INNER_IDX),
                              _obj_square(cfg.inner_m), Kf, df)
        pose = _relabel(sol, fit_mask)
        reasons.append("pose: only the outer square -> its own IPPE solution (%s), "
                       "%.2f px, %.3f m" % (why, pose.reproj_max_px, pose.range_m))
    elif idx == set(INNER_IDX) and sq_sols["inner"]:
        sol, why = _pick_twin(sq_sols["inner"], uv8, list(OUTER_IDX),
                              _obj_square(cfg.outer_m), Kf, df)
        pose = _relabel(sol, fit_mask)
        reasons.append("pose: only the inner square -> its own IPPE solution (%s), "
                       "%.2f px, %.3f m" % (why, pose.reproj_max_px, pose.range_m))
    else:
        pose, demoted = _leave_one_out(uv8, fit_mask, cfg, Kf, df, init)
        if pose is None:
            reasons.append("pose: subset PnP over %d corner(s) failed or is "
                           "degenerate -> no pose, corners kept" % len(idx))
        else:
            reasons.append("pose: subset PnP over %d of %d corner(s), %.2f px max, "
                           "%.3f m, normal (%.2f, %.2f, %.2f)"
                           % (pose.n_pts, len(idx), pose.reproj_max_px, pose.range_m,
                              pose.normal_cam[0], pose.normal_cam[1],
                              pose.normal_cam[2]))
    gravity_ok = False
    if (pose is None and (cfg.gravity_pose or params.get("DET_V3_GRAVITY_POSE", live=True)) and upright is not None
            and int((fit_mask & confirmed).sum()) >= 3):
        import gate_gravity_pose as _ggp
        g_bar = float(params.get("DET_V3_GRAVITY_REPROJ_PX", live=True))
        gp = _ggp.gravity_solution(uv8, fit_mask & confirmed, cfg.inner_m, cfg.outer_m, Kf, df, upright.down_cv,
                                   _make_solution)
        if gp is None:
            reasons.append("gravity pose: no unambiguous solution from %d confirmed corner(s)"
                           % int((fit_mask & confirmed).sum()))
        elif not (gp.reproj_max_px <= g_bar and gp.facing > 0):
            reasons.append("gravity pose: %d corner(s), %.2f px max (bar %.2f), facing %+d -> refused"
                           % (gp.n_pts, gp.reproj_max_px, g_bar, int(gp.facing)))
        else:
            pose = dataclasses.replace(gp, gravity=True)
            gravity_ok = True
            reasons.append("gravity pose: %d confirmed corner(s) and the vertical, %.2f px max, %.3f m, normal "
                           "(%.2f, %.2f, %.2f)" % (pose.n_pts, pose.reproj_max_px, pose.range_m,
                                                   pose.normal_cam[0], pose.normal_cam[1], pose.normal_cam[2]))
    if (not gravity_ok and upright is not None
            and (cfg.gravity_drop_one or params.get("DET_V3_GRAVITY_DROP_ONE", live=True))
            and int((fit_mask & confirmed).sum()) >= 4
            and not _pose_trustable(pose, independent, upright, cfg)):
        import gate_gravity_pose as _ggp
        g_bar = float(params.get("DET_V3_GRAVITY_REPROJ_PX", live=True))
        factor = float(params.get("DET_V3_GRAVITY_DROP_FACTOR", live=True))
        gmask = fit_mask & confirmed
        gp, k, off, n_pass = _ggp.drop_one_solution(uv8, gmask, cfg.inner_m, cfg.outer_m, Kf, df, upright.down_cv,
                                                    _make_solution, g_bar, factor)
        if gp is None:
            if n_pass != 1:
                why = ("%d subset(s) fit the bar (one is needed: none means no three corners agree, more that no "
                       "corner is the odd one out)" % n_pass)
            else:
                why = "the left-out %s is only %.1f px off (< %.1f): not an outlier" % (SLOT_NAMES[k], off,
                                                                                         factor * g_bar)
            reasons.append("gravity drop-one: %s -> refused" % why)
        else:
            pose = dataclasses.replace(gp, gravity=True)
            gravity_ok = True
            demoted = [k]
            reasons.append("gravity drop-one: leaves out %s, %.1f px off the pose of the other %d; %d corner(s) and the "
                           "vertical, %.2f px max, %.3f m, normal (%.2f, %.2f, %.2f)"
                           % (SLOT_NAMES[k], off, int(gmask.sum()) - 1, pose.n_pts, pose.reproj_max_px, pose.range_m,
                              pose.normal_cam[0], pose.normal_cam[1], pose.normal_cam[2]))
    if demoted and not conf_only and np.any(fit_mask & ~confirmed):
        keep = [s for s in demoted if not confirmed[s]]
        if len(keep) < len(demoted):
            reasons.append("pose: the fit had to include %d unconfirmed "
                           "corner(s), so it may not demote the confirmed "
                           "%s -- the blame lies with the unconfirmed"
                           % (int((fit_mask & ~confirmed).sum()),
                              [SLOT_NAMES[s] for s in demoted
                               if confirmed[s]]))
        demoted = keep
    for s in demoted:
        if vis8[s] == 2:
            vis8[s] = 1
        reasons.append("%s: DEMOTED by the leave-one-out PnP check (> %.1f px); "
                       "kept at vis %d" % (SLOT_NAMES[s], cfg.demote_reproj_px, vis8[s]))

    trusted = False
    if pose is not None:
        # The gate plane is vertical, so its normal is horizontal; in the
        # OpenCV camera frame (+y DOWN) that makes the camera-frame Y
        # component the "tilt out of horizontal" that
        # gate_detector._MAX_GATE_NORMAL_TILT_Z (:797) bounds in the BODY
        # frame as |n_z|. Same bound, the axis this frame calls it by.
        import gate_upright as _gu
        tilt = _gu.tilt_cv(pose.normal_cam, upright)
        n_indep = int((pose.used_mask & independent).sum())
        trusted = bool(pose.reproj_max_px <= cfg.trusted_reproj_px
                       and pose.n_pts >= 4
                       and n_indep >= 4
                       and tilt <= cfg.max_normal_tilt_z)
        if gravity_ok:
            # three independent confirmed corners and the vertical leave two redundant equations; the bar was
            # applied when the pose was accepted, and the normal is horizontal by construction
            trusted = bool(n_indep >= 3)
        elif n_indep < 4:
            reasons.append("pose NOT trusted: only %d of its %d point(s) are "
                           "independent of the concentric model"
                           % (n_indep, pose.n_pts))
        if not trusted:
            reasons.append(("pose NOT trusted: reproj %.2f px (bar %.2f), n=%d, "
                            + ("|normal_cam.y|" if upright is None else "|normal_cam.down|")
                            + " %.3f (bar %.2f)")
                           % (pose.reproj_max_px, cfg.trusted_reproj_px,
                              pose.n_pts, tilt, cfg.max_normal_tilt_z))
    reasons.append("result: %d corner(s), %d confirmed, pose %s, trusted %s"
                   % (int(np.sum(vis8 >= 1)), int(np.sum(vis8 == 2)),
                      "yes" if pose is not None else "no", trusted))
    return GateCorners(uv8=uv8, vis8=vis8, src8=src8, pose=pose,
                       pose_trusted=bool(trusted), demoted=list(demoted),
                       reasons=reasons, cand=cand)


def _relabel(sol, present):
    """A 4-point square solution re-expressed over the 8-slot mask."""
    if sol is None:
        return None
    m = np.asarray(present, bool).reshape(8).copy()
    res8 = np.full(8, np.nan)
    finite = sol.residuals_px[np.isfinite(sol.residuals_px)]
    if len(finite) == int(m.sum()):
        res8[m] = finite
    return SubsetSolution(rvec=sol.rvec, tvec=sol.tvec, R=sol.R,
                          normal_cam=sol.normal_cam, range_m=sol.range_m,
                          reproj_max_px=sol.reproj_max_px, rms_px=sol.rms_px,
                          n_pts=int(m.sum()), used_mask=m, residuals_px=res8,
                          facing=sol.facing)


def _refine_all(ctx, uv8, vis8, src8, reasons, cfg, side_outer, line_dirs=None):
    """Refine every present corner the quad ranking has not already confirmed.

    The detector's whole-quad refiner (:1665) aborts the square when one edge
    cannot be measured; this cannot, because each corner is its own call --
    that is what lets a square down to two corners, or one filled in from the
    concentric square, still be confirmed (D-84/D-96). A corner whose
    refinement moves it further than max(8 px, frac * side) has found a
    DIFFERENT edge -- the wordmark, the other square, the frame border, a
    gate leg -- so the coarse value is kept, vis stays 1, and the attempt is
    logged. Corners already at vis 2 come from `_rank_quad_candidates`, which
    measured them with this same `ctx` (and its memo), and are left alone."""
    geom = {}
    for tag, slots in (("inner", INNER_IDX), ("outer", OUTER_IDX)):
        d, ln = _square_edges(uv8[list(slots)].astype(np.float64))
        hint = None if line_dirs is None else line_dirs.get(tag)
        if hint is not None:
            for i in range(4):                       # a fitted edge with no
                if (not np.all(np.isfinite(d[i]))    # corner still has a
                        and np.all(np.isfinite(hint[i]))):   # direction
                    d[i] = hint[i]
        geom[tag] = (d, ln)
    filled = {}
    for tag, slots in (("inner", INNER_IDX), ("outer", OUTER_IDX)):
        other = "outer" if tag == "inner" else "inner"
        scale = _CONCENTRIC_K if tag == "inner" else 1.0 / _CONCENTRIC_K
        fb = side_outer * (_CONCENTRIC_K if tag == "inner" else 1.0)
        filled[tag] = _fill_edges(geom[tag][0], geom[tag][1],
                                  geom[other][0], geom[other][1], scale, fb)

    for tag, slots, red_inside in (("inner", INNER_IDX, False),
                                   ("outer", OUTER_IDX, True)):
        dirs, lens = filled[tag]
        good = lens[np.isfinite(lens)]
        side = float(np.mean(good)) if len(good) else side_outer
        limit = max(8.0, float(cfg.refine_max_shift_frac) * side)
        for j, k in enumerate(slots):
            if vis8[k] != 1 or not np.all(np.isfinite(uv8[k])):
                continue                             # absent, or already vis 2
            jp = (j - 1) % 4
            if not (np.all(np.isfinite(dirs[j])) and np.all(np.isfinite(dirs[jp]))):
                reasons.append("%s: no edge directions available -> not refined, "
                               "vis 1" % SLOT_NAMES[k])
                continue
            c = uv8[k].astype(np.float64)
            res = ctx.corner(c, dirs[j], dirs[jp], lens[j], lens[jp], red_inside)
            if res is None:
                reasons.append("%s: edges not measurable -> coarse kept, vis 1"
                               % SLOT_NAMES[k])
                continue
            p, (line_a, line_b) = res
            moved = float(np.linalg.norm(p - c))
            if not np.isfinite(moved) or moved > limit:
                reasons.append("%s: refinement moved %.2f px > the %.1f px limit "
                               "-> coarse kept, vis 1"
                               % (SLOT_NAMES[k], moved, limit))
                continue
            uv8[k] = p
            vis8[k] = 2
            if not src8[k].endswith("+refined"):
                src8[k] = src8[k] + "+refined"
            reasons.append("%s: edge-refined, moved %.2f px -> vis 2"
                           % (SLOT_NAMES[k], moved))
            if not _inside_frame(p, ctx.w, ctx.h, cfg.border_margin_px):
                reasons.append("%s: FLAG within %.0f px of the frame edge after "
                               "refinement (kept)"
                               % (SLOT_NAMES[k], cfg.border_margin_px))
            # the fitted lines say which way the edges run NOW; keep the sign
            for e_i, ln, prior in ((j, line_a, dirs[j]), (jp, line_b, dirs[jp])):
                fd = np.asarray(ln[1], np.float64)
                if float(np.dot(fd, prior)) < 0.0:
                    fd = -fd
                dirs[e_i] = fd


def detect_gates_v2(img_bgr, K=None, dist=None, seg_cfg=None, cfg=None, debug=None, upright=None):
    """`gate_segment_v2.segment_gates` then `extract_corners` per candidate.

    `gate_segment_v2` is imported LAZILY so this module loads (and its unit
    tests run) without it. K/dist default to the drone's own calibration via
    `camera_model` (AIGP_DRONE picks the drone)."""
    if K is None or dist is None:
        import camera_model as _cm
        if K is None:
            K = _cm.CAMERA_MATRIX
        if dist is None:
            dist = _cm.DIST_COEFFS
    import gate_segment_v2 as _seg
    cands = _seg.segment_gates(img_bgr, seg_cfg, debug)
    return [extract_corners(img_bgr, c, K, dist, cfg, upright=upright) for c in cands]


if params.get("DET_V2_NATIVE"):   # the C++ port swaps in on import; native/README.md
    import gate_v2_native as _v2n   # noqa: F401 -- install() runs at import
