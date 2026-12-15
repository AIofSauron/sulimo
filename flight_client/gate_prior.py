"""
GATE-PRIOR + DIRECT MODEL-TO-MASK (CHAMFER) POSE REFINEMENT.

Motivation. Round 2's binding precision wall is
the TERMINAL band (r < ~8 m): the outer 2.72 m ring clips off the FOV, the
opening frequently sits below/outside the frame, and every single-frame corner
method (approxPolyDP quad -> IPPE_SQUARE, or the concentric-squares subset PnP
in gate_detector's DET_P8) either collapses to bearing-only or fits a handful
of blur-fragile corner pixels. What is still available in those frames is a
LOT of red-mask EDGE pixels along whatever gate members are visible.

This module implements the classical fiducial-refinement idea the AIRR-winning
pipeline (De Wagter et al. 2022, sec 3.2; docs/references.md) and modern marker trackers use, adapted
to the assets this sim uniquely gives us:

  * an EXACTLY-known wireframe model  -> the two concentric squares (2.72 m outer
    border, 1.5 m inner opening), sampled densely as 3D edge points;
  * a REFERENCE-CERTIFIED body attitude       -> the drone's roll/pitch/yaw come from the
    certified gyro chain, and the gate's world orientation is a frozen-map
    quantity, so the gate->camera ROTATION is KNOWN. Only the 3-DOF gate-center
    TRANSLATION is unknown per frame. Optimizing 3 DOF (not 6) is what makes the
    basin of convergence wide enough to lock from a metres-off prior init.

DIRECT MODEL-TO-MASK ALIGNMENT ("chamfer"): given a coarse pose init (from the
prior projection, or a partial-corner PnP), refine it by minimizing, over every
IN-FRAME projected model-edge sample, the distance-transform value of the red
mask's edge image. This:
  * uses ALL mask edge pixels, not 3-8 corners  -> sub-pixel by construction;
  * handles FOV clipping natively -- only in-frame model-edge samples contribute,
    no special clipped-case code path;
  * is robust to motion blur (no corner detection, the blur-fragile step);
  * is cheap: one cv2.distanceTransform per frame + a few GN iterations at 640x360.

SELF-CONFIRMATION GUARD (the documented failure family this codebase has been
burned by -- TERMCOAST reprojection self-confirmation, the r1_controller terminal
override frame bug). The init may come from the estimate, but the CONVERGED pose
is PIXEL-DRIVEN: the cost depends ONLY on the mask distance transform, never on
the prior. The prior is used solely to (a) seed the optimizer and (b) decide
per-frame ACCEPT/REJECT (final chamfer cost too high => reject the frame). It is
never blended into the output pose. A unit test proves this by feeding a
deliberately-offset init and asserting the converged pose tracks the synthetic
mask, not the init.

Everything here is PURE GEOMETRY + segmentation. It holds no filter state and is
directly unit-testable. Live integration is env-gated (DET_PRIOR) and default-off
in gate_detector.observe(); OFF is byte-identical to the baseline.
"""
import math

import cv2
import numpy as np

import params

from gate_detector import (
    FX, FY, CX, CY, CAMERA_TILT, _dist, distort_norm,
    GATE_OUTER_SIZE_M, GATE_INNER_SIZE_M, GATE_HALF_SIZE_M, GATE_INNER_HALF_M,
    _red_gate_mask, _camera_to_body, _camera_pos_to_body, CAM_OFFSET_BODY,
)

# --------------------------------------------------------------------------
# 3D gate model: two concentric squares in the gate-local Z=0 plane, sampled
# densely as edge points. Local +Y is up, +Z is the gate normal toward the
# camera -- the SAME convention as gate_detector.estimate_pose_solvepnp's object
# points, so a pose from that solver can seed this refiner directly.
# --------------------------------------------------------------------------
_SAMPLES_PER_EDGE = 24   # 24*4*2 = 192 model points; dense enough for sub-px DT


def _square_edge_points(half, n_per_edge):
    """n_per_edge points along each of the 4 edges of a square of half-size
    `half` in the Z=0 plane, ordered CCW. Returns (4*n_per_edge, 3)."""
    t = np.linspace(0.0, 1.0, n_per_edge, endpoint=False)
    # corners TL,TR,BR,BL (matching estimate_pose_solvepnp)
    c = np.array([[-half, half], [half, half], [half, -half], [-half, -half]])
    pts = []
    for i in range(4):
        a, b = c[i], c[(i + 1) % 4]
        seg = a[None, :] + t[:, None] * (b - a)[None, :]
        pts.append(seg)
    p2 = np.concatenate(pts, axis=0)
    return np.hstack([p2, np.zeros((len(p2), 1))])


def gate_model_points(outer_half=GATE_HALF_SIZE_M, inner_half=GATE_INNER_HALF_M,
                      n_per_edge=_SAMPLES_PER_EDGE):
    """Full model edge cloud: outer 2.72 m square + inner 1.5 m opening."""
    outer = _square_edge_points(outer_half, n_per_edge)
    inner = _square_edge_points(inner_half, n_per_edge)
    return np.vstack([outer, inner])


_MODEL_PTS = gate_model_points()


# --------------------------------------------------------------------------
# Camera / frame conventions.
#
# This module works internally in the OPENCV camera frame (x=right, y=down,
# z=forward/optical axis), matching cv2.solvePnP and estimate_pose_solvepnp's
# object frame. `pose` throughout is (R_gate_to_cam 3x3, t_gate_center 3,) in
# that opencv camera frame.
# --------------------------------------------------------------------------
_K = np.array([[FX, 0.0, CX], [0.0, FY, CY], [0.0, 0.0, 1.0]])


def _project(R, t, pts3d, K=_K):
    """Project (N,3) model points at pose (R,t) into pixels. Returns (uv (N,2),
    in_front bool mask). Points behind the camera get uv = nan."""
    return _project_rotated(pts3d @ R.T, t, K)


def _project_rotated(Xr, t, K=_K):
    """_project with the rotation already applied (Xr = pts3d @ R.T): the chamfer LM
    holds R fixed, so the product is made once per refinement, not once per evaluation."""
    Xc = Xr + t[None, :]
    z = Xc[:, 2]
    infront = z > 1e-6
    uv = np.full((len(Xr), 2), np.nan)
    zc = np.where(infront, z, 1.0)
    # The model points are matched against the REAL (distorted) mask edge, so
    # they must land where the lens actually puts them. distort_norm is the
    # identity when no calibration is loaded, keeping the sim path unchanged.
    xy = distort_norm(np.stack([Xc[:, 0] / zc, Xc[:, 1] / zc], axis=1))
    uv[:, 0] = K[0, 0] * xy[:, 0] + K[0, 2]
    uv[:, 1] = K[1, 1] * xy[:, 1] + K[1, 2]
    uv[~infront] = np.nan
    return uv, infront


def mask_edge_distance_transform(mask):
    """Distance transform (px) of the mask's EDGE image: DT[y,x] = distance to
    the nearest red-mask boundary pixel. A projected model edge that lands on a
    real gate edge reads DT ~ 0. Uses the morphological gradient of the mask as
    the edge set (robust to the mask being a solid patch or a thin ring)."""
    m = (mask > 0).astype(np.uint8) * 255
    k = np.ones((3, 3), np.uint8)
    edges = cv2.morphologyEx(m, cv2.MORPH_GRADIENT, k)
    inv = np.where(edges > 0, 0, 255).astype(np.uint8)
    dt = cv2.distanceTransform(inv, cv2.DIST_L2, 3)
    return dt


def _sample_dt(dt, uv, in_bounds_pad=0.0):
    """BILINEAR DT lookup for each uv. Bilinear (not nearest) is REQUIRED: the
    numeric-Jacobian translation step at gate range is sub-pixel, so a
    nearest-neighbour lookup rounds it away and the gradient is identically
    zero -> the optimizer never moves (measured: basin collapsed to <1 m).
    Bilinear gives the smooth sub-pixel gradient that lets a metres-off init
    slide down the distance transform onto the edge.

    Points outside the image get value = OUT_PENALTY (a large constant), so the
    optimizer is not rewarded for pushing edges off-frame. Returns
    (values (N,), inbounds mask)."""
    h, w = dt.shape[:2]
    u = uv[:, 0]
    v = uv[:, 1]
    inb = (np.isfinite(u) & np.isfinite(v)
           & (u >= 0) & (u <= w - 1) & (v >= 0) & (v <= h - 1))
    vals = np.full(len(uv), OUT_PENALTY, dtype=np.float64)
    if inb.any():
        uu = u[inb]
        vv = v[inb]
        x0 = np.floor(uu).astype(int)
        y0 = np.floor(vv).astype(int)
        # inb puts x0, y0 in [0, w-1], [0, h-1] already; only the +1 can leave the image
        x1 = np.minimum(x0 + 1, w - 1)
        y1 = np.minimum(y0 + 1, h - 1)
        fx = uu - x0
        fy = vv - y0
        v00 = dt[y0, x0]
        v01 = dt[y0, x1]
        v10 = dt[y1, x0]
        v11 = dt[y1, x1]
        top = v00 * (1 - fx) + v01 * fx
        bot = v10 * (1 - fx) + v11 * fx
        vals[inb] = top * (1 - fy) + bot * fy
    return vals, inb


OUT_PENALTY = 40.0   # px-equivalent cost charged to an off-frame model sample


HUBER_DELTA = 4.0


def _robust_cost(vals, delta=HUBER_DELTA):
    """Huber-robustified mean of the DT values (px). delta ~ ring thickness /
    glow bleed, so genuine on-edge samples are quadratic and gross mismatches
    (a model edge over background) saturate instead of dominating."""
    a = np.abs(vals)
    quad = 0.5 * a * a
    lin = delta * (a - 0.5 * delta)
    return float(np.mean(np.where(a <= delta, quad, lin)))


# Coarse-to-fine blur schedule (px sigma on the DT). Blurring the distance
# transform WIDENS the convergence basin (a smoothed DT has a gradient that
# points toward the edge from much farther away, smoothing over the medial-axis
# ridges where the raw DT gradient flips), at the cost of precision; the final
# sigma=0 pass on the sharp DT restores sub-pixel accuracy. This is the standard
# coarse-to-fine chamfer trick and it roughly doubles the usable basin.
_BLUR_SCHEDULE = (6.0, 2.0, 0.0)
# Trust-region cap on the per-iteration translation step (m). Bounds the weakly
# observed depth axis so the optimizer cannot run the gate off to a degenerate
# range; with more iterations the basin is unchanged but the runaway is gone.
_MAX_STEP_M = 0.3
# Soft depth-tether weight (per in-frame sample) keeping the weakly-observed
# along-range axis near the size-based seed. See _lm_stage.
_DEPTH_ANCHOR_W = 0.05


def chamfer_refine_translation(dt, R_gc, t_init, model_pts=_MODEL_PTS, K=_K,
                               max_iter=30, huber_delta=HUBER_DELTA,
                               step_px_tol=1e-3, blur_schedule=_BLUR_SCHEDULE,
                               optimize_depth=False):
    """Refine the 3-DOF gate-center TRANSLATION t (opencv cam frame) by
    minimizing the Huber DT cost of the projected model edges. The rotation
    R_gc (gate->camera) is held FIXED (known from the certified attitude + the
    frozen-map gate normal). Coarse-to-fine Levenberg-Marquardt with a numeric
    Jacobian.

    Returns dict:
      t            refined translation (3,)
      cost         final robust cost (px) on the SHARP dt
      median_dt    median DT of in-frame samples (px) -- the honest fit quality
      inlier_frac  fraction of in-frame samples with DT <= huber_delta
      n_inframe    number of model samples that projected in-frame
      iters        iterations taken (final stage)
    """
    t = np.asarray(t_init, dtype=np.float64).copy()
    it = 0
    for sigma in blur_schedule:
        if sigma > 0:
            # ksize ~ 6 sigma, odd
            k = int(2 * round(3 * sigma) + 1)
            dts = cv2.GaussianBlur(dt, (k, k), sigma)
        else:
            dts = dt
        t, it = _lm_stage(dts, R_gc, t, model_pts, K, max_iter,
                          huber_delta, step_px_tol,
                          axes=((0, 1, 2) if optimize_depth else (0, 1)))

    uv, _ = _project(R_gc, t, model_pts, K)
    vals, inb = _sample_dt(dt, uv)
    inframe = vals[inb]
    median_dt = float(np.median(inframe)) if inb.any() else float("inf")
    inlier_frac = (float(np.mean(inframe <= huber_delta))
                   if inb.any() else 0.0)
    return {"t": t, "cost": _robust_cost(vals, huber_delta),
            "median_dt": median_dt, "inlier_frac": inlier_frac,
            "n_inframe": int(inb.sum()), "iters": it}


def _lm_stage(dt, R_gc, t_init, model_pts, K, max_iter, huber_delta,
              step_px_tol, axes=(0, 1)):
    """One LM stage against a given (possibly blurred) DT, optimizing only the
    translation axes in `axes` (camera frame: 0=lateral/right, 1=vertical/down,
    2=depth/range). Returns (t, iters).

    DEFAULT axes=(0,1): TRANSVERSE-ONLY. Depth is only weakly observable for a
    near-frontal gate (its projected size barely changes with range) AND admits
    a concentric-square SCALE AMBIGUITY -- an untethered depth trades scale for
    range and locks the inner model square onto the outer mask edge (the exact
    wrong-minimum the design brief warned about). The size-based seed depth is
    the best range estimate, so chamfer holds depth fixed and drives ONLY the
    well-observed lateral/vertical (gate-plane placement) axes with the mask.
    optimize_depth=True re-enables the 3rd axis for a genuinely oblique gate."""
    t = np.asarray(t_init, dtype=np.float64).copy()
    axes = tuple(axes)

    Xr = model_pts @ R_gc.T

    def residuals(tv):
        uv, _ = _project_rotated(Xr, tv, K)
        vals, inb = _sample_dt(dt, uv)
        return vals, inb, uv

    lam = 1e-2
    # the residuals at the accepted point are carried from the line search that
    # accepted it (residuals is pure in t, and vals0 is never written to)
    vals0, inb0, _ = residuals(t)
    cost = _robust_cost(vals0, huber_delta)
    eps = 1e-2   # m, numeric-Jacobian step (~0.4 px at 8 m -> stable gradient)
    step = 0.0
    for it in range(max_iter):
        # IRLS Huber: residual = RAW dt value (carries magnitude AND gradient
        # even when saturated), down-WEIGHTED by the Huber weight -- NOT the
        # clipped residual delta*sign(v), whose numeric derivative is ~0 once
        # every sample is beyond delta (that collapsed the basin to <0.5 m).
        w0 = np.minimum(1.0, huber_delta / np.maximum(np.abs(vals0), 1e-6))
        ws = np.sqrt(w0)
        r0 = ws * vals0
        na = len(axes)
        J = np.zeros((len(vals0), na))
        for k, a in enumerate(axes):
            tp = t.copy()
            tp[a] += eps
            vp, _, _ = residuals(tp)
            J[:, k] = ws * (vp - vals0) / eps
        # only in-frame samples inform the step
        m = inb0
        if m.sum() < 6:
            break
        Jm = J[m]
        rm = r0[m]
        H = Jm.T @ Jm
        g = Jm.T @ rm
        improved = False
        for _ls in range(8):
            try:
                step_a = np.linalg.solve(H + lam * np.diag(np.diag(H) + 1e-9), -g)
            except np.linalg.LinAlgError:
                step_a = np.zeros(na)
            dt_step = np.zeros(3)
            for k, a in enumerate(axes):
                dt_step[a] = step_a[k]
            # TRUST REGION: cap the step norm so a weakly-conditioned axis cannot
            # take a runaway step onto the flat OUT_PENALTY plateau.
            sn = float(np.linalg.norm(dt_step))
            if sn > _MAX_STEP_M:
                dt_step = dt_step * (_MAX_STEP_M / sn)
            t_new = t + dt_step
            vals_new, inb_new, _ = residuals(t_new)
            c_new = _robust_cost(vals_new, huber_delta)
            if c_new < cost:
                t = t_new
                cost = c_new
                vals0, inb0 = vals_new, inb_new
                lam = max(lam * 0.5, 1e-6)
                improved = True
                step = float(np.linalg.norm(dt_step))
                break
            lam = min(lam * 3.0, 1e6)
        if not improved:
            break
        if step < step_px_tol:
            break

    return t, it + 1


# --------------------------------------------------------------------------
# Acceptance / trust. A refined pose is ACCEPTED as metric only when the mask
# actually constrained it: enough in-frame edge samples, a low median DT, and a
# high inlier fraction. These are MEASURED fit-quality signals, NOT a range or
# prior-agreement test -- the guard against self-confirmation.
# --------------------------------------------------------------------------
ACCEPT_MEDIAN_DT_PX = 2.5     # projected model edges sit within ~2.5 px of a real edge
ACCEPT_MIN_INLIER_FRAC = 0.55
ACCEPT_MIN_INFRAME = 24       # at least ~one full square-ish of samples in view


def chamfer_accept(res, median_dt_px=ACCEPT_MEDIAN_DT_PX,
                   min_inlier_frac=ACCEPT_MIN_INLIER_FRAC,
                   min_inframe=ACCEPT_MIN_INFRAME):
    """Metric-pose acceptance decision for a chamfer_refine result."""
    return (res["n_inframe"] >= min_inframe
            and res["median_dt"] <= median_dt_px
            and res["inlier_frac"] >= min_inlier_frac)


def pose_from_corners(corners_px, half_size, K=_K):
    """IPPE_SQUARE pose from 4 ordered corners -> (R_gc, t) in opencv cam frame,
    the seed for chamfer_refine. Returns None on failure."""
    obj = np.array([[-half_size, half_size, 0.0], [half_size, half_size, 0.0],
                    [half_size, -half_size, 0.0], [-half_size, -half_size, 0.0]])
    img = np.asarray(corners_px, dtype=np.float64).reshape(4, 2)
    try:
        ok, rvecs, tvecs, errs = cv2.solvePnPGeneric(
            obj, img, K, _dist(), flags=cv2.SOLVEPNP_IPPE_SQUARE)
    except cv2.error:
        return None
    if not ok or not rvecs:
        return None
    i = int(np.argmin(np.asarray(errs).reshape(-1)))
    R, _ = cv2.Rodrigues(rvecs[i])
    return R, np.asarray(tvecs[i], float).reshape(3)


def opencv_pose_to_body(R_gc, t_gc, camera_tilt_rad=CAMERA_TILT):
    """Convert an opencv-cam-frame gate pose to this codebase's body-frame
    outputs (pos_body fwd/right/down, normal_body, range). Mirrors
    gate_detector.estimate_pose_solvepnp's remap + _camera_to_body."""
    def to_module_cam(v):
        return np.array([v[2], v[0], v[1]])
    pos_cam = to_module_cam(np.asarray(t_gc, float).reshape(3))
    normal_cam = to_module_cam(R_gc @ np.array([0.0, 0.0, 1.0]))
    # POSITION carries the VIS_CAM_OFFSET_M camera-to-body lever arm (identity at
    # the 0,0,0 default); the NORMAL is a direction -> pure rotation only.
    pos_body = _camera_pos_to_body(pos_cam, camera_tilt_rad)
    normal_body = _camera_to_body(normal_cam, camera_tilt_rad)
    rng = float(np.linalg.norm(pos_body))
    az = math.atan2(pos_body[1], pos_body[0])
    el = math.atan2(pos_body[2], pos_body[0])
    return pos_body, normal_body, rng, az, el


# ==========================================================================
# CLIPCOV-SEEDED DEPTH  (DET_PRIOR_CLIPCOV_DEPTH, DEFAULT-OFF)
# ==========================================================================
# THE DEFECT. chamfer_refine_
# translation runs TRANSVERSE-ONLY: depth is frozen at whatever the IPPE seed
# said and is never refined. When the gate is clipped, that seed comes from
# quad_corners_from_contour on the VISIBLE SLIVER but is solved at the FULL
# outer half-size, so the seed reads too far -- and a frozen wrong depth
# projects the model at the wrong SIZE, which the transverse solve absorbs as a
# spurious ELEVATION shift. Measured on the 16-flight reference corpus (deduplicated,
# capture-rewound), chamfer's elevation error binned by SEED-SCALE ratio:
#
#     seed_range/true_range   n    elevation error
#         0.80-1.05          55        -0.48 deg     <- scale right => NO bias
#         1.05-1.15          37        +5.94 deg
#            >=1.15          12       +22.70 deg
#
# Spearman +0.411 for chamfer; ~0 for solvepnp, which RE-SOLVES depth and so
# does not inherit its seed. Slope ~ +25 deg per unit scale ratio: a mere 12%
# scale error buys ~20 deg of elevation error. The bias is therefore not an
# intrinsic property of chamfer -- it is the frozen seed, and it VANISHES when
# the seed scale is correct.
#
# THE FIX. BLACKOUT's _clipcov_opening_center (gate_detector.py) measures a
# CLIP-INVARIANT outer width: for a blob touching exactly ONE frame border, the
# extent ALONG that border is the gate's full 2.72 m outer width regardless of
# how deeply it is clipped, giving range = GATE_OUTER_SIZE_M * FX / width_px.
# We rescale the seed translation ALONG ITS OWN RAY to that range -- bearing
# untouched, depth corrected -- and let chamfer refine transverse from there.
#
# SIGN NOTE (a coordinator-level error worth keeping written down): a px_per_m
# that reads 0.85x SHORT and a range that reads 1.18x LONG are the SAME defect
# -- scale and range are RECIPROCAL, not opposite. Do not go looking for a flip.
#
# COVERAGE LIMIT, stated honestly: _clipcov_opening_center returns None when the
# blob touches more than one border (n is ambiguous, the width is no longer the
# full outer width) or outside 0.3-15 m. So this fix reaches the single-border
# clip in 6-15 m -- which is exactly where the bias lives (+15.2 deg at 6-10 m,
# +5.1 at 10-14) and naturally EXCLUDES the 14-20 m band that is already fine
# (-0.86 deg). Multi-border deep-terminal frames keep the IPPE seed; DET_MFRAME
# is the intended owner there.
#
# DEFAULT-OFF: unset -> clipcov_seed_range_m is never consulted and the seed is
# byte-identical to the baseline.
DET_PRIOR_CLIPCOV_DEPTH = params.get('DET_PRIOR_CLIPCOV_DEPTH')


def clipcov_seed_depth_m(det, img_w, img_h):
    """Clip-invariant DEPTH (m, along the optical axis) for a single-border
    clipped gate, or None. Read-only consumption of BLACKOUT's detector-side
    geometry -- this module does not duplicate or re-tune it.

    !!! UNITS -- the value is a DEPTH, not a euclidean range. It is computed as
        range_m = GATE_OUTER_SIZE_M * FX / width_px
    and for a fronto-parallel square of width W at depth z the projected width
    is exactly FX*W/z, INDEPENDENT of how far off-axis the square sits. So the
    quantity recovered is z (depth), and |t| > z for any off-axis gate -- which
    a clipped gate always is, since it is by definition at a frame edge.
    Measured discrepancy: a gate centre at the top image row is 180 px off a
    320 px focal length, i.e. |ray| = sqrt(1+0.5625^2) = 1.147 -> ~15%.
    Consuming it as a range (scaling a unit ray by it) therefore places the
    gate ~8-15% too NEAR in the near band. This module sets t[2] = depth and
    leaves the ray alone, which is correct for either interpretation of the
    bearing. See the design notes sec 9 -- the same value is consumed
    as a range by gate_detector's own clipcov regime via _nf_backproject, which
    is a defect in that path, reported to its owner and NOT fixed here."""
    if det is None:
        return None
    try:
        from gate_detector import _clipcov_opening_center
    except ImportError:
        return None
    cc = _clipcov_opening_center(det, img_w, img_h)
    if not cc:
        return None
    r = float(cc.get('range_m', float('nan')))
    return r if math.isfinite(r) and r > 1e-3 else None


def rescale_seed_depth(t_seed, depth_m):
    """Move the seed translation along its OWN ray so its DEPTH (t[2], the
    optical-axis component) equals depth_m. Preserves the bearing/ray exactly --
    only the weakly-observed depth axis moves.

    Scaling to |t| == depth_m instead would be wrong: the clip-invariant width
    measures depth, not range (see clipcov_seed_depth_m), and for an off-axis
    clipped gate the two differ by ~8-15%. That error was caught by the
    synthetic study, which showed range degrading 0.98 -> 0.88 of the rendered
    value when it was consumed as a range."""
    t = np.asarray(t_seed, dtype=np.float64).reshape(3)
    z = float(t[2])
    if z < 1e-9 or not math.isfinite(depth_m) or depth_m <= 0.0:
        return t
    return t * (float(depth_m) / z)


def refine_detection_pose(img_bgr, corners_px, half_size, mask=None,
                          camera_tilt_rad=CAMERA_TILT, det=None):
    """End-to-end near-field refinement for one gate:
      seed pose from the visible corners (IPPE_SQUARE) -> chamfer-refine the
      3-DOF translation against the red-mask edge DT (rotation held fixed) ->
      convert to body-frame outputs + an accept/trust decision.

    Returns dict {pos_body, normal_body, range_m, az, el, cost, median_dt,
    inlier_frac, n_inframe, accept} or None if the seed pose fails.
    """
    seed = pose_from_corners(corners_px, half_size)
    if seed is None:
        return None
    R_gc, t0 = seed
    if mask is None:
        mask = _red_gate_mask(img_bgr)
    # CLIPCOV-seeded depth (default-off; see the block above). Bearing is left
    # exactly as the IPPE seed had it -- only the frozen depth axis is corrected.
    seed_range_src, seed_scale_ratio = 'ippe', 1.0
    if DET_PRIOR_CLIPCOV_DEPTH and det is not None:
        h, w = mask.shape[:2]
        dm = clipcov_seed_depth_m(det, w, h)
        if dm is not None:
            z0 = float(t0[2])
            t0 = rescale_seed_depth(t0, dm)
            seed_range_src = 'clipcov'
            # INERTNESS INSTRUMENT: how far the seed actually moved (old depth /
            # new depth). If an A/B shows this ~1.0 everywhere, the wiring fired
            # but changed nothing and the arm is VOID (the STAMP2/LEAD-v1
            # inert-fix family). Compared in DEPTH, the axis actually rewritten.
            seed_scale_ratio = (z0 / dm) if dm > 1e-9 else 1.0
    dt = mask_edge_distance_transform(mask)
    res = chamfer_refine_translation(dt, R_gc, t0)
    pos_body, normal_body, rng, az, el = opencv_pose_to_body(
        R_gc, res["t"], camera_tilt_rad)
    accept = chamfer_accept(res)
    # Refined gate-center projection (model origin at the refined translation).
    tt = res["t"]
    center_px = None
    if tt[2] > 1e-6:
        center_px = (float(_K[0, 0] * tt[0] / tt[2] + _K[0, 2]),
                     float(_K[1, 1] * tt[1] / tt[2] + _K[1, 2]))
    return {"pos_body": pos_body, "normal_body": normal_body, "range_m": rng,
            "az": az, "el": el, "cost": res["cost"],
            "median_dt": res["median_dt"], "inlier_frac": res["inlier_frac"],
            "n_inframe": res["n_inframe"], "accept": accept, "R_gc": R_gc,
            "t": res["t"], "center_px": center_px,
            "seed_range_src": seed_range_src,
            "seed_scale_ratio": seed_scale_ratio}


# --------------------------------------------------------------------------
# Synthetic gate renderer -- TEST/DEV ONLY (used by the unit tests and the
# offline basin-of-convergence study). Renders the two-square wireframe at a
# known opencv-cam-frame pose into a binary mask, so the chamfer refiner can be
# validated against a KNOWN rendered pose with no sim.
# --------------------------------------------------------------------------
def render_gate_mask(R_gc, t_gc, img_w=640, img_h=360, K=_K,
                     outer_half=GATE_HALF_SIZE_M, inner_half=GATE_INNER_HALF_M,
                     thickness=3):
    """Rasterize the two concentric squares at pose (R_gc, t_gc) as a filled
    ring band (outer filled, inner opening cut) -> uint8 mask, mimicking the
    live red-gate mask. Returns the mask."""
    mask = np.zeros((img_h, img_w), np.uint8)

    def poly(half):
        c = np.array([[-half, half, 0.0], [half, half, 0.0],
                      [half, -half, 0.0], [-half, -half, 0.0]])
        Xc = c @ R_gc.T + t_gc[None, :]
        if np.any(Xc[:, 2] <= 1e-6):
            return None
        uv = np.empty((4, 2))
        uv[:, 0] = K[0, 0] * Xc[:, 0] / Xc[:, 2] + K[0, 2]
        uv[:, 1] = K[1, 1] * Xc[:, 1] / Xc[:, 2] + K[1, 2]
        return uv.astype(np.int32)

    o = poly(outer_half)
    i = poly(inner_half)
    if o is None:
        return mask
    cv2.fillPoly(mask, [o], 255)
    if i is not None:
        cv2.fillPoly(mask, [i], 0)
    return mask


# ==========================================================================
# MULTI-FRAME ODOMETRY-AIDED JOINT SOLVE  (DET_MFRAME, candidate 2)
# ==========================================================================
# "Candidate 2" +.
#
# WHY. Single-frame chamfer (above) locks the TRANSVERSE (lateral/vertical)
# gate-center placement globally but leaves DEPTH/along-track UNOBSERVABLE for a
# near-frontal gate (its projected size barely changes with range -> depth is
# tethered to the size seed). And in the DEEP TERMINAL band (r<=6 m) BOTH
# concentric squares clip off-frame, so a single frame with one visible member
# is geometrically under-determined even transversely (chamfer accepts only 7%).
#
# A short WINDOW is not under-determined. Over ~5-10 consecutive frames the
# camera moves a known amount (odometry: certified gyro attitude + slow-drift
# position), so the SAME world-fixed gate projects into each frame through a
# DIFFERENT, KNOWN camera pose. Summing the mask-DT cost of the ONE unknown
# gate-center over all those frames:
#   * pools the visible members ACROSS frames (a member that clipped out in one
#     frame is in-frame in another) -> a metric constraint where no single frame
#     had one;
#   * lateral camera motion turns depth into a PARALLAX observable -> along-track
#     is genuinely constrained (quantified honestly below: on a near-collinear
#     approach the lateral baseline is small and depth stays weak -- we DETECT
#     that per window and refuse to trust depth, rather than emit a lie).
#
# SELF-CONFIRMATION GUARD (load-bearing -- the r1_controller terminal-override
# and TERMCOAST failure family). The unknown is parametrized as the gate center
# in the LATEST frame's camera coords, and the ONLY odometry inputs are the
# RELATIVE inter-frame transforms (latest->frame_i). A relative transform depends
# on the POSITION DIFFERENCE (p_L - p_i), so a constant ABSOLUTE position error
# common to the whole window cancels EXACTLY -- a drifting estimate can never drag
# the solved gate-relative pose toward itself. Proven by
# test_mframe_absolute_drift_immune_SELF_CONFIRM_GUARD.

# Fixed body<->camera extrinsic. The camera optical frame is the OPENCV frame
# (x=right, y=down, z=fwd). A vector in opencv-cam coords maps to the module cam
# frame (x=fwd, y=right, z=down) by the (z,x,y) permutation used throughout
# gate_detector, then to the body frame by the CAMERA_TILT rotation
# (_camera_to_body). NOTE: this returns a pure ROTATION R_bc; the camera-to-body
# LEVER ARM is gate_detector.CAM_OFFSET_BODY (the drone's calibration, measured
# 2026-09-17; VIS_CAM_OFFSET_M overrides, 0,0,0 = the old "camera at the body
# origin" assumption). Callers that need a POINT,
# not a direction, must add it -- opencv_pose_to_body already does, via
# _camera_pos_to_body (once, on the pooled solve's output -- so the lever arm is
# applied exactly once on this path too). camera_rel_transform below takes BODY
# position differences; strictly the camera positions differ by
# (R_wb_L - R_wb_i) @ t_bc, which is NOT zero when the attitude changes across the
# window. That residual is second order (|t_bc| * the window's attitude change,
# ~cm over a <=6-frame terminal window) and DET_MFRAME is default-off, so it is
# knowingly left unmodelled here; revisit if DET_MFRAME is ever promoted.
def body_cam_rotation(camera_tilt_rad=CAMERA_TILT):
    """R_bc: rotation mapping an OPENCV-camera-frame vector to the BODY frame,
    consistent with gate_detector's opencv->module remap + _camera_to_body."""
    # opencv (right,down,fwd) -> module (fwd,right,down) = (z,x,y)
    M = np.array([[0.0, 0.0, 1.0],
                  [1.0, 0.0, 0.0],
                  [0.0, 1.0, 0.0]])
    ct, st = math.cos(camera_tilt_rad), math.sin(camera_tilt_rad)
    # module-cam -> body (inverse tilt about the right axis), as a matrix acting
    # on (x=fwd,y=right,z=down): [ct*x+st*z, y, -st*x+ct*z]
    R_tilt = np.array([[ct, 0.0, st],
                       [0.0, 1.0, 0.0],
                       [-st, 0.0, ct]])
    return R_tilt @ M


def camera_rel_transform(R_wb_L, p_L, R_wb_i, p_i, R_bc):
    """Relative camera transform LATEST->frame_i in the OPENCV cam frame:
    a point X in latest-cam coords maps to frame_i cam coords as
        X_i = R_rel @ X + t_rel.
    Inputs are BODY poses (R_wb: body->world rotation, p: body position world).
    Only the POSITION DIFFERENCE (p_L - p_i) enters t_rel -> a constant absolute
    offset added to both cancels (the self-confirmation guard, by construction).
    """
    R_wb_L = np.asarray(R_wb_L, float)
    R_wb_i = np.asarray(R_wb_i, float)
    dP = np.asarray(p_L, float) - np.asarray(p_i, float)
    R_rel = R_bc.T @ R_wb_i.T @ R_wb_L @ R_bc
    t_rel = R_bc.T @ (R_wb_i.T @ dP)
    return R_rel, t_rel


def _blur_dt(dt, sigma):
    if sigma <= 0:
        return dt
    k = int(2 * round(3 * sigma) + 1)
    return cv2.GaussianBlur(dt, (k, k), sigma)


def _joint_project_frame(R_gc_L, t_L, R_rel, t_rel, model_pts, K):
    """Project the gate model (gate-local pts) into frame_i, given the gate
    center t_L in LATEST-cam coords and the latest->i relative transform."""
    R_eff = R_rel @ R_gc_L
    t_eff = R_rel @ t_L + t_rel
    return _project(R_eff, t_eff, model_pts, K)


def _joint_cost(frames, R_gc_L, t_L, model_pts, K, huber_delta, dt_key):
    tot = 0.0
    for fr in frames:
        uv, _ = _joint_project_frame(R_gc_L, t_L, fr["R_rel"], fr["t_rel"],
                                     model_pts, K)
        vals, _ = _sample_dt(fr[dt_key], uv)
        tot += _robust_cost(vals, huber_delta)
    return tot / max(len(frames), 1)


def _sample_grad(gx, gy, uv):
    """Bilinear sample of a precomputed gradient pair (gx, gy) at pixel coords
    uv (N,2). Returns (gu (N,), gv (N,)); out-of-bounds -> 0 (flat plateau, the
    OUT_PENALTY region has no gradient)."""
    h, w = gx.shape[:2]
    u = uv[:, 0]
    v = uv[:, 1]
    inb = (np.isfinite(u) & np.isfinite(v)
           & (u >= 0) & (u <= w - 1) & (v >= 0) & (v <= h - 1))
    gu = np.zeros(len(uv))
    gv = np.zeros(len(uv))
    if inb.any():
        uu, vv = u[inb], v[inb]
        x0 = np.clip(np.floor(uu).astype(int), 0, w - 1)
        y0 = np.clip(np.floor(vv).astype(int), 0, h - 1)
        x1 = np.clip(x0 + 1, 0, w - 1)
        y1 = np.clip(y0 + 1, 0, h - 1)
        fx = uu - x0
        fy = vv - y0
        for g, out in ((gx, gu), (gy, gv)):
            top = g[y0, x0] * (1 - fx) + g[y0, x1] * fx
            bot = g[y1, x0] * (1 - fx) + g[y1, x1] * fx
            out[inb] = top * (1 - fy) + bot * fy
    return gu, gv


def _grad_of(dt):
    """Precompute the DT image gradient (d/du, d/dv) for the analytic Jacobian."""
    gx = cv2.Sobel(dt, cv2.CV_64F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(dt, cv2.CV_64F, 0, 1, ksize=3) / 8.0
    return gx, gy


def _joint_lm_stage(frames, R_gc_L, t_init, model_pts, K, max_iter,
                    huber_delta, step_tol, axes, dt_key):
    """One LM stage summing the Huber DT cost of the single unknown gate center
    over ALL windowed frames. ANALYTIC Jacobian: uv = project(R_rel R_gc X + R_rel
    t_L + t_rel), so d uv/d t_L chains the pinhole Jacobian with R_rel, and the DT
    derivative is the precomputed Sobel gradient bilinearly sampled -- ONE
    projection per iteration instead of the numeric 4x, the cost that put the
    solve over the worker budget. IRLS-Huber + LM damping + trust region."""
    t = np.asarray(t_init, float).copy()
    axes = tuple(axes)
    na = len(axes)
    # cache per-frame DT gradient alongside the blurred DT
    gkey = dt_key + "_grad"
    for fr in frames:
        if gkey not in fr:
            fr[gkey] = _grad_of(fr[dt_key])
    fx, fy = K[0, 0], K[1, 1]
    lam = 1e-2
    cost = _joint_cost(frames, R_gc_L, t, model_pts, K, huber_delta, dt_key)
    step = 0.0
    for it in range(max_iter):
        H = np.zeros((na, na))
        g = np.zeros(na)
        ninf = 0
        for fr in frames:
            R_eff = fr["R_rel"] @ R_gc_L
            Xc = model_pts @ R_eff.T + (fr["R_rel"] @ t + fr["t_rel"])[None, :]
            z = Xc[:, 2]
            infront = z > 1e-6
            uv = np.full((len(model_pts), 2), np.nan)
            zc = np.where(infront, z, 1.0)
            uv[:, 0] = fx * Xc[:, 0] / zc + K[0, 2]
            uv[:, 1] = fy * Xc[:, 1] / zc + K[1, 2]
            uv[~infront] = np.nan
            vals0, inb0 = _sample_dt(fr[dt_key], uv)
            m = inb0 & infront
            if m.sum() < 3:
                continue
            gxs, gys = fr[gkey]
            gu, gv = _sample_grad(gxs, gys, uv)
            # d uv / d Xc  (pinhole), then d Xc / d t_L = R_rel
            invz = 1.0 / zc
            # duv/dXc rows: [fx/z, 0, -fx*Xx/z^2] and [0, fy/z, -fy*Xy/z^2]
            dU = np.stack([fx * invz, np.zeros_like(invz),
                           -fx * Xc[:, 0] * invz * invz], axis=1)
            dV = np.stack([np.zeros_like(invz), fy * invz,
                           -fy * Xc[:, 1] * invz * invz], axis=1)
            # d DT / d t_L = (gu*dU + gv*dV) @ R_rel   -> (N,3)
            dDdXc = gu[:, None] * dU + gv[:, None] * dV
            Jfull = dDdXc @ fr["R_rel"]                      # (N,3)
            w0 = np.minimum(1.0, huber_delta / np.maximum(np.abs(vals0), 1e-6))
            ws = np.sqrt(w0)
            Jm = (ws[:, None] * Jfull)[m][:, list(axes)]
            rm = (ws * vals0)[m]
            H += Jm.T @ Jm
            g += Jm.T @ rm
            ninf += int(m.sum())
        if ninf < 6:
            break
        improved = False
        for _ls in range(4):
            try:
                step_a = np.linalg.solve(H + lam * np.diag(np.diag(H) + 1e-9), -g)
            except np.linalg.LinAlgError:
                step_a = np.zeros(na)
            dstep = np.zeros(3)
            for k, a in enumerate(axes):
                dstep[a] = step_a[k]
            sn = float(np.linalg.norm(dstep))
            if sn > _MAX_STEP_M:
                dstep = dstep * (_MAX_STEP_M / sn)
            t_new = t + dstep
            c_new = _joint_cost(frames, R_gc_L, t_new, model_pts, K,
                                huber_delta, dt_key)
            if c_new < cost:
                t, cost = t_new, c_new
                lam = max(lam * 0.5, 1e-6)
                improved = True
                step = float(np.linalg.norm(dstep))
                break
            lam = min(lam * 3.0, 1e6)
        if not improved:
            break
        if step < step_tol:
            break
    return t, it + 1


def _joint_observability(frames, R_gc_L, t, model_pts, K, huber_delta, dt_key):
    """Gauss-Newton normal-equation Hessian (3x3) in the gate-center axes at the
    converged t, plus per-axis marginal sigma (m). The DEPTH marginal sigma is
    the honest along-track uncertainty -- large when the window has no lateral
    parallax (near-collinear approach), small when it does. residual variance is
    the robust mean square DT (px^2), converted through the numeric Jacobian.
    Returns (H 3x3, sigma_axes 3, resid_var_px2)."""
    H = np.zeros((3, 3))
    eps = 1e-2
    sq = 0.0
    nn = 0
    for fr in frames:
        uv0, _ = _joint_project_frame(R_gc_L, t, fr["R_rel"], fr["t_rel"],
                                      model_pts, K)
        vals0, inb0 = _sample_dt(fr[dt_key], uv0)
        m = inb0
        if m.sum() < 3:
            continue
        w0 = np.minimum(1.0, huber_delta / np.maximum(np.abs(vals0), 1e-6))
        ws = np.sqrt(w0)
        J = np.zeros((len(vals0), 3))
        for a in range(3):
            tp = t.copy()
            tp[a] += eps
            vp, _ = _sample_dt(
                fr[dt_key],
                _joint_project_frame(R_gc_L, tp, fr["R_rel"], fr["t_rel"],
                                     model_pts, K)[0])
            J[:, a] = ws * (vp - vals0) / eps
        H += J[m].T @ J[m]
        sq += float(np.sum((ws[m] * vals0[m]) ** 2))
        nn += int(m.sum())
    resid_var = (sq / nn) if nn else float("inf")
    try:
        cov = np.linalg.inv(H + 1e-9 * np.eye(3)) * max(resid_var, 1.0)
        sig = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    except np.linalg.LinAlgError:
        sig = np.full(3, float("inf"))
    return H, sig, resid_var


# Depth-marginal sigma (m) below which the JOINT depth is trusted over the size
# seed. Sized like the map/triangulation bars: know the gate depth to within its
# own physical extent (outer 2.72 m). A motionless / degenerate window's depth
# sigma blows far past this and depth stays the size seed (transverse still
# improves). NOTE: over a window, depth is observable from TWO cues -- lateral
# PARALLAX and forward LOOMING (the gate's apparent size grows as the camera
# closes, at a rate set by absolute depth). Even a near-collinear (pure-closing)
# approach therefore constrains depth via looming; the truly degenerate case is
# NO camera motion (hover). Both cues are captured by the GN covariance, so the
# depth-trust decision is the covariance sigma, not a lateral-only heuristic.
MFRAME_DEPTH_SIGMA_MAX_M = 2.72
# Minimum TOTAL camera baseline (3D, m) across the window -- there must be some
# real camera motion for any multi-frame benefit (a hover window adds nothing and
# its depth is unobservable). Both looming and parallax need motion; this is the
# cheap floor, the covariance is the real test.
MFRAME_MIN_BASELINE_M = 0.10


# Lighter model + schedule for the JOINT solve: the window is well-seeded
# (anchor propagated from the far frame), so it needs a NARROWER basin than the
# cold single-frame chamfer -> fewer points/iters/blur stages keep it inside the
# vision-worker frame budget. 96 model points (12/edge) is plenty when summed
# over a multi-frame window.
_MODEL_PTS_LITE = gate_model_points(n_per_edge=12)
_MFRAME_BLUR = (4.0, 0.0)


def joint_solve_translation(frames, R_gc_L, t_init, model_pts=_MODEL_PTS_LITE, K=_K,
                            max_iter=10, huber_delta=HUBER_DELTA,
                            blur_schedule=_MFRAME_BLUR, optimize_depth=True):
    """Joint multi-frame solve for ONE gate's center in the LATEST camera frame.

    frames: list of per-frame dicts, latest frame LAST, each with:
        'dt'    : distance transform (HxW) of that frame's red-mask edges
        'R_rel' : 3x3, latest-cam -> this-frame-cam rotation (identity for last)
        't_rel' : (3,), latest-cam -> this-frame-cam translation
      (build R_rel/t_rel with camera_rel_transform from the odometry body poses.)
    R_gc_L : gate->cam rotation in the LATEST frame, held fixed (from the seed).
    t_init : seed gate center in latest-cam coords (3,).

    Two-phase: first lock the well-observed TRANSVERSE axes (lateral/vertical)
    over the whole window; then, if optimize_depth, refine depth too -- but the
    RETURNED depth is trusted (depth_trusted) only when the window's measured
    parallax makes it observable (baseline + covariance test). Otherwise depth
    stays the seed. Returns a dict with t, per-axis sigma, fit quality, and
    depth_trusted."""
    # per-frame blurred-DT cache keys, filled lazily per sigma
    t = np.asarray(t_init, float).copy()
    it = 0
    # Axes to drive. Unlike the single-frame chamfer (transverse-only, because
    # depth is unobservable from one frame and a transverse-first pass at the
    # wrong depth-scale would still lock the well-observed axes), the multi-frame
    # window makes depth a PARALLAX observable -- so all three axes are optimized
    # JOINTLY through the coarse-to-fine schedule. A transverse-first pass here is
    # actively harmful: it locks lateral to the best fit at the SEED's wrong scale
    # (the concentric-square scale ambiguity), poisoning the basin for depth.
    axes = (0, 1, 2) if optimize_depth else (0, 1)
    for sigma in blur_schedule:
        key = "_dt_%.1f" % sigma
        for fr in frames:
            if key not in fr:
                fr[key] = _blur_dt(fr["dt"], sigma)
        t, it = _joint_lm_stage(frames, R_gc_L, t, model_pts, K, max_iter,
                                huber_delta, 1e-3, axes, key)
    # ensure the sharp DT is cached under _dt_0.0 (blur_schedule may omit 0.0).
    for fr in frames:
        fr.setdefault("_dt_0.0", fr["dt"])

    H, sig, resid_var = _joint_observability(frames, R_gc_L, t, model_pts, K,
                                             huber_delta, "_dt_0.0")
    # aggregate fit quality on the SHARP dt across the window
    n_inframe = 0
    dts_all = []
    for fr in frames:
        uv, _ = _joint_project_frame(R_gc_L, t, fr["R_rel"], fr["t_rel"],
                                     model_pts, K)
        vals, inb = _sample_dt(fr["dt"], uv)
        n_inframe += int(inb.sum())
        if inb.any():
            dts_all.append(vals[inb])
    inframe = np.concatenate(dts_all) if dts_all else np.array([np.inf])
    median_dt = float(np.median(inframe))
    inlier_frac = float(np.mean(inframe <= huber_delta))
    baseline = _window_baseline(frames)
    depth_trusted = bool(optimize_depth
                         and baseline >= MFRAME_MIN_BASELINE_M
                         and sig[2] <= MFRAME_DEPTH_SIGMA_MAX_M
                         and np.isfinite(sig[2]))
    return {"t": t, "sigma_axes": sig, "median_dt": median_dt,
            "inlier_frac": inlier_frac, "n_inframe": int(n_inframe),
            "n_frames": len(frames), "iters": it, "baseline_m": baseline,
            "depth_trusted": depth_trusted, "resid_var_px2": resid_var}


def _window_baseline(frames):
    """Largest TOTAL (3D) camera displacement across the window, in the LATEST
    cam frame (m). Depth is observable from BOTH the transverse component
    (parallax) AND the forward component (looming), so total motion is the
    relevant lever; the covariance sigma weighs the two correctly."""
    # camera position of frame_i in latest-cam coords is -R_rel^T @ t_rel.
    pts = np.asarray([-fr["R_rel"].T @ fr["t_rel"] for fr in frames])
    if len(pts) < 2:
        return 0.0
    c = pts - pts.mean(axis=0)
    return float(np.max(np.linalg.norm(c[:, None, :] - c[None, :, :], axis=-1)))


def window_transverse_baseline(frames):
    """Transverse-only (lateral+vertical) camera displacement across the window
    (m) -- the pure PARALLAX lever, reported for diagnostics."""
    pts = np.asarray([(-fr["R_rel"].T @ fr["t_rel"])[:2] for fr in frames])
    if len(pts) < 2:
        return 0.0
    c = pts - pts.mean(axis=0)
    return float(np.max(np.linalg.norm(c[:, None, :] - c[None, :, :], axis=-1)))


# Acceptance mirrors chamfer_accept: MEASURED fit quality, never prior agreement.
def mframe_accept(res, median_dt_px=ACCEPT_MEDIAN_DT_PX,
                  min_inlier_frac=ACCEPT_MIN_INLIER_FRAC,
                  min_inframe=ACCEPT_MIN_INFRAME):
    return (res["n_inframe"] >= min_inframe
            and res["median_dt"] <= median_dt_px
            and res["inlier_frac"] >= min_inlier_frac)


class MultiFrameWindow:
    """Fixed-lag window accumulator for the joint solve. Holds a short deque of
    per-frame (DT, body-pose, seed) and solves for the active gate's center
    relative to the LATEST frame. PURE geometry -- no filter/estimator state; the
    body poses go in from outside and only their RELATIVE motion is ever used
    (self-confirmation guard). Env-tunable window length.

    Typical live use (vision worker thread):
        win.push(mask_or_dt, R_wb, p, seed_R_gc, seed_t)   # per detected frame
        res = win.solve()                                  # or None if too few
    """
    def __init__(self, maxlen=6, camera_tilt_rad=CAMERA_TILT,
                 blur_schedule=_MFRAME_BLUR):
        from collections import deque
        self.buf = deque(maxlen=maxlen)
        self.R_bc = body_cam_rotation(camera_tilt_rad)
        self.blur_schedule = blur_schedule

    def push(self, dt, R_wb, p, seed_R_gc, seed_t):
        """Append a frame. `dt` is the mask edge distance transform (or a raw
        mask, converted here). R_wb/p are the RAW ODOMETRY body pose at capture.
        seed_R_gc/seed_t are the single-frame seed pose (latest frame's seed is
        used as the solve anchor).

        The per-frame blurred DTs + Sobel gradients (the solve's fixed, pose-
        independent inputs) are precomputed HERE, ONCE per pushed frame, and
        reused by every subsequent solve() while the frame is in the window -- so
        the marginal per-live-frame cost is one DT build + this precompute + one
        joint solve, not a full window's worth of Sobels each solve."""
        if dt.dtype == np.uint8:
            dt = mask_edge_distance_transform(dt)
        entry = {"dt": dt, "R_wb": np.asarray(R_wb, float),
                 "p": np.asarray(p, float),
                 "R_gc": np.asarray(seed_R_gc, float),
                 "t": np.asarray(seed_t, float)}
        # precompute the fixed blur/gradient pyramid used by the LM stages
        for sigma in tuple(self.blur_schedule) + (0.0,):
            key = "_dt_%.1f" % sigma
            if key not in entry:
                entry[key] = _blur_dt(dt, sigma)
                entry[key + "_grad"] = _grad_of(entry[key])
        self.buf.append(entry)

    def __len__(self):
        return len(self.buf)

    def clear(self):
        self.buf.clear()

    def solve(self, min_frames=3, optimize_depth=True):
        """Solve the joint window against the LATEST pushed frame. Returns the
        joint_solve_translation result dict augmented with the latest seed's
        R_gc (for body-frame conversion) and center_px, or None if too few
        frames / no motion / seed missing."""
        if len(self.buf) < min_frames:
            return None
        L = self.buf[-1]
        R_gc_L = L["R_gc"]
        t_init = L["t"].copy()
        frames = []
        for fr in self.buf:
            R_rel, t_rel = camera_rel_transform(L["R_wb"], L["p"],
                                                fr["R_wb"], fr["p"], self.R_bc)
            f = {"dt": fr["dt"], "R_rel": R_rel, "t_rel": t_rel}
            # carry the push-time blur/gradient caches (fixed, pose-independent)
            for k, v in fr.items():
                if k.startswith("_dt_"):
                    f[k] = v
            frames.append(f)
        res = joint_solve_translation(frames, R_gc_L, t_init,
                                      optimize_depth=optimize_depth)
        res["R_gc"] = R_gc_L
        tt = res["t"]
        res["center_px"] = None
        if tt[2] > 1e-6:
            res["center_px"] = (float(_K[0, 0] * tt[0] / tt[2] + _K[0, 2]),
                                float(_K[1, 1] * tt[1] / tt[2] + _K[1, 2]))
        return res
