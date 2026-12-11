"""The gate-9 rigid stage on a frame's published observations (DET_V3_STACKED_RIGID, DET_NET_STACKED_RIGID).

`apply` takes a frame's published list and the frame's corner candidates, solves gate_nine_rigid's joint pose
and, when it is accepted:

  * PUBLISHES ONE sighting for the stack: the pose of the opening nearer the camera, from every corner of both
    frames, method 'stack9+pnp', its range sigma and, as `external_pose_cov` = (its full 3x3 position covariance, body frame,
    metres^2, its normal sigma in rad) -- the name pose_uncertainty.PoseUncertainty.for_observation reads and passes to
    the fusion under --gate-map-pose-cov, as the C++ stage does (the fusion's noise model is not changed here);
  * REPLACES, in place, every range-trusted row of the list that sits on the stack and contradicts the joint pose
    (a partial fit 17 % long, a half the segmenter cut the wrong way): the row keeps its box, its method and its
    place in the list and takes the joint pose of the opening its bearing points at, so what the frame offers
    never has fewer ranged rows than it had. `localize_reason` says what happened and what the row had read.

Rows that agree with the joint pose are left alone. A row that is not on the stack (a gate seen through the
opening, another gate in the same box) is never touched: it has to be inside the stack's box, within
`BEARING_TOL_DEG` of one of its openings and between half and twice its range.

Pure functions of their arguments: `gd` is the gate_detector module (its camera, its conversions, its observation
class), nothing is kept between frames.
"""
import dataclasses
import math

import numpy as np

import gate_nine_rigid as G

METHOD = "stack9+pnp"
BEARING_TOL_DEG = 4.0
RANGE_WINDOW = (0.5, 2.0)
MIN_TOL_M = 0.35


def config_from(gd):
    """The StackConfig of the detector module's parameters (params.yaml DET_V3_STACKED_RIGID_*)."""
    return G.StackConfig(max_rms_px=float(gd.STACKED_RIGID_MAX_RMS_PX), max_max_px=float(gd.STACKED_RIGID_MAX_PX),
                         min_distinct=int(gd.STACKED_RIGID_MIN_DISTINCT),
                         max_range_sigma_frac=float(gd.STACKED_RIGID_RANGE_SIGMA_MAX),
                         max_sets=int(gd.STACKED_RIGID_MAX_SETS))


def solver_dict(cfg):
    """The C++ solver's configuration dictionary (native/detector_v2/stack_rigid_load.hpp) from a StackConfig."""
    d = dataclasses.asdict(cfg)
    d["gate_px_fixed"] = [float(v) for v in cfg.gate_px_fixed]
    d["gate_frac"] = [float(v) for v in cfg.gate_frac]
    return d


def stage_dict(gd):
    """The `stack_rigid` dictionary of the C++ frame driver (tools/ros2/vision_cfg.build, the binding's stack_stage):
    the switches and the solver's bars, from the detector module's parameters."""
    return dict(enabled=bool(gd.V3_STACKED_RIGID), suppress=bool(gd.STACKED_RIGID_SUPPRESS), solver=solver_dict(config_from(gd)))


def corner_sets(gcs):
    """CornerSets of GateCorners (v2's candidates, the net's instances)."""
    out = []
    for g in gcs:
        uv8 = np.asarray(g.uv8, float).reshape(8, 2)
        if int(np.isfinite(uv8[:, 0]).sum()) < 2:
            continue
        bb = g.cand.bbox
        out.append(G.CornerSet(uv8, np.asarray(g.vis8).reshape(8), tuple(g.src8), tuple(float(v) for v in bb),
                               str(getattr(g.cand, "cid", ""))))
    return out


def _body_map(gd):
    """3x3 B: a vector in the OpenCV camera frame -> the body frame (gate_detector's own conversions)."""
    ct, st = math.cos(gd.CAMERA_TILT), math.sin(gd.CAMERA_TILT)
    to_module = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    to_body = np.array([[ct, 0.0, st], [0.0, 1.0, 0.0], [-st, 0.0, ct]])
    return to_body @ to_module


def _box_union(boxes):
    b = np.array(boxes, float)
    return (float(b[:, 0].min()), float(b[:, 1].min()), float(b[:, 2].max()), float(b[:, 3].max()))


def _inside_frac(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    area = max((a[2] - a[0]) * (a[3] - a[1]), 1e-9)
    return ix * iy / area


def pose_in_body(gd, fit, frame):
    """(pos_body, normal_body, cov_body 3x3) of the opening `frame` ('b' or 't') of the fitted stack."""
    c = fit.centre_cam(frame)
    pos_body = gd._camera_pos_to_body(gd._cv_cam_to_module_cam(c))
    normal_body = gd._camera_to_body(gd._cv_cam_to_module_cam(fit.normal_cam()))
    B = _body_map(gd)
    return np.asarray(pos_body, float), np.asarray(normal_body, float), B @ fit.centre_cov(frame) @ B.T


def _range_sigma(pos_body, cov_body):
    u = pos_body / max(float(np.linalg.norm(pos_body)), 1e-9)
    return float(math.sqrt(max(u @ cov_body @ u, 0.0)))


def _bearing(pos):
    return math.atan2(pos[1], pos[0]), math.atan2(pos[2], pos[0])


def _angle_deg(a, b):
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    return math.degrees(math.acos(max(-1.0, min(1.0, float(a @ b)))))


def make_observation(gd, fit, boxes, centre_px):
    """The stack's own sighting, centred on the opening nearer the camera."""
    pos, nrm, cov = pose_in_body(gd, fit, fit.anchor)
    r = float(np.linalg.norm(pos))
    az, el = _bearing(pos)
    bb = _box_union(boxes)
    o = gd.GateObservation(
        range_m=r, bearing_az_rad=az, bearing_el_rad=el, pos_body_xyz=pos, bbox_used=bb, method=METHOD,
        normal_body_xyz=nrm, corners_px=None, reproj_error_px=float(fit.rms_px),
        area_px=float((bb[2] - bb[0]) * (bb[3] - bb[1])), reliable=True, range_trusted=True,
        range_sigma_m=_range_sigma(pos, cov), center_px=centre_px, opening_center=True, opening_verified=True,
        pose_trusted=True, verdict="gate", n_corners=int(fit.n_used), reproj_max_px=float(fit.max_px))
    o.external_pose_cov = (cov, fit.normal_sigma_rad())   # pose_uncertainty.for_observation passes it through
    o.stack_anchor = fit.anchor
    return o


def _project_px(gd, fit, frame):
    c = fit.centre_cam(frame)
    K = gd.CAMERA_MATRIX
    return (float(K[0, 0] * c[0] / c[2] + K[0, 2]), float(K[1, 1] * c[1] / c[2] + K[1, 2]))


def replace_contradicting(gd, out, fit, union):
    """Rows of `out` on the stack that the joint pose contradicts take its pose, in place. Returns (n_replaced,
    n_consistent): the second counts the rows on the stack that agree and are left alone."""
    poses = {f: pose_in_body(gd, fit, f) for f in ("b", "t")}
    n_rep = n_ok = 0
    for o in out:
        if getattr(o, "method", "") == METHOD or not getattr(o, "range_trusted", False):
            continue
        bb = getattr(o, "bbox_used", None)
        pos = getattr(o, "pos_body_xyz", None)
        if bb is None or pos is None or _inside_frac(tuple(float(v) for v in bb), union) < 0.5:
            continue
        pos = np.asarray(pos, float)
        r = float(np.linalg.norm(pos))
        best = None
        for f, (p, _n, _c) in poses.items():
            ang = _angle_deg(pos, p)
            ratio = r / max(float(np.linalg.norm(p)), 1e-9)
            if ang <= BEARING_TOL_DEG and RANGE_WINDOW[0] <= ratio <= RANGE_WINDOW[1] and (best is None or ang < best[0]):
                best = (ang, f)
        if best is None:
            continue
        f = best[1]
        p, nrm, cov = poses[f]
        s_row = float(o.range_sigma_m) if o.range_sigma_m is not None and math.isfinite(o.range_sigma_m) else 0.03 * r
        tol = max(MIN_TOL_M, 2.5 * math.hypot(s_row, _range_sigma(p, cov)))
        d = float(np.linalg.norm(pos - p))
        if d <= tol:
            n_ok += 1
            continue
        o.localize_reason = "stack9: replaced (%s read %.2f m, joint %.2f m)" % (getattr(o, "method", "?"), r, float(np.linalg.norm(p)))
        o.pos_body_xyz = p.copy()
        o.normal_body_xyz = nrm.copy()
        o.range_m = float(np.linalg.norm(p))
        o.bearing_az_rad, o.bearing_el_rad = _bearing(p)
        o.range_sigma_m = _range_sigma(p, cov)
        o.reproj_error_px = float(fit.rms_px)
        o.range_trusted = True
        o.reliable = True
        o.external_pose_cov = (cov, fit.normal_sigma_rad())
        n_rep += 1
    return n_rep, n_ok


def apply(gd, out, gcs, upright, suppress=True):
    """The frame's list `out` with the stack's sighting added and contradicting rows replaced, or `out` itself
    when no joint fit is accepted. `gcs`: the frame's GateCorners (every candidate, rejected ones included)."""
    stats = gd.VIS_OBSERVE_STATS
    stats["stack_frames"] = stats.get("stack_frames", 0) + 1
    sets = corner_sets(gcs)
    cfg = config_from(gd)
    if len(sets) > cfg.max_sets:
        sets = [sets[i] for i in G.select_sets(sets, cfg)]
    if len(sets) < 2:
        return out
    if upright is None:
        import gate_upright
        upright = gate_upright.Upright((0.0, 0.0, 1.0), gd.CAMERA_TILT)
    down_cv = np.asarray(upright.down_cv, float)
    fit, why = G.find_stack(sets, gd.CAMERA_MATRIX, gd.DIST_COEFFS, down_cv, cfg)
    if why != "ok":
        key = "stack_refused"
        stats[key] = stats.get(key, 0) + (1 if fit is not None and fit.ok else 0)
        return out
    pos, _n, _c = pose_in_body(gd, fit, fit.anchor)
    if float(np.linalg.norm(pos)) > gd.FAR_PUBLISH_MAX_RANGE_M:
        stats["stack_far"] = stats.get("stack_far", 0) + 1
        return out
    used = sorted(set(int(s) for s in fit.obs_set.tolist()))
    boxes = [sets[i].bbox for i in used]
    union = _box_union(boxes)
    o = make_observation(gd, fit, boxes, _project_px(gd, fit, fit.anchor))
    n_rep = n_ok = 0
    if suppress:
        n_rep, n_ok = replace_contradicting(gd, out, fit, union)
    stats["stack_fits"] = stats.get("stack_fits", 0) + 1
    stats["stack_replaced"] = stats.get("stack_replaced", 0) + n_rep
    stats["stack_agreeing"] = stats.get("stack_agreeing", 0) + n_ok
    return list(out) + [o]               # appended: the other rows keep their order
