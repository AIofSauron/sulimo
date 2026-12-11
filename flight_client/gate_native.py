"""The gate detector's live path in C++ (native/detector, module _gate_native), behind the
Python API it replaces.

DET_NATIVE=1 (default 0) makes gate_detector.GateDetector this module's NativeGateDetector
(gate_detector.py calls install() at the end of its import), so vision_proc, gate_hold,
start_sequence, vision_rx and the replay tools get it with no change. With DET_NATIVE unset
nothing here is imported and gate_detector is exactly what it was.

What is native: GateDetector.detect / observe / _observe_impl / _observe_all_classical (which is
observe_all's v1 cascade; observe_all itself stays the Python's, so its DET_CORNERS_V2 dispatch
is not shadowed and a --gate-map run reaches v2) / observe_partial
and everything they call with the default flags -- _red_gate_mask with the chroma hysteresis,
_hsv_contours, the observe cascade (quad fit, solvePnP IPPE_SQUARE + polish, DET_EDGE_REFINE,
the inner opening, the chamfer refinement of gate_prior (DET_PRIOR), the near-field nf-*
constructions, centroid, bbox), and partial_lines. What stays Python: building the Detection /
GateObservation objects (real ones, from gate_detector), and observe_partial's final solve
(plane_from_line / partial_geometry / partial_solve, a 3x3 LAPACK lstsq), called as is. With
DET_NATIVE=1, gate_detector.partial_lines, _inner_opening_corners, refine_quad_edges and
estimate_pose_solvepnp (gate_hold's hot module calls) are the native ones too, with the same
arguments and results (a non-default intrinsics / `dom` / `ranges` argument falls back to the
Python function).

The outputs are the Python reference's, not approximations of them: every constant is read
from gate_detector / gate_prior / camera_model when a detector is built (so Python stays the
one source of truth), the C++ calls the same OpenCV functions, and the numpy arithmetic is
reproduced in numpy's order (native/detector/npcompat.hpp). tools/native/detector_equiv.py
checks it frame by frame on recorded runs; flight_client/test_gate_native.py on synthetic ones.

One deliberate difference, in cost only: observe() (and so observe_all) does not measure a blob
that DET_VERIFIED_ONLY would refuse whatever regime measured it -- an unclipped blob whose
opening is not verified and that is too small to publish as a bearing, or a clipped blob under
both near_clip_min_area_px and DET_BEARING_MIN_AREA_PX. Python measures and then drops them;
the result is the same, and _observe_impl (which the replay tools call) still measures
everything. It makes VIS_OBSERVE_BUDGET_MS truncate later, never earlier.

Not ported (their default is off): LINE_CORNERS, DET_HYST, DET_SHAPEOK (and DET_SHAPE2 under it),
DET_SEGGUARD, DET_CLIPCOV, DET8 (and DET8_REGIME / DET8_EDGE), DET_P8 / DET_POSE8, DET_PNP8,
DET_PRIOR_CLIPCOV_DEPTH, and GateDetector(refine=True / detect_marker=True): building a native
detector with any of them on raises, naming it. DET_MFRAME and DET_ELCAL are not read by the
detector (vision_rx owns them).
"""
import inspect
import math

import numpy as np

_KIND_SOLVEPNP, _KIND_CHAMFER, _KIND_INNER, _KIND_NF, _KIND_CENTROID, _KIND_BBOX = 1, 2, 3, 4, 5, 6


def _gd():
    import gate_detector
    return gate_detector


def unsupported(gd=None, gp=None):
    """The on-flags the native path does not implement (names), empty when it can run."""
    gd = gd or _gd()
    bad = [{"DET_P8": "DET_P8/DET_POSE8"}.get(name, name)
           for name in ("LINE_CORNERS", "DET_HYST", "DET_SHAPEOK", "DET_SEGGUARD", "DET_CLIPCOV",
                        "DET8", "DET_P8", "DET_PNP8") if getattr(gd, name, False)]
    if gp is not None and getattr(gp, "DET_PRIOR_CLIPCOV_DEPTH", False):
        bad.append("DET_PRIOR_CLIPCOV_DEPTH")
    if not getattr(gd, "_RED_MASK_FASTPATH", True):
        bad.append("_RED_DOM_MARGIN/_RED_DOM_MIN_R < 1")
    return bad


def config(gd=None):
    """The native configuration, read now from the Python modules' globals."""
    gd = gd or _gd()
    import camera_model as ci
    import gate_prior as gp
    bad = unsupported(gd, gp)
    if bad:
        raise NotImplementedError("DET_NATIVE=1: not in the native detector: %s (set DET_NATIVE=0 "
                                  "or turn them off)" % ", ".join(bad))
    crt = inspect.signature(gp.chamfer_refine_translation).parameters
    acc = inspect.signature(gp.chamfer_accept).parameters
    if crt["optimize_depth"].default or crt["max_iter"].default != 30 or crt["step_px_tol"].default != 1e-3:
        raise NotImplementedError("DET_NATIVE=1: gate_prior.chamfer_refine_translation's defaults changed")
    hw, step = float(gd._EDGE_REFINE_HALF_W_PX), float(gd._EDGE_REFINE_STEP_PX)
    dist_active = bool(gd._DIST_ACTIVE)
    if dist_active != bool(ci.DIST_ACTIVE):
        raise NotImplementedError("DET_NATIVE=1: gate_detector._DIST_ACTIVE differs from camera_model's")
    f = np.float64
    return dict(
        FX=float(gd.FX), FY=float(gd.FY), CX=float(gd.CX), CY=float(gd.CY),
        IMG_W=int(gd.IMG_W), IMG_H=int(gd.IMG_H), FRAME_SCALE=float(gd.FRAME_SCALE),
        dist_active=dist_active, dist=np.asarray(gd.DIST_COEFFS, f).ravel(),
        dist8=np.asarray(ci._DIST8, f).ravel(), K=np.asarray(gd.CAMERA_MATRIX, f).ravel(),
        tilt_ct=math.cos(gd.CAMERA_TILT), tilt_st=math.sin(gd.CAMERA_TILT),
        cam_offset_active=bool(gd._CAM_OFFSET_ACTIVE), cam_off=np.asarray(gd.CAM_OFFSET_BODY, f).ravel(),
        outer_size=float(gd.GATE_OUTER_SIZE_M), half=float(gd.GATE_HALF_SIZE_M),
        inner_size=float(gd.GATE_INNER_SIZE_M), inner_half=float(gd.GATE_INNER_HALF_M),
        red_dom_margin=int(gd._RED_DOM_MARGIN), red_dom_min_r=int(gd._RED_DOM_MIN_R),
        bright_ranges=[list(lo) + list(hi) for lo, hi in gd._BRIGHT_RED_RANGES],
        c2seg=bool(gd.DET_C2SEG), c2hyst=bool(gd.DET_C2HYST), c2bloom=bool(gd.DET_C2BLOOM),
        chroma_min=float(gd._RED_CHROMA_MIN), blown_min=int(gd._BLOWN_MIN),
        k5=np.ascontiguousarray(gd._K5, np.uint8),
        min_contour_area=float(gd._MIN_CONTOUR_AREA), ring_test_min_area=float(gd._RING_TEST_MIN_AREA_PX),
        hole_min_frac=float(gd._HOLE_MIN_FRAC), solid_aspect_limit=float(gd._GATE_SOLID_ASPECT_LIMIT),
        close_min_area=float(gd._CLOSE_MIN_AREA_PX), nf_min_area=float(gd._NF_MIN_AREA_PX),
        border_margin=int(gd._BORDER_MARGIN_PX), min_quad_area=float(gd._MIN_AREA_FOR_QUAD),
        opening=bool(gd.DET_OPENING), opening_min_frac=float(gd._OPENING_MIN_FRAC),
        opening_min_area=float(gd._OPENING_MIN_AREA_PX),
        mergeguard=bool(gd.DET_MERGEGUARD), merge_max_aspect=float(gd._MERGE_MAX_ASPECT),
        verified_only=bool(gd.DET_VERIFIED_ONLY), publish_inner=bool(gd.DET_PUBLISH_INNER),
        publish_bearing=bool(gd.DET_PUBLISH_BEARING), publish_partial=bool(gd.DET_PUBLISH_PARTIAL),
        inner_max_range=float(gd.DET_INNER_MAX_RANGE_M), inner_min_hole_frac=float(gd.DET_INNER_MIN_HOLE_FRAC),
        bearing_min_area=float(gd.DET_BEARING_MIN_AREA_PX),
        pnp_polish=bool(gd.DET_PNP_POLISH), edge_refine=bool(gd.DET_EDGE_REFINE), prior=bool(gd.DET_PRIOR),
        prior_min_range=float(gd.DET_PRIOR_MIN_RANGE_M),
        max_gate_normal_tilt_z=float(gd._MAX_GATE_NORMAL_TILT_Z), det8_cov_safety=float(gd._DET8_COV_SAFETY),
        apparent_px_floor=float(gd.APPARENT_PX_FLOOR),
        er_half_w=hw, er_step=step, er_min_contrast=float(gd._EDGE_REFINE_MIN_CONTRAST),
        er_resid=float(gd._EDGE_REFINE_RESID_PX), er_max_shift=float(gd._EDGE_REFINE_MAX_SHIFT_PX),
        er_max_shift_frac=float(gd._EDGE_REFINE_MAX_SHIFT_FRAC), er_min_pts=int(gd._EDGE_REFINE_MIN_PTS),
        er_n_in=max(2, int(round(0.5 * hw / step))),
        er_ts=np.linspace(0.2, 0.8, gd._EDGE_REFINE_SAMPLES), er_offs=np.arange(-hw, hw + 1e-6, step),
        nf_member_w=float(gd._NF_MEMBER_W_M), nf_area_range_k=float(gd._NF_AREA_RANGE_K),
        nf_min_range=float(gd._NF_MIN_RANGE_M), nf_max_range=float(gd._NF_MAX_RANGE_M),
        nf_min_edge=float(gd._NF_MIN_EDGE_PX), nf_corner_ang_lo=float(gd._NF_CORNER_ANG_LO),
        nf_corner_ang_hi=float(gd._NF_CORNER_ANG_HI), nf_cos_corner_lo=math.cos(gd._NF_CORNER_ANG_LO),
        nf_parallel_cos=float(gd._NF_PARALLEL_COS), nf_beam_min_px=int(gd._NF_BEAM_MIN_PX),
        line_border_margin=int(gd._LINE_BORDER_MARGIN_PX),
        lin_7=np.linspace(0.2, 0.8, 7), lin_15=np.linspace(0.15, 0.85, 15),
        model_pts=np.asarray(gp._MODEL_PTS, f).ravel(),
        blur_schedule=np.asarray(crt["blur_schedule"].default, f),
        max_step_m=float(gp._MAX_STEP_M), huber_delta=float(crt["huber_delta"].default),
        out_penalty=float(gp.OUT_PENALTY),
        accept_median_dt=float(acc["median_dt_px"].default), accept_min_inlier=float(acc["min_inlier_frac"].default),
        accept_min_inframe=int(acc["min_inframe"].default),
        partial_cos30=math.cos(math.radians(30.0)), partial_cx=int(round(gd.CX)), partial_cy=int(round(gd.CY)),
    )


def _native_module():
    try:
        import _gate_native
    except ImportError as e:
        raise ImportError("DET_NATIVE=1 but the native detector is not built for this Python: run "
                          "native/build.sh detector (%s)" % e) from e
    return _gate_native


def core(gd=None):
    """A native detector core configured from the Python globals now."""
    return _native_module().Native(config(gd))


_MODULE_CORE = None
_PY = {}          # the Python functions install() replaced, by name


def _module_core():
    """The core the module-level functions use (built on first use)."""
    global _MODULE_CORE
    if _MODULE_CORE is None:
        _MODULE_CORE = core()
    return _MODULE_CORE


def frame_config(det, gd=None):
    """The C++ frame's FrameConfig dictionary (frame_v2.hpp), ONE copy: the replay / worker path
    (NativeGateDetector._frame_core) and the ROS node's FrameDriver (tools/ros2/vision_cfg.build) both read it,
    so an arm added here reaches both."""
    gd = gd or _gd()
    d = _PY["partial_lines_defaults"] if "partial_lines_defaults" in _PY else gd.partial_lines.__defaults__
    return dict(vis_budget_ms=float(gd.VIS_OBSERVE_BUDGET_MS), publish_partial=bool(gd.DET_PUBLISH_PARTIAL),
                near_clip_min_area_px=float(det.near_clip_min_area_px), max_range_m=float(det.max_range_m),
                pl_min_area=float(d[0]), pl_line_min=float(d[1]), pl_line_inlier=float(d[2]),
                pl_region_min_frac=float(d[3]), stacked_tall_min_hw=float(gd.STACKED_TALL_MIN_HW),
                far_publish_max_range_m=float(gd.FAR_PUBLISH_MAX_RANGE_M), merge_iou=float(gd.MERGE_IOU),
                chroma_same_blob_iou=float(gd.V3_CHROMA_SAME_BLOB_IOU),
                partial_dim=bool(gd.V3_PARTIAL_DIM), partial_dim_r_min=float(gd.V3_PARTIAL_DIM_R_MIN),
                partial_dim_dom_min=float(gd.V3_PARTIAL_DIM_DOM_MIN), partial_dim_frac=float(gd.V3_PARTIAL_DIM_FRAC),
                partial_dim_grow=float(gd.V3_PARTIAL_DIM_GROW),
                partial_dim_cos_max_off=float(gd.V3_PARTIAL_DIM_COS_MAX_OFF),
                partial_upright=bool(gd.V3_PARTIAL_UPRIGHT),
                partial_level_max_tilt_deg=float(gd.V3_PARTIAL_LEVEL_MAX_TILT_DEG),
                partial_edge_ends=bool(gd.V3_PARTIAL_EDGE_ENDS), partial_edge_ends_max=float(gd.V3_PARTIAL_EDGE_ENDS_MAX),
                partial_range_conditioning=bool(gd.V3_PARTIAL_RANGE_CONDITIONING),
                partial_range_line_end_px=float(gd.V3_PARTIAL_RANGE_LINE_END_PX),
                partial_range_sigma_max=float(gd.V3_PARTIAL_RANGE_SIGMA_MAX),
                loose_fit_yields=bool(gd.V3_LOOSE_FIT_YIELDS), loose_fit_px=float(gd.V3_LOOSE_FIT_PX),
                # DET_V3_EXPOSURE_NORM: read by the ROS node's FrameDriver (frame_driver.cpp), which scales its frame
                # itself; FrameV1pV2 ignores it (the worker's frame is already scaled, GateDetector._expo)
                expo_norm=bool(gd.V3_EXPOSURE_NORM), expo_norm_local=gd.V3_EXPOSURE_NORM_MODE == 'local',
                expo_norm_ref=float(gd.V3_EXPOSURE_NORM_REF), expo_norm_sigma_px=float(gd.V3_EXPOSURE_NORM_SIGMA_PX),
                expo_norm_above=float(gd.V3_EXPOSURE_NORM_ABOVE),
                warm_fallback=bool(gd.V3_WARM_FALLBACK), warm_above=float(gd.V3_WARM_ABOVE),
                warm_r_min=int(gd.V3_WARM_R_MIN), warm_g_min=int(gd.V3_WARM_G_MIN), warm_gb_min=int(gd.V3_WARM_GB_MIN),
                expo_norm_stride=4, expo_norm_below=float(gd.V3_EXPOSURE_NORM_BELOW),
                nf_corner_outer_withhold=bool(gd.V3_NF_CORNER_OUTER_WITHHOLD),
                far_red_hole_max=float(gd.V3_FAR_RED_HOLE_MAX),
                unrefined_withhold=bool(gd.V3_UNREFINED_WITHHOLD))


def partial_lines(img_bgr, dets, min_area_px=None, line_min_px=None, line_inlier_px=None,
                  region_min_frac=None, _core=None):
    """gate_detector.partial_lines, native (same arguments and defaults, same result)."""
    gd = _gd()
    d = _PY["partial_lines_defaults"] if "partial_lines_defaults" in _PY else gd.partial_lines.__defaults__
    dets = list(dets)
    if not dets:
        max(())                                        # the Python raises here too (max of nothing)
    return (_core or _module_core()).partial_lines(
        img_bgr, dets, float(d[0] if min_area_px is None else min_area_px),
        float(d[1] if line_min_px is None else line_min_px), float(d[2] if line_inlier_px is None else line_inlier_px),
        float(d[3] if region_min_frac is None else region_min_frac))


def inner_opening_corners(img_bgr, bbox_xyxy, pad_frac=0.15, ranges=None, min_area=None, _core=None):
    """gate_detector._inner_opening_corners, native (the gate mask only, as its default)."""
    gd = _gd()
    if ranges is not None and ranges is not gd._RED_HSV_RANGES:
        return _PY["_inner_opening_corners"](img_bgr, bbox_xyxy, pad_frac=pad_frac, ranges=ranges,
                                             min_area=gd._MIN_AREA_FOR_QUAD if min_area is None else min_area)
    return (_core or _module_core()).inner_opening_corners(
        img_bgr, tuple(bbox_xyxy), float(pad_frac), float(gd._MIN_AREA_FOR_QUAD if min_area is None else min_area))


def estimate_pose_solvepnp(corners_px, fx=None, fy=None, cx=None, cy=None, half_size=None, _core=None):
    """gate_detector.estimate_pose_solvepnp, native (the module's own intrinsics only)."""
    gd = _gd()
    py = _PY["estimate_pose_solvepnp"]
    dfx, dfy, dcx, dcy, dhalf = py.__defaults__
    if any(v is not None and v != d for v, d in ((fx, dfx), (fy, dfy), (cx, dcx), (cy, dcy))):
        return py(corners_px, fx=dfx if fx is None else fx, fy=dfy if fy is None else fy,
                  cx=dcx if cx is None else cx, cy=dcy if cy is None else cy,
                  half_size=dhalf if half_size is None else half_size)
    return (_core or _module_core()).estimate_pose_solvepnp(corners_px, float(dhalf if half_size is None else half_size))


def refine_quad_edges(img_bgr, corners, red_inside=True, dom=None, _core=None):
    """gate_detector.refine_quad_edges, native (without a precomputed `dom`)."""
    if dom is not None:
        return _PY["refine_quad_edges"](img_bgr, corners, red_inside=red_inside, dom=dom)
    if img_bgr is None or corners is None:
        return None
    return (_core or _module_core()).refine_quad_edges(img_bgr, corners, bool(red_inside))


class _FrameFirst(list):
    """The stage-4 frame's hand-off between gate_detector.observe_all's V1pV2 steps: what
    _classical_dets returns when the C++ frame already ran, carrying the classical list it made."""

    def __init__(self, first):
        super().__init__()
        self.first = first


def _up6(upright):
    """gate_upright.Upright -> the C++'s six numbers, or None (the flown body-frame test)."""
    return None if upright is None else upright.as_tuple()


def _make_class(base):
    gd = _gd()
    import params
    frame_native = bool(params.get("DET_FRAME_NATIVE"))     # --native-det (stage 4 of the C++ port)

    class NativeGateDetector(base):
        """gate_detector.GateDetector with the live path in C++ (see gate_native)."""
        native = True

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            if self.refine:
                raise NotImplementedError("DET_NATIVE=1: GateDetector(refine=True) is not in the native detector")
            if self.detect_marker:
                raise NotImplementedError("DET_NATIVE=1: GateDetector(detect_marker=True) is not in the native detector")
            self._gn = core(gd)
            # --native-det (DET_FRAME_NATIVE): per instance, so a test can hold both beside each other
            self._frame_native = frame_native

        def _inst(self):
            return (float(self.min_gate_area), float(self.min_gate_dim), float(self.max_gate_aspect),
                    float(self.max_range_m), float(self.max_reproj_err_px), float(self.reliable_range_m),
                    float(self.range_trusted_min_px), float(self.near_clip_min_area_px), float(self.max_area_frac))

        # ------------------------------------------------------------ detect --
        def detect(self, img_bgr, strong=None, upright=None) -> list:
            # DET_CORNERS_V2: the same as the Python class -- v2's contour-less stubs, the
            # classical detect reachable as _detect_hsv (gate_detector.GateDetector.detect)
            if gd.DET_CORNERS_V2:
                return base.detect(self, img_bgr, upright=upright)
            return self._detect_classical(img_bgr, strong)

        def _detect_classical(self, img_bgr, strong=None) -> list:
            # strong: this frame's _red_gate_mask, when a caller (e.g. _v2_detect, on the
            # same frame object) already has it -- SPEED.md row 15 -- so it is not recomputed
            # here. None (the default): reuse the memo from a same-frame v2 call if there is
            # one, exactly as the pure-Python _detect_hsv does via _shared_strong.
            if strong is None and hasattr(self, "_shared_strong"):
                strong = self._shared_strong(img_bgr)
            mask, rows = self._gn.detect(img_bgr, self._inst(), strong)
            D, label = gd.Detection, gd.GATE_LABEL
            dets = [D(bbox_xyxy=(x1, y1, x2, y2), confidence=min(1.0, area / 2000.0), label=label, area=area,
                      contour=c, clipped=cl, holes=h, mask=mask, opening_ok=ok)
                    for (x1, y1, x2, y2, area, c, h, cl, ok) in rows]
            self._strong_frame, self._strong_mask = img_bgr, mask
            return dets

        _detect_hsv = _detect_classical

        # ----------------------------------------------------------- observe --
        def _obs(self, t, det):
            (kind, method, range_m, az, el, pos, normal, corners, reproj, reliable, range_trusted,
             opening_center, opening_verified, sigma, center, nf_feature, nf_scale_src, md, inl) = t
            bbox = det.bbox_xyxy
            if det.area is not None:
                area_px = det.area
            else:
                bx1, by1, bx2, by2 = bbox
                area_px = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
            if kind == _KIND_CHAMFER:
                nf_feature = "chamfer-md%.2f-if%.2f" % (md, inl)
            elif kind in (_KIND_CENTROID, _KIND_BBOX) and gd._DIST_ACTIVE and not gd._CAM_OFFSET_ACTIVE:
                # backproject_bbox's range is a numpy scalar there (the undistorted corners are)
                range_m = np.float64(range_m)
                if kind == _KIND_BBOX and not det.clipped:
                    reliable = range_m <= self.reliable_range_m
            return gd.GateObservation(
                range_m=range_m, bearing_az_rad=az, bearing_el_rad=el, pos_body_xyz=pos, bbox_used=bbox,
                method=method, normal_body_xyz=normal, corners_px=corners, reproj_error_px=reproj,
                area_px=area_px, reliable=reliable, range_trusted=range_trusted, opening_center=opening_center,
                nf_feature=nf_feature, nf_scale_src=nf_scale_src, range_sigma_m=sigma, center_px=center,
                opening_verified=opening_verified)

        def _observe_one(self, det, img_bgr, impl_only, upright=None):
            res, _trunc, _sk = self._gn.observe_all(img_bgr, [det], self._inst(), 0.0, impl_only,
                                                    _up6(upright))
            return self._obs(res[0][1], det) if res else None

        def _observe_impl(self, det, img_bgr=None, upright=None):
            return self._observe_one(det, img_bgr, True, upright)

        def observe(self, det, img_bgr=None, upright=None):
            return self._observe_one(det, img_bgr, False, upright)

        def _observe_all_classical_c(self, detections, img_bgr=None, upright=None):
            # gate_detector.observe_all's CLASSICAL cascade, in C++. observe_all itself is
            # deliberately NOT overridden: it carries the DET_CORNERS_V2 dispatch, and a
            # copy of it here had no v2 branch -- which is why --gate-map with a v2 mode
            # and --native detector/both used to be refused at parse time. Inheriting it
            # means the map run reaches v2 through the same line the Python detector does.
            gate_dets = [d for d in detections if d.label in gd.GATE_PROMPTS]
            gate_dets.sort(key=lambda d: d.area if d.area is not None else 0.0, reverse=True)
            gd.VIS_OBSERVE_STATS['calls'] += 1
            res, trunc, _sk = self._gn.observe_all(img_bgr, gate_dets, self._inst(),
                                                   float(gd.VIS_OBSERVE_BUDGET_MS), False, _up6(upright))
            if trunc >= 0:
                gd.VIS_OBSERVE_STATS['truncated'] += 1
                if gd.FLIGHT_TRACE:
                    print('[VIS_OBSERVE_BUDGET] truncated %d/%d detections '
                          '(budget %.0f ms)' % (trunc, len(gate_dets), gd.VIS_OBSERVE_BUDGET_MS))
            obs = [self._obs(t, gate_dets[k]) for k, t in res]
            if gd.DET_PUBLISH_PARTIAL and img_bgr is not None and gate_dets and gate_dets[0].clipped \
                    and float(gate_dets[0].area or 0.0) >= self.near_clip_min_area_px \
                    and not any(o.range_trusted and o.bbox_used == tuple(gate_dets[0].bbox_xyxy) for o in obs):
                o = self.observe_partial(gate_dets, img_bgr, **gd._ukw(upright))
                if o is None and gd.V3_PARTIAL_DIM:
                    o = self.observe_partial_dim(gate_dets, img_bgr, **gd._ukw(upright))
                if o is not None:
                    obs = [x for x in obs if x.bbox_used != tuple(gate_dets[0].bbox_xyxy)] + [o]
            return [o for o in obs if o.range_m <= self.max_range_m]

        def observe_partial(self, gate_dets, img_bgr, method="hsv", upright=None):
            # gate_detector.GateDetector.observe_partial with the native partial_lines
            lines, _region = partial_lines(img_bgr, gate_dets, _core=self._gn)
            if lines is None or "L" not in lines or "R" not in lines or not ("T" in lines or "B" in lines):
                return None
            if gd.V3_PARTIAL_EDGE_ENDS and gd.partial_edge_overrun(lines) > gd.V3_PARTIAL_EDGE_ENDS_MAX:
                return None
            planes = {k: gd.plane_from_line(v) for k, v in lines.items()}
            dv = gd.partial_vertical(planes, upright)    # partial_geometry unless DET_V3_PARTIAL_UPRIGHT
            if dv is None:
                return None
            pos_cam, n_cam = gd.partial_solve(planes, dv, gd.GATE_INNER_HALF_M)
            if pos_cam is None:
                return None
            rms = math.sqrt(sum(v["rms"] ** 2 * v["n"] for v in lines.values()) / sum(v["n"] for v in lines.values()))
            p = gd._camera_pos_to_body(pos_cam)
            r = float(np.linalg.norm(p))
            L, R = lines["L"], lines["R"]
            y_mid = 0.5 * (L["p0"][1] + R["p0"][1])
            x_at = lambda f: f["p0"][0] + (y_mid - f["p0"][1]) * f["v"][0] / (f["v"][1] if abs(f["v"][1]) > 1e-6 else 1e-6)  # noqa: E731
            span_px = max(abs(x_at(R) - x_at(L)), 1.0)
            ring = max((d for d in gate_dets if d.clipped), key=lambda d: float(d.area or 0.0))
            o = gd.GateObservation(
                range_m=r, bearing_az_rad=math.atan2(p[1], p[0]), bearing_el_rad=math.atan2(p[2], math.hypot(p[0], p[1])),
                pos_body_xyz=p, bbox_used=tuple(ring.bbox_xyxy), method=method + "+partial",
                normal_body_xyz=gd._camera_to_body(n_cam), corners_px=None, reproj_error_px=rms,
                area_px=float(ring.area or 0.0), reliable=True, range_trusted=True, opening_center=True,
                nf_feature="partial-" + "".join(sorted(lines)), opening_verified=True,
                range_sigma_m=max(0.03 * r, gd._DET8_COV_SAFETY * r * max(rms, 0.5) / span_px),
                center_px=(float(x_at(L) + x_at(R)) / 2.0, float(y_mid)))
            if gd.V3_PARTIAL_RANGE_CONDITIONING:
                gd.partial_condition_demote(o, lines, upright)    # an ill-conditioned range goes out bearing-only
            return o

        # ------------------------------------------ stage 4a: v2's half in C++ --
        # DET_FRAME_NATIVE (--native-det on): gate_detector.GateDetector._v2_published in C++
        # (native/detector_v2/publish_v2.cpp, _gate_v2_native.V2Frame). Everything around it --
        # the detection memo, the verdicts, the classical stage and the merge -- is the Python
        # class's until the next steps; the objects handed back are the Python's own
        # GateObservations, each with the `_v2_gc` the Python attaches.
        def _publish_cfg(self):
            """What 4a's v2 half reads of gate_detector and of this detector."""
            return dict(FX=float(gd.FX), outer_size_m=float(gd.GATE_OUTER_SIZE_M),
                        apparent_px_floor=float(gd.APPARENT_PX_FLOOR), apparent_px_sigma=float(gd.APPARENT_PX_SIGMA),
                        max_normal_tilt_z=float(gd._MAX_GATE_NORMAL_TILT_Z),
                        reliable_range_m=float(self.reliable_range_m), far_bearing=bool(gd.DET_V2_FAR_BEARING),
                        far_bearing_window_m=float(gd._V2_FAR_BEARING_WINDOW_M),
                        localize_filter=bool(gd.DET_V2_LOCALIZE_FILTER), verified_only=bool(gd.DET_VERIFIED_ONLY),
                        max_bearing=int(gd.DET_V2_MAX_BEARING), max_sightings=int(gd.DET_V2_MAX_SIGHTINGS),
                        merge_iou=float(gd.MERGE_IOU), chroma_same_blob_iou=float(gd.V3_CHROMA_SAME_BLOB_IOU),
                        subset_centre=bool(gd.V3_SUBSET_CENTRE), inner_half_m=float(gd.GATE_INNER_HALF_M),
                        subset_centre_max_shear=float(gd.V3_SUBSET_CENTRE_MAX_SHEAR),
                        subset_centre_max_stretch=float(gd.V3_SUBSET_CENTRE_MAX_STRETCH),
                        ring_span=bool(gd.V2_RING_SPAN), bearing_no_normal=bool(gd.V2_BEARING_NO_NORMAL),
                        **gd.cref_publish_cfg())

        def _v2_frame_core(self, img_bgr):
            fr = getattr(self, "_v2_frame_c", None)
            if fr is not None:
                return fr
            import camera_model as cm
            import gate_v2_native as v2n
            h, w = img_bgr.shape[:2]
            # the filter's own core, as gate_v2_native.NativeLocalizeFilter builds it:
            # core(K=CAMERA_MATRIX, img_w, img_h, lcfg=localize_config()), dist from camera_model
            filt = v2n.config(gd.CAMERA_MATRIX, cm.DIST_COEFFS, w, h, lcfg=gd.localize_config())
            self._v2_frame_c = fr = v2n._native_module().V2Frame(filt, self._publish_cfg(), config(gd))
            return fr

        def _v2_obs_from(self, t, gcs):
            (gi, range_m, az, el, pos, bbox, method, normal, corners, reproj, area_px, trusted, sigma, center,
             opening_center, _ov, _uv, _vis, pose_trusted, verdict, score, vreason, n_corners, reproj_max,
             merged_junk, _split, far_bearing, _stacked, localize_reason) = t
            g = gcs[gi]
            cand = g.cand
            o = gd.GateObservation(
                range_m=range_m, bearing_az_rad=az, bearing_el_rad=el, pos_body_xyz=pos, bbox_used=bbox,
                method=method, normal_body_xyz=normal, corners_px=corners, reproj_error_px=reproj,
                area_px=area_px, reliable=trusted, range_trusted=trusted, range_sigma_m=sigma, center_px=center,
                opening_center=opening_center, opening_verified=cand.opening_ok,
                uv8=np.asarray(g.uv8, dtype=np.float32).reshape(8, 2), vis8=np.asarray(g.vis8).reshape(8),
                pose_trusted=pose_trusted, verdict=verdict, verdict_score=score, verdict_reason=vreason,
                n_corners=n_corners, reproj_max_px=reproj_max, merged_junk=merged_junk,
                split_from=cand.split_from, far_bearing=far_bearing)
            if localize_reason is not None:
                o.localize_reason = localize_reason
            o._v2_gc = g
            return o

        def _v2_published(self, img_bgr, upright=None):
            if not self._frame_native:
                return base._v2_published(self, img_bgr, upright=upright)
            import time
            t0 = time.perf_counter()
            stats = gd.VIS_OBSERVE_STATS
            stats['calls'] += 1
            gcs = self._v2_detect(img_bgr, **gd._ukw(upright))
            verdicts = gd._v2_judge(gcs, img_bgr=img_bgr, K=gd.CAMERA_MATRIX)
            budget = float(gd.DET_V2_OBSERVE_BUDGET_MS)
            if budget > 0.0:        # what is left of it: the Python's clock starts before the detection
                budget = max(budget - (time.perf_counter() - t0) * 1e3, 1e-9)
            fr = self._v2_frame_core(img_bgr)
            all_t, pub, trunc, demoted, capped, _ran, err = fr.publish(
                list(gcs), [tuple(v) for v in verdicts], img_bgr, budget, _up6(upright))
            if trunc >= 0:
                stats['v2_truncated'] += 1
                if gd.FLIGHT_TRACE:
                    print('[DET_V2_OBSERVE_BUDGET] truncated %d/%d candidates (budget %.0f ms)'
                          % (trunc, len(gcs), gd.DET_V2_OBSERVE_BUDGET_MS), flush=True)
            stats['v2_ms'] += (time.perf_counter() - t0) * 1000.0
            obs = [self._v2_obs_from(t, gcs) for t in all_t]
            self._v2_frame_all = list(obs)
            self._v2_filter_k = fr.filter_k
            if err is not None:
                e = RuntimeError(err)
                if self._v2_filter_err != repr(e):
                    self._v2_filter_err = repr(e)
                    print('[DET_V2_LOCALIZE_FILTER] not run on this frame: %r' % (e,), flush=True)
            if demoted:
                stats['v2_demoted'] = stats.get('v2_demoted', 0) + demoted
            if capped:
                stats['v2_capped'] += capped
            return [obs[i] for i in pub]

        # ----------------------------- stage 4b: observe_all's V1pV2 branch in C++ --
        # The whole branch -- the classical stage on v2's strong mask, the partial fit, 4a's v2
        # half, the stacked-pair and tall-blob demotions, the merge and the far bound -- in one
        # call (native/detector_v2/frame_v2.cpp, _gate_v2_native.FrameV2). The other modes, and
        # a frame without an image, are the Python class's.
        def _frame_core(self, img_bgr):
            fr = getattr(self, "_frame_c", None)
            if fr is not None:
                return fr
            import camera_model as cm
            import gate_v2_native as v2n
            h, w = img_bgr.shape[:2]
            filt = v2n.config(gd.CAMERA_MATRIX, cm.DIST_COEFFS, w, h, lcfg=gd.localize_config())
            frame = frame_config(self, gd)
            self._frame_c = fr = v2n._native_module().FrameV2(filt, self._publish_cfg(), frame, config(gd))
            return fr

        def _partial_obs(self, t, rows):
            (ring, r, az, el, pos, normal, rms, sigma, center, feature, sigma_np, bb, bb_area, cond_sigma) = t
            if ring >= 0:
                x1, y1, x2, y2, area = rows[ring][:5]
            else:                # DET_V3_PARTIAL_DIM: the ring is a blob of the widened mask, not of `rows`
                (x1, y1, x2, y2), area = (int(v) for v in bb), bb_area
            if sigma_np:        # max(0.03 * r, <numpy term>) returned the numpy term
                sigma = np.float64(sigma)
            o = gd.GateObservation(
                range_m=r, bearing_az_rad=az, bearing_el_rad=el, pos_body_xyz=pos, bbox_used=(x1, y1, x2, y2),
                method="hsv+partial", normal_body_xyz=normal, corners_px=None, reproj_error_px=rms,
                area_px=float(area or 0.0), reliable=True, range_trusted=True, opening_center=True,
                nf_feature=feature, opening_verified=True, range_sigma_m=sigma, center_px=center)
            if cond_sigma == cond_sigma:       # NaN: the arm is off
                o.partial_range_sigma_m = cond_sigma
            return o

        # observe_all itself stays the Python class's (PREFLIGHT's `native modules` check and
        # test_gate_detector_v2_path hold that: its mode dispatch is where a --gate-map run reaches
        # v2). Its V1pV2 branch is _far_bound(_merge_v2_into(_observe_all_classical(
        # _classical_dets(...)))), so the C++ frame runs at the first of those and the other two
        # hand its results on; _far_bound then finds every sighting past the bound already
        # untrusted (the C++ applied it) and changes nothing.
        def _classical_dets(self, detections, img_bgr, upright=None):
            if not self._frame_native or img_bgr is None or gd.detector_mode() not in ('V1pV2', 'learned'):
                return base._classical_dets(self, detections, img_bgr, upright=upright)
            first, out = self._frame_v1pv2(img_bgr, **gd._ukw(upright))
            self._frame_out = (img_bgr, first, out)
            return _FrameFirst(first)

        def _observe_all_classical(self, detections, img_bgr=None, upright=None):
            if isinstance(detections, _FrameFirst):
                return detections.first
            return self._observe_all_classical_c(detections, img_bgr, upright)

        def _merge_v2_into(self, first, img_bgr, upright=None):
            fo = getattr(self, "_frame_out", None)
            if fo is not None and fo[0] is img_bgr and fo[1] is first:
                self._frame_out = None
                return fo[2]
            return base._merge_v2_into(self, first, img_bgr, upright=upright)

        def _frame_v1pv2(self, img_bgr, upright=None):
            """observe_all's V1pV2 branch in C++ for one frame: (the classical list, the frame's)."""
            import time
            stats = gd.VIS_OBSERVE_STATS
            t0 = time.perf_counter()
            gcs = self._v2_detect(img_bgr, **gd._ukw(upright))
            verdicts = gd._v2_judge(gcs, img_bgr=img_bgr, K=gd.CAMERA_MATRIX)
            budget = float(gd.DET_V2_OBSERVE_BUDGET_MS)
            if budget > 0.0:
                budget = max(budget - (time.perf_counter() - t0) * 1e3, 1e-9)
            fr = self._frame_core(img_bgr)
            (mask, rows, first_t, vis_trunc, all_t, _pub, v2_trunc, demoted, capped, err, out,
             (stacked, tall, far)) = fr.frame(img_bgr, self._shared_strong(img_bgr), self._inst(), list(gcs),
                                              [tuple(v) for v in verdicts], budget, _up6(upright))
            self._strong_frame, self._strong_mask = img_bgr, mask
            # the classical stage's list, as _observe_all_classical built it
            D, label = gd.Detection, gd.GATE_LABEL
            dets = [D(bbox_xyxy=(x1, y1, x2, y2), confidence=min(1.0, area / 2000.0), label=label, area=area,
                      clipped=cl, mask=mask, opening_ok=ok) for (x1, y1, x2, y2, area, cl, ok) in rows]
            stats['calls'] += 2                    # _observe_all_classical's and detect_and_observe_v2's
            if vis_trunc >= 0:
                stats['truncated'] += 1
                if gd.FLIGHT_TRACE:
                    print('[VIS_OBSERVE_BUDGET] truncated %d/%d detections (budget %.0f ms)'
                          % (vis_trunc, len(rows), gd.VIS_OBSERVE_BUDGET_MS))
            first = []
            for det_i, ot, pt, (dem, why) in first_t:
                o = self._obs(ot, dets[det_i]) if ot is not None else self._partial_obs(pt, rows)
                if dem:
                    o.range_trusted = False
                    o.reliable = False
                    o.normal_body_xyz = None
                    o.localize_reason = why
                first.append(o)
            # v2's list (4a), with the far bound's changes already on it
            if v2_trunc >= 0:
                stats['v2_truncated'] += 1
                if gd.FLIGHT_TRACE:
                    print('[DET_V2_OBSERVE_BUDGET] truncated %d/%d candidates (budget %.0f ms)'
                          % (v2_trunc, len(gcs), gd.DET_V2_OBSERVE_BUDGET_MS), flush=True)
            stats['v2_ms'] += (time.perf_counter() - t0) * 1000.0
            v2 = [self._v2_obs_from(t, gcs) for t in all_t]
            self._v2_frame_all = list(v2)
            self._v2_filter_k = fr.filter_k
            if err is not None:
                e = RuntimeError(err)
                if self._v2_filter_err != repr(e):
                    self._v2_filter_err = repr(e)
                    print('[DET_V2_LOCALIZE_FILTER] not run on this frame: %r' % (e,), flush=True)
            if demoted:
                stats['v2_demoted'] = stats.get('v2_demoted', 0) + demoted
            if capped:
                stats['v2_capped'] += capped
            stats['stacked_demote'] += stacked
            stats['tall_demote'] += tall
            stats['far_bound'] += far
            return first, [first[i] if src == 0 else v2[i] for src, i in out]

    NativeGateDetector.__qualname__ = NativeGateDetector.__name__ = "GateDetector"
    return NativeGateDetector


_CLASSES = {}


def native_class(gd=None):
    """The native GateDetector class over gate_detector's Python one (for side-by-side use)."""
    gd = gd or _gd()
    base = getattr(gd, "_PyGateDetector", gd.GateDetector)
    if base not in _CLASSES:
        _CLASSES[base] = _make_class(base)
    return _CLASSES[base]


def install(gd):
    """DET_NATIVE=1: gate_detector.GateDetector, partial_lines, _inner_opening_corners,
    refine_quad_edges and estimate_pose_solvepnp become the native ones. Called by
    gate_detector at the end of its import."""
    _native_module()                                   # fail at import, not at the first frame
    bad = unsupported(gd)
    if bad:
        raise NotImplementedError("DET_NATIVE=1: not in the native detector: %s" % ", ".join(bad))
    gd._PyGateDetector = gd.GateDetector
    _PY["partial_lines"] = gd.partial_lines
    _PY["partial_lines_defaults"] = gd.partial_lines.__defaults__
    _PY["_inner_opening_corners"] = gd._inner_opening_corners
    _PY["estimate_pose_solvepnp"] = gd.estimate_pose_solvepnp
    _PY["refine_quad_edges"] = gd.refine_quad_edges
    gd.GateDetector = native_class(gd)
    gd.partial_lines = partial_lines
    gd._inner_opening_corners = inner_opening_corners
    gd.estimate_pose_solvepnp = estimate_pose_solvepnp
    gd.refine_quad_edges = refine_quad_edges
