"""Is this detection a GATE? -- the verdict layer the v2 corner path lacks.

WHY THIS EXISTS. `gate_segment_v2` + `gate_corners_v2` are deliberately
un-judgemental: a real gate's corners are never deleted for a square-level
reason, so the pair returns EVERY red thing it can put corners on. Measured on
the first 150 labelled frames of session 0044 that is 5.6 detections per frame
against 1.0 labelled gate (`tools/replay/corner_recall.py`, run dir
`tools/learned/data/corner_recall/0044_manual_fuck_wifi_smoke_both/`): ~4.6
detections per frame match no labelled gate. Some of those are real far gates
the labels never covered -- the labels are not exhaustive -- but most are not
gates at all.

`gate_detector` already has an answer, `DET_VERIFIED_ONLY`: withhold everything
whose opening verdict is not True. That is the wrong knife. The opening test is
unresolvable below ~70 px of outer side (`SegmentConfig.opening_resolvable_
side_px`), so `DET_VERIFIED_ONLY` also throws away most real FAR gates -- the
ones a course-follower most wants.

So this module judges, and it judges with the evidence the corner path already
computed plus two cheap image statistics. It does not touch the corners. A
`Verdict` is advice that a consumer may act on (fly to it / seed a track /
drop it); nothing here mutates a `GateCorners`.

WHAT THE NON-GATES ACTUALLY ARE (measured, 264 detections over 44 frames of
0044 spread from frame 4 to 4670; `judge`'s thresholds are all quoted from
this sample, see `VerdictConfig`):

  1. WHITE-DOT FRAGMENTS, by far the largest class. The gate panels carry a
     white pixel-dot pattern; the hysteresis mask punches those dots out of
     the red panel, and each dot's SURROUND comes back as its own component
     when the panel is split. Signature: 20-60 px "outer side", no hole, and
     -- decisively -- the middle of the fitted square is as RED as its ring
     (red-dominance 94..149 inside vs 82..127 in the ring), because the whole
     thing sits inside solid red panel. A real gate's middle is the scene seen
     through the opening (measured -29..+28, median -12).
  2. CROWD BARRIERS / signage / red floor crates. Red-ish but the ring is
     weakly red (red-dominance 6..33 vs a gate's 34..127) or the middle is
     red, and there is no hole.
  3. THE DRONE'S OWN AIRFRAME. A very large red blob welded to the BOTTOM
     border with no hole and usually no pose at all (measured 142 k and 531 k
     px, 0 and 2 corners). Near gates also run off the bottom border, but they
     bring their opening with them.
  4. LENS FLARE on the floor. The one class that fools the opening test: an
     orange ellipse with a bright middle passed `opening_ok=True` at 0044/4552
     with a plausible 19 m range. Its geometry gives it away -- the mask is
     2.8x the area of the ring its own corners enclose and its PnP range
     disagrees with its apparent size by 36 %.
  5. SLIVERS: 16-30 px scraps and border shavings.

THE LAW, in order (`judge`):

  * A resolved opening is proof. `opening_ok is True` -> 'gate' unless the
    pose is PHYSICALLY impossible (range outside 0.3..200 m, or the gate faces
    away), the hole is the wrong size for a gate opening, or the geometry is
    grossly self-inconsistent (class 4 above) -- and the last of those demotes
    to 'uncertain', never to 'reject'.
  * A trusted pose that AGREES with the apparent size is proof, so a far gate
    whose opening was never resolvable can still be a gate.
  * A big clipped blob with corners is a near gate cut by the border.
  * Everything else must earn 'gate' with positive evidence, and the classes
    above are rejected by name -- EXCEPT that a hole-less blob whose ring is
    red and whose middle is not (`red_ring - red_hole >= red_margin_gate`) is
    only ever demoted to 'uncertain', because that is what an edge-on gate
    whose opening the segmenter could not cut looks like.

NEVER ON CORNER COUNT. `gate_corners_v2` exists because a 2-corner gate is a
valid result; nothing here may read `n_corners` as gate-likeness. The only
count that appears below is `pose.n_pts`, and only as part of "is this pose
worth believing".

NO NEW IMPORTS. cv2 + numpy only: red-dominance is re-derived here (it is one
subtract, `gate_detector.red_dominance_f32`:1735) rather than imported, so
this module loads and its unit tests run with no camera calibration bound.
"""

from __future__ import annotations

import dataclasses
import math

import cv2
import numpy as np

__all__ = ["Verdict", "VerdictConfig", "judge", "judge_all",
           "GATE", "UNCERTAIN", "REJECT"]

GATE = "gate"
UNCERTAIN = "uncertain"
REJECT = "reject"

_INNER_M = 1.4986
_OUTER_M = 2.69875
_CONCENTRIC_K = _INNER_M / _OUTER_M      # 0.5552941, D-14


# ==========================================================================
# Public types
# ==========================================================================

@dataclasses.dataclass
class Verdict:
    label: str                       # 'gate' | 'uncertain' | 'reject'
    score: float                     # 0..1 gate-likeness
    reasons: list = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class VerdictConfig:
    """Every threshold, with the number it was measured from.

    Measurements are over 264 detections on 44 frames of 0044 spread from
    frame 4 to 4670 (49 matched a label; 25 more were confirmed gates by eye,
    71 were confirmed junk by eye, the rest small/ambiguous).
    """

    # --- physical impossibility (the ONLY reason a resolved opening is lost)
    min_range_m: float = 0.3         # closer than the gate's own half-width
    max_range_m: float = 200.0       # the venue is ~60 m; junk poses out at
                                     # 100-275 m, real gates measured 2.9-43 m
    require_facing: bool = True      # pose.facing < 0 = the gate's face points
                                     # away from the camera; unphysical for a
                                     # detection made from its own red face
    # ... but only when the pose is credible at all. Measured: the clipped
    # left-edge gate at 0044/3626 fits at 12.9 px reproj and comes out
    # facing AWAY; a pose that bad cannot revoke a real gate (D-48).
    pose_credible_reproj_px: float = 6.0

    # --- the opening, when it was resolved -----------------------------------
    hole_frac_lo: float = 0.10       # hole_area / (area+hole_area). Ideal is
    hole_frac_hi: float = 0.55       # (1.4986/2.69875)^2 = 0.308; measured on
                                     # gates 0.17..0.44 (label-matched 0.20..0.42)
    hole_frac_good_lo: float = 0.15  # the tighter band that scores as evidence
    hole_frac_good_hi: float = 0.50

    # --- geometric self-consistency ------------------------------------------
    ring_fill_lo: float = 0.70       # mask px / (outer quad - inner quad) area.
    ring_fill_hi: float = 1.60       # gates 0.79..1.95 (median 1.06, p95 3.27
                                     # -- the tail is merged/clipped gates), the
                                     # white-dot fragments 1.7..3.9
    ring_fill_absurd: float = 2.20   # lens flare at 0044/4552 measured 2.79
    range_rel_gate: float = 0.25     # |pose range - fx*2.69875/est_side| / size
                                     # range. Gates: median 0.10, p95 0.35
    range_rel_absurd: float = 0.30   # paired with ring_fill_absurd; the flare
                                     # had BOTH (2.79 and 0.36), no gate did
    range_rel_reject: float = 0.50   # spec: a hole-less unclipped blob whose
                                     # pose and size disagree by half is junk
    reproj_trusted_px: float = 4.0   # = gate_corners_v2.CornerConfig.trusted_reproj_px (3.0 from
                                     # 2026-09-19, measured on 0077; 4.0 since 2026-09-20 pm; the
                                     # max residual)
    reproj_reject_px: float = 6.0    # 2x that; label-matched gates go to 47 px
                                     # when clipped, so this is hole-less only
    n_pts_trusted: int = 4           # a pose fitted to fewer is not a pose
    # Aspect is bbox WIDTH/HEIGHT (long side over short), re-measured after the
    # xyxy unpack fix -- the numbers below are the corrected ones, on 1358
    # detections over the 206-frame subsample.
    aspect_no_hole: float = 2.2      # gate_segment_v2.SegmentConfig.signage_aspect_no_hole
                                     # is 1.8, and at 1.8 this test catches 8
                                     # LABEL-MATCHED gates: a hole-less gate
                                     # measures up to 2.08 (n=17, median 1.79).
                                     # 2.2 catches none of them, and of the 76
                                     # junk blobs in (1.8, 2.2] it lets go, 73
                                     # already fire another reject sign -- the
                                     # real cost is 3 detections in 752
    aspect_evidence: float = 3.5     # squarish enough to count as evidence, and
                                     # to let the trusted-pose accept fire: gates
                                     # measured max 3.41 (p95 1.96, p99 3.02), so
                                     # 3.0 excluded three real edge-on gates
    aspect_with_hole_max: float = 8.0  # gate_segment_v2.SegmentConfig.max_aspect_with_hole.
                                     # A gate WITH a hole measured max 3.41, and
                                     # only 1 of 243 unmatched detections with a
                                     # hole exceeds 8; this is a sliver guard
                                     # (0044/1676 measured 17.4), not a shape filter

    # --- red-dominance statistics (R - max(G,B), gate_detector:1735) ---------
    red_hole_max: float = 30.0       # a gate's opening shows the SCENE: measured
                                     # -29..+28 (median -12). Junk inside solid
                                     # red panel: +24..+149
    red_hole_junk: float = 40.0      # above this the "opening" is red -> junk
    red_hole_good: float = 15.0      # scores as evidence below this
    red_ring_min: float = 30.0       # a gate ring IS red: gates 34..127, the
                                     # white/grey objects the mask catches 6..29
    red_ring_good: float = 40.0
    red_margin_gate: float = 40.0    # red_ring - red_hole, the single cleanest
                                     # number measured: "the ring is red and
                                     # its middle is not". Every hole-less junk
                                     # blob checked by eye scored NEGATIVE
                                     # (-8 .. -32); the three edge-on gates at
                                     # 0044/2606, /2634, /2708 whose opening was
                                     # not segmented scored +54, +54, +61
    red_sample_min_px: int = 20      # fewer pixels than this -> statistic unusable

    # --- the drone's own airframe --------------------------------------------
    airframe_min_area_px: float = 40000.0   # measured 142 455 and 531 262 px;
                                            # no hole-less non-airframe blob on
                                            # the bottom border came near it
    airframe_border_px: int = 3      # bbox within this of the bottom border

    # --- slivers --------------------------------------------------------------
    big_no_hole_uncertain_area_px: float = 20000.0
                                     # A gate whose opening the segmenter did not
                                     # cut comes out hole-less and fails the
                                     # signage test on aspect alone: 0044/3250
                                     # (100 868 px, LABEL-MATCHED: two gates in
                                     # one blob), and 8 more at 12-17 m in 206
                                     # frames, every one a real gate by eye
                                     # (0044/1787 #2, /1803 #3, /2957 #1, ...).
                                     # Above this area, with a red ring and off
                                     # the border, the reject is softened to
                                     # 'uncertain'; no junk that big was measured

    min_est_side_px: float = 12.0    # below this nothing is measurable
    clipped_gate_min_area_px: float = 8000.0   # a clipped blob this big is a
                                               # near gate cut by the border
    clipped_gate_min_corners: int = 2

    # --- score -> label ------------------------------------------------------
    score_gate: float = 0.75
    score_reject: float = 0.25


# ==========================================================================
# feature extraction
# ==========================================================================

def _quad_area(p):
    p = np.asarray(p, float)
    if p.shape != (4, 2) or not np.all(np.isfinite(p)):
        return None
    x, y = p[:, 0], p[:, 1]
    return float(abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))) / 2.0)


def _shrink_quad(q, k):
    """`q` scaled by `k` about its own centroid -- the concentric inner square
    of an outer one (D-14), used when the inner slots are absent."""
    q = np.asarray(q, float)
    c = q.mean(axis=0)
    return c + (q - c) * float(k)


def red_dominance_f32(img_bgr):
    """R - max(G,B) as float32 (gate_detector.red_dominance_f32:1735, re-derived
    here so this module imports nothing that binds a calibration)."""
    b, g, r = cv2.split(img_bgr)
    return cv2.subtract(r.astype(np.float32), cv2.max(g, b).astype(np.float32))


def _fx_of(K):
    if K is None:
        return None
    try:
        return float(np.asarray(K, float).reshape(3, 3)[0, 0])
    except Exception:
        return None


def _bbox(cand):
    """`GateCandidate.bbox` -> (x1, y1, width, height).

    The candidate's bbox is (x1, y1, x2, y2), x2/y2 EXCLUSIVE
    (gate_segment_v2.py:685, and the same convention in gate_corners_v2,
    gate_localize_filter_v2 and gate_detector's bbox_xyxy). Reading it as
    (x, y, w, h) silently turns x2 into a width, which is what this function
    exists to stop happening twice.
    """
    try:
        x1, y1, x2, y2 = [float(v) for v in cand.bbox]
    except Exception:
        return None
    return x1, y1, x2 - x1, y2 - y1


def _num(v, default=float("nan")):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return default
    return f


def features(gc, img_bgr=None, K=None, cfg=None, dom=None):
    """Every number `judge` reads, as a plain dict. NaN = not measurable.

    Kept public because the eval harness wants the same table `judge` sees.
    """
    cfg = cfg or VerdictConfig()
    c = getattr(gc, "cand", None)
    f = {}

    area = _num(getattr(c, "area_px", np.nan))
    hole_area = _num(getattr(c, "hole_area_px", 0.0), 0.0)
    if not np.isfinite(hole_area):
        hole_area = 0.0
    hole_pts = getattr(c, "hole_pts", None)
    f["area_px"] = area
    f["hole_area_px"] = hole_area
    f["has_hole"] = bool(hole_pts is not None and len(hole_pts) > 0) or hole_area > 0.0
    filled = (area if np.isfinite(area) else 0.0) + hole_area
    f["hole_frac"] = (hole_area / filled) if filled > 0 else 0.0

    bb = _bbox(c)
    if bb is None:
        f["aspect"] = float("nan")
        f["bbox"] = None
    else:
        x, y, w, h = bb
        f["bbox"] = (x, y, w, h)
        f["aspect"] = max(w, h) / max(1.0, min(w, h))

    f["clipped"] = bool(getattr(c, "clipped", False))
    f["opening_ok"] = getattr(c, "opening_ok", None)
    f["merged_junk"] = bool(getattr(c, "merged_junk", False))
    touches = getattr(c, "touches", None)
    f["touches_bottom"] = bool(touches.get("bottom", False)) if isinstance(touches, dict) else False
    f["est_side_px"] = _num(getattr(c, "est_outer_side_px", np.nan))

    # ---- pose ------------------------------------------------------------
    p = getattr(gc, "pose", None)
    f["has_pose"] = p is not None
    f["range_m"] = _num(getattr(p, "range_m", np.nan)) if p is not None else float("nan")
    f["reproj_px"] = _num(getattr(p, "reproj_max_px", np.nan)) if p is not None else float("nan")
    f["n_pts"] = int(_num(getattr(p, "n_pts", 0), 0)) if p is not None else 0
    f["facing"] = _num(getattr(p, "facing", np.nan)) if p is not None else float("nan")
    f["pose_trusted"] = bool(getattr(gc, "pose_trusted", False))

    # ---- range implied by apparent size ----------------------------------
    fx = _fx_of(K)
    if fx is None:
        fx = _fx_of(_default_K())
    side = f["est_side_px"]
    if fx is not None and np.isfinite(side) and side > 0:
        f["size_range_m"] = fx * _OUTER_M / side
    else:
        f["size_range_m"] = float("nan")
    if np.isfinite(f["size_range_m"]) and np.isfinite(f["range_m"]) and f["size_range_m"] > 0:
        f["range_rel"] = abs(f["range_m"] - f["size_range_m"]) / f["size_range_m"]
    else:
        f["range_rel"] = float("nan")

    # ---- the two image statistics ----------------------------------------
    f["ring_fill"] = float("nan")
    f["red_ring"] = float("nan")
    f["red_hole"] = float("nan")
    uv8 = getattr(gc, "uv8", None)
    outer = inner = None
    if uv8 is not None:
        uv8 = np.asarray(uv8, float)
        if uv8.shape == (8, 2):
            if np.all(np.isfinite(uv8[4:])):
                outer = uv8[4:]
            if np.all(np.isfinite(uv8[:4])):
                inner = uv8[:4]
    if outer is not None and inner is None:
        inner = _shrink_quad(outer, _CONCENTRIC_K)      # D-14
    if outer is None and inner is not None:
        outer = _shrink_quad(inner, 1.0 / _CONCENTRIC_K)

    if outer is not None:
        ao = _quad_area(outer)
        ai = _quad_area(inner) or 0.0
        if ao is not None and ao - ai > 1.0 and np.isfinite(area):
            f["ring_fill"] = area / (ao - ai)
        if img_bgr is not None:
            if dom is None:
                dom = red_dominance_f32(img_bgr)
            h, w = dom.shape[:2]
            mo = np.zeros((h, w), np.uint8)
            cv2.fillConvexPoly(mo, np.round(outer).astype(np.int32), 1)
            mi = np.zeros((h, w), np.uint8)
            if inner is not None:
                cv2.fillConvexPoly(mi, np.round(inner).astype(np.int32), 1)
            ring = (mo > 0) & (mi == 0)
            hole = mi > 0
            if int(ring.sum()) >= cfg.red_sample_min_px:
                f["red_ring"] = float(dom[ring].mean())
            if int(hole.sum()) >= cfg.red_sample_min_px:
                f["red_hole"] = float(dom[hole].mean())
    f["red_margin"] = f["red_ring"] - f["red_hole"]
    return f


_K_CACHE = [False, None]


def _default_K():
    """The drone's own K, imported lazily and at most once (D-33/D-34: the
    calibration binds at import time from AIGP_DRONE). None when unavailable --
    the range-consistency tests then simply do not fire."""
    if not _K_CACHE[0]:
        _K_CACHE[0] = True
        try:
            import camera_model as _cm
            _K_CACHE[1] = _cm.CAMERA_MATRIX
        except Exception:
            _K_CACHE[1] = None
    return _K_CACHE[1]


# ==========================================================================
# the law
# ==========================================================================

def _pose_impossible(f, cfg):
    """The ONLY thing that takes a resolved opening away (physics, not policy).

    A pose that does not even close on its own corners is not evidence of
    anything, so a bad fit cannot revoke a gate: the test needs `reproj` within
    `pose_credible_reproj_px` before it is allowed to speak.
    """
    if not f["has_pose"]:
        return None
    if np.isfinite(f["reproj_px"]) and f["reproj_px"] > cfg.pose_credible_reproj_px:
        return None
    r = f["range_m"]
    if np.isfinite(r):
        if r < cfg.min_range_m:
            return "range_impossible:%.2fm<%.2f" % (r, cfg.min_range_m)
        if r > cfg.max_range_m:
            return "range_impossible:%.0fm>%.0f" % (r, cfg.max_range_m)
    if cfg.require_facing and np.isfinite(f["facing"]) and f["facing"] < 0:
        return "facing_away"
    return None


def _airframe(f, cfg):
    """The drone's own red canopy: a huge hole-less blob on the bottom border."""
    if f["has_hole"]:
        return False
    if not f["touches_bottom"]:
        return False
    return np.isfinite(f["area_px"]) and f["area_px"] >= cfg.airframe_min_area_px


def _score(f, cfg):
    """0..1 gate-likeness from positive evidence only. Never reads a corner
    count. Weights are a flat partition of 1.0 over six independent signs."""
    s = 0.0
    got = []
    if f["opening_ok"] is True:
        s += 0.30
        got.append("opening")
    if f["has_hole"] and cfg.hole_frac_good_lo <= f["hole_frac"] <= cfg.hole_frac_good_hi:
        s += 0.15
        got.append("hole_size")
    rh, rr, rm = f["red_hole"], f["red_ring"], f["red_margin"]
    if np.isfinite(rm) and rm >= cfg.red_margin_gate and rr >= cfg.red_ring_min:
        s += 0.20
        got.append("red_ring_dark_hole")
    elif np.isfinite(rh) and rh >= cfg.red_hole_junk:
        s -= 0.20
        got.append("red_inside_hole")
    if np.isfinite(f["ring_fill"]) and cfg.ring_fill_lo <= f["ring_fill"] <= cfg.ring_fill_hi:
        s += 0.15
        got.append("ring_fill")
    if f["has_pose"] and np.isfinite(f["reproj_px"]) \
            and f["reproj_px"] <= cfg.reproj_trusted_px and f["n_pts"] >= cfg.n_pts_trusted:
        s += 0.10
        got.append("pose")
    if np.isfinite(f["range_rel"]) and f["range_rel"] <= cfg.range_rel_gate:
        s += 0.10
        got.append("range_agrees")
    if np.isfinite(f["aspect"]) and f["aspect"] > cfg.aspect_evidence and not f["has_hole"]:
        s -= 0.10
        got.append("thin_no_hole")
    return float(min(1.0, max(0.0, s))), got


def judge(gc, img_bgr=None, K=None, cfg=None, _dom=None, _frame_ctx=None):
    """One `GateCorners` -> `Verdict`.

    `img_bgr` buys the two red-dominance statistics (the strongest single
    discriminator measured); without it the red tests neither accept nor
    reject and more detections land on 'uncertain'. `K` buys the
    range-vs-apparent-size test; it falls back to the drone's own calibration.
    """
    cfg = cfg or VerdictConfig()
    f = features(gc, img_bgr, K, cfg, dom=_dom)
    reasons = []

    # ---------------------------------------------------------------- rejects
    # Order matters only in that everything here is either impossible for a
    # detection with a resolved opening, or physics.
    bad = _pose_impossible(f, cfg)
    if bad is not None:
        return Verdict(REJECT, 0.0, [bad])

    if np.isfinite(f["est_side_px"]) and f["est_side_px"] < cfg.min_est_side_px:
        return Verdict(REJECT, 0.0, ["sliver:est_side=%.0fpx<%.0f"
                                     % (f["est_side_px"], cfg.min_est_side_px)])

    if _airframe(f, cfg):
        return Verdict(REJECT, 0.0, ["airframe:bottom_border+no_hole+area=%.0f" % f["area_px"]])

    if not f["has_hole"] and not f["clipped"]:
        why = []
        hard = []                    # every sign EXCEPT the aspect one
        if np.isfinite(f["red_hole"]) and f["red_hole"] >= cfg.red_hole_junk:
            hard.append("solid_red:red_hole=%.0f>=%.0f" % (f["red_hole"], cfg.red_hole_junk))
        if np.isfinite(f["red_ring"]) and f["red_ring"] < cfg.red_ring_min:
            hard.append("ring_not_red:%.0f<%.0f" % (f["red_ring"], cfg.red_ring_min))
        if np.isfinite(f["reproj_px"]) and f["reproj_px"] > cfg.reproj_reject_px:
            hard.append("no_hole_reproj=%.1fpx>%.1f" % (f["reproj_px"], cfg.reproj_reject_px))
        if np.isfinite(f["range_rel"]) and f["range_rel"] > cfg.range_rel_reject:
            hard.append("no_hole_range_disagree=%.0f%%" % (100.0 * f["range_rel"]))
        thin = (np.isfinite(f["aspect"]) and f["aspect"] > cfg.aspect_no_hole)
        why = list(hard)
        if thin:
            why.append("no_hole_aspect=%.2f>%.2f" % (f["aspect"], cfg.aspect_no_hole))
        if why:
            s, _ = _score(f, cfg)
            # ... unless the ring IS red and its middle is NOT. An edge-on gate
            # whose opening the segmenter could not cut (0044/2606, /2634,
            # /2708: aspect 3.2-3.5, no hole, but red_ring - red_hole = +54..
            # +61) is still a gate, and NOTHING here may delete one. Every
            # hole-less junk blob measured scored a NEGATIVE margin, so this
            # exemption costs nothing; the detection is merely not confirmed.
            if np.isfinite(f["red_margin"]) and f["red_margin"] >= cfg.red_margin_gate:
                return Verdict(UNCERTAIN, s,
                               ["no_hole", "but_red_ring_dark_middle:margin=%.0f"
                                % f["red_margin"]] + why)
            # ... and the same for a big red thing in open frame: that is two
            # gates the segmenter did not split, not a sign (0044/3250).
            if (np.isfinite(f["area_px"]) and f["area_px"] >= cfg.big_no_hole_uncertain_area_px
                    and np.isfinite(f["red_ring"]) and f["red_ring"] >= cfg.red_ring_min):
                return Verdict(UNCERTAIN, s,
                               ["no_hole", "but_big_and_red:area=%.0f" % f["area_px"]] + why)
            # ... and when SHAPE is the only complaint. A far gate seen edge-on
            # is thin, and the consumer publishes anything that is not
            # 'reject', so a red-ringed blob whose middle is not red, whose fit
            # closes and whose range matches its size keeps the benefit of the
            # doubt (0044/4670 #2: aspect 4.02, red_ring 33, red_hole -1).
            # 'reject' is kept the moment aspect is joined by any other sign.
            if (not hard and thin
                    and np.isfinite(f["red_ring"]) and f["red_ring"] >= cfg.red_ring_min):
                return Verdict(UNCERTAIN, s,
                               ["no_hole", "but_shape_is_the_only_complaint"] + why)
            return Verdict(REJECT, s, ["no_hole"] + why)

    score, got = _score(f, cfg)

    # ---------------------------------------------------------------- accepts
    # 1. a resolved opening is proof.
    if f["opening_ok"] is True:
        if np.isfinite(f["red_hole"]) and f["red_hole"] >= cfg.red_hole_junk:
            return Verdict(UNCERTAIN, score, ["opening_ok", "but_red_inside_hole=%.0f" % f["red_hole"]])
        if np.isfinite(f["aspect"]) and f["aspect"] > cfg.aspect_with_hole_max:
            return Verdict(UNCERTAIN, score,
                           ["opening_ok", "but_sliver_aspect=%.1f>%.1f"
                            % (f["aspect"], cfg.aspect_with_hole_max)])
        if not (cfg.hole_frac_lo <= f["hole_frac"] <= cfg.hole_frac_hi):
            return Verdict(UNCERTAIN, score,
                           ["opening_ok", "but_hole_frac=%.2f outside [%.2f,%.2f]"
                            % (f["hole_frac"], cfg.hole_frac_lo, cfg.hole_frac_hi)])
        # ... and only for an UNCLIPPED blob: a near gate running off the
        # border fits its outer square on points that are not there, so its
        # ring_fill is meaningless (measured 3.5 and 470 on two label-matched
        # near gates). The flare that motivated this test was unclipped.
        if (not f["clipped"]
                and np.isfinite(f["ring_fill"]) and f["ring_fill"] > cfg.ring_fill_absurd
                and np.isfinite(f["range_rel"]) and f["range_rel"] > cfg.range_rel_absurd):
            return Verdict(UNCERTAIN, score,
                           ["opening_ok", "but_geometry_inconsistent:ring_fill=%.2f,range_disagree=%.0f%%"
                            % (f["ring_fill"], 100.0 * f["range_rel"])])
        return Verdict(GATE, max(score, cfg.score_gate), ["opening_ok"] + got)

    # 2. a trusted pose that agrees with the apparent size is proof -- this is
    #    the far gate whose opening was never resolvable.
    if (f["has_pose"] and np.isfinite(f["reproj_px"]) and f["reproj_px"] <= cfg.reproj_trusted_px
            and f["n_pts"] >= cfg.n_pts_trusted
            and np.isfinite(f["range_rel"]) and f["range_rel"] <= cfg.range_rel_gate
            and not (np.isfinite(f["red_hole"]) and f["red_hole"] > cfg.red_hole_max)
            and not (np.isfinite(f["red_ring"]) and f["red_ring"] < cfg.red_ring_min)
            # with no frame there are no red statistics, and range-vs-size is
            # close to tautological (both come off the same quad), so the rule
            # then needs the hole to carry it alone.
            and (f["has_hole"] or np.isfinite(f["red_ring"]))
            and np.isfinite(f["aspect"]) and f["aspect"] <= cfg.aspect_evidence):
        return Verdict(GATE, max(score, cfg.score_gate),
                       ["pose_trusted_and_size_agrees:reproj=%.1fpx,n=%d,disagree=%.0f%%"
                        % (f["reproj_px"], f["n_pts"], 100.0 * f["range_rel"])] + got)

    # 3. a big clipped blob with corners is a near gate cut by the border.
    if (f["clipped"] and np.isfinite(f["area_px"])
            and f["area_px"] >= cfg.clipped_gate_min_area_px
            and _n_finite_corners(gc) >= cfg.clipped_gate_min_corners
            # no red-hole veto here: when the gate fills the frame (0044/3460,
            # /3673, both LABEL-MATCHED) the derived inner square lands on the
            # panel and reads +106/+139. The airframe -- the one big red thing
            # that is not a gate -- is already gone, by the bottom-border rule
            # above. Only the ring's own redness still has to hold.
            and not (np.isfinite(f["red_ring"]) and f["red_ring"] < cfg.red_ring_min)):
        return Verdict(GATE, max(score, cfg.score_gate),
                       ["clipped_near_gate:area=%.0f" % f["area_px"]] + got)

    # ----------------------------------------------------------- the residue
    if score >= cfg.score_gate:
        return Verdict(GATE, score, ["evidence"] + got)
    if score <= cfg.score_reject:
        # A blob big enough to be a near gate and cut by the border is the one
        # case where NO evidence is expected: at 0044/948 and /993 a split
        # piece of the near gate carries one corner and no pose, and at
        # 0044/3460 and /3673 the gate fills the frame, so the derived inner
        # square lands on the panel and the red statistics invert. Absence of
        # evidence there is not evidence of junk.
        if not (f["clipped"] and np.isfinite(f["area_px"])
                and f["area_px"] >= cfg.clipped_gate_min_area_px):
            return Verdict(REJECT, score, ["no_evidence"] + got)
        return Verdict(UNCERTAIN, score, ["big_clipped_no_evidence"] + got)
    return Verdict(UNCERTAIN, score, ["weak_evidence"] + got)


def _n_finite_corners(gc):
    """Corners present. Used ONCE, as "this blob produced corners at all" for
    the clipped-near-gate rule -- never as gate-likeness (see the docstring)."""
    uv8 = getattr(gc, "uv8", None)
    if uv8 is None:
        return 0
    uv8 = np.asarray(uv8, float)
    if uv8.ndim != 2 or uv8.shape[1] != 2:
        return 0
    return int(np.all(np.isfinite(uv8), axis=1).sum())


def judge_all(gcs, img_bgr=None, K=None, cfg=None):
    """Every detection in ONE frame, with the frame-level context `judge`
    cannot see: the drone's own airframe is the LARGEST hole-less blob welded
    to the bottom border, so a smaller one is not excused by being second."""
    cfg = cfg or VerdictConfig()
    gcs = list(gcs or [])
    dom = red_dominance_f32(img_bgr) if img_bgr is not None else None

    out = [judge(g, img_bgr, K, cfg, _dom=dom) for g in gcs]

    # frame context: name the airframe explicitly (it is already rejected by
    # `judge`; this only adds the certainty that it is THE airframe, and lets a
    # consumer find it).
    best_i, best_a = -1, -1.0
    for i, g in enumerate(gcs):
        f = features(g, None, K, cfg)
        if _airframe(f, cfg) and f["area_px"] > best_a:
            best_i, best_a = i, f["area_px"]
    if best_i >= 0 and "airframe:" in " ".join(out[best_i].reasons):
        out[best_i].reasons.append("largest_bottom_blob_in_frame")
    return out
