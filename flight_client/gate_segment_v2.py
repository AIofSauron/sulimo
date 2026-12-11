"""Corner-centric gate segmentation: one BGR frame -> every labelable gate in it.

WHY THIS EXISTS. `gate_detector`'s cascade (HSV/red-dominance mask -> contours
-> quad -> solvePnP) loses gate corners for POLICY reasons, not for want of
signal. Measured on session 0044 against the human-verified labels, the mask
carried 65-96 % of the gate ring on every single miss, and the misses split:

  * 59 % CLIPPED. The blob's bbox touches a frame edge within
    `gate_detector._BORDER_MARGIN_PX` (2), so the quad path is skipped
    outright and the gate is dropped -- although the near gate of almost every
    keyframe runs off an edge and its opening is fully in frame.
  * 31 % MERGED. Two red things of the same red are one connected component:
    a gate plus the orange crowd barrier, a second gate standing partly behind
    the first, a gate seen through another gate's opening, a gate beside a
    light bar. The convex hull of that component is not a square, so the quad
    fit fails and BOTH gates are lost.
  * 11 % ASPECT. `_plausible_gate_blob`'s `max_aspect` of 3.0 killed an
    edge-on gate measured at 3.11.

So this module replaces the SELECTION POLICY, not the segmentation law. It
keeps the shipping mask as its strong core, keeps every candidate instead of
returning on the first one that poses, splits merged components among their
openings, band-limits the junk welded onto a gate, and hands each candidate out
with the boundary points a downstream corner refiner needs plus a `trace` of
every decision that was taken about it. Nothing here deletes a candidate for
failing the opening test: a far gate whose opening is not resolved is still a
gate (measured on 0078: 8,453 of 12,010 gates in the 20-70 px band fail the
opening test), and `opening_ok=None` says "unresolvable", not "absent".

WHAT IS PORTED, AND FROM WHERE. `flight_client/` is what the Jetson runs, so
nothing under `tools/learned` may be imported from here; the code below is
ported and the origin is cited at each function:

  * `hysteresis_mask`            <- tools/learned/label/multigate_seeder.py:461
  * `hole_is_opening` (halo)     <- tools/learned/label/multigate_seeder.py:950
  * `classify_holes` (big+centred) <- .../multigate_seeder.py:1028, D-76
  * `cut_openings`               <- .../multigate_seeder.py:1120
  * `split_component`            <- .../multigate_seeder.py:1183, D-81a
  * `_hull_extreme_quad`         <- .../multigate_seeder.py:530
  * `_centre_off_frac`, `_holes_of`, `_fill`, `side_ratio` <- same file

`gate_detector` IS imported (it is flight code) for the shipping mask
`_red_gate_mask`, the polygon fit `quad_corners_from_contour`, and the gate
geometry constants. The import is LAZY (D-33/D-34): `gate_detector` binds
FX/CX/DIST_COEFFS at import time from `AIGP_DRONE`/`DET_CALIB_JSON`, so it must
not be pulled in before the caller has named the drone.

THIS MODULE IS OPT-IN. Nothing in the flight path calls it yet; the defaults of
`gate_detector` are untouched until this path is measured against the same
labels.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

_GD = None


def _detector():
    """`gate_detector`, imported on first use (D-33/D-34: it binds calibration
    at import time from AIGP_DRONE / DET_CALIB_JSON, so the import must happen
    after the caller has named the drone, never at module import)."""
    global _GD
    if _GD is None:
        import gate_detector as _mod
        _GD = _mod
    return _GD


# ---------------------------------------------------------------------------
# public types
# ---------------------------------------------------------------------------

@dataclass
class GateCandidate:
    """One labelable gate found in one frame.

    `outer_pts` is the product. It is the OUTER boundary of this gate's own
    ring pixels with every point that cannot be trusted removed -- points on a
    frame edge (where the outer border is a fiction, D-70/D-81b) and points on
    the seam where this gate was split off a neighbour (where the boundary is
    an artefact of the split, D-81a). `outer_all_pts` keeps everything, so a
    downstream refiner can still see where the free points stop.
    """
    cid: int
    outer_pts: np.ndarray
    outer_all_pts: np.ndarray
    hole_pts: np.ndarray | None
    bbox: tuple
    area_px: float
    hole_area_px: float
    touches: dict
    clipped: bool
    opening_ok: bool | None
    est_outer_side_px: float
    split_from: int | None
    merged_junk: bool
    mask: np.ndarray
    trace: list = field(default_factory=list)
    stacked_half: bool = False     # one of the two halves a STACKED DOUBLE GATE was
                                   # split into (native/detector_v2/gate_v2_core.hpp
                                   # SegmentConfig::stacked_pair_split). C++-decided; the
                                   # frozen Python segmenter never sets it. Read by
                                   # gate_detector._stacked_pair_demote, which refuses a
                                   # CLASSICAL pose that covers a pair v2 has split.
    nested_in: int | None = None   # cid of the candidate whose OPENING this gate is
                                   # seen through (D-79). The gates are opaque, so a
                                   # nested gate is partly occluded by the near frame
                                   # and its ring is usually incomplete; it is emitted
                                   # whole anyway and its pixels are removed from the
                                   # enclosing candidate.


@dataclass
class SegmentConfig:
    """Every threshold this module owns, with its default.

    The first block is the spec'd surface. The second block is knobs the ported
    code needs that the spec did not name; they carry the seeder's own measured
    defaults (`MULTIGATE_DEFAULTS`, multigate_seeder.py:275) so a run here can
    be diffed against a seeder run.
    """
    border_margin_px: int = 2
    min_area_px: float = 100.0
    hyst_dom_margin: int = 10
    hyst_min_r: int = 80
    hyst_chroma_min: float = 0.10
    lowfill_close_px: int = 9
    opening_min_frac: float = 0.05
    secondary_opening_min_frac: float = 0.02   # a NON-centred hole is another gate's
                                               # opening, and it is only ever a small
                                               # part of the merged blob (D-76: the left
                                               # opening at 0044/2739 is 2.6 % of it, and
                                               # the 207 px gate behind the near gate at
                                               # 0044/2411 is 3.3 %); it is admitted on
                                               # the halo test, not on its size
    opening_centre_tol: float = 0.15
    opening_resolvable_side_px: float = 70.0
    concentric_k: float = 1.4986 / 2.69875          # 0.5552941, D-14
    band_tol: float = 0.25
    signage_aspect_no_hole: float = 2.5   # MEASURED, not guessed: the washed-out oblique
                                          # gate at 0044/2527-2588 (gate 6, merged with the
                                          # light pole beside it) runs at aspect 1.81-2.04
                                          # with no resolvable opening, and the 1.8 this
                                          # started at deleted it on all 62 frames -- 73 of
                                          # the 73 segmentation misses in the triage sample.
                                          # A solid venue arrow measures 2.95.
    signage_min_solidity: float = 0.65    # ... and an aspect kill needs a SECOND witness,
                                          # because aspect alone cannot tell an oblique gate
                                          # from a banner. A gate whose opening the mask did
                                          # not close is still a RING: its contour snakes
                                          # around the opening, so area/convex-hull-area is
                                          # 0.48-0.62 on those frames, against 1.00 for a
                                          # solid bar. Only a blob that is BOTH long and
                                          # convex is signage.
    max_aspect_with_hole: float = 8.0

    # --- ported knobs the spec left unnamed (seeder MULTIGATE_DEFAULTS) ---
    hyst_low_fill: float = 0.6        # strong-pixel fraction below which a component is closed
    min_aspect: float = 0.25          # a hole quad thinner than this is printing, never an opening
    opening_annulus_min_fill: float = 0.5
    opening_halo_max_red: float = 0.5
    opening_halo_start: float = 0.10
    opening_halo_width: float = 0.15
    # --- a gate seen THROUGH another gate's opening (D-79) ---
    # Such a gate's opening is a hole of the ENCLOSING component, and the halo
    # test refuses it: the halo at 1.10-1.25 of its predicted border lands on
    # the near gate's ring, so "background on half the sides" is never true
    # (measured 0044/1212-1224: halo 0.70-0.78, against 0.64 at 1208 where it
    # just passed). What IS true of a nested gate and false of printing is that
    # there is a BACKGROUND GAP between its outer border and whatever surrounds
    # it -- the near gate's opening showing through. Measured red fraction in
    # the band below: nested 0.54-0.63, printing on the panel 0.89-0.98.
    nested_gap_start: float = 1.15     # band outside the predicted outer square,
    nested_gap_end: float = 1.45       # ... as multiples of its half-size
    nested_gap_max_red: float = 0.78   # a nested ring shows background here
    clipped_centre_tol_mult: float = 2.0   # centring test is this much looser on a clipped ring
    junk_keep_dilate_frac: float = 0.08    # merged-junk: keep pixels inside the predicted
                                           # square grown by this fraction of its side
    junk_min_excess_px: float = 8.0        # ... and only band-limit when the overhang also
                                           # clears this in absolute pixels (a 25 px far gate
                                           # overhangs its own prediction by 2-4 px of
                                           # quantisation and is not "merged")


# ---------------------------------------------------------------------------
# mask (ported: multigate_seeder.hysteresis_mask, :461 -- D-81c)
# ---------------------------------------------------------------------------

def hysteresis_mask(strong, img_bgr, cfg):
    """Grow the shipping mask into a weaker red test by connectivity (D-81c).

    Ported from tools/learned/label/multigate_seeder.py:461. An oblique panel
    in shadow (0044/2739's right gate, 60 deg off axis) measures R - max(G,B)
    at a median of 24-29 with chromaticity 0.2-0.25 over its top bar: half its
    pixels fail the detector's `dom >= 30 and dom >= 0.35 R` and the ring comes
    apart into fragments no quad fits. So the panel is FOUND by the strong test
    and COMPLETED by the weak one: every 8-connected component of the weak mask
    containing at least one strong pixel is kept whole, every component with
    none is dropped. Weak-only material never seeds anything, which is what
    lets the weak test be this permissive -- the hall's warm concrete and the
    far wall measure dom p95 of +1 and -19 on the same frame.

    LOW-FILL CLOSE. A component owing more than `1 - hyst_low_fill` of its
    pixels to the weak test is a shadowed or washed panel still pocked with
    sub-threshold specks; that component alone gets a `lowfill_close_px` close,
    applied to its own pixels so it cannot heal the printing on a neighbouring
    well-lit gate (D-76: a kernel wide enough to close a wordmark is wider than
    a far gate's opening; 9 px heals neither).

    HOTPATH. The seeder computes the weak test in numpy over int16 and float32
    (three 2 MP temporaries and a float multiply, 18.4 ms at 1080p on the
    laptop). The same three-part rule in saturating uint8 with `cv2.compare` is
    10.2 ms and gives a bit-identical mask on the measured frames: the
    chromaticity test `dom >= c R` is taken as the integer `100 dom >= round(100 c) R`
    in int16, and the saturation of `cv2.subtract` at 0 is harmless because a
    pixel with dom <= 0 fails `dom >= hyst_dom_margin` in any case.
    """
    b, g, r = cv2.split(img_bgr)
    dom8 = cv2.subtract(r, cv2.max(g, b))
    weak = cv2.bitwise_and(
        cv2.compare(dom8, int(cfg.hyst_dom_margin) - 1, cv2.CMP_GT),
        cv2.compare(r, int(cfg.hyst_min_r) - 1, cv2.CMP_GT))
    num = int(round(100.0 * float(cfg.hyst_chroma_min)))
    weak = cv2.bitwise_and(weak, cv2.compare(
        cv2.addWeighted(dom8, 100.0, r, -float(num), 0.0, dtype=cv2.CV_16S),
        0, cv2.CMP_GE))
    weak = cv2.bitwise_or(weak, strong)
    weak = cv2.morphologyEx(weak, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(weak, 8)
    if n <= 1:
        return strong
    strong_on = strong > 0
    keep = np.zeros(n, dtype=bool)
    keep[np.unique(lab[strong_on])] = True
    keep[0] = False
    drop = np.nonzero(~keep)[0]
    drop = drop[drop != 0]
    if len(drop) <= 64:
        # HOTPATH. `keep[lab]` over a 2 MP int32 label image costs 10 ms;
        # weak-only components are few and small (they are the ones with no
        # strong pixel at all), so they are erased inside their own bounding
        # rectangles instead, which costs their area, not the frame's.
        out = weak.copy()
        for i in drop:
            x, y = int(st[i, cv2.CC_STAT_LEFT]), int(st[i, cv2.CC_STAT_TOP])
            w, h = int(st[i, cv2.CC_STAT_WIDTH]), int(st[i, cv2.CC_STAT_HEIGHT])
            roi = out[y:y + h, x:x + w]
            roi[lab[y:y + h, x:x + w] == i] = 0
    else:
        out = np.where(keep[lab], np.uint8(255), np.uint8(0))
    k = int(cfg.lowfill_close_px)
    if k >= 3:
        n_strong = np.bincount(lab[strong_on], minlength=n)
        ker = np.ones((k, k), np.uint8)
        h_img, w_img = strong.shape
        for i in range(1, n):
            if not keep[i]:
                continue
            area = int(st[i, cv2.CC_STAT_AREA])
            if area < float(cfg.min_area_px) or n_strong[i] >= float(cfg.hyst_low_fill) * area:
                continue
            x, y = int(st[i, cv2.CC_STAT_LEFT]), int(st[i, cv2.CC_STAT_TOP])
            w, h = int(st[i, cv2.CC_STAT_WIDTH]), int(st[i, cv2.CC_STAT_HEIGHT])
            x0, y0 = max(x - k, 0), max(y - k, 0)
            x1, y1 = min(x + w + k, w_img), min(y + h + k, h_img)
            own = (lab[y0:y1, x0:x1] == i).astype(np.uint8) * 255
            closed = cv2.morphologyEx(own, cv2.MORPH_CLOSE, ker)
            np.bitwise_or(out[y0:y1, x0:x1], closed, out=out[y0:y1, x0:x1])
    return out


# ---------------------------------------------------------------------------
# small geometry helpers (ported from multigate_seeder.py)
# ---------------------------------------------------------------------------

def _hull_extreme_quad(hull):
    """The 4 extreme points of a convex hull (multigate_seeder.py:530).

    The fallback when `approxPolyDP` will not reduce a contour to 4 vertices.
    Same sum/difference rule `gate_detector._order_quad_tl_tr_br_bl` uses to
    ORDER four points, applied here to SELECT them; None when one vertex wins
    twice, which is that function's own guard.
    """
    p = np.asarray(hull, dtype=np.float64).reshape(-1, 2)
    if len(p) < 4:
        return None
    s = p.sum(axis=1)
    d = p[:, 0] - p[:, 1]
    idx = (int(np.argmin(s)), int(np.argmax(d)), int(np.argmax(s)), int(np.argmin(d)))
    if len(set(idx)) != 4:
        return None
    return p[list(idx)]


def _fit_quad(contour):
    """Contour -> ordered (4,2) TL,TR,BR,BL quad, or None (seeder `fit_quad`, :552).

    `gate_detector.quad_corners_from_contour` first (hull, approxPolyDP over the
    widening epsilon ladder, convexity, ordering); the hull's four extreme
    points when that declines. The detector has no such fallback because a blob
    it cannot fit is a blob it declines to FLY on; here a rounded ring is still
    worth a prediction, and everything downstream re-measures the corners.
    """
    q = _detector().quad_corners_from_contour(contour, min_area=0.0)
    if q is not None:
        return np.asarray(q, dtype=np.float64).reshape(4, 2)
    return _hull_extreme_quad(cv2.convexHull(contour).reshape(-1, 2))


def _side_ratio(quad):
    """min/max of the four side lengths of a quad (seeder `side_ratio`, :792)."""
    p = np.asarray(quad, dtype=np.float64).reshape(4, 2)
    s = np.hypot(*(np.roll(p, -1, axis=0) - p).T)
    hi = float(s.max())
    return float(s.min()) / hi if hi > 0 else 0.0


def _mean_side(quad):
    p = np.asarray(quad, dtype=np.float64).reshape(-1, 2)
    return float(np.hypot(*(np.roll(p, -1, axis=0) - p).T).mean())


def _centre_off_frac(hole_rect, ring_rect):
    """(|dx|, |dy|) between two bbox centres as a fraction of the ring bbox
    (multigate_seeder.py:898)."""
    hx, hy, hw, hh = hole_rect
    rx, ry, rw, rh = ring_rect
    return (abs((hx + hw / 2.0) - (rx + rw / 2.0)) / max(float(rw), 1.0),
            abs((hy + hh / 2.0) - (ry + rh / 2.0)) / max(float(rh), 1.0))


def _holes_of(contours, hierarchy, i):
    """(area, index) of every child contour of external contour i, largest first
    (multigate_seeder.py:914)."""
    out = []
    j = hierarchy[i][2]
    while j != -1:
        out.append((float(cv2.contourArea(contours[j])), j))
        j = hierarchy[j][0]
    out.sort(key=lambda t: -t[0])
    return out


def _fill(shape, poly, origin):
    """uint8 canvas of `shape` with `poly` (N,2 image coords) filled, offset by
    `origin` (multigate_seeder.py:942)."""
    out = np.zeros(shape, np.uint8)
    p = (np.asarray(poly, dtype=np.float64).reshape(-1, 2)
         - np.asarray(origin, dtype=np.float64))
    cv2.fillPoly(out, [p.round().astype(np.int32).reshape(-1, 1, 2)], 255)
    return out


def _free_flags(pts, img_w, img_h, margin):
    """Boolean mask: points far enough from EVERY frame edge to be real border."""
    x = pts[:, 0]
    y = pts[:, 1]
    return ((x > margin) & (y > margin)
            & (x < img_w - 1 - margin) & (y < img_h - 1 - margin))


def _dist_to_quad_perimeter(pts, quad):
    """Distance from each point to the closed polyline through `quad` (vectorised).

    Used to band-limit a merged component's outer boundary to the part of it
    that lies on the gate's predicted outer square; `cv2.pointPolygonTest` in a
    Python loop over a CHAIN_APPROX_NONE contour costs more than the rest of
    the frame put together.
    """
    p = np.asarray(pts, dtype=np.float64).reshape(-1, 1, 2)
    q = np.asarray(quad, dtype=np.float64).reshape(-1, 2)
    a = q[None, :, :]
    b = np.roll(q, -1, axis=0)[None, :, :]
    ab = b - a
    denom = (ab * ab).sum(axis=2)
    denom[denom == 0] = 1.0
    t = np.clip(((p - a) * ab).sum(axis=2) / denom, 0.0, 1.0)
    proj = a + t[:, :, None] * ab
    return np.sqrt(((p - proj) ** 2).sum(axis=2)).min(axis=1)


# ---------------------------------------------------------------------------
# openings (ported: multigate_seeder.hole_is_opening :950 / classify_holes :1028)
# ---------------------------------------------------------------------------

def _hole_is_opening(hole_contour, mask, cfg):
    """Is this hole a gate's OPENING, or printing on a panel? (fill, halo, ok).

    Ported from multigate_seeder.py:950. The two are told apart by what
    SURROUNDS them, not by size: at 0044/2739 the left gate's opening is 2.6 %
    of the merged blob and the foreground gate's two checker columns, merged
    into strips by the 5x5 close, are 2.4 % and 2.1 %. An opening is a hole
    with a ring of red around it AND nothing red just outside that ring;
    printing has panel on both sides of where its "ring" would end. So the
    hole's quad is scaled by 1/k about its centroid (D-14's concentric model,
    2D, good enough for a test with 50 % margins) to predict the border, and
    two fractions are read off the mask: the red fill of the annulus between
    hole and predicted border, and the red fraction of a thin halo just
    outside it, read SIDE BY SIDE -- a gate that TOUCHES another has the
    neighbour's panel in the halo on one side and background on the others,
    while printing sits in panel on every side.
    """
    q = _fit_quad(hole_contour)
    if q is None:
        x, y, w, h = cv2.boundingRect(hole_contour)
        q = np.array([[x, y], [x + w - 1, y], [x + w - 1, y + h - 1], [x, y + h - 1]],
                     dtype=np.float64)
    if _side_ratio(q) < float(cfg.min_aspect):
        return 0.0, 1.0, False
    c = q.mean(axis=0)
    outer = c + (q - c) / float(cfg.concentric_k)
    s0 = 1.0 + float(cfg.opening_halo_start)
    halo_in = c + (outer - c) * s0
    halo_out = c + (outer - c) * (s0 + float(cfg.opening_halo_width))
    h_img, w_img = mask.shape[:2]
    x0 = int(max(np.floor(halo_out[:, 0].min()), 0))
    y0 = int(max(np.floor(halo_out[:, 1].min()), 0))
    x1 = int(min(np.ceil(halo_out[:, 0].max()) + 1, w_img))
    y1 = int(min(np.ceil(halo_out[:, 1].max()) + 1, h_img))
    if x1 - x0 < 2 or y1 - y0 < 2:
        return 0.0, 1.0, False
    shape, org = (y1 - y0, x1 - x0), (x0, y0)
    annulus = cv2.bitwise_and(_fill(shape, outer, org), cv2.bitwise_not(_fill(shape, q, org)))
    red = mask[y0:y1, x0:x1] > 0
    n_a = int(np.count_nonzero(annulus))
    if n_a < 16:
        return 0.0, 1.0, False
    fill = float(np.count_nonzero(red & (annulus > 0))) / n_a
    sides = []
    for e in range(4):
        band = np.array([halo_in[e], halo_in[(e + 1) % 4], halo_out[(e + 1) % 4], halo_out[e]])
        m = _fill(shape, band, org) > 0
        n = int(np.count_nonzero(m))
        if n < 16:
            continue
        sides.append(float(np.count_nonzero(red & m)) / n)
    if not sides:
        return fill, 1.0, False
    free = sum(1 for r in sides if r <= float(cfg.opening_halo_max_red))
    ok = (fill >= float(cfg.opening_annulus_min_fill)
          and free >= max(1, int(math.ceil(0.5 * len(sides)))))
    return fill, float(np.mean(sides)), ok


def _nested_gap_red(hole_contour, mask, cfg):
    """Red fraction in the band just OUTSIDE this hole's predicted outer square.

    The test that finds a gate seen through another gate's opening (D-79), and
    the only one that works here. Such a gate's opening is a hole of the
    ENCLOSING component, and `_hole_is_opening`'s halo test refuses it: the
    halo at 1.10-1.25 of the predicted border lands on the near gate's own
    ring, so "background on at least half the sides" is never true (0044/1212-
    1224: halo 0.70-0.78, against 0.64 at 1208 where it scraped through, which
    is why the far gate appeared and vanished frame to frame).

    What IS true of a nested gate and false of printing is a BACKGROUND GAP:
    between the far gate's outer border and the near gate's ring lies the near
    opening, showing the hall. Printing sits on panel, with panel on both sides
    of where its "border" would be. Measured over 0044/1208-1224:

        nested gate   0.54, 0.57, 0.63, 0.59, 0.61
        printing      0.89, 0.89, 0.93, 0.98

    so `nested_gap_max_red` 0.78 has ~24 % margin either way. NOTHING here
    requires the nested ring to be closed or to own a complete hole: the gates
    are OPAQUE, so a gate seen through an opening is partly occluded by the
    near frame and shows a partial ring. The band is read over whatever part of
    it is in the image.
    """
    q = _fit_quad(hole_contour)
    if q is None:
        x, y, w, h = cv2.boundingRect(hole_contour)
        q = np.array([[x, y], [x + w - 1, y], [x + w - 1, y + h - 1], [x, y + h - 1]],
                     dtype=np.float64)
    c = q.mean(axis=0)
    outer = c + (q - c) / float(cfg.concentric_k)
    lo = c + (outer - c) * float(cfg.nested_gap_start)
    hi = c + (outer - c) * float(cfg.nested_gap_end)
    h_img, w_img = mask.shape[:2]
    x0 = int(max(np.floor(hi[:, 0].min()), 0))
    y0 = int(max(np.floor(hi[:, 1].min()), 0))
    x1 = int(min(np.ceil(hi[:, 0].max()) + 1, w_img))
    y1 = int(min(np.ceil(hi[:, 1].max()) + 1, h_img))
    if x1 - x0 < 2 or y1 - y0 < 2:
        return 1.0
    shape, org = (y1 - y0, x1 - x0), (x0, y0)
    band = cv2.bitwise_and(_fill(shape, hi, org), cv2.bitwise_not(_fill(shape, lo, org)))
    n = int(np.count_nonzero(band))
    if n < 32:
        return 1.0
    return float(np.count_nonzero((mask[y0:y1, x0:x1] > 0) & (band > 0))) / n


def _rect_strictly_inside(inner, outer, margin=1):
    """Is xywh `inner` inside xywh `outer` by at least `margin` on every side?"""
    ix, iy, iw, ih = inner
    ox, oy, ow, oh = outer
    return (ix - ox >= margin and iy - oy >= margin
            and (ox + ow) - (ix + iw) >= margin and (oy + oh) - (iy + ih) >= margin)


def _classify_holes(contours, holes, rect, mask, filled, cfg, clipped):
    """Every hole of one component that is an OPENING (D-76), largest first.

    Ported from multigate_seeder.classify_holes:1028. The primary rule is BIG
    AND CENTRED: at least `opening_min_frac` of the ring's FILLED area (the area
    the external contour encloses, holes included) with its bbox centre within
    `opening_centre_tol` of the ring bbox from the ring bbox centre. Measured at
    0078/1129 the opening is 23.1 % of the filled area and off centre by
    (0.003, 0.002); the largest piece of printing is 2.3 % and off by
    (0.333, 0.393); a SECOND GATE's opening seen through the first is off by
    (0.207, 0.159). So the centring test separates the opening of THIS gate
    from a neighbour's, and the area test separates both from the wordmark.

    A hole that is NOT centred is exactly the interesting case -- a gate
    behind, beside or seen through this one, merged into one component -- and
    it is put to the halo test rather than thrown away, because size cannot
    tell it from printing (2739: the left opening is 2.6 % of the merged blob,
    the checker columns 2.4 % and 2.1 %). Such a hole is only ever a SMALL
    part of the merged blob, so its floor is `secondary_opening_min_frac`, not
    `opening_min_frac`: at 0044/2411 the gate standing behind the near gate's
    left edge has an opening 3.3 % of the merged component, and the 5 % primary
    floor threw it away, leaving the two gates merged as one candidate.

    On a CLIPPED ring the centring test is loosened by
    `clipped_centre_tol_mult`: the ring bbox is only the VISIBLE part of the
    ring, so a concentric opening is genuinely off its centre.
    """
    tol = float(cfg.opening_centre_tol)
    if clipped:
        tol *= float(cfg.clipped_centre_tol_mult)
    prim_min = float(cfg.opening_min_frac) * float(filled)
    sec_min = float(cfg.secondary_opening_min_frac) * float(filled)
    out = []
    for a, j in holes:
        if a < min(prim_min, sec_min):
            continue
        hc = contours[j]
        hrect = cv2.boundingRect(hc)
        dx, dy = _centre_off_frac(hrect, rect)
        centred = a >= prim_min and max(dx, dy) <= tol
        why = "centred"
        nested = False
        if not centred:
            fill, halo, ok = _hole_is_opening(hc, mask, cfg)
            if ok:
                why = "halo fill=%.2f halo=%.2f" % (fill, halo)
            else:
                # Not printing necessarily -- the halo test cannot see a gate
                # standing BEHIND this one, seen through its opening, because
                # the near ring is what fills that gate's halo. Ask instead for
                # TWO witnesses: red around the hole (a ring, even a partial
                # one, since the near frame occludes part of it) and background
                # OUTSIDE that ring (the near opening showing the hall).
                #
                # Both are needed. `fill` alone admits printing (0044/1212
                # printing reads 0.76). `gap` alone admits a hole near the edge
                # of a panel, whose predicted border falls off the panel
                # entirely -- the synthetic wordmark on a gate's bottom bar
                # reads fill 0.00, gap 0.45 and would be called a gate.
                gap = _nested_gap_red(hc, mask, cfg)
                if (fill < float(cfg.opening_annulus_min_fill)
                        or gap > float(cfg.nested_gap_max_red)):
                    continue
                nested = True
                why = ("nested: ring fill %.2f, background gap %.2f (the halo test "
                       "refused it at %.2f -- the near gate's ring is in its halo)"
                       % (fill, gap, halo))
        out.append({"j": j, "area": float(a), "contour": hc, "rect": hrect,
                    "centred": bool(centred), "why": why, "cut": False,
                    "nested": nested})
    return out


def _cut_openings(contour, rect, filled, cfg, img_w, img_h):
    """The openings the FRAME cut out of a clipped ring that encloses no hole.

    Ported from multigate_seeder.cut_openings:1120. When the drone is at or
    inside a gate the opening runs off the image, and to `findContours` a
    region that reaches the border is not a hole at all -- the ring is a U or
    an L with no child contour, indistinguishable by that test from the landing
    pad. The frame is what closed the opening, so the frame is put back: the
    component is drawn on a canvas one pixel larger than its bbox and the pad
    row or column is painted red on every side where the bbox reaches the image
    border. An opening cut by the frame is then an enclosed hole. The pad, a
    solid blob against three borders, gains no hole from this: a concavity of
    its top edge is open to the top, which is not padded.

    Returns `[{...}]` in image coordinates (points on the pad line clamped into
    the image), largest first.
    """
    x, y, w, h = rect
    m = float(cfg.border_margin_px)
    W, H = w + 2, h + 2
    own = np.zeros((H, W), np.uint8)
    cv2.drawContours(own, [contour - np.array([[[x - 1, y - 1]]], dtype=np.int32)], -1, 255, -1)
    padded = False
    if x <= m:
        own[:, 0] = 255
        padded = True
    if y <= m:
        own[0, :] = 255
        padded = True
    if x + w >= img_w - 1 - m:
        own[:, -1] = 255
        padded = True
    if y + h >= img_h - 1 - m:
        own[-1, :] = 255
        padded = True
    if not padded:
        return []
    cs, hier = cv2.findContours(own, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hier is None:
        return []
    hier = hier[0]
    floor = float(cfg.opening_min_frac) * float(filled)
    out = []
    for i, c in enumerate(cs):
        if hier[i][3] == -1:
            continue
        a = float(cv2.contourArea(c))
        if a < floor:
            continue
        hx, hy, hw, hh = cv2.boundingRect(c)
        if not (hx <= 0 or hy <= 0 or hx + hw >= W or hy + hh >= H):
            continue
        pts = c.reshape(-1, 2).astype(np.int32) + np.array([[x - 1, y - 1]], dtype=np.int32)
        pts[:, 0] = np.clip(pts[:, 0], 0, img_w - 1)
        pts[:, 1] = np.clip(pts[:, 1], 0, img_h - 1)
        pc = pts.reshape(-1, 1, 2)
        out.append({"j": -1, "area": a, "contour": pc, "rect": cv2.boundingRect(pc),
                    "centred": False, "why": "cut_by_frame", "cut": True, "nested": False})
    out.sort(key=lambda o: -o["area"])
    return out


# ---------------------------------------------------------------------------
# split (ported: multigate_seeder.split_component :1183 -- D-81a)
# ---------------------------------------------------------------------------

def _split_component(comp, rect, openings):
    """Partition a merged component's ring pixels among its openings (D-81a).

    Ported from multigate_seeder.split_component:1183. Two touching gates of
    the same red are one connected component, and the outer quad of either
    fitted from the merged outline is wrong on the shared side -- it had handed
    0044/2739's foreground gate a corner at (162, 533), on its neighbour's
    panel, and emitted it as measured. So each pixel goes to the opening it is
    nearest in units of THAT opening's own size: distance to the opening's
    bbox, dx over the bbox width and dy over its height. In those units a
    concentric ring ends at the same distance from every opening, so the seam
    falls where the panels meet -- at 2739 the seam between the 138 px left
    opening and the 573 px foreground opening lands at x = 402, on the panels'
    common edge, where a plain Voronoi cut puts it at x = 486, 80 px into the
    foreground panel.

    `comp` is the component's own ring pixels as a bbox-local bool array.
    Returns the bbox-local int32 label image (-1 off the component).

    HOTPATH. The seeder builds `np.mgrid` and evaluates the distance over the
    whole component rectangle per opening (79 ms for 0044/2411's 658 x 691
    merged blob, more than half the frame's budget). The distance is SEPARABLE
    -- `ddx` depends only on the column and `ddy` only on the row -- so each is
    a 1-D array of the rectangle's width and height, broadcast into the hypot.
    Same numbers, one 2-D temporary per opening instead of seven.
    """
    x, y, w, h = rect
    xs = np.arange(w, dtype=np.float32)
    ys = np.arange(h, dtype=np.float32)
    best = np.full((h, w), np.inf, dtype=np.float32)
    label = np.full((h, w), -1, dtype=np.int32)
    for idx, o in enumerate(openings):
        hx, hy, hw, hh = o["rect"]
        hx, hy = hx - x, hy - y
        ddx = np.maximum(np.maximum(hx - xs, xs - (hx + hw - 1)), 0) / max(float(hw), 1.0)
        ddy = np.maximum(np.maximum(hy - ys, ys - (hy + hh - 1)), 0) / max(float(hh), 1.0)
        d = np.hypot(ddx[None, :], ddy[:, None])
        upd = d < best
        best[upd] = d[upd]
        label[upd] = idx
    label[~comp] = -1
    return label


# ---------------------------------------------------------------------------
# candidate construction
# ---------------------------------------------------------------------------

def _solidity(contour):
    """area / convex-hull area: how much of its own hull the blob fills.

    The witness that a no-opening blob is still a RING. When the mask does not
    close a gate's opening -- a washed-out oblique panel, a ring broken by the
    blue targeting beam -- `findContours` returns no child hole and the
    external contour snakes AROUND the opening instead, so the blob reads as
    "solid" to any fill test (ring/filled = 1.00 at 0044/2540) while its hull
    still bulges over the missing middle. Measured on 0044's gate 6 over
    frames 2527-2588: 0.48-0.62, against 1.00 for a solid bar and 0.66 for an
    arrow with its notch.
    """
    a = float(cv2.contourArea(contour))
    h = float(cv2.contourArea(cv2.convexHull(contour)))
    return a / h if h > 0 else 1.0


def _is_signage(contour, w, h, cfg):
    """(is_signage, aspect, solidity) for a blob with no resolved opening.

    Signage is LONG **and** CONVEX. Either test alone is wrong: an oblique gate
    is long (2.04 measured) and an arrow is concave (0.66 measured), so only
    the conjunction separates them. A blob that fails either test is kept --
    the module never deletes on a single weak witness.
    """
    aspect = max(w, h) / float(max(min(w, h), 1))
    sol = _solidity(contour)
    return (aspect > float(cfg.signage_aspect_no_hole)
            and sol >= float(cfg.signage_min_solidity)), aspect, sol


def _remainder_parts(seam, cfg):
    """The connected pieces of what a band-limit cut away, big enough to be gates.

    Yields `((mask, (x, y, w, h)), note)` in bbox-local coordinates, largest
    first. A piece under `min_area_px` is the crumb left along the cut itself
    and is not worth a candidate; anything larger is red, gate-sized material
    that the predicted square could not account for, and on 0044 it is usually
    a whole second gate (see the caller).
    """
    if seam is None or not seam.any():
        return []
    n, lab, st, _ = cv2.connectedComponentsWithStats(seam.astype(np.uint8), 8)
    out = []
    for k in range(1, n):
        area = int(st[k, cv2.CC_STAT_AREA])
        if area < float(cfg.min_area_px):
            continue
        out.append((area, k,
                    (int(st[k, cv2.CC_STAT_LEFT]), int(st[k, cv2.CC_STAT_TOP]),
                     int(st[k, cv2.CC_STAT_WIDTH]), int(st[k, cv2.CC_STAT_HEIGHT]))))
    out.sort(key=lambda t: -t[0])
    return [(((lab == k), r),
             "band-limit remainder %d/%d of component: %d px the predicted "
             "square did not explain, kept as its own candidate" % (j + 1, len(out), a))
            for j, (a, k, r) in enumerate(out)]


def _make_candidate(part, rect, opening, cfg, img_w, img_h, split_from,
                    seam=None, trace=None):
    """A bbox-local pixel set -> one GateCandidate, or None if it is empty.

    `part` is bbox-local bool, `rect` the (x,y,w,h) of that bbox in the image,
    `seam` an optional bbox-local bool of pixels belonging to a SIBLING part --
    the boundary points touching those are the split seam and are not real
    outer border, so they are dropped from `outer_pts` exactly as border points
    are (D-81a: a gate's outer quad is fitted from its own share of the ring,
    never from the merged outline).
    """
    x, y, w, h = rect
    sub = part.astype(np.uint8) * 255
    n = int(np.count_nonzero(part))
    if n <= 0:
        return None
    cs, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea)
    outer_all = c.reshape(-1, 2).astype(np.float32) + np.array([[x, y]], dtype=np.float32)

    m = float(cfg.border_margin_px)
    free = _free_flags(outer_all, img_w, img_h, m)
    if seam is not None and seam.any():
        near_other = cv2.dilate(seam.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        ix = np.clip(outer_all[:, 0].astype(np.int32) - x, 0, w - 1)
        iy = np.clip(outer_all[:, 1].astype(np.int32) - y, 0, h - 1)
        on_seam = near_other[iy, ix]
        free = free & (~on_seam)
        if trace is not None and bool(on_seam.any()):
            trace.append("seam: %d/%d outer points dropped" % (int(on_seam.sum()), len(free)))
    outer_pts = np.ascontiguousarray(outer_all[free])

    ys, xs = np.nonzero(part)
    bbox = (int(xs.min()) + x, int(ys.min()) + y, int(xs.max()) + x + 1, int(ys.max()) + y + 1)

    # `touches` is about THIS gate's PIXELS, so it is read off the pixel bbox,
    # not off the boundary points: a one-pixel column against the frame edge is
    # a clip whether or not the traced boundary happens to sample it.
    touches = {"left": bbox[0] <= m, "right": bbox[2] - 1 >= img_w - 1 - m,
               "top": bbox[1] <= m, "bottom": bbox[3] - 1 >= img_h - 1 - m}
    clipped = any(touches.values())

    hole_pts, hole_area, est = None, 0.0, float(max(bbox[2] - bbox[0], bbox[3] - bbox[1]))
    if opening is not None:
        hole_pts = opening["contour"].reshape(-1, 2).astype(np.float32)
        hole_area = float(opening["area"])
        hx, hy, hw, hh = opening["rect"]
        est = float(max(hw, hh)) / float(cfg.concentric_k)

    full = np.zeros((img_h, img_w), np.uint8)
    full[y:y + h, x:x + w] = sub

    return GateCandidate(
        cid=-1, outer_pts=outer_pts, outer_all_pts=np.ascontiguousarray(outer_all),
        hole_pts=hole_pts, bbox=bbox, area_px=float(n), hole_area_px=hole_area,
        touches=touches, clipped=bool(clipped), opening_ok=None,
        est_outer_side_px=est, split_from=split_from, merged_junk=False,
        mask=full, trace=list(trace) if trace else [])


def _predicted_outer(opening, cfg):
    """The outer square a gate with this opening would have (D-14 concentricity).

    The hole's quad scaled about its centroid by 1/k, or the hole's bbox when no
    quad fits. `k` is the measured inner/outer edge ratio, 1.4986 / 2.69875.
    """
    q = _fit_quad(opening["contour"])
    if q is None or _side_ratio(q) < float(cfg.min_aspect):
        hx, hy, hw, hh = opening["rect"]
        q = np.array([[hx, hy], [hx + hw - 1, hy],
                      [hx + hw - 1, hy + hh - 1], [hx, hy + hh - 1]], dtype=np.float64)
    c = q.mean(axis=0)
    outer = c + (q - c) / float(cfg.concentric_k)
    return outer, _mean_side(outer)


def _resolve_opening_ok(cand, has_opening, cfg):
    """D-76 read as a THREE-valued answer, never as a delete.

    True  -- a big, centred (or halo-confirmed) opening was seen.
    None  -- unresolvable: the gate is smaller than
             `opening_resolvable_side_px`, or it is clipped, so the absence of
             an opening says nothing. Measured on 0078, 8,453 of the 12,010
             gates in the 20-70 px band fail the opening test while being
             perfectly good gates, which is why this value exists.
    False -- large, unclipped and genuinely without a hole.
    """
    if has_opening:
        return True
    if cand.clipped or cand.est_outer_side_px < float(cfg.opening_resolvable_side_px):
        return None
    return False


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------

def segment_gates(img_bgr, cfg=None, debug=None):
    """Full frame -> list of GateCandidate, largest area first.

    If `debug` is a dict it is filled with 'strong_mask', 'mask' (after
    hysteresis), 'labels' (connected-component map of the mask) and 'rejected',
    a list of `(bbox, reason)` for every component that did not become a
    candidate.
    """
    cfg = cfg if cfg is not None else SegmentConfig()
    gd = _detector()
    img_h, img_w = img_bgr.shape[:2]
    m = float(cfg.border_margin_px)

    strong = gd._red_gate_mask(img_bgr)
    mask = hysteresis_mask(strong, img_bgr, cfg)

    rejected = []
    cands = []
    comp_cands = {}        # contour index -> candidates emitted from that component
    nest_links = []        # (nested candidate, enclosing contour index)

    hole_rects = []
    contours, hier = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hier is not None:
        hier = hier[0]
        # Every hole big enough to hold a gate, with the component that owns it.
        # `RETR_CCOMP` already returns a component lying inside a hole at level 0
        # (which is what lets a gate seen through an opening be its own contour
        # when the two do not touch), so a level-0 component whose bbox sits
        # inside one of these is a NESTED gate: it is exempt from the signage
        # kill, because an opaque near frame shows only part of its ring, and it
        # is linked to the enclosing candidate afterwards.
        for i, c in enumerate(contours):
            if hier[i][3] != -1:
                continue
            j = hier[i][2]
            while j != -1:
                if cv2.contourArea(contours[j]) >= float(cfg.min_area_px):
                    hole_rects.append((cv2.boundingRect(contours[j]), i))
                j = hier[j][0]

        for i, c in enumerate(contours):
            if hier[i][3] != -1:
                continue                      # a hole, handled with its parent
            filled = float(cv2.contourArea(c))
            rect = cv2.boundingRect(c)
            x, y, w, h = rect
            if filled < float(cfg.min_area_px) or w < 2 or h < 2:
                rejected.append(((x, y, x + w, y + h), "filled_area<%g" % cfg.min_area_px))
                continue

            # This component's own ring pixels: the external contour filled,
            # its holes punched back out, intersected with the mask (the
            # contour of a concave ring encloses pixels of its NEIGHBOUR).
            org = np.array([[[x, y]]], dtype=np.int32)
            own = np.zeros((h, w), np.uint8)
            cv2.drawContours(own, [c - org], -1, 255, -1)
            holes = _holes_of(contours, hier, i)
            if holes:
                cv2.drawContours(own, [contours[j] - org for _a, j in holes], -1, 0, -1)
            comp = cv2.bitwise_and(own, mask[y:y + h, x:x + w]) > 0
            area_px = int(np.count_nonzero(comp))
            if area_px < float(cfg.min_area_px):
                rejected.append(((x, y, x + w, y + h), "ring_area<%g" % cfg.min_area_px))
                continue

            clipped = (x <= m or y <= m or x + w - 1 >= img_w - 1 - m
                       or y + h - 1 >= img_h - 1 - m)
            aspect = max(w, h) / float(max(min(w, h), 1))

            # Is this whole component a gate seen through another's opening?
            inside_of = next((p for hr, p in hole_rects
                              if p != i and _rect_strictly_inside(rect, hr)), None)

            openings = _classify_holes(contours, holes, rect, mask, filled, cfg, clipped)

            # An opening lying INSIDE another opening of the same component is a
            # gate seen through that one, whatever the halo said. It must never
            # reach `_split_component`: that partitions by distance to each
            # opening's bbox in units of its own size, and the distance to a
            # bbox one is INSIDE is zero, so every pixel of the nested gate's
            # ring -- which sits inside the near opening -- is handed to the
            # near gate and the nested share comes out empty. Measured on
            # 0078/1610 and /1650: the split emitted "1/2" and the 235 px gate
            # seen through the big gate's opening was lost.
            for oa in openings:
                if oa.get("nested"):
                    continue
                for ob in openings:
                    if ob is not oa and ob["area"] > oa["area"] \
                            and _rect_strictly_inside(oa["rect"], ob["rect"]):
                        oa["nested"] = True
                        oa["why"] += "; lies inside a larger opening -> seen through it"
                        break

            # ---- gates seen THROUGH this one's opening (D-79) ----------------
            # Carve each one out BEFORE anything else looks at `comp`, so the
            # near gate's own opening test, area and bbox are unaffected.
            nested_open = [o for o in openings if o.get("nested")]
            openings = [o for o in openings if not o.get("nested")]
            for o in nested_open:
                pred, pred_side = _predicted_outer(o, cfg)
                cc = pred.mean(axis=0)
                grow = 1.0 + 2.0 * float(cfg.junk_keep_dilate_frac)
                foot = _fill((h, w), cc + (pred - cc) * grow, (x, y)) > 0
                part = comp & foot
                if int(np.count_nonzero(part)) < float(cfg.min_area_px):
                    continue
                nc = _make_candidate(
                    part, rect, o, cfg, img_w, img_h, None, seam=comp & (~foot),
                    trace=["comp %d: a gate seen THROUGH this component's opening" % i,
                           o["why"],
                           "nested: predicted outer side %.1f px; its pixels are removed "
                           "from the enclosing candidate" % pred_side])
                if nc is None:
                    continue
                nc.opening_ok = True
                cands.append(nc)
                nest_links.append((nc, i))
                comp = comp & (~part)        # the near gate no longer owns them
            area_px = int(np.count_nonzero(comp))
            if nested_open and area_px < float(cfg.min_area_px):
                continue

            cut = False
            if not openings and clipped:
                openings = _cut_openings(c, rect, filled, cfg, img_w, img_h)
                cut = bool(openings)

            base = ["comp %d: filled=%.0f ring=%d bbox=%dx%d aspect=%.2f clipped=%s"
                    % (i, filled, area_px, w, h, aspect, clipped),
                    "openings=%d%s%s" % (len(openings), " (cut by frame)" if cut else "",
                                         ", %d nested gate(s) carved out" % len(nested_open)
                                         if nested_open else "")]
            if inside_of is not None:
                base.append("this component lies inside component %d's opening: a gate "
                            "seen through another gate, exempt from the signage kill"
                            % inside_of)

            # ---- no opening -------------------------------------------------
            if not openings:
                # A gate whose opening is not resolved is still a gate; only
                # two things are dropped here. SIGNAGE: an unclipped blob with
                # no hole and an aspect over `signage_aspect_no_hole` is an
                # arrow, a banner or the AI-GP wordmark on a solid panel (a
                # gate's own ring is 1:1 and stays under 1.8 until it is nearly
                # edge on, and an edge-on gate shows its opening). A CLIPPED
                # blob is never aspect-killed: the frame chose its aspect.
                sign, asp2, sol2 = _is_signage(c, w, h, cfg)
                if inside_of is not None:
                    sign = False        # an opaque near frame hides most of its ring
                if (not clipped) and sign:
                    rejected.append(((x, y, x + w, y + h),
                                     "signage: no hole, unclipped, aspect %.2f > %.2f "
                                     "AND solidity %.2f >= %.2f"
                                     % (asp2, cfg.signage_aspect_no_hole,
                                        sol2, cfg.signage_min_solidity)))
                    continue
                base.append("no opening: aspect %.2f, solidity %.2f -> kept" % (asp2, sol2))
                cand = _make_candidate(comp, rect, None, cfg, img_w, img_h, None,
                                       trace=base + ["kept without an opening"])
                if cand is None:
                    rejected.append(((x, y, x + w, y + h), "empty_after_mask"))
                    continue
                cand.opening_ok = _resolve_opening_ok(cand, False, cfg)
                cand.trace.append("opening_ok=%s (est_side=%.1f px)"
                                  % (cand.opening_ok, cand.est_outer_side_px))
                cands.append(cand)
                comp_cands.setdefault(i, []).append(cand)
                continue

            # A blob WITH an opening is never aspect-killed below
            # `max_aspect_with_hole`: the 11 % of 0044's misses that were
            # aspect kills were edge-on gates at 3.11 against a 3.0 bound, and
            # an edge-on gate is exactly the one whose opening is visible.
            if aspect > float(cfg.max_aspect_with_hole):
                rejected.append(((x, y, x + w, y + h),
                                 "aspect %.2f > %.2f with %d opening(s)"
                                 % (aspect, cfg.max_aspect_with_hole, len(openings))))
                continue

            # ---- two or more openings: one merged component, several gates ---
            if len(openings) >= 2:
                label = _split_component(comp, rect, openings)
                for idx, o in enumerate(openings):
                    part = (label == idx)
                    if not part.any():
                        continue
                    seam = comp & (label != idx)
                    tr = base + ["split %d/%d off component %d (%s)"
                                 % (idx + 1, len(openings), i, o["why"])]
                    cand = _make_candidate(part, rect, o, cfg, img_w, img_h, i,
                                           seam=seam, trace=tr)
                    if cand is None:
                        continue
                    if cand.area_px < float(cfg.min_area_px):
                        rejected.append((cand.bbox, "split share < min_area_px"))
                        continue
                    cand.opening_ok = _resolve_opening_ok(cand, True, cfg)
                    cand.trace.append("opening_ok=%s (est_side=%.1f px)"
                                      % (cand.opening_ok, cand.est_outer_side_px))
                    cands.append(cand)
                    comp_cands.setdefault(i, []).append(cand)
                continue

            # ---- exactly one opening: check for junk welded onto the gate ----
            o = openings[0]
            pred, pred_side = _predicted_outer(o, cfg)
            px0, py0 = pred[:, 0].min(), pred[:, 1].min()
            px1, py1 = pred[:, 0].max(), pred[:, 1].max()
            band = float(cfg.band_tol) * pred_side
            over = max(px0 - x, py0 - y, (x + w - 1) - px1, (y + h - 1) - py1)
            part, seam, junk = comp, None, False
            tr = list(base)
            tr.append("predicted outer side %.1f px from opening %dx%d (%s)"
                      % (pred_side, o["rect"][2], o["rect"][3], o["why"]))
            if o["cut"]:
                # NEVER band-limit against a frame-cut opening. The predicted
                # square is `_fit_quad` of the opening scaled by 1/k, and a
                # frame-cut opening's quad is fitted to the TRUNCATED region,
                # so the prediction is a fraction of the real gate. Measured on
                # 0044: frame 1263 predicts 1245 px for a 1902 px gate and the
                # band-limit amputated the component from 1722x872 to 1722x498,
                # cutting off the very corners the label carries; 3669, 3678,
                # 3630 and 3633 fail the same way. A gate whose opening runs off
                # the image is CLIPPED, and what bounds it is the frame, not
                # junk welded to it.
                tr.append("no band-limit: the opening is cut by the frame, so "
                          "the predicted square is fitted to a truncated quad "
                          "and underestimates the gate")
            elif over > band and over > float(cfg.junk_min_excess_px):
                # MERGED JUNK. The component runs well past the square its own
                # opening predicts: an orange crowd barrier bolted to the gate,
                # a light bar beside it, a banner. The prediction is the only
                # thing here that knows where the gate ENDS, so the ring is cut
                # back to it -- pixels inside the predicted square grown by
                # `junk_keep_dilate_frac` of its side (the concentric
                # prediction is 2D and runs a few per cent off under yaw,
                # D-39) -- and the outer boundary points are kept only where
                # they lie on the predicted perimeter, within `band_tol` of it.
                # Nothing is deleted: the candidate survives, flagged.
                grow = 1.0 + 2.0 * float(cfg.junk_keep_dilate_frac)
                cc = pred.mean(axis=0)
                keep_poly = cc + (pred - cc) * grow
                keep = _fill((h, w), keep_poly, (x, y)) > 0
                part = comp & keep
                seam = comp & (~keep)
                junk = True
                tr.append("merged_junk: bbox overhangs prediction by %.1f px "
                          "(band %.1f px); ring cut to the predicted square x%.2f"
                          % (over, band, grow))
            # `seam` is the junk that was cut away. The boundary the cut itself
            # created is no more a gate border than a split seam is (D-81a), so
            # it is withheld from `outer_pts` the same way.
            cand = _make_candidate(part, rect, o, cfg, img_w, img_h, None,
                                   seam=seam, trace=tr)
            if cand is None:
                rejected.append(((x, y, x + w, y + h), "empty_after_band_limit"))
                continue
            if junk:
                keep_pt = _dist_to_quad_perimeter(cand.outer_pts, pred) <= band \
                    if len(cand.outer_pts) else np.zeros(0, dtype=bool)
                cand.outer_pts = np.ascontiguousarray(cand.outer_pts[keep_pt])
                cand.merged_junk = True
                cand.trace.append("band-limited outer: %d of %d free points kept"
                                  % (len(cand.outer_pts), len(keep_pt)))
            cand.opening_ok = _resolve_opening_ok(cand, True, cfg)
            cand.trace.append("opening_ok=%s (est_side=%.1f px)"
                              % (cand.opening_ok, cand.est_outer_side_px))
            cands.append(cand)
            comp_cands.setdefault(i, []).append(cand)
            if junk:
                # THE REMAINDER IS NOT RUBBISH. Band-limiting answers "where
                # does the gate around THIS opening end", and the module's rule
                # is that nothing is deleted for failing an opening test -- but
                # until now the pixels outside the predicted square were simply
                # dropped, which deleted whole gates. Measured on 0044: at 3453
                # a 1422x762 component was cut to 315x310 around a 154 px hole
                # and the 1284 px gate sharing it was gone; 3993 (1133x656 cut
                # to 359x378, a 769 px gate lost), 4001 (1226x691 -> 279x408,
                # 909 px lost) and 1982/1983/1984 (the clipped top-left gate cut
                # off above y=136, which is where its labelled corners are) all
                # failed this way. So the discarded material is emitted as its
                # own candidate(s), by the same rules a no-opening component
                # gets: it is red, it is gate-sized, and no opening was resolved
                # for it -- which is exactly `opening_ok=None`, not absent.
                for part2, note in _remainder_parts(seam, cfg):
                    x2, y2, w2, h2 = part2[1]
                    clip2 = (x + x2 <= m or y + y2 <= m
                             or x + x2 + w2 - 1 >= img_w - 1 - m
                             or y + y2 + h2 - 1 >= img_h - 1 - m)
                    cs2, _h2 = cv2.findContours(part2[0].astype(np.uint8),
                                                cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    if not cs2:
                        continue
                    sign2, asp2, sol2 = _is_signage(max(cs2, key=cv2.contourArea),
                                                    w2, h2, cfg)
                    if (not clip2) and sign2:
                        rejected.append(((x + x2, y + y2, x + x2 + w2, y + y2 + h2),
                                         "band-limit remainder: signage aspect %.2f, "
                                         "solidity %.2f" % (asp2, sol2)))
                        continue
                    rc = _make_candidate(part2[0], rect, None, cfg, img_w, img_h, i,
                                         seam=part, trace=base + [note])
                    if rc is None:
                        continue
                    rc.opening_ok = _resolve_opening_ok(rc, False, cfg)
                    rc.trace.append("opening_ok=%s (est_side=%.1f px)"
                                    % (rc.opening_ok, rc.est_outer_side_px))
                    cands.append(rc)
                    comp_cands.setdefault(i, []).append(rc)

    # A component that is itself nested inside another's opening, but was not
    # carved out of it (it never touched the near ring, so `RETR_CCOMP` already
    # handed it over at level 0), is linked here.
    for i, lst in comp_cands.items():
        if not lst:
            continue
        r = cv2.boundingRect(contours[i])
        parent = next((p for hr, p in hole_rects
                       if p != i and _rect_strictly_inside(r, hr)), None)
        if parent is not None:
            nest_links.append((max(lst, key=lambda t: t.area_px), parent))

    cands.sort(key=lambda c: -c.area_px)
    for n, cand in enumerate(cands):
        cand.cid = n
    # `nested_in` is a cid, so it can only be filled once the cids exist.
    for nc, parent_i in nest_links:
        owners = comp_cands.get(parent_i) or []
        if owners:
            nc.nested_in = max(owners, key=lambda t: t.area_px).cid
    # Finally, the purely geometric reading of the same relation, so that a
    # candidate produced by any route (carved out, band-limited, or its own
    # component) reports it the same way: A is nested in B when A's extent lies
    # inside B's OPENING. Only fills gaps; never overrides a link already made.
    holed = [b for b in cands if b.hole_pts is not None and len(b.hole_pts)]
    for a in cands:
        if a.nested_in is not None:
            continue
        for b in holed:
            if b is a:
                continue
            hx1, hy1 = b.hole_pts[:, 0].min(), b.hole_pts[:, 1].min()
            hr = (int(hx1), int(hy1),
                  int(b.hole_pts[:, 0].max() - hx1) + 1, int(b.hole_pts[:, 1].max() - hy1) + 1)
            ar = (a.bbox[0], a.bbox[1], a.bbox[2] - a.bbox[0], a.bbox[3] - a.bbox[1])
            if _rect_strictly_inside(ar, hr):
                a.nested_in = b.cid
                a.trace.append("nested_in=%d (its extent lies inside that gate's opening)"
                               % b.cid)
                break

    if debug is not None:
        debug["strong_mask"] = strong
        debug["mask"] = mask
        debug["labels"] = cv2.connectedComponents(mask)[1]
        debug["rejected"] = rejected
    return cands
