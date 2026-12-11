"""Which v2 gate detections are good enough to LOCALIZE from.

`gate_corners_v2` emits every corner it can find and `gate_verdict_v2` says what
is not a gate; neither says which detections the estimator should consume. This
module does, with a small stateful filter that is deliberately stricter than
"has a pose":

  per detection (stateless)
    * verdict == 'gate'                (not 'uncertain', not 'reject')
    * pose present and trusted: max residual <= max_reproj_px (2 px, the repo's
      bar for a 4-corner fit) or, for a fit on >= multi_fit_pts corners,
      <= multi_fit_px (3 px, also for a 4-point fit with all four corners
      refiner-confirmed: measured on 0044 frames 1200-1800, 6-8 point fits
      sit at p50 2.2 / p90 2.9 px max residual with rms 1.5, and every one of
      them is under 3 px while the bad ones are past 7); normal within
      max_normal_tilt of horizontal either way
    * >= min_confirmed corners at vis == 2 (the refiner confirmed them on two
      edges), OR a fit on >= strong_fit_pts corners at <= strong_fit_px -- an
      8-point residual that small is stronger evidence than the refiner flag
    * facing the camera                (pose.facing > 0)
    * range inside [range_min_m, range_max_m]; range_max_m is the LOC_MAX_RANGE_M
      env flag, default 20 m -- and since 2026-09-20 that bound is the FLIGHT
      PATH's, not v2's: `gate_detector.observe_all` refuses a trusted range past
      it on EVERY sighting it publishes, whichever detector made it. A gate
      further off than that contributes a bearing and nothing more. What keeps a
      far NORMAL out of attitude is separately map_fusion's normal_max_range_m
      = 5.0
    * range agrees with the apparent size: |fx * outer_m / side_px - range| <=
      size_agree_frac * range  (a merged or mis-fitted square breaks this first)
    * it is a HOLLOW gate: the ring between the quads is red (>= ring_red_min),
      the opening is not a red panel (mean <= hole_red_max, margin >=
      red_margin_min), and the opening is ONE connected non-red region: the
      largest connected non-red component inside the shrunk inner quad covers
      >= hole_clear_min of it. A bar or barrier across the opening or a solid
      panel fails this; another gate visible THROUGH the opening is an island
      and does not. Means from gate_verdict_v2.features.
  across frames (stateful)
    * persistence: the same gate (bbox centre within match_frac of its size, range
      within range_ratio) must have passed the per-detection test in >= min_hits
      of the last `window` frames. A single-frame fit is never used.
    * one detection per gate per frame: when two passing detections overlap
      (centre within match_frac of the larger size) only the lower-reprojection
      one is kept; the other is marked "duplicate" (map_fusion.py does the same
      after association; here it is done before, in image space).

Thresholds follow what the repo already applies to the classical detector's
observations (replay_vision.candidates, pnp_audit.clean, vision_rx's landmark
confirmation and track timeout), so a v2 fix that passes here is one the
existing fuser would have accepted.

Nothing here deletes a detection from the v2 output; it only marks it. Consumers
that want everything read the raw list.
"""
from dataclasses import dataclass, field

import math

import numpy as np

import params

# DET_V2_SIZE_ANGULAR (anygap, 2026-11-06; default off: the size test is exactly as flown).
# The size-vs-pose test reads the gate's apparent size as a PIXEL length divided by fx
# (r_size = fx * outer_m / side_px). That is the range only on the optical axis: a pinhole
# stretches an object off the axis by 1 / cos^2(theta) along the radial direction (x = f tan
# theta), and `_side_px` takes the LONGEST edge, which is the radial one. At 30-37 deg off axis
# -- a gate near the image border, e.g. the top edge while the drone pitches 25 deg nose-down
# after a gate -- r_size reads 1.33-1.45x short and the test refuses the pose. Measured on the
# 30 s sim lap (2 ms): every one of the main net's 57 and V3's 23 size refusals sat 25-37 deg off
# axis, pose/size ratio 1.33-1.45 against 1 / cos^2 1.22-1.57, and the refused PnPs were right
# (96 % / 100 % within 0.3 m of the truth). On, the size is the ANGLE the edge subtends (the
# undistorted rays of its two corners), which is the same wherever the gate sits in the image:
# r_size = S / (2 tan(alpha / 2)), S the side of the square the corners belong to. Same
# agreement fraction, same longest-edge rule; no threshold changes. Python filter only: the
# native filter (DET_V2_NATIVE=1, filter_v2.cpp) has no camera matrix and refuses the flag.
DET_V2_SIZE_ANGULAR = bool(params.get('DET_V2_SIZE_ANGULAR'))

# LOC_MAX_RANGE_M: the farthest gate the estimator may localize from (metres).
#
# 20 m, and since 2026-09-20 it is not v2's number but THE FLIGHT PATH'S: no sighting is
# published with a trusted RANGE beyond it, whichever detector made it
# (gate_detector.FAR_PUBLISH_MAX_RANGE_M, applied in `observe_all`'s publish path, so it
# binds on the classical rows inside `V1pV2` too). A far gate contributes a BEARING
# and nothing more -- the sighting still goes out, with `range_trusted` cleared, the normal
# dropped and `localize_reason` reading `far 34m >20m`.
#
# WHY IT IS BACK. On 2026-09-20 this default was raised to 80 m -- gate_detector's
# RELIABLE_RANGE_M, the classical path's own publish bound -- on the drop-in bar: a window
# that refuses a range v1 publishes is v2 declining to answer where v1 answers, which the
# harness scores as FLOOR. That reasoning priced only half the trade. It assumed v1's far
# ranges are worth having; measured on 0134, `V1pV2` at 80 m published 39
# range-trusted fits at 31-76 m off blobs 25-57 px across, where a one-pixel error in the
# apparent side moves the range by metres. The rule now is a rule about the WORLD and not
# about a detector: an apparent size that small cannot carry a metric range, so past 20 m
# nobody publishes one. The FLOOR that follows is a deliberate purchase, not a regression,
# and the harness reports the count of v1 poses beyond 20 m beside it so the trade is
# visible.
#
# The classical path RUN ON ITS OWN (`--gate-detector classical`) is untouched: the bound
# lives on the v2-bearing branches of `observe_all`, which `classical` never reaches. Its
# own RELIABLE_RANGE_M (80 m) and MAX_PLAUSIBLE_RANGE_M (180 m) are unchanged.
#
# WHAT ELSE KEEPS A FAR GATE OUT OF ATTITUDE: map_fusion's normal_max_range_m = 5.0. Past
# 5 m a LONE gate's normal gives its heading only (update_yaw), never the full attitude --
# "a single gate's PnP attitude is unusable past ~5 m", map_fusion.py at the firing site.
#
# Read at import so the flight path and every replay tool agree;
# LocalizeConfig(range_max_m=...) and v2_quicklook --max-range override per call.
LOC_MAX_RANGE_M = params.get("LOC_MAX_RANGE_M")


@dataclass
class LocalizeConfig:
    range_min_m: float = 2.0          # replay_vision.candidates() --min-range (the fuser's window)
    range_max_m: float = LOC_MAX_RANGE_M   # env LOC_MAX_RANGE_M, default 20 m
    max_reproj_px: float = 2.0
    multi_fit_pts: int = 6
    multi_fit_px: float = 3.0
    reproj_side_frac: float = 0.005   # the bar grows with apparent side: a pixel residual scales with
                                      # gate size for the same angular error, so a near askew gate at
                                      # 600 px is allowed 3 px, at 1000 px 5 px (measured: near askew
                                      # 4-corner fits with all four corners confirmed sit at 2.1-2.8 px)
    max_normal_tilt: float = 0.45     # |normal_cam[1]| bound, as gate_corners_v2.pose_trusted
    min_confirmed: int = 4
    strong_fit_pts: int = 6           # alternative to min_confirmed: many corners, tiny residual
    strong_fit_px: float = 1.5
    size_agree_frac: float = 0.25
    outer_m: float = 2.69875
    inner_m: float = 1.4986
    min_hits: int = 3                 # vision_rx PENDING_CONFIRM_N: a landmark needs 3 consistent sightings
    window: int = 10                  # frames of memory: 3 sightings in the last 10 (a gate seen through
                                      # another gate is lost for 3-4 frames when the rings touch; vision_rx
                                      # drops a track after 6 unseen frames, so 10 bridges one such gap)
    dedup: bool = True                # one detection per gate per frame (map_fusion marks the rest "duplicate")
    match_frac: float = 0.5
    range_ratio: float = 1.25
    require_verdict_gate: bool = True
    hole_red_max: float = 60.0        # mean dominance inside the opening, a sanity bound only: gates read
                                      # -29..+28 with an empty opening, a solid red panel +94..+149; the
                                      # connectivity test below is the real hollow-centre test
    ring_red_min: float = 40.0        # verdict's red_ring_good: gates 34..127
    red_margin_min: float = 20.0      # ring minus centre; 40 was the "clean" case, a gate behind the
                                      # opening legitimately narrows it
    hole_clear_min: float = 0.60      # the opening must be ONE connected non-red region: largest
                                      # connected non-red component inside the shrunk inner quad, as a
                                      # share of the quad. Empty opening ~1.0; a gate visible through the
                                      # opening is an island and leaves the surround connected (still
                                      # ~0.9); a bar or barrier across it splits it (~0.5); a solid red
                                      # panel ~0. Replaces a red-pixel share, which cut real gates with
                                      # another gate behind them (user, 0044 frames 1200-1800).
    red_px_dom: float = 30.0          # the strong-mask dominance margin (gate_detector._RED_DOM_MARGIN)
    hole_shrink: float = 0.85         # inner quad scaled about its centre before sampling


@dataclass
class _Track:
    cx: float
    cy: float
    size: float
    range_m: float
    hits: list = field(default_factory=list)   # frame indices where it passed


def _finite(uv8):
    return np.isfinite(uv8).all(axis=1)


def corner_bbox(gc):
    """(x1, y1, x2, y2) of the finite corners; falls back to the candidate's blob
    extent when fewer than two corners exist. The blob extent can be much wider
    than the gate (a barrier merged into the ring), the corners are the gate."""
    uv = gc.uv8
    ok = _finite(uv)
    if ok.sum() >= 2:
        p = uv[ok]
        return (float(p[:, 0].min()), float(p[:, 1].min()), float(p[:, 0].max()), float(p[:, 1].max()))
    return tuple(float(x) for x in gc.cand.bbox)


def _side_px(gc):
    """Apparent side of the square we can measure best: the LONGEST edge of the
    outer square when all four are present, else of the inner scaled to outer.
    Longest, not mean: on an askew gate the foreshortened edges shrink while the
    edge nearest the image plane still reads the true apparent size."""
    uv = gc.uv8
    ok = _finite(uv)
    for idx, scale in (((4, 5, 6, 7), 1.0), ((0, 1, 2, 3), 2.69875 / 1.4986)):
        if all(ok[i] for i in idx):
            p = uv[list(idx)]
            e = [np.linalg.norm(p[(i + 1) % 4] - p[i]) for i in range(4)]
            return float(np.max(e)) * scale
    return float("nan")


def _size_range_angular(gc, K, outer_m):
    """DET_V2_SIZE_ANGULAR: the range the apparent size says, from the ANGLE the longest edge of
    the outer square (else the inner, its own side) subtends between the undistorted rays of its
    corners -- free of the pinhole's off-axis stretch. NaN when no full square is present."""
    uv = gc.uv8
    ok = _finite(uv)
    for idx, side_m in (((4, 5, 6, 7), outer_m), ((0, 1, 2, 3), outer_m * 1.4986 / 2.69875)):
        if all(ok[i] for i in idx):
            import gate_detector as _gd          # the flight's own undistortion (K, DIST_COEFFS)
            p = np.asarray(_gd.undistort_px(np.asarray(uv)[list(idx)].astype(float)), float).reshape(-1, 2)
            if not np.isfinite(p).all():
                return float("nan")
            Ki = np.linalg.inv(np.asarray(K, float))
            ray = (Ki @ np.c_[p, np.ones(len(p))].T).T
            ray /= np.linalg.norm(ray, axis=1, keepdims=True)
            a = max(math.acos(float(np.clip(ray[i] @ ray[(i + 1) % 4], -1.0, 1.0))) for i in range(4))
            return float(side_m / (2.0 * math.tan(0.5 * a))) if a > 0 else float("nan")
    return float("nan")


def _hole_clear_coverage(gc, dom, shrink, red_dom=30.0):
    """Largest connected NON-red region inside the (shrunk) inner quad, as a share
    of the quad's area. NaN when the inner quad is not fully present. This is
    the hollow-gate test: an empty opening is one region (~1.0); another gate
    seen through the opening is an island in it and the surround stays connected
    (~0.9); a bar or barrier across the opening splits it (~0.5); a solid red
    panel leaves nothing (~0)."""
    import cv2
    uv = gc.uv8
    if not _finite(uv)[:4].all():
        return float("nan")
    q = uv[:4].astype(np.float64)
    c = q.mean(axis=0)
    q = c + shrink * (q - c)
    H, W = dom.shape[:2]
    x1, y1 = np.floor(q.min(axis=0)).astype(int)
    x2, y2 = np.ceil(q.max(axis=0)).astype(int)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(W, x2 + 1), min(H, y2 + 1)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return float("nan")
    m = np.zeros((y2 - y1, x2 - x1), np.uint8)
    cv2.fillConvexPoly(m, np.round(q - [x1, y1]).astype(np.int32), 1)
    n = int(m.sum())
    if n < 16:
        return float("nan")
    clear = ((dom[y1:y2, x1:x2] <= red_dom) & (m > 0)).astype(np.uint8)
    k, lab, stats, _ = cv2.connectedComponentsWithStats(clear, connectivity=4)
    if k <= 1:
        return 0.0
    return float(stats[1:, cv2.CC_STAT_AREA].max()) / n


def colour_tests_active(cfg):
    """Can ANY of the four colour tests still refuse a detection under this config?

    The flight path neutralises them by setting their thresholds past anything a
    measurement can reach (gate_detector.localize_config, DET_V2_FILTER_CENTRE_RED). With
    every threshold neutralised the only refusal the colour block could still produce is
    `no_colour_stats` -- a refusal for the absence of statistics that nothing is going to
    read. That is not a test, it is a missing input, so the block is skipped whole.

    Sentinels: hole_red_max 1e6, ring_red_min -1e6, red_margin_min -1e6, hole_clear_min 0.
    A coverage FRACTION cannot be < 0, dominance is bounded well under 1e6, and the margin
    is ring-minus-centre. Any value a caller would plausibly MEAN leaves this True.
    """
    return (cfg.hole_red_max < 1e5 or cfg.ring_red_min > -1e5
            or cfg.red_margin_min > -1e5 or cfg.hole_clear_min > 0.0)


def passes_static(gc, verdict_label, fx, cfg=None, img_bgr=None, dom=None, K=None, upright=None):
    """Per-detection test. Returns (ok, reason). `img_bgr` enables the
    hollow-centre test (`dom`, its red-dominance map, may be passed to avoid
    recomputing it per detection); without the image the test is skipped."""
    cfg = cfg or LocalizeConfig()
    if cfg.require_verdict_gate and verdict_label != "gate":
        return False, "verdict=%s" % verdict_label
    if gc.pose is None:
        return False, "no_pose"
    n_pts = int(getattr(gc.pose, "n_pts", 0))
    side = _side_px(gc)
    n_conf_fit = int((np.asarray(gc.vis8) == 2).sum())
    # a 4-point fit whose four corners were all refiner-confirmed is as good a
    # measurement as a 6-point fit: same 3 px bar (0044/1232: 4 confirmed, 2.0 px)
    bar = cfg.multi_fit_px if (n_pts >= cfg.multi_fit_pts or n_conf_fit >= 4) else cfg.max_reproj_px
    if np.isfinite(side):
        bar = max(bar, cfg.reproj_side_frac * side)
    # DET_V3_GRAVITY_POSE: a pose from three confirmed corners and the vertical is a fit, with two redundant equations
    min_pts = 3 if getattr(gc.pose, "gravity", False) else 4
    if gc.pose.reproj_max_px > bar or n_pts < min_pts:
        return False, "pose_untrusted reproj=%.1f n=%d bar=%.1f" % (gc.pose.reproj_max_px, n_pts, bar)
    nrm = np.asarray(getattr(gc.pose, "normal_cam", (0.0, 0.0, 1.0)), dtype=float)
    if nrm.shape == (3,) and upright is None and abs(nrm[1]) > cfg.max_normal_tilt:
        return False, "normal_tilt %.2f" % abs(nrm[1])
    if nrm.shape == (3,) and upright is not None:
        # --gate-upright level: against the world's vertical at the frame's capture (gate_upright)
        import gate_upright as _gu
        tl = _gu.tilt_cv(nrm, upright)
        if tl > cfg.max_normal_tilt:
            return False, "normal_tilt %.2f" % tl
    if getattr(gc.pose, "facing", 1.0) <= 0:
        return False, "facing_away"
    n_conf = int((np.asarray(gc.vis8) == 2).sum())
    strong = int(getattr(gc.pose, "n_pts", 0)) >= cfg.strong_fit_pts and gc.pose.reproj_max_px <= cfg.strong_fit_px
    if n_conf < cfg.min_confirmed and not strong:
        return False, "confirmed=%d" % n_conf
    r = float(gc.pose.range_m)
    if not (cfg.range_min_m <= r <= cfg.range_max_m):
        return False, "range=%.1f" % r
    if np.isfinite(side) and side > 0:
        r_size = fx * cfg.outer_m / side
        if DET_V2_SIZE_ANGULAR and K is not None:
            ra = _size_range_angular(gc, K, cfg.outer_m)
            if np.isfinite(ra):
                r_size = ra
        if abs(r_size - r) > cfg.size_agree_frac * r:
            return False, "size_range_disagree %.1f vs %.1f" % (r_size, r)
    if img_bgr is not None and colour_tests_active(cfg):
        import gate_verdict_v2 as gv2
        if dom is None:
            dom = gv2.red_dominance_f32(img_bgr)
        f = gv2.features(gc, img_bgr, K, None, dom=dom)
        rh, rr, rm = f.get("red_hole", np.nan), f.get("red_ring", np.nan), f.get("red_margin", np.nan)
        if not (np.isfinite(rh) and np.isfinite(rr)):
            return False, "no_colour_stats"
        if rh > cfg.hole_red_max:
            return False, "centre_not_clear red_hole=%.0f" % rh
        if rr < cfg.ring_red_min:
            return False, "ring_not_red red_ring=%.0f" % rr
        if rm < cfg.red_margin_min:
            return False, "red_margin=%.0f" % rm
        cover = _hole_clear_coverage(gc, dom, cfg.hole_shrink, cfg.red_px_dom)
        if np.isfinite(cover) and cover < cfg.hole_clear_min:
            return False, "centre_obstructed clear=%.2f" % cover
    return True, "ok"


class LocalizeFilter:
    """Stateful: call `update(frame_idx, gcs, verdicts, fx)` once per frame, in
    order. Returns a list of (usable: bool, reason: str) aligned with `gcs`."""

    def __init__(self, cfg=None):
        self.cfg = cfg or LocalizeConfig()
        self.tracks = []

    def _match(self, cx, cy, size, r):
        best, best_d = None, None
        for t in self.tracks:
            d = np.hypot(cx - t.cx, cy - t.cy)
            if d <= self.cfg.match_frac * max(size, t.size) and \
               (1.0 / self.cfg.range_ratio) <= (r / max(t.range_m, 1e-6)) <= self.cfg.range_ratio:
                if best is None or d < best_d:
                    best, best_d = t, d
        return best

    def update(self, k, gcs, verdicts, fx, img_bgr=None, K=None, upright=None):
        cfg = self.cfg
        # drop stale tracks
        self.tracks = [t for t in self.tracks if k - t.hits[-1] < cfg.window]
        dom = None
        if img_bgr is not None and len(gcs) and colour_tests_active(cfg):
            import gate_verdict_v2 as gv2
            dom = gv2.red_dominance_f32(img_bgr)
        out = []
        for gc, v in zip(gcs, verdicts):
            ok, why = passes_static(gc, getattr(v, "label", v), fx, cfg, img_bgr=img_bgr, dom=dom, K=K,
                                    upright=upright)
            if not ok:
                out.append((False, why))
                continue
            x1, y1, x2, y2 = corner_bbox(gc)
            cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            size = float(max(x2 - x1, y2 - y1))
            r = float(gc.pose.range_m)
            t = self._match(cx, cy, size, r)
            if t is None:
                t = _Track(cx, cy, size, r)
                self.tracks.append(t)
            if not t.hits or t.hits[-1] != k:
                t.hits.append(k)
            t.cx, t.cy, t.size, t.range_m = cx, cy, size, r
            recent = [h for h in t.hits if k - h < cfg.window]
            if len(recent) >= cfg.min_hits:
                out.append((True, "ok hits=%d" % len(recent)))
            else:
                out.append((False, "persistence hits=%d" % len(recent)))
        if cfg.dedup:
            out = self._dedup(gcs, out)
        return out

    def _dedup(self, gcs, out):
        """Keep one passing detection per image-space gate: the lower reprojection."""
        keep = [i for i, (ok, _) in enumerate(out) if ok]
        keep.sort(key=lambda i: float(gcs[i].pose.reproj_max_px))
        taken = []
        for i in keep:
            x1, y1, x2, y2 = corner_bbox(gcs[i])
            cx, cy, sz = 0.5 * (x1 + x2), 0.5 * (y1 + y2), float(max(x2 - x1, y2 - y1))
            dup = False
            for (tx, ty, ts) in taken:
                if np.hypot(cx - tx, cy - ty) <= self.cfg.match_frac * max(sz, ts):
                    dup = True
                    break
            if dup:
                out[i] = (False, "duplicate")
            else:
                taken.append((cx, cy, sz))
        return out
