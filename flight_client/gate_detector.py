"""
Vision gate detector + pinhole back-projection to a 3D position relative to
the drone body.

VQ2 provides no gate pose or vehicle attitude over MAVLink, so this is the
only live source of gate localization: find the gate in the FPV camera frame,
then use the known real gate size + the camera's geometry to back-project the
2D detection into range/bearing/3D position. The surveyed map
(`course_map_pq1.json`) says where the gates are in the world; this module is
what measures where they are relative to the drone right now.

Detection is classical HSV colour-threshold + contour finding. The gates
render as a highly saturated, glowing red square against a desaturated
grey/black background, which makes the threshold both trivial and precise. A
zero-shot open-vocabulary detector (YOLO-World) was tried first and found
nothing usable on these visuals -- the stylized neon-wireframe aesthetic is
out of distribution for a detector trained on natural photos.

Camera geometry constants (CAMERA_H_FOV/CAMERA_TILT, "per spec Sec3.8") are
ported from the Round 1 reference client -- copied rather than imported, since
that client is not part of this submission. FX/FY and CAMERA_TILT were then
corrected empirically against captured frames; see the calibration notes at
their definitions. Gate dimensions (2.72 m outer border, 1.5 m opening) are
from the competition spec.
"""

import math
import os
import sys
import time
from dataclasses import dataclass

import cv2
import numpy as np

import params

import camera_model as _ci
from qprint import FLIGHT_TRACE   # hot-loop print gate (default OFF)

# LINE_CORNERS: use line-fit sub-pixel corners (quad_corners_from_lines,
# deliverable 2) in place of approxPolyDP contour vertices.
#
# DEFAULT OFF -- MEASURED, and the reason is a real coupling, not a tuning nit:
#
# The ring GLOWS. Its segmented boundary therefore bulges OUTWARD along the
# middle of each edge (where the halo is strongest) and is rounded at the
# corners (where it is weakest, and where the 5x5 morphological close cuts).
# The line fit deliberately uses the middles of the edges -- exactly the bulged
# part -- so each fitted edge sits ~0.6 px outboard of the true edge, and the
# quad comes out systematically LARGER:
#     gate 0 (23m):  contour edge 37.03 px -> lines 38.35 px  (+3.55%)
#     gate 1 (47m):  contour edge 18.57 px -> lines 19.61 px  (+5.63%)
#     gate 2 (76m):  contour edge 15.66 px -> lines 15.10 px  (-3.56%, at the floor)
# Apparent size IS the range (range = S*fx/px), so that bias lands straight on
# the range and on the solvePnP pose:
#     the detector scorer: 0.6% -> 3.7%   (range 23.199 -> 22.455 m)
#     spawn mean bearing error:  0.429 -> 0.498 deg (gate 0: 0.14 -> 0.279)
#
# The point is NOT that line fitting is wrong -- geometrically it is the more
# principled corner. The point is that FX/FY and CAMERA_TILT are LOCKED, and
# they were calibrated against the CONTOUR-corner convention (that is why that
# convention reads the true size to ~1% at 23 m and 47 m). Switching the corner
# convention shifts apparent size by 3-6%, which the locked calibration then
# mis-scales into range. Turning this on would require re-deriving FX jointly
# with it -- a coupled change to a LOCKED constant, out of scope here.
#
# Also note the promised clipped-gate benefit does NOT materialize in the
# current pipeline: observe() skips the quad path entirely when det.clipped is
# set, so a clipped gate never reaches this code. Realizing that benefit needs
# the clipped regimes reworked to fit lines on the visible remainder, which is
# a larger change than this flag.
#
# Kept, tested, and env-gated so it is ready if FX is ever recalibrated against
# it. LINE_CORNERS=1 to enable.
LINE_CORNERS = params.get('LINE_CORNERS')

# WALL-CLOCK BUDGET for observe_all (VIS_OBSERVE_BUDGET_MS; "0" = unbounded
# legacy). MEASURED DEFECT: even with JCBB capped, the per-gate
# observe() pipeline (quad_corners_from_contour -> quad_corners_from_lines ->
# estimate_pose_solvepnp/cv2.solvePnPGeneric) runs once per detected gate with
# no bound; at gate-0 threading ~10 gates in frame produced 316-386 ms
# beat-stalls (+ gen2 GC pauses from 40-50k transient objects). On the CPython
# GIL that starves the RX/control threads -> command loss -> tumble. gate_dets
# is sorted largest-first (= nearest-first), so a wall-clock truncation drops
# only the far tail; the active gate is the largest blob and is never dropped.
VIS_OBSERVE_BUDGET_MS = params.get('VIS_OBSERVE_BUDGET_MS')

# Diagnostics: {'calls': observe_all calls, 'truncated': budget expiries,
# 'v2_ms': cumulative wall-clock spent in the DET_CORNERS_V2 path}.
VIS_OBSERVE_STATS = {'calls': 0, 'truncated': 0, 'v2_ms': 0.0,
                     'v2_demoted': 0, 'v2_capped': 0, 'v2_truncated': 0,
                     'far_bound': 0,      # sightings demoted by FAR_PUBLISH_MAX_RANGE_M
                     'stacked_demote': 0,  # CLASSICAL poses demoted because v2 split that
                                           # blob into a stacked pair (_stacked_pair_demote)
                     'tall_demote': 0}     # CLASSICAL poses demoted because v2 saw a blob
                                           # TWO GATES TALL there and could not resolve it
                                           # (_stacked_pair_demote, the same method)

# DET_V2_OBSERVE_BUDGET_MS / DET_V2_MAX_SIGHTINGS / DET_V2_MAX_BEARING: what v2 may
# offer the fusion in one frame. The classical cascade has had VIS_OBSERVE_BUDGET_MS
# since it existed; v2 had nothing at all -- detect_and_observe_v2's own docstring said
# so ("There is no wall-clock budget here"). What that cost, measured on the 2026-09-19
# night (board_vs_checkout.md 2.1-2.2, runs 0122-0129):
#
#   * 11-13 sightings OFFERED per frame, 66-86 % of them pose-less `v2+corners+mixed`
#     fragments whose bbox back-projection read 50-90 m on a <= 30 m course;
#   * `offer_ms` p90 20-43 ms against a ~35 ms frame period -- 24-41 % of wall-clock
#     time inside MapFusion.offer, which holds the ESTIMATOR LOCK and rewinds the filter
#     to the capture epoch on every call;
#   * association starvation: max_joint is 4 and the joint assignment takes the four
#     LARGEST-AREA scored sightings, so v2 fragments routinely filled all four slots and
#     otherwise-good sightings came back `ambiguous`.
#
# The bad ranges never corrupted the state (the chi-squared gate refused them: zero of
# 108-379 matched gate-1 rows in any run exceeds 12 m). The COST is what hurt.
#
# These are BOUNDS, not tuning. With the publish gate on, v2 offers 1.2-2.1 sightings a
# frame (tools/replay/reports/v1v2/summary.md 2), so the caps do not bite in normal
# operation -- they bound the pathological frame, which is the one that cost the flights.
# "0" turns any of them off, as VIS_OBSERVE_BUDGET_MS's 0 does.
# DET_V2_OBSERVE_BUDGET_MS is measured from the START of detect_and_observe_v2, not from
# the start of its emission loop as VIS_OBSERVE_BUDGET_MS is -- v1's detect() is a
# separate call and v2's segmentation is inside this one. So the default is a FRAME
# PERIOD (35 ms at ~29 fps), and what it says is: when this frame's v2 work has already
# eaten the period, offer the nearest gate and stop. DET_V2_BUDGET_MS (gate_hover.yaml,
# the C++ SpeedConfig) bounds the detection itself; this bounds what comes out of it.
DET_V2_OBSERVE_BUDGET_MS = params.get('DET_V2_OBSERVE_BUDGET_MS')
DET_V2_MAX_SIGHTINGS = params.get('DET_V2_MAX_SIGHTINGS')
DET_V2_MAX_BEARING = params.get('DET_V2_MAX_BEARING')

# DET_CORNERS_V2: route observe_all through the CORNER-CENTRIC v2 path
# (`gate_corners_v2.detect_gates_v2` on `gate_segment_v2.segment_gates`)
# instead of the per-Detection observe() cascade above.
#
# WHAT IT DOES. One call per frame returns, per gate candidate, all EIGHT
# corners (inner opening TL,TR,BR,BL then outer border TL,TR,BR,BL) with a
# per-corner visibility, plus a subset-PnP pose when >= 4 of them solve.
# `detect_and_observe_v2` maps each of those to a GateObservation in exactly
# the body-frame conventions regime 1 emits (pos_cam -> _camera_pos_to_body,
# normal -> _camera_to_body, the same reliable/range_trusted rules), and fills
# the new uv8/vis8/n_corners/pose_trusted/verdict/... fields that the classical
# GateObservation has nowhere to carry.
#
# WHY. The classical path drops corners of gates it can plainly see, for
# POLICY reasons rather than for lack of signal (measured on session 0044
# against human-verified labels, see gate_corners_v2's module docstring):
# a clipped blob skips the quad path entirely (59 % of the misses), a MERGED
# blob's hull is not square so solvePnP rejects at 12-29 px and the corners go
# out with the pose (31 %), and the whole-quad edge refiner aborts the square
# when one edge cannot be measured. v2 inverts the principle -- corners are the
# PRODUCT, the pose is QA -- so a 2-corner gate is a valid result and a square
# test may DEMOTE a corner, never delete it. That is also why
# `_observation_verified` publishes a v2 observation on corners alone: we never
# withhold a real gate for lacking a pose.
#
# DEFAULT OFF -- PENDING MEASUREMENT, not pending a fix. Flight defaults must
# not move until the corner recall and the pose accuracy of this path have been
# measured against the labelled corpus the same way every other flag here was:
# `tools/replay/corner_recall.py` is that tool (and `tools/replay/replay_vision.py
# --corners-v2` writes the per-corner columns it reads). DET_CORNERS_V2=1 to
# enable; with it off, not a line of this path executes and the detector is
# byte-identical to before.
DET_CORNERS_V2 = params.get('DET_CORNERS_V2')

# GATE_DETECTOR_MODE: which gate path runs on a frame and in which order, for the
# WHOLE-FRAME consumers -- `observe_all`, i.e. the MAP run (vision_proc), vision_rx,
# gate_projection. start_sequence sets it from --gate-detector and the detector's
# worker inherits it (the worker is spawned, so the environment is the channel).
#
# `gate_hold.GateMeasurement.mode()` is the SINGLE gate's version of this and
# restates the same rule rather than calling it, because gate_hold imports this
# module lazily (cv2, the calibration, the mount tilt) and its own tests stand a stub
# in for it. They must not drift: the tuples are equal and the resolvers agree on
# every (environment, flag) pair, which test_gate_detector_v2_path asserts.
# The names are DECLARED in aigp.registry (DETECTOR_MODE_NAMES), which gate_hold and seqlib.args
# read too (2026-10-13: three hand-kept copies before); onboard/test_detector_names.py holds them to it.
from aigp.registry import DETECTOR_MODE_NAMES as GATE_DETECTOR_MODES   # noqa: E402

# Old names still accepted wherever a mode is named -- the environment, --gate-detector,
# the replay harness's --modes, GateMeasurement(mode=...).  `V1pV2` was called
# `hybrid-merge` until 2026-09-20; every command, run config and report written with the
# old spelling still runs, and `resolve_mode` is the ONE place that maps it, so the rest
# of the code only ever compares against the canonical names above.
from aigp.registry import DETECTOR_MODE_ALIASES as GATE_DETECTOR_MODE_ALIASES   # noqa: E402


def resolve_mode(name):
    """The canonical GATE_DETECTOR_MODES spelling of `name`, or None when it names no
    mode.  Aliases (GATE_DETECTOR_MODE_ALIASES) resolve to their canonical name."""
    m = (name or '').strip()
    m = GATE_DETECTOR_MODE_ALIASES.get(m, m)
    return m if m in GATE_DETECTOR_MODES else None


# Every spelling --gate-detector and the harness accept: the canonical modes then the
# aliases, canonical first so a --help or a choices list reads as the modes plus history.
GATE_DETECTOR_MODE_CHOICES = GATE_DETECTOR_MODES + tuple(GATE_DETECTOR_MODE_ALIASES)

# MERGE_IOU: two observations are "the same blob" when their bboxes overlap this much.
# The same bar `tools/replay/v1v2_compare.py` scores FLOOR and POISON with
# (IOU_SAME_BLOB = 0.5), so the harness and the flight path agree on what one blob is.
MERGE_IOU = params.get('DET_MERGE_IOU')


def _bbox_iou(a, b):
    """Intersection over union of two (x1, y1, x2, y2) boxes; 0.0 when either is empty."""
    ax1, ay1, ax2, ay2 = (float(v) for v in a)
    bx1, by1, bx2, by2 = (float(v) for v in b)
    iw = min(ax2, bx2) - max(ax1, bx1)
    ih = min(ay2, by2) - max(ay1, by1)
    if iw <= 0.0 or ih <= 0.0:
        return 0.0
    inter = iw * ih
    ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return float(inter / ua) if ua > 0.0 else 0.0


def _bbox_inside_frac(a, b):
    """How much of box `a` lies inside box `b`, as a fraction of a's own area.

    Not an IoU: a v1 fit on ONE gate of a stacked pair has IoU ~0.5 with the pair, which is
    exactly the case that must be caught, while the fraction of v1's own blob inside the
    pair is ~1. Both boxes are (x1, y1, x2, y2)."""
    ax1, ay1, ax2, ay2 = (float(v) for v in a)
    bx1, by1, bx2, by2 = (float(v) for v in b)
    aa = (ax2 - ax1) * (ay2 - ay1)
    if aa <= 0.0:
        return 0.0
    iw = min(ax2, bx2) - max(ax1, bx1)
    ih = min(ay2, by2) - max(ay1, by1)
    if iw <= 0.0 or ih <= 0.0:
        return 0.0
    return float(iw * ih / aa)


# STACKED_TALL_MIN_HW: a blob at least this many times as tall as it is wide is at
# least TWO GATES TALL. It is condition (0) of v2's row-profile split written out --
# 2 x (1 - band_tol) with the segmenter's own band_tol (gate_segment_v2.SegmentConfig,
# native/detector_v2/gate_v2_core.hpp) -- because a yaw foreshortens a gate's width and
# never its height, so a single gate is at most about one width tall and anything half
# again as tall as that is two of them. Not imported from the segmenter: gate_detector
# must keep working with the native module absent and with the frozen pure-Python
# segmenter, and this is a number the two agree on by construction.
STACKED_TALL_MIN_HW = 2.0 * (1.0 - 0.25)


def _is_v2_observation(o):
    """Did v2 make this observation? Its `method` always begins 'v2+' (_v2_observation);
    every classical regime's begins with the detector tag ('hsv+...')."""
    return str(getattr(o, 'method', '') or '').startswith('v2')


def _v2_stacked_half(o):
    """Is this observation one half of a stacked double gate v2 split?

    `stacked_half` is set by the C++ segmenter (gate_v2_core.hpp
    SegmentConfig::stacked_pair_split) and travels to Python on the candidate tuple. It is
    read through the GateCorners the observation was built from (`_v2_gc`), which is where
    every other per-candidate fact reaches this module. getattr all the way down: the
    frozen pure-Python segmenter never sets the field, and a routing test's stand-in
    object has no `_v2_gc` at all."""
    gc = getattr(o, '_v2_gc', None)
    cand = getattr(gc, 'cand', None)
    return bool(getattr(cand, 'stacked_half', False))


def detector_mode():
    """One of GATE_DETECTOR_MODES: the GATE_DETECTOR_MODE parameter (params.yaml) when it
    names one (an alias such as `hybrid-merge` resolving to its canonical name),
    else DET_CORNERS_V2's own meaning -- 'hybrid-v2-first' on (the hybrid
    v2 originally shipped as, which is what every pre-mode caller meant), 'classical'
    off. Read per call, not frozen at import: DET_CORNERS_V2 is the attribute every
    other path reads and the tests monkeypatch it."""
    m = resolve_mode(params.get('GATE_DETECTOR_MODE', live=True) or '')
    if m is not None:
        return m
    return 'hybrid-v2-first' if DET_CORNERS_V2 else 'classical'


def mode_runs_v2(mode=None):
    """Does this mode put v2 output on the wire? Every mode but 'classical'."""
    return (mode or detector_mode()) != 'classical'


def localize_config():
    """The LocalizeConfig the FLIGHT path gives gate_localize_filter_v2 -- the module's own
    defaults, with the three centre-colour thresholds neutralised unless
    DET_V2_FILTER_CENTRE_RED says otherwise, and the per-frame dedup off unless
    DET_V2_FILTER_DEDUP says otherwise (see those flags)."""
    import dataclasses as _dc
    import gate_localize_filter_v2 as _glf
    cfg = _glf.LocalizeConfig()
    if not DET_V2_FILTER_DEDUP:
        # map_fusion does this after association, on map identity instead of image
        # overlap, and it is the one that runs with the map in hand.
        cfg = _dc.replace(cfg, dedup=False)
    if DET_V2_FILTER_REPROJ_ALPHA > 0.0:
        # max(k*sigma, alpha*side): a noise floor in pixels and a shape tolerance that
        # scales with the figure (see DET_V2_FILTER_REPROJ_SIGMA_PX).
        _floor = DET_V2_FILTER_REPROJ_K * DET_V2_FILTER_REPROJ_SIGMA_PX
        cfg = _dc.replace(cfg, max_reproj_px=_floor, multi_fit_px=_floor,
                          reproj_side_frac=DET_V2_FILTER_REPROJ_ALPHA)
    if DET_V2_FILTER_NORMAL_TILT != cfg.max_normal_tilt:
        # >= 1.0 is "off": |normal_cam[1]| is a unit-vector component.
        cfg = _dc.replace(cfg, max_normal_tilt=max(DET_V2_FILTER_NORMAL_TILT, 1e9)
                          if DET_V2_FILTER_NORMAL_TILT <= 0 else DET_V2_FILTER_NORMAL_TILT)
    if DET_V2_FILTER_MIN_CONFIRMED != cfg.min_confirmed:
        cfg = _dc.replace(cfg, min_confirmed=DET_V2_FILTER_MIN_CONFIRMED)
    if DET_V2_FILTER_REQUIRE_GATE != cfg.require_verdict_gate:
        cfg = _dc.replace(cfg, require_verdict_gate=DET_V2_FILTER_REQUIRE_GATE)
    if DET_V2_FILTER_MIN_HITS != cfg.min_hits:
        # 2 of 10, not 3 of 10: the window is unchanged, the delay before a newly visible
        # gate may be used is one frame shorter (see DET_V2_FILTER_MIN_HITS).
        cfg = _dc.replace(cfg, min_hits=int(DET_V2_FILTER_MIN_HITS))
    import v3_tune                       # V3 sweep tunables (null = untouched, the same object)
    cfg = v3_tune.apply("localize", cfg)
    if DET_V2_FILTER_CENTRE_RED:
        return cfg
    # values no measurement can trip: red dominance is bounded well under 1e6, the margin
    # is ring-minus-centre and cannot fall below -1e6, and a coverage FRACTION is >= 0.
    # ring_red_min joined them on 2026-09-20 -- the whole colour FAMILY, not three of four;
    # with every threshold neutralised `colour_tests_active` is False and the block,
    # including its `no_colour_stats` refusal, is skipped whole.
    return _dc.replace(cfg, hole_red_max=1e6, ring_red_min=-1e6, red_margin_min=-1e6,
                       hole_clear_min=0.0)


def localize_filter_state():
    """What the v2 acceptance filter IS on this path, as one short string for the console
    banner and meta.json -- never a guess and never silence; 'off' is a statement too."""
    if not DET_V2_LOCALIZE_FILTER:
        return 'off (DET_V2_LOCALIZE_FILTER=0)'
    try:
        import gate_localize_filter_v2 as _glf
        cfg = localize_config()
    except Exception as e:                       # noqa: BLE001
        return 'UNAVAILABLE (%s)' % e
    where = 'C++' if getattr(_glf.LocalizeFilter, '__module__', '') == 'gate_v2_native' else 'python'
    return ('on in %s: range %.0f-%.0f m, reproj <= %.1f px, confirmed >= %d, size agree '
            '%.0f%%, %d of %d frames, dedup %s, colour tests %s'
            % (where, cfg.range_min_m, cfg.range_max_m, cfg.multi_fit_px, cfg.min_confirmed,
               100.0 * cfg.size_agree_frac, cfg.min_hits, cfg.window,
               'ON' if cfg.dedup else 'OFF -- map_fusion dedups after association',
               'ON (hole clear >= %.2f, ring red >= %.0f)'
               % (cfg.hole_clear_min, cfg.ring_red_min) if DET_V2_FILTER_CENTRE_RED
               else 'ALL OFF -- segmentation already established red membership'))


class _V2Label(object):
    """What `gate_localize_filter_v2.LocalizeFilter.update` wants for a verdict: anything
    with a `.label`. The observation already carries the judged label, so the frame is
    never judged twice."""
    __slots__ = ('label',)

    def __init__(self, label):
        self.label = label


def _v2_accepted(obs):
    """Did v2 ACCEPT anything on this frame -- i.e. does the classical stage get it?

    The same test `gate_hold._measure_v2` applies to the single gate: a candidate not
    judged 'reject' whose pose v2 trusts (>= 4 independent corners, max reprojection
    <= 2 px, a vertical gate -> `pose_trusted`). Nothing is filtered OUT of the
    published list by this; it only decides whether the other stage also runs."""
    return any(o.verdict != 'reject' and bool(o.pose_trusted) for o in obs)


# DET_V2_FAR_BEARING (default off; start_sequence.py --far-gates-bearing): FAR GATES AS
# BEARING-ONLY SIGHTINGS. Two halves, one flag.
#
#   C++ half (native/detector_v2, SpeedConfig::far_bearing_only): a candidate the v2 speed
#   prune keeps out of the corner extractor -- size-implied range past 25 m, or past the
#   4-candidate area cap -- comes back with a CENTRE instead of nothing at all: no corners,
#   no PnP, no refiner, just the hole or mask centroid and a `far_bearing_only` reason tag.
#   `_v2_observation` turns that centre into a bearing here, exactly as the classical
#   corner-less regimes do (`_nf_backproject`), with `range_trusted=False`.
#
#   Python half (this module, and it works with or without the native path): an EXTRACTED v2
#   gate whose pose solved past the localize window is published with `range_trusted`
#   CLEARED rather than trusted out to RELIABLE_RANGE_M (80 m). Its bearing was never in
#   doubt; its range is one the estimator already refuses to localize from
#   (gate_localize_filter_v2.LOC_MAX_RANGE_M, 20 m), and trusting it past that was the
#   detector and the filter disagreeing about the same gate.
#
#   Since 2026-09-20 this half is the SPECIAL CASE of a rule that no longer belongs to v2:
#   FAR_PUBLISH_MAX_RANGE_M below refuses a trusted range past the same window on EVERY
#   sighting `observe_all` publishes, classical ones included. This flag still matters --
#   it decides what the C++ bothers to extract, and it demotes at the detector rather than
#   at the publish point -- but a far gate now goes out bearing-only with it OFF as well.
#
# The window is LOC_MAX_RANGE_M itself, read the same way gate_localize_filter_v2 reads it,
# so the two cannot drift apart.
DET_V2_FAR_BEARING = params.get('DET_V2_FAR_BEARING')
# DET_V2_LOCALIZE_FILTER (default ON): the v2 ACCEPTANCE FILTER on the FLIGHT path.
#
# `gate_localize_filter_v2` carries the nine tests that decide whether a v2 pose may be
# localized from -- the 2-20 m window (LOC_MAX_RANGE_M), the reprojection bar that grows
# with apparent side, the confirmed-corner count, the normal tilt, the size-vs-pose
# agreement (size_agree_frac 0.25), the red-hole / ring-red / red-margin colour tests, the
# hollow-centre connectivity test (hole_clear_min 0.60 -- the nested "gate seen through
# gate 1" defence) -- plus 3-of-10 persistence and a per-frame dedup.
#
# Until 2026-09-20 NONE of it ran in flight. `observe_all` and `onboard/vision_proc` never
# imported the module; it was constructed only by `gate_v2_native.install()` for the
# offline tools (`tools/replay/v2_quicklook.py`, `corner_recall.py`). Every published v2
# number -- the quick-look's blue boxes, the corner-recall "in window" counts, the
# "402 of 402 gates the localize filter ever used" that justifies prune_max_range_m in
# gate_v2_core.hpp -- was measured THROUGH `passes_static`, a nine-test gate, while the
# board ran a one-test gate (`_observation_verified`). The diagnostics and the flight code
# were not measuring the same detector: board_vs_checkout.md 1.6 and H4, "proven as fact".
#
# WHAT IT GATES HERE: the RANGE, not the emission. `passes_static` answers "may this pose
# localize", and its first refusal is `no_pose` -- so used as an emission filter it would
# delete every pose-less v2 sighting, which is the clipped and merged rings v2 exists to
# recover (GATE_DETECTOR_V2.md: the corners are the PRODUCT, the pose is QA). So a
# candidate the filter refuses is DEMOTED to bearing-only (range_trusted cleared, and the
# gate normal dropped with it -- map_fusion will not fuse attitude off an untrusted
# sighting) with the reason kept in `localize_reason`, instead of being deleted. An
# accepted candidate is untouched. Flight and the offline tools then apply the same tests
# to the same question; what differs is the consequence, and here it is the safer one.
#
# The filter is STATEFUL (3 hits in a 10-frame window), so it lives on the GateDetector,
# is fed every frame in order, and is shown EVERY candidate -- including the ones the
# publish gate will refuse -- or its tracks would be built from an already-filtered stream.
DET_V2_LOCALIZE_FILTER = (params.get('DET_V2_LOCALIZE_FILTER'))

# DET_V2_FILTER_CENTRE_RED (default OFF): the localize filter's COLOUR tests -- all four
# of them since 2026-09-20 evening, the three centre tests and the ring test.
#
#   centre_not_clear   `red_hole` (mean red dominance inside the opening) > hole_red_max
#   red_margin         ring redness minus centre redness < red_margin_min
#   centre_obstructed  `hole_clear_coverage` < hole_clear_min -- the largest connected
#                      non-red region inside the shrunk inner quad, as a share of it
#   ring_not_red       `red_ring` < ring_red_min
#   no_colour_stats    red_hole/red_ring not finite -- with every threshold neutralised
#                      this is a refusal for a missing input, not a test, so the block is
#                      skipped whole (`gate_localize_filter_v2.colour_tests_active`)
#
# THEY REJECT GOOD GATES, and not rarely: gate 1 at 8 m with gate 2 filling its opening is
# the pad, the takeoff and the hover of every course start, and that is exactly the picture
# these three score as an obstructed or red centre. Measured in the field, 2026-09-20 --
# "center red is eliminating good gates and frames". `hole_clear_coverage`'s own docstring
# expects a gate seen through the opening to read ~0.9 because it is an island that leaves
# the surround connected; a gate that FILLS the opening is not an island, and the test has
# no way to tell it from a barrier.
#
# What stays on is what is physically sound and does not depend on what is behind the gate:
# the 2-80 m range window, the size-vs-pose agreement, the reprojection bar, >= 4 confirmed
# corners, the normal tilt, and the persistence window (2 of 10, DET_V2_FILTER_MIN_HITS).
#
# 2026-09-20 evening -- `ring_red_min` and `no_colour_stats` JOINED THEM. The ring test was
# kept on the argument that a red ring is a property of the gate and not of its background,
# and that argument is sound; what is not sound is asking it twice. SEGMENTATION ALREADY
# ESTABLISHED RED MEMBERSHIP: a candidate exists because a red-dominant blob was segmented,
# and under the round-5 C++ (`v2_segverdict.patch`) a candidate whose opening was found as
# an enclosed non-red hole concentric with the ring is hollow BY CONSTRUCTION. Asking the
# same pixels again through `gate_verdict_v2.features` adds a second threshold on the same
# evidence and subtracts nothing. Measured over the 11 flight sessions
# (reports/v1v2_integ/demotions.md 1): `ring_not_red` refused 114 poses, 68 of them on a
# blob the classical detector range-trusted, and ALL 68 agreed with v1's own range to
# within 5 %. ZERO were POISON. `no_colour_stats` refused 232 more, 16 of its 17 with a v1
# fit consistent, 1 POISON. A test with no false-positive catches in 68 tries is not a
# test, it is a tax.
#
# HOW they are turned off: the three thresholds are set to values no measurement can trip,
# on the LocalizeConfig this path builds. That keeps the C++ filter in the loop (passing
# `img_bgr=None` instead would fall the native class back to the Python one) and leaves
# gate_localize_filter_v2 and filter_v2.cpp untouched, which matters because the offline
# tools share them.
#
# The replacement is being built in the C++ (wt-fix2, `v2_segverdict.patch`): segmentation
# hollowness plus per-side ring geometry, which asks whether the RING is a ring rather than
# whether the background is dark. When that lands this flag is how the old test comes back
# for a comparison, not how it stays.
DET_V2_FILTER_CENTRE_RED = params.get('DET_V2_FILTER_CENTRE_RED')

# DET_V2_FILTER_DEDUP (default OFF): the localize filter's per-frame, image-space dedup.
#
# `LocalizeFilter._dedup` keeps one passing detection per image-space gate -- two passing
# detections whose centres are within match_frac of the larger size, the lower-reprojection
# one wins, the other is marked "duplicate". It is off here because MAP_FUSION ALREADY DOES
# IT, after association and on better evidence:
#
#   MapFusion.offer step 2/4 -- "One gate per sighting, one sighting per gate"; two
#   sightings that associate to the same map opening leave the better one matched and the
#   other status='duplicate', and only matched sightings are fused.
#
# The filter's version asks whether two boxes OVERLAP IN THE IMAGE; map_fusion's asks
# whether two sightings are the SAME MAP GATE. The second is the question, and the second
# is the one that runs under the estimator's lock with the map in hand. Doing it twice
# cannot make the map safer; it can only lose a sighting the image-space test confuses for
# a duplicate -- gate 1 and gate 2 at a course start overlap heavily in the image and are
# not the same gate. Measured on the 11 flight sessions
# (reports/v1v2_integ/demotions.md 1): 58 refusals, 34 on a blob the classical detector
# range-trusted, and 33 of those 34 agreed with v1's own range to within 5 %. One was
# POISON. 33 of them were FLOOR.
#
# Set to 1 to restore the image-space dedup (the offline tools that construct their own
# LocalizeConfig keep the module default, True, and are unaffected).
DET_V2_FILTER_DEDUP = params.get('DET_V2_FILTER_DEDUP')

# DET_V2_FILTER_MIN_HITS (default 2): the localize filter's persistence count, in a window
# that stays at 10 frames. The module default is 3 (vision_rx's PENDING_CONFIRM_N).
#
# WHY IT COMES DOWN AND WHY IT DOES NOT COME OFF. Persistence asks "did something that
# looked like a gate sit in the same part of the image for N of the last 10 frames". That
# is a WEAK question, and the measurement says so: over the 11 flight sessions
# (reports/v1v2_integ/demotions.md 1 and 5) it refused 228 poses, 135 on a blob the
# classical detector range-trusted, and 118 of those 135 -- 87 % -- agreed with v1's own
# range to within 5 %. SIX were POISON. It is the least discriminating test in the filter.
# It is also not the defence anyone thinks it is: a nested-hole fit and a merged blob
# persist perfectly, frame after frame, and that is what POISON-N is made of. The size,
# verdict and segmentation tests are what catch those.
#
# 187 of the 228 refusals (82 %) are FIRST-APPEARANCE frames, hits=1 on 104 and hits=2 on
# 124, so the cost is almost entirely the delay before a newly visible gate may be used --
# not mid-track flicker, which is 41. min_hits=2 gives back the hits=2 half at one frame of
# latency instead of two.
#
# What map_fusion does that makes the rest of it redundant, for a MATCHED sighting:
# a per-sighting chi-square NIS against the map (assoc_conf 0.99) so a pose must be
# geometrically consistent with a KNOWN opening to be a candidate at all; a joint
# assignment over up to 4 sightings at the same bar; an ambiguity margin (5.0) that SKIPS a
# sighting whose gate differs between the best and the runner-up assignment; the ESKF's own
# innovation gate inside update_landmark_body; and _deweight, which fuses the k-th fix on a
# gate within tau_c=1 s with k x V. A transient one-frame mis-fit that survives all of that
# is one deweighted update.
#
# WHY NOT 1: while the estimator is LOST (lost_sigma_m 3.5) association is off and every
# ranged sighting with a normal spawns Reloc hypotheses instead, where nothing tests it
# against the map at all. Persistence is the only thing standing there, so it stays on. The
# filter runs in a spawned worker and cannot see the estimator's lost flag, so "on while
# Reloc is active" is implemented as "on, always, at 2" rather than as a channel between
# the two processes -- the flight path gets no new cross-process coupling for this.
DET_V2_FILTER_MIN_HITS = params.get('DET_V2_FILTER_MIN_HITS')

# DET_V2_FILTER_REPROJ_SIGMA_PX / _ALPHA: the localize filter's REPROJECTION bar, as a
# statement about the two error sources instead of a constant.
#
# WHAT THE BAR IS TODAY. `passes_static` refuses a pose whose max residual exceeds
#   max(3.0 px if n_pts >= 6 or 4 corners confirmed else 2.0 px, 0.005 * side_px).
# The side term needs a 400 px gate before it reaches 2 px, so on the 1507 poses this test
# refused over the 11 flight sessions the bar it actually applied was p50 **2.0 px** (min
# 2.0, max 4.3). The CLASSICAL detector's own trust bar on the same picture is
# `_MAX_REPROJ_ERR_PX` = **8.0 px, flat**. v2 was being held to a quarter of v1's tolerance
# and it cost 397 poses that agreed with v1's own range to within 5 %
# (reports/v1v2_integ/demotions.md 1; the residuals refused were p50 4.1 px, p90 11.5).
#
# WHY A CONSTANT IS THE WRONG SHAPE. Two things put residual on a correct fit and they
# scale differently:
#   * CORNER LOCALIZATION NOISE -- where the threshold puts an edge on a blurred ring. It
#     is a PIXEL quantity, set by the optics and the mask, and it does not shrink as the
#     gate gets smaller. Measured: stage1_contour_quad.md 9.1, the refiner-versus-contour
#     side offset over 848 side fits on 212 blobs, +0.409 px mean with **sd 1.402 px**, the
#     same few tenths in every apparent-size bucket. `_SIGMA` is that sd.
#   * MODEL ERROR -- lens residual, a gate that is not exactly planar or exactly square,
#     the pose's own linearisation. This is a FRACTION OF THE FIGURE: the same shape error
#     is more pixels on a bigger square. `_ALPHA` is that fraction.
# The bar is therefore `max(k * sigma, alpha * side)`, and neither number is tuned to these
# logs: k = 2 is the two-sigma allowance anyone would give a noise term, sigma is measured
# on a different corpus by a different agent, and alpha = 0.025 is HALF the 5 % that the
# scorer itself calls "the same pose" (FLOOR_RANGE_TOL) -- a fit may be wrong by half of
# what agreement means. At 60-120 px the bar is 2.8 px, at 250 px 6.3, at 600 px 15.
#
# MEASURED on the refusals, 11 sessions (the sweep is offline: `localize_reason` records
# reproj, n and the bar the filter applied, so a candidate bar can be replayed exactly):
#   in force      admits 20 of them,   2 v1-consistent,   6 POISON  (25 % precision)
#   alpha 0.015   admits 420,         65 v1-consistent, 157 POISON  (29 %)
#   alpha 0.020   admits 756,        201 v1-consistent, 247 POISON  (45 %)
#   **alpha 0.025 admits 1011,       341 v1-consistent, 295 POISON  (54 %)**
#   alpha 0.030   admits 1092,       368 v1-consistent, 324 POISON  (53 %)
#   v1's 8 px     admits 1268,       388 v1-consistent, 431 POISON  (47 %)
# 0.025 is the maximum of the precision curve and it recovers 86 % of what v1's own bar
# would, at better precision than v1's bar. Past it precision falls and POISON climbs.
#
# HOW IT IS SET: both `max_reproj_px` and `multi_fit_px` become k*sigma and
# `reproj_side_frac` becomes alpha, so the bar is exactly max(k*sigma, alpha*side). The
# point-count distinction goes: the noise floor does not know how many corners were fitted,
# and the quantity tested is the MAXIMUM residual, which over more points is larger, not
# smaller, for the same noise. The offline tools keep the module defaults.
DET_V2_FILTER_REPROJ_SIGMA_PX = params.get('DET_V2_FILTER_REPROJ_SIGMA_PX')
DET_V2_FILTER_REPROJ_K = params.get('DET_V2_FILTER_REPROJ_K')
DET_V2_FILTER_REPROJ_ALPHA = params.get('DET_V2_FILTER_REPROJ_ALPHA')

# The three tests that still demote v1-consistent poses, as knobs so they can be MEASURED
# rather than reasoned about. Defaults are the module's own values, so this changes nothing
# until one is set. `localize_reason` records the FIRST test that refuses a pose, so a
# per-reason census tells you which test spoke first, not which one is binding -- the
# reprojection bar was rebuilt on such a census and recovered nothing, because the poses it
# refused were refused again by these (demotions.md 16). The only way to price one of these
# is to run the pipeline without it.
#
#   DET_V2_FILTER_NORMAL_TILT   |normal_cam[1]| bound, default 0.45 (LocalizeConfig's own,
#                               the same bound gate_corners_v2 uses for pose_trusted).
#                               0 or a value >= 1 removes the test: |n_y| cannot exceed 1.
#   DET_V2_FILTER_MIN_CONFIRMED corners at vis == 2 required, default 4. The classical
#                               cascade ranges from four CONTOUR corners with no refiner
#                               confirmation at all, so 4-confirmed is strictly stronger
#                               evidence than v1 demands of itself.
#   DET_V2_FILTER_REQUIRE_GATE  whether verdict must be exactly 'gate', default 1.
DET_V2_FILTER_NORMAL_TILT = params.get('DET_V2_FILTER_NORMAL_TILT')
DET_V2_FILTER_MIN_CONFIRMED = params.get('DET_V2_FILTER_MIN_CONFIRMED')
DET_V2_FILTER_REQUIRE_GATE = params.get('DET_V2_FILTER_REQUIRE_GATE')

_V2_FAR_BEARING_TAG = 'far_bearing_only'          # gate_v2_core.hpp kFAR_BEARING
# The V3 x-ray arm (gate_v2_core.hpp XrConfig, kXRAY; docs/V3_XRAY.md): a GateCorners whose FIRST
# reason is this was extracted only as evidence and is published BEARING-ONLY. Only the C++
# pipeline writes the tag (DET_V3_XR_ENABLE); with it off no GateCorners carries it and the three
# places below that test for it change nothing. This is the Python half of publish_v2.cpp's.
_V2_XRAY_TAG = 'xray_bearing_only'
# DET_V3_SEG_CHROMA (docs/V3_XRAY.md 5f): the trace line the C++ puts on a candidate the chroma
# segmentation added (gate_v2_core.hpp kV3CHROMA). Never present with the arm off.
_V3_CHROMA_TAG = 'v3-chroma: added by the DET_V3_SEG_CHROMA segmentation'


def _v2_gravity_pose(o):
    """The observation's pose was solved from three corners and the frame's vertical (DET_V3_GRAVITY_POSE /
    DET_V3_GRAVITY_DROP_ONE). Such a row does not retire a bearing-only sighting of its blob in `_v2_cap` rule 1:
    the bearing-only row may be a blob V1pV2 publishes whole (a stacked pair merged into one: 0185 frame 2838)."""
    g = getattr(o, '_v2_gc', None)
    pose = getattr(g, 'pose', None) if g is not None else None
    return bool(pose is not None and getattr(pose, 'gravity', False))


def _v3_chroma(o):
    g = getattr(o, '_v2_gc', None)
    cand = getattr(g, 'cand', None) if g is not None else None
    return bool(cand is not None and _V3_CHROMA_TAG in (getattr(cand, 'trace', None) or ()))


# DET_V3_UNION_ARMS (docs/V3_CANDIDATE.md section 7): the trace line the C++ puts on a candidate a
# union arm's segmentation added (gate_v2_core.hpp kV3UNION). Never present with the arm off.
_V3_UNION_TAG = 'v3-union: added by a DET_V3_UNION_ARMS segmentation'
DET_V3_UNION_MAX_CANDIDATES = params.get('DET_V3_UNION_MAX_CANDIDATES')
UNION_DEDUP_IOU = 0.3           # the union dedup against every V1pV2 row: IoU above this, or ...
                                # ... the added box's centre inside the row's box (measured offline,
                                # docs/V3_CANDIDATE.md section 7: the stricter of the two rules tried)


def _v3_union(o):
    g = getattr(o, '_v2_gc', None)
    cand = getattr(g, 'cand', None) if g is not None else None
    return bool(cand is not None and _V3_UNION_TAG in (getattr(cand, 'trace', None) or ()))


# DET_V3_CREF (docs/V3_CANDIDATE.md section 9): the trace line on a flown candidate re-refined on
# chromaticity (gate_v2_core.hpp kV3CREF); never present with it off.
# DET_V3_SEG_CHROMA: the chroma sighting's same-blob IoU, fixed at the validated 0.5 (publish_v2.hpp
# PublishConfig::chroma_same_blob_iou), not the shared MERGE_IOU.
V3_CHROMA_SAME_BLOB_IOU = params.get('DET_V3_CHROMA_SAME_BLOB_IOU')
# DET_V3_PARTIAL_DIM: the partial fit's second chance on a dim ring (params.yaml)
V3_PARTIAL_DIM = bool(params.get('DET_V3_PARTIAL_DIM'))
V3_PARTIAL_DIM_R_MIN = int(params.get('DET_V3_PARTIAL_DIM_R_MIN'))
V3_PARTIAL_DIM_DOM_MIN = int(params.get('DET_V3_PARTIAL_DIM_DOM_MIN'))
V3_PARTIAL_DIM_FRAC = float(params.get('DET_V3_PARTIAL_DIM_FRAC'))
V3_PARTIAL_DIM_GROW = float(params.get('DET_V3_PARTIAL_DIM_GROW'))
V3_PARTIAL_DIM_COS_MAX_OFF = math.cos(math.radians(float(params.get('DET_V3_PARTIAL_DIM_MAX_OFF_DEG'))))
# DET_V3_LOOSE_FIT_YIELDS (params.yaml): a range-trusted classical corner fit whose reprojection error is past
# DET_V3_LOOSE_FIT_PX yields its blob to v2's trusted fit of the same blob (_loose_fit_yield)
V3_LOOSE_FIT_YIELDS = bool(params.get('DET_V3_LOOSE_FIT_YIELDS'))
V3_LOOSE_FIT_PX = float(params.get('DET_V3_LOOSE_FIT_PX'))
# DET_V3_EXPOSURE_NORM (params.yaml): a frame brighter than DET_V3_EXPOSURE_NORM_REF is scaled down to it before
# every stage of the V1pV2 frame (native only: gate_native.NativeGateDetector._expo, frame_driver.cpp)
V3_EXPOSURE_NORM = bool(params.get('DET_V3_EXPOSURE_NORM'))
V3_EXPOSURE_NORM_REF = float(params.get('DET_V3_EXPOSURE_NORM_REF'))
V3_EXPOSURE_NORM_MODE = str(params.get('DET_V3_EXPOSURE_NORM_MODE'))
V3_EXPOSURE_NORM_SIGMA_PX = float(params.get('DET_V3_EXPOSURE_NORM_SIGMA_PX'))
V3_EXPOSURE_NORM_ABOVE = float(params.get('DET_V3_EXPOSURE_NORM_ABOVE'))
V3_WARM_FALLBACK = bool(params.get('DET_V3_WARM_FALLBACK'))
V3_WARM_ABOVE = float(params.get('DET_V3_WARM_ABOVE'))
V3_WARM_R_MIN = int(params.get('DET_V3_WARM_R_MIN'))
V3_WARM_G_MIN = int(params.get('DET_V3_WARM_G_MIN'))
V3_WARM_GB_MIN = int(params.get('DET_V3_WARM_GB_MIN'))
V3_EXPOSURE_NORM_BELOW = float(params.get('DET_V3_EXPOSURE_NORM_BELOW'))
if V3_EXPOSURE_NORM_MODE not in ('local', 'global'):
    raise ValueError("DET_V3_EXPOSURE_NORM_MODE %r: local or global" % V3_EXPOSURE_NORM_MODE)
# DET_V3_PARTIAL_UPRIGHT (params.yaml): the partial fit's vertical from the frame's attitude (partial_vertical)
V3_PARTIAL_UPRIGHT = bool(params.get('DET_V3_PARTIAL_UPRIGHT'))
# DET_V3_SUBSET_CENTRE (params.yaml): a pose-less v2 sighting's centre from its corners and the gate's
# shape, not their mean (subset_centre)
V3_SUBSET_CENTRE = bool(params.get('DET_V3_SUBSET_CENTRE'))
# DET_V3_SUBSET_CENTRE_MAX_SHEAR / DET_V3_FAR_RED_HOLE_MAX (params.yaml): C++ only (publish_v2.cpp / frame_v2.cpp);
# read here to be handed to the native frame (gate_native.frame_config / _publish_cfg), never applied in Python
V3_SUBSET_CENTRE_MAX_SHEAR = float(params.get('DET_V3_SUBSET_CENTRE_MAX_SHEAR'))
V3_FAR_RED_HOLE_MAX = float(params.get('DET_V3_FAR_RED_HOLE_MAX'))
# DET_V3_SUBSET_CENTRE_MAX_STRETCH / DET_V3_UNREFINED_WITHHOLD (params.yaml): C++ only as well (publish_v2.cpp /
# frame_v2.cpp), handed to the native frame, never applied in Python
V3_SUBSET_CENTRE_MAX_STRETCH = float(params.get('DET_V3_SUBSET_CENTRE_MAX_STRETCH'))
V3_UNREFINED_WITHHOLD = bool(params.get('DET_V3_UNREFINED_WITHHOLD'))
# DET_V3_PARTIAL_LEVEL_MAX_TILT_DEG (params.yaml): C++ only (frame_v2.cpp FrameV1pV2::partial, with the level attitude the
# ROS node hands over), handed to the native frame, never applied in Python
V3_PARTIAL_LEVEL_MAX_TILT_DEG = float(params.get('DET_V3_PARTIAL_LEVEL_MAX_TILT_DEG'))
# DET_V2_RING_SPAN (params.yaml): a v2 pose's range is trusted only when its fit spans a ring (ring_span_ok)
V2_RING_SPAN = bool(params.get('DET_V2_RING_SPAN'))
# DET_V2_BEARING_NO_NORMAL (params.yaml): a v2 pose whose range is not trusted publishes no normal. Off: as flown.
V2_BEARING_NO_NORMAL = bool(params.get('DET_V2_BEARING_NO_NORMAL'))


def ring_span_ok(used_mask):
    """DET_V2_RING_SPAN: True when a pose's fit corners (used_mask, 8 slots, inner 0-3 then outer 4-7) hold three or more corners of
    one ring -- a set that spans the gate's plane in both directions. A 2+2 set of one edge (the clipped gate's '+mixed' strip) does
    not: its tilt about that edge, and so the range of the centre ~1 m away, rests on the two rings' relative scale. None: True
    (no mask to judge, as before)."""
    if used_mask is None:
        return True
    m = [bool(x) for x in list(used_mask)[:8]]
    return max(sum(m[0:4]), sum(m[4:8])) >= 3
# DET_V3_PARTIAL_EDGE_ENDS (params.yaml): the partial fit is refused when a horizontal edge runs past a member
# by more than DET_V3_PARTIAL_EDGE_ENDS_MAX of the members' span (partial_edge_overrun)
V3_PARTIAL_EDGE_ENDS = bool(params.get('DET_V3_PARTIAL_EDGE_ENDS'))
V3_PARTIAL_EDGE_ENDS_MAX = float(params.get('DET_V3_PARTIAL_EDGE_ENDS_MAX'))
# DET_V3_PARTIAL_RANGE_CONDITIONING (params.yaml): a partial fit whose own line errors leave a range uncertainty
# past DET_V3_PARTIAL_RANGE_SIGMA_MAX of its range goes out bearing-only (partial_range_sigma,
# partial_condition_demote); DET_V3_PARTIAL_RANGE_LINE_END_PX is the 1-sigma error of a fitted line at each of
# its ends, in px at the calibration's native width
V3_PARTIAL_RANGE_CONDITIONING = bool(params.get('DET_V3_PARTIAL_RANGE_CONDITIONING'))
V3_PARTIAL_RANGE_LINE_END_PX = float(params.get('DET_V3_PARTIAL_RANGE_LINE_END_PX'))
V3_PARTIAL_RANGE_SIGMA_MAX = float(params.get('DET_V3_PARTIAL_RANGE_SIGMA_MAX'))
# DET_V3_STACKED_RIGID / DET_NET_STACKED_RIGID (params.yaml, default OFF): gate 9's two stacked frames solved as one
# rigid object (gate_nine_rigid.py, applied by gate_nine_stage.apply at the end of observe_all's V1pV2 branch and on
# the learned detector's instances). The bars below are the acceptance of a joint fit.
V3_STACKED_RIGID = bool(params.get('DET_V3_STACKED_RIGID'))
NET_STACKED_RIGID = bool(params.get('DET_NET_STACKED_RIGID'))
STACKED_RIGID_SUPPRESS = bool(params.get('DET_V3_STACKED_RIGID_SUPPRESS'))
STACKED_RIGID_MAX_RMS_PX = float(params.get('DET_V3_STACKED_RIGID_MAX_RMS_PX'))
STACKED_RIGID_MAX_PX = float(params.get('DET_V3_STACKED_RIGID_MAX_PX'))
STACKED_RIGID_MIN_DISTINCT = int(params.get('DET_V3_STACKED_RIGID_MIN_DISTINCT'))
STACKED_RIGID_RANGE_SIGMA_MAX = float(params.get('DET_V3_STACKED_RIGID_RANGE_SIGMA_MAX'))
STACKED_RIGID_MAX_SETS = int(params.get('DET_V3_STACKED_RIGID_MAX_SETS'))


def partial_dim_mask(img_bgr, strong):
    """DET_V3_PARTIAL_DIM: the frame's gate mask OR the dim saturated red its absolute floors drop, closed
    with the 5x5 kernel (frame_v2.cpp FrameV1pV2::partial_dim, the same numbers)."""
    import cv2
    b, g, r = [img_bgr[..., i].astype(np.int16) for i in range(3)]
    dom = r - np.maximum(g, b)
    dim = ((r >= V3_PARTIAL_DIM_R_MIN) & (dom >= V3_PARTIAL_DIM_DOM_MIN)
           & (dom.astype(np.float64) >= V3_PARTIAL_DIM_FRAC * r.astype(np.float64))).astype(np.uint8) * 255
    return cv2.morphologyEx(cv2.bitwise_or(strong, dim), cv2.MORPH_CLOSE, _K5)
_V3_CREF_TAG = 'v3-cref: a flown candidate re-refined on chromaticity (DET_V3_CREF_FALLBACK)'
DET_V3_CREF_CHROMA_CANDS = params.get('DET_V3_CREF_CHROMA_CANDS')
DET_V3_CREF_FALLBACK = params.get('DET_V3_CREF_FALLBACK')
DET_V3_CREF_TILT_DEG = params.get('DET_V3_CREF_TILT_DEG')


def _v3_cref(o):
    g = getattr(o, '_v2_gc', None)
    cand = getattr(g, 'cand', None) if g is not None else None
    return bool(cand is not None and _V3_CREF_TAG in (getattr(cand, 'trace', None) or ()))


def cref_tilt_sin():
    """sin(DET_V3_CREF_TILT_DEG) with either DET_V3_CREF switch on, else 0 (off)."""
    if not (DET_V3_CREF_CHROMA_CANDS or DET_V3_CREF_FALLBACK):
        return 0.0
    return math.sin(math.radians(float(DET_V3_CREF_TILT_DEG)))


def cref_publish_cfg():
    """The publish config's DET_V3_CREF keys (publish_v2.hpp PublishConfig::cref_*); {} with it off."""
    s = cref_tilt_sin()
    return {} if s <= 0.0 else {"cref_tilt_sin": s, "chroma_bypass_tilted": 1.0}


def _upright(o, s, upright=None):
    n = getattr(o, 'normal_body_xyz', None)
    return n is None or _gate_upright.tilt_body(n, upright) <= s


def union_dedup(obs):
    """DET_V3_UNION_ARMS' final rule, on observe_all's merged list: every row not from a union arm
    is kept as it is, in place; a union row is kept only where no such row has IoU > UNION_DEDUP_IOU
    with it or holds its centre, and at most DET_V3_UNION_MAX_CANDIDATES of them, largest first.
    With the arm off no row is a union row and the list is returned as it came."""
    un = [o for o in obs if _v3_union(o)]
    if not un:
        return obs
    base = [o.bbox_used for o in obs if not _v3_union(o) and o.bbox_used is not None]

    def dup(b):
        cx, cy = (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0
        return any(_bbox_iou(b, a) > UNION_DEDUP_IOU or (a[0] <= cx <= a[2] and a[1] <= cy <= a[3]) for a in base)

    keep = [o for o in un if o.bbox_used is not None and not dup(o.bbox_used)]
    keep.sort(key=lambda o: -(o.bbox_used[2] - o.bbox_used[0]) * (o.bbox_used[3] - o.bbox_used[1]))
    if DET_V3_UNION_MAX_CANDIDATES > 0:
        keep = keep[:DET_V3_UNION_MAX_CANDIDATES]
    ids = {id(o) for o in keep}
    VIS_OBSERVE_STATS['union_withheld'] = VIS_OBSERVE_STATS.get('union_withheld', 0) + len(un) - len(keep)
    return [o for o in obs if not _v3_union(o) or id(o) in ids]
_V2_FAR_BEARING_WINDOW_M = params.get('LOC_MAX_RANGE_M')

# ------------------------------------------------------------------ THE FAR BOUND (18 m)
# FAR_PUBLISH_MAX_RANGE_M: beyond this NO sighting leaves `observe_all` carrying a trusted
# RANGE, whichever detector produced it. The sighting itself still goes out -- with
# `range_trusted` cleared, the gate normal dropped, and the refusal in `localize_reason`
# ('far 34m >20m') so a log and the quick-look say WHY -- because a far gate's BEARING was
# never in doubt and is the thing the map wants from it.
#
# WHY IT BINDS ON THE CLASSICAL ROWS TOO. Until now the only far bound on this path was the
# v2 acceptance filter's window, and `V1pV2` returns every classical fit UNTOUCHED
# (`_merge_v2_into`), so a v1 row rode through it whatever its range. MEASURED on 0134:
# `V1pV2` published 39 range-trusted fits at 31-76 m, on blobs 25-57 px across. At
# 25 px of apparent outer side, one pixel of segmentation error is ~4 % of the side and so
# ~4 % of the range; the fit is a bearing dressed as a position. The rule the user set is
# about the WORLD, not about a detector -- "a far gate contributes no more than a bearing"
# -- so it is applied to the PUBLISHED list, after the merge, where every sighting of the
# frame is in one place and none of them can get past it.
#
# WHAT IS OUT OF SCOPE: `--gate-detector classical` on its own. It returns from
# `observe_all` before the bound (and `_observe_all_classical` is never touched), so what
# the classical mode alone publishes is byte for byte what it published before. v1's own
# RELIABLE_RANGE_M (80 m) is unchanged; this is a narrower bound applied later, not a
# redefinition of when v1 trusts a fit.
#
# It is LOC_MAX_RANGE_M -- the same number the acceptance filter reads, read the same way,
# so the detector and the filter cannot come to disagree about the same gate.
FAR_PUBLISH_MAX_RANGE_M = params.get('LOC_MAX_RANGE_M')

# DET_V3_NF_PAD_SUPPRESS (default OFF; docs/V3_CANDIDATE.md "Near-field pad suppression"). The
# classical near-field modes (hsv+centroid, hsv+nf-*) publish a "gate" on the red start pad, the
# floor mat or the tarp in the bottom of the frame: 0.63 rows per all-labelled frame on the nine
# label-sweep sessions, ~1700 x 100 px boxes on the bottom edge; on 0185's baseline 300 such rows,
# none ever matched or used as a bearing by the map. With the arm on, a near-field row is WITHHELD
# (not published) when its box touches the bottom edge and not the top, is at least
# NF_PAD_MIN_ASPECT times as wide as it is tall and at most NF_PAD_MAX_H_FRAC of the frame tall, and
# no other sighting on the frame is ranged inside NF_PAD_SEED_M (a real gate that close fills the
# frame, which is what the near-field modes exist for). Applied in observe_all's V1pV2 branch after
# the far bound, so the Python and the native (--native det / --native-det) paths both pass through
# it. NOT in the ROS node's C++ FrameDriver (native/detector_v2/frame_driver.cpp): port it there
# before that node flies it.
DET_V3_NF_PAD_SUPPRESS = params.get('DET_V3_NF_PAD_SUPPRESS')
NF_PAD_EDGE_FRAC = 0.005        # "touches" an edge: within 0.5 % of the frame height of it
NF_PAD_MIN_ASPECT = 6.0
NF_PAD_MAX_H_FRAC = 0.15
NF_PAD_SEED_M = 3.0


def _is_near_field(o):
    m = str(getattr(o, 'method', '') or '')
    return m.startswith('hsv') and ('+centroid' in m or '+nf-' in m)


# DET_V3_NF_CORNER_OUTER_WITHHOLD (default OFF; on in the V3 preset). The near-field 'corner-outer' construction
# (regime 2.5, _nf_opening_center: one convex corner of the OUTER square, the opening put OUTER_HALF along its
# bisector at the coarse area-law scale) is not published. On the closed-loop Gazebo flights of 2026-10-22 (four V3
# flights, normal floor 3) its fused bearings were 10 deg off at the median and 35 deg at p90 (0.7 / 1.5 m across at
# the true range), wrong at every range it claims (2 to 10+ m), and one in five went to the wrong gate; no other
# near-field feature is that bad (nf-pair 2.7 deg, nf-corner-inner 4.9 deg median). Replayed with the fixed map
# model (pose_cov off, the default) withholding it alone takes the course error p90 0.19 -> 0.155 m; with
# --gate-map-pose-cov its ~1.5 m bearing sigma already makes it harmless (no change). The row stays in the classical
# list (`first`); only the published list loses it. Python reference; the C++ is FrameV1pV2::frame (frame_v2.cpp),
# which the worker and the ROS node's FrameDriver both run.
V3_NF_CORNER_OUTER_WITHHOLD = bool(params.get('DET_V3_NF_CORNER_OUTER_WITHHOLD'))


def nf_corner_outer_withheld(o):
    """True for a row DET_V3_NF_CORNER_OUTER_WITHHOLD takes off the published list, whatever the flag."""
    return str(getattr(o, 'method', '') or '').endswith('+nf-corner-outer')


def nf_pad_withheld(obs, img_h):
    """The indices of `obs` that DET_V3_NF_PAD_SUPPRESS withholds (the rule above), whatever the flag."""
    for o in obs:
        if _is_near_field(o):
            continue
        r = getattr(o, 'range_m', None)
        if r is not None and r == r and r < NF_PAD_SEED_M:
            return []
    tol = NF_PAD_EDGE_FRAC * img_h
    out = []
    for i, o in enumerate(obs):
        bb = getattr(o, 'bbox_used', None)
        if bb is None or not _is_near_field(o):
            continue
        x1, y1, x2, y2 = (float(v) for v in bb)
        w, h = x2 - x1, y2 - y1
        if h <= 0 or y2 < img_h - 1 - tol or y1 <= tol:
            continue
        if w / h >= NF_PAD_MIN_ASPECT and h <= NF_PAD_MAX_H_FRAC * img_h:
            out.append(i)
    return out

# --------------------------------------------------------------------------------------
# Camera geometry
# --------------------------------------------------------------------------------------
# IMG_W/IMG_H/CAMERA_H_FOV/FX/FY/CX/CY/CAMERA_TILT come from camera_model
# below. CAMERA_TILT is a MOUNTING angle, not an intrinsic (it does not come
# from the ChArUco solve), but it lives in the same camera_intrinsics.json
# (`camera_tilt_deg`) since it is a property of the same physical mount;
# DET_CAMERA_TILT_DEG still overrides it, same as before.
CAMERA_TILT = _ci.CAMERA_TILT_RAD

# CAM_OFFSET_BODY is the camera's lever arm from the CG (body fwd/right/down,
# metres), the same mount's `camera_offset_body_m` in camera_intrinsics.json,
# loaded by camera_model next to the tilt (VIS_CAM_OFFSET_M overrides, as it
# always did; zero with the sim pinhole). Measured 2026-09-17: (0.12, 0.02,
# 0.013) m on both drones. It is added to every camera-frame POSITION after the
# tilt rotation (_camera_pos_to_body) and never to a direction.
CAM_OFFSET_BODY = np.asarray(_ci.CAM_OFFSET_BODY, dtype=float)
_CAM_OFFSET_ACTIVE = bool(_ci.CAM_OFFSET_ACTIVE)


def _apply_cam_offset(pos_body):
    """Add the camera-to-body lever arm to a BODY-frame POSITION (never to a
    direction). Exact identity (same object) when the lever arm is zero."""
    if not _CAM_OFFSET_ACTIVE:
        return pos_body
    return np.asarray(pos_body, dtype=float) + CAM_OFFSET_BODY

# HISTORICAL (the SIM pinhole, now camera_model's DET_CALIB=0 fallback):
# fx/fy: empirically verified against the same spawn-frame/reference
# check. Deriving fy from image height + a 90deg half-VFoV (fy=180) made a
# real ~1:1-aspect gate render as width/height-based range estimates
# disagreeing by ~87% (22.3m vs 11.9m) -- physically inconsistent. Using
# square pixels (fx=fy=320; true vertical FOV is then ~59deg, not the
# commented 90deg) brought the two independent range estimates to ~5%
# agreement (22.3m vs 21.2m) and matched a reference (23.3m expected vs
# 21.8m computed, ~7% error).
# The camera model (fx, fy, cx, cy, image size, lens distortion) lives in
# camera_model: it is loaded ONCE from calibrate_camera.py's
# camera_intrinsics.json and shared with the cv2-free consumers
# (corner_fusion, r1_controller), which used to carry their own literal copies
# of the sim numbers. DET_CALIB=0 falls back to the sim pinhole those copies
# encoded (fx=fy=320, 640x360, no distortion).
#
# Distortion is threaded into BOTH halves of the geometry here: cv2's
# PnP/projectPoints calls take the coefficients directly (see _dist), and the
# closed-form pinhole paths (backproject_bbox / _nf_backproject) rectify their
# pixel inputs first (see undistort_px), since (u-cx)/fx is only a ray for an
# ideal lens. Measured on flight.mkv at 1920x1080, running the sim intrinsics
# against real footage put a clean 4-corner gate quad at 16-25 px reprojection
# -- past _MAX_REPROJ_ERR_PX, so the pose was thrown away and observe()
# degraded to its bbox-only/centroid fallbacks.
FX, FY = _ci.FX, _ci.FY
CX, CY = _ci.CX, _ci.CY
IMG_W, IMG_H = _ci.IMG_W, _ci.IMG_H
FRAME_SCALE = _ci.FRAME_SCALE            # working width / native width (1.0 unscaled; 0.5 at a 960 tap)
CAMERA_H_FOV = _ci.CAMERA_H_FOV
DIST_COEFFS = _ci.DIST_COEFFS
CALIB_SOURCE = _ci.CALIB_SOURCE          # diagnostics: source file, None => sim pinhole
distort_norm = _ci.distort_norm          # re-exported (gate_prior projects with it)

_DIST_ACTIVE = _ci.DIST_ACTIVE

# Gate real-world size. Tape-measured on a physical gate (2026-09-16): the
# OUTER edge of the red border is 106.25 in and the INNER opening (the
# through-hole the drone flies) is 59 in. The sim's 2720/1500 mm stood here
# until then; the outer was 2 cm too large.
#
# Which edge to measure switches with range/apparent size (see observe()):
#   - FAR/mid gate: the whole outer border is in frame and the inner opening
#     is too few pixels to resolve -> measure the OUTER square.
#   - NEAR gate (outer border clipping off-frame): the outer square is gone
#     but the inner OPENING edge stays visible -> measure that opening, so the
#     range stays correct on final approach.
# Tape measure on a physical gate, 2026-09-16: 106.25 in outer, 59 in opening.
# These replace the 2.72/1.50 the sim used; the outer was 2 cm (0.79 %) large.
GATE_OUTER_SIZE_M = 2.69875       # 106.25 in
GATE_HALF_SIZE_M = GATE_OUTER_SIZE_M / 2.0
GATE_INNER_SIZE_M = 1.49860       # 59 in, inner opening (through-hole) edge length
GATE_INNER_HALF_M = GATE_INNER_SIZE_M / 2.0

CAMERA_MATRIX = np.array([[FX, 0.0, CX], [0.0, FY, CY], [0.0, 0.0, 1.0]])


def _dist():
    """distCoeffs for the cv2 PnP / projectPoints calls. None (OpenCV's
    zero-distortion fast path, and the byte-identical sim behaviour) when no
    calibration is loaded or its coefficients are all zero; the measured
    coefficients otherwise. Read at CALL time so a test can swap the
    calibration after import."""
    return DIST_COEFFS if _DIST_ACTIVE else None


def undistort_px(points_px):
    """Observed pixel points -> IDEAL-PINHOLE pixel points (lens distortion
    removed, same K), for the closed-form paths that turn a pixel into a ray
    with (u-cx)/fx -- that identity holds for an ideal lens only, so a real
    lens has to be rectified first. Identity when no distortion is loaded.

    Returns an (N,2) float array. Points far outside the frame are returned
    unchanged: the distortion model is only fitted inside the image, and
    cv2.undistortPoints' iterative solve does not converge meaningfully beyond
    it (the near-field cascade legitimately constructs opening centers that lie
    off-frame -- see _nf_backproject)."""
    pts = np.asarray(points_px, dtype=np.float64).reshape(-1, 2)
    if not _DIST_ACTIVE:
        return pts
    inside = ((pts[:, 0] >= -IMG_W) & (pts[:, 0] <= 2 * IMG_W)
              & (pts[:, 1] >= -IMG_H) & (pts[:, 1] <= 2 * IMG_H))
    if not inside.any():
        return pts
    out = pts.copy()
    und = cv2.undistortPoints(pts[inside].reshape(-1, 1, 2), CAMERA_MATRIX,
                              DIST_COEFFS, P=CAMERA_MATRIX)
    out[inside] = und.reshape(-1, 2)
    return out

_MIN_AREA_FOR_QUAD = params.get('DET_MIN_QUAD_AREA')

GATE_LABEL = "red square"
MARKER_LABEL = "glowing icon"  # active-gate marker rendered inside the gate (exact glyph/color unconfirmed)

GATE_PROMPTS = (GATE_LABEL, "red square outline")  # labels that carry a known size

# HSV thresholds, BGR->HSV, OpenCV H range 0-179.
# _RED_HSV_RANGES is retained (identity-checked by _hsv_contours as the "gate"
# request, and used by callers/tests as the canonical red spec) but the actual
# gate segmentation now runs through _red_gate_mask (below), which is
# brightness-invariant and does NOT breathe with the active-gate pulse. The
# floors here only matter for the legacy direct-HSV path.
_RED_HSV_RANGES = [((150, 80, 70), (179, 255, 255)), ((0, 80, 70), (12, 255, 255))]

_RED_DOM_MARGIN = 30       # R - max(G,B) >= this  => red-dominant pixel
_RED_DOM_MIN_R = 45        # and R at least this   (reject near-black speckle)
_BRIGHT_RED_RANGES = [((150, 90, 120), (179, 255, 255)),
                      ((0, 90, 120), (12, 255, 255))]

# Signage/arrow rejection (deliverable C). A real gate is a hollow, NEAR-SQUARE
# red RING; the ceiling direction-arrows and the "AI-GP" banner are SOLID and,
# for the banner, WIDE (aspect 2.2-3.8 vs a gate's ~1.0-1.3). Reject a large
# blob only when it is BOTH solid (no through-hole) AND wide -- this keeps every
# near-square marker (a real gate whose thin ring blurred/pulsed into a solid
# patch is still square) and every hollow ring, while dropping banners/arrows.
_GATE_SOLID_ASPECT_LIMIT = 1.8
_HOLE_MIN_FRAC = 0.05      # child-contour area / parent area to count as a hole


DET_C2SEG = params.get('DET_C2SEG')
_RED_CHROMA_MIN = params.get('DET_C2SEG_CHROMA')

# --------------------------------------------------------------------------
# DET_MERGEGUARD -- DEFAULT-ON. Backstop for the same failure
# family: refuse to emit a bbox-only centroid for a NEAR, UNCLIPPED blob that
# is not square. A dragged centroid poisons the landmark map (which averages
# bearings and cannot reject an outlier it is handed); a missed frame costs one
# sample out of hundreds. Full derivation at the firing site in observe().
# DET_MERGEGUARD=0 restores the previous emit-anyway behaviour.
DET_MERGEGUARD = params.get('DET_MERGEGUARD')
# Genuine unclipped spawn gates measure <= 1.33; every broken frame in the
# corpus measures >= 1.37 (1.37 / 1.42 / 1.58 / 1.75). See the firing site.
_MERGE_MAX_ASPECT = params.get('DET_MERGEGUARD_ASPECT')

# --------------------------------------------------------------------------
# DET_C2HYST: CHROMA HYSTERESIS -- the required companion to DET_C2SEG
# --------------------------------------------------------------------------
# DET_C2SEG ALONE IS A REGRESSION AND MUST NOT BE ENABLED WITHOUT THIS.
# Measured: it cuts the course-1 RESOLVABLE-OPENING rate 60% -> 14% while
# retaining ~90% of mask pixels. The lost 10% are not noise -- they are
# concentrated in BLOOM-WASHED RING BARS, so they sever the ring, and
# DET_SHAPEOK depends on exactly that ring integrity. The two features are
# COUPLED; this is the decoupling.
#
# THE FAILURE, MEASURED AT PIXEL LEVEL (rendered full-res, not thumbnails):
# a clean, unoccluded course-1 gate at ~23 m blooms toward white in its upper
# ring. Those pixels keep R - max(G,B) >= 30 (they are bright) but their
# CHROMA falls to 0.08 - 0.33, below the 0.35 gate. The seed mask is then a U
# or C -- on one measured frame the seed spans 39x24 px of a 40x41 px gate,
# i.e. the entire upper 40% of BOTH side bars is gone, not merely the top bar.
# The interior connects to the background, there is no enclosed hole, and the
# annulus test sees "no-opening". The locked-geometry ring-gap bridge cannot
# recover it because the material is absent, not nicked.
#
# WHY A SECOND THRESHOLD CANNOT FIX IT: the washed-bar pixels (chroma
# 0.08-0.33) and the course-2 yellow marker-beam pixels (chroma 0.16-0.27) are
# PHOTOMETRICALLY INSEPARABLE -- their distributions overlap almost entirely.
# Any lower threshold that recovers the bar re-admits the beam. The separation
# is SPATIAL, not photometric, which is what makes hysteresis the right tool:
#   seed       = red-dominant AND chroma >= 0.35   (confident gate pixels)
#   permissive = red-dominant                      (the pre-C2SEG law)
#   result     = the permissive material CONNECTED to a seed, bounded below.
# A bloom-washed bar is contiguous with its own ring's saturated pixels, so it
# is recovered; an isolated warm object has no confident seed adjacent to it,
# so it is not.
#
# THE BOUND -- AND WHY IT NEEDS NO CONSTANT. Unbounded growth is useless here:
# the marker beam is CONTIGUOUS with the gate's bottom bar, so plain
# morphological reconstruction re-merges precisely what DET_C2SEG severed
# (measured: spawn blob returns to 86x153, i.e. exactly the baseline defect).
# Bounding it by geodesic distance or by a slackened bbox both FAIL: every such
# variant plateaus at 47% on course 1, and any bound loose enough to help
# course 1 re-admits the beam (spawn aspect climbs back to 1.5-1.8). A
# thickness bound is FALSIFIED outright -- the beam is 0.87 bar-widths thick,
# THINNER than the ring material it would have to reject.
#
# What does work is the gate's own LOCKED SQUARENESS:
#
#     side     = max(seed_w, seed_h)            # the surviving dimension
#     deficit  = side - min(seed_w, seed_h)     # what bloom ate
#     envelope = the seed's bbox, grown by `deficit` on each side of the SHORT
#                axis only (which end was eaten is unknowable, so both).
#
# The outer border is a SQUARE (2.72 m, LOCKED), so a seed that still spans
# both dimensions has ALREADY captured the gate's full extent and needs no
# growth room, while a seed short in one dimension is short by exactly what
# bloom removed. The rule is therefore SELF-LIMITING: the expansion is
# identically ZERO on a square seed. That is not a tuning coincidence -- it is
# the course-2 spawn case (seed ring intact at 82x82), which is why the beam
# stays severed there while course-1's washed rings are fully restored.
# There is NO free parameter: capping the deficit at 2 or 3 bar-widths changes
# nothing, and capping at 1 makes it worse, so it ships UNCAPPED.
#
# ORDER OF OPERATIONS IS LOAD-BEARING (this was the whole 47% plateau).
# Connectivity must be evaluated on the CLOSED masks. The baseline law is
# CLOSE(dominance | bright), and that 5x5 close is what bridges small ring
# gaps; growing on the UNCLOSED permissive cannot reach a washed segment
# separated from its seed by a 2-3 px gap the baseline would have joined.
# Verification that connectivity is SUFFICIENT: growing on closed masks with
# the envelope removed reproduces the baseline mask EXACTLY (course-1 ring rate
# 60.0% = baseline, spawn blob 86x153 = baseline). So nothing is unreachable in
# principle, and the envelope is doing all and only the bounding work.
#
# MEASURED (scene-deduped corpora; course-1 82 scenes, course-2 24 scenes):
#              course-1 ring   course-2 ring   course-2 spawn blob
#   baseline      60.0%            31.2%           86x153  (merged)
#   DET_C2SEG     14.3%  <-BROKEN  31.2%           82x82
#   + DET_C2HYST    60.0%  restored  50.0%  better   82x83   (still severed)
# Course-1 spawn is 41x40 in ALL THREE modes -- unchanged.
#
# Was DEFAULT-OFF; PROMOTED to default-ON 2026-07-30 as part of the C2 set --
# see the promotion block above DET_C2SEG. Byte-identical when off.
# Inert unless DET_C2SEG is also set
# (with no chroma gate there is no seed/permissive split to reconcile).
#
# NAME: deliberately NOT "DET_HYST" -- that env var is ALREADY TAKEN by the
# 2026-07-18 regime-selection Schmitt trigger,
# which is an unrelated feature on the clipped/near-field selection path.
# Reusing it would have made one env var silently toggle two independent
# features (and, since the later definition wins at import, would have left
# this one permanently dead). Caught during acceptance; do not "simplify" the
# name back.
DET_C2HYST = params.get('DET_C2HYST')

# --------------------------------------------------------------------------
# DET_C2BLOOM: admit BLOWN-OUT ring material into the hysteresis
# --------------------------------------------------------------------------
# WHY DET_C2HYST COULD ONLY RESTORE RING INTEGRITY TO BASELINE, NEVER ABOVE IT.
# The hysteresis grows a confident red SEED into a PERMISSIVE set, and that
# permissive set is "red-dominant" -- the pre-C2SEG law. So it can only ever
# recover material that the BASELINE would also have kept. Baseline course-1
# resolvable-opening rate is 58.1% (665 scenes): ~40% of large blobs have no
# enclosed opening even with every chroma fix applied. That residual is what
# puts DET_SHAPEOK's false-rejection floor at 34.7% ON A COURSE WITH NO
# OCCLUDERS, which in turn is what blocks any honest occlusion measurement --
# an instrument whose false-positive rate is comparable to the quantity being
# measured cannot produce a point estimate.
#
# ADJUDICATED VISUALLY AT FULL RESOLUTION (method law 15), then measured at
# pixel level on the rendered frames. The course-1 `notched`/`no-opening`
# rejections are CLEAN, UNOCCLUDED, CLOSE-RANGE gates whose mask is a U: the
# ring's top bar is missing. In RGB that bar is plainly there -- it is BLOWN
# OUT toward white. Measured on the ring's unmasked top-bar block
# (archive_postaudit_base_1/f0011_t9.28, blob 40x38 px, n=273 px):
#
#     region                     min(R,G,B) p25/p50/p75      dominance p50
#     washed TOP BAR                 208 / 231 / 243              0
#     gate opening interior           16 /  33 /  43              -
#     mean BGR of the washed bar = (225, 213, 215)  -- i.e. WHITE
#
# A blown pixel is ACHROMATIC BY CONSTRUCTION: once two or more channels clip
# at the 8-bit ceiling, the hue information is destroyed in the sensor, not in
# our threshold. Dominance is 0 and chromaticity is 0, so red-dominance AND the
# DET_C2SEG ratio BOTH reject it, and no colour rule of any kind can recover
# it. This is a photometric-saturation problem wearing a segmentation costume.
#
# THE FIX: add blown-out pixels to the PERMISSIVE set only. They are never
# seeds, so a blown region is admitted ONLY when it is spatially connected to
# confident red gate material and falls inside the same locked-squareness
# envelope. Ceiling lights, white signage and the sky have no adjacent red
# seed, so they are never admitted -- the discrimination is SPATIAL, exactly as
# it is for the chroma case. Nothing here is a colour constant: the rule is
# "at the imaging ceiling", which is a property of the camera, not the course.
#
# THRESHOLD. _BLOWN_MIN = 200 means all three channels within 22% of full
# white. It is bracketed on both sides by measurement, not fitted:
#   upper bound from the material it must ADMIT: washed-bar p25 = 208
#   lower bound from the scene it must EXCLUDE: min(R,G,B) p99 over scene
#     pixels away from any gate is 56 (course 1) and 143 (course 2); the share
#     of scene pixels at or above 200 is 0.0% (c1) and 0.9% (c2).
# The gap between 143 and 208 is where 200 sits. Because it is an imaging-
# ceiling property it should carry across courses, but the exposure and tone
# mapping of an unseen venue could move it:
# NEEDS-COURSE-DATA: re-measure min(R,G,B) of blown ring material vs the scene
#   p99 on the COMPETITION course; settled by the vision2_blown.py sweep over
#   any corpus with close-range gates (needs blobs >= ~34 px outer).
#
# Runs the hysteresis growth pass whether or not DET_C2SEG is set, because the
# U-shaped-ring defect is present in the BASELINE segmentation and is not
# caused by the chroma gate. Was DEFAULT-OFF; PROMOTED to default-ON
# 2026-07-30 as part of the C2 set -- see the promotion block above DET_C2SEG.
# Byte-identical to the baseline when DET_C2BLOOM=0.
#
# REAL CAMERA (2026-09-15): DEFAULT FLIPPED TO **OFF** WHENEVER A MEASURED
# CALIBRATION IS LOADED (i.e. we are not in sim). The rescue's premise -- "at
# the imaging ceiling AND adjacent to confident red => it is blown ring
# material" -- does not survive contact with a real venue: a white wall or
# panel seen THROUGH a gate's opening also clips to white and is also adjacent
# to the ring, so the rescue grows across the opening and FILLS IT IN. That
# destroys the one feature that tells a gate from any other red object.
#
# Measured on flight.mkv (1920x1080, 254 frames sampled every 30th):
#   blobs passing the square-annulus test:  152 with the rescue on,
#                                           208 with it off (+37%)
#   a mid-range gate at frame 240:  hole/area 0.04 ('no-opening')  ->  0.31
#     ('ok') -- 0.31 against the gate's true GATE_HOLE_AREA_FRAC of 0.304.
#   red standpipes/hydrants are unaffected (hole/area 0.000 either way).
# The sim default is unchanged (no calibration file => rescue stays ON), so
# sim runs stay byte-identical; DET_C2BLOOM=1 forces it back on with a real
# camera if a venue ever needs it.
DET_C2BLOOM = params.get('DET_C2BLOOM', derived=not CALIB_SOURCE)   # null = the calibration decides
_BLOWN_MIN = params.get('DET_C2BLOOM_MIN')

# --------------------------------------------------------------------------------------
# DET_OPENING -- "a gate has a hole in it" as a per-blob FLAG (never a drop)
# --------------------------------------------------------------------------------------
# A gate is a square ANNULUS. Solid red scene furniture (the venue's red
# standpipes and hydrants, floor banners, signage) is not, and it was being
# detected, observed and then PICKED as the active gate: the existing
# solid-blob rejection in _hsv_contours only fires on ELONGATED blobs
# (`not has_hole and aspect > _GATE_SOLID_ASPECT_LIMIT`), and a hydrant is
# compact (measured aspect 1.11-1.54), so it walks straight through.
#
# This does NOT reject. Measured over the same 254-frame sample, a hard
# "no opening => drop" rule loses no annulus-'ok' gate, but it does drop a few
# MOTION-BLURRED distant gates whose opening smears shut -- and blob fill
# cannot separate those from a hydrant (blurred gates 0.55-0.91, pipes
# 0.45-0.70, overlapping). Losing a real gate on a blurry frame is worse than
# carrying a demoted blob nothing selects, so the verdict is recorded on the
# Detection/GateObservation and consumed by nearest_observation, which prefers
# a blob whose opening is NOT DISPROVEN over one that is.
#
# Tri-state, and the third state carries the honesty:
#   True  -> an opening of at least _OPENING_MIN_FRAC of the blob area is there
#   False -> big enough that an opening MUST have been resolvable, and there is
#            none: solid red furniture
#   None  -> no information (test off, blob CLIPPED so its opening legitimately
#            runs off-frame, or too small to resolve an opening). Treated as
#            "not disproven" everywhere -- never as a demotion.
DET_OPENING = params.get('DET_OPENING')
# Hole must be this fraction of the blob area to count (same bar as the
# existing _HOLE_MIN_FRAC child-contour test). The gate's true ratio is
# GATE_HOLE_AREA_FRAC = 0.304 and real gates measure 0.30-0.32, so 0.05 is a
# floor against speckle, not a fit.
_OPENING_MIN_FRAC = params.get('DET_OPENING_MIN_FRAC')
# Below this blob area an opening cannot be resolved, so absence carries no
# information -> None. Deliberately NOT scaled by the frame size: resolvability
# is an absolute pixel property (can the segmentation carve a hole at all?),
# not a fraction of the image. 400 px of blob is a ~20 px outer edge, whose
# opening is ~11 px across -- comfortably resolvable at any resolution. Same
# bar as _RING_TEST_MIN_AREA_PX, which asks the same question.
_OPENING_MIN_AREA_PX = params.get('DET_OPENING_MIN_AREA_PX')


def _opening_verdict(area_px, holes, clipped):
    """Tri-state opening test for one blob -- see the DET_OPENING block."""
    if not DET_OPENING or clipped:
        return None
    if float(area_px or 0.0) < _OPENING_MIN_AREA_PX:
        return None
    biggest = max((cv2.contourArea(h) for h in (holes or ())), default=0.0)
    return bool(biggest >= _OPENING_MIN_FRAC * float(area_px))


# --------------------------------------------------------------------------------------
# DET_VERIFIED_ONLY -- publish only observations that are demonstrably a gate
# --------------------------------------------------------------------------------------
# DEFAULT ON (2026-09-16). observe() returns None -- so observe_all, and through
# it vision_rx and gate_projection, publish NOTHING for that detection -- unless
# the observation has BOTH:
#   - opening_verified True: the blob HAS the opening a gate must have. False
#     (solid red furniture) and None (clipped, too small to resolve, or unknown)
#     are both refused; "not disproven" is no longer enough.
#   - corners_px: a 4-corner quad fit, i.e. the observation came from a
#     corner-based pose (solvepnp) rather than a bbox / centroid / near-field
#     construction whose "center" is the visible red, not the gate.
#
# This supersedes the flag-don't-drop stance of DET_OPENING for the published
# stream, by choice: an observation that cannot prove it is a gate is not sent
# at all. THE COST IS REAL AND DELIBERATE: every CLIPPED gate reads
# opening_verified None, so the near-field regimes (inner-solvepnp, nf-*,
# centroid, chamfer) never publish -- the vision fix goes silent on final
# approach, exactly when the gate fills the frame. And every bbox-only fallback
# (a far gate whose quad fit was rejected) goes silent too.
#
# Measured 2026-09-16, observe_all over every Nth frame, Bilbo calibration:
#                         observations      frames with any     near frames (a gate
#                         published         observation         >= 100k px) left dark
#   mkv/our_walk.mkv      190 / 1185        245 -> 133          86 / 197
#   mkv/archer_AIGP.mkv    70 /  346         59 ->  42          15 /  54
# Everything published is outer-corner 'solvepnp'. Refusals overlap: our_walk
# 647 opening False (standpipes, signage, the red squares between a gate's own
# border dots), 332 opening None (clipped or under 400 px), 263 without corners.
#
# If DET_OPENING is off there is no opening verdict to require (every blob would
# read None and the stream would go permanently dark), so only the corner fit is
# required then. DET_VERIFIED_ONLY=0 restores publishing everything observe()
# measures.
#
# Two exceptions (2026-09-17, measured on run 0019, 58,677 observations, of which
# the rule above offered 5,003 and 2,979 of the 6,972 frames with a gate blob
# over 8000 px offered nothing):
#   DET_PUBLISH_INNER    a CLIPPED ring whose hole is whole in the frame and
#                        quad-fits (Regime 2, inner-solvepnp) IS the opening
#                        proof, when the fit is plausible for a gate: range
#                        under DET_INNER_MAX_RANGE_M (past ~20 m the "hole" is a
#                        36 px signage feature), the hole at least
#                        DET_INNER_MIN_HOLE_FRAC of the blob's larger side (a
#                        gate's is 0.55), and the normal within
#                        _MAX_GATE_NORMAL_TILT_Z of horizontal. 477 of 1,457
#                        clean inner fits pass on run 0019, 344 in frames that
#                        offered nothing; the range is trusted with a per-fit
#                        range_sigma_m (below).
#   DET_PUBLISH_BEARING  a corner-less observation (nf-*, centroid, bbox-only)
#                        of a blob over DET_BEARING_MIN_AREA_PX whose opening is
#                        not disproven is published as BEARING-ONLY: it keeps
#                        range_trusted=False and its size-derived range is
#                        meaningless (bbox-only median 9.8 m, centroid 1.4 m on
#                        run 0019), so a consumer must re-scale the ray to the
#                        candidate gate's predicted range. 3,991 on run 0019,
#                        in 1,462 frames with no other candidate.
DET_VERIFIED_ONLY = params.get('DET_VERIFIED_ONLY')
DET_PUBLISH_INNER = params.get('DET_PUBLISH_INNER')
DET_PUBLISH_BEARING = params.get('DET_PUBLISH_BEARING')
DET_INNER_MAX_RANGE_M = params.get('DET_INNER_MAX_RANGE_M')
DET_INNER_MIN_HOLE_FRAC = params.get('DET_INNER_MIN_HOLE_FRAC')
DET_BEARING_MIN_AREA_PX = params.get('DET_BEARING_MIN_AREA_PX')


def _observation_verified(obs):
    """DET_VERIFIED_ONLY acceptance test for one GateObservation."""
    # DET_CORNERS_V2 observations are judged on the CORNERS, which are this
    # path's product; the pose is QA. Withholding a gate that shows two good
    # corners because no pose solved would throw away exactly the sightings the
    # v2 path exists to recover (clipped and merged rings). The only hard
    # refusal is the verdict module's own 'reject' -- and even that observation
    # is still RETURNED by detect_and_observe_v2, only unpublished, so a
    # measurement sweep can see what was thrown away and why.
    if obs.uv8 is not None:
        if obs.far_bearing:
            # DET_V2_FAR_BEARING. This detection has no corners because this path CHOSE not
            # to extract them (the size-implied range prune, or the 4-candidate area cap) --
            # so the rule above, which asks for two corners or a trusted pose, would refuse
            # every one of them and the flag would do nothing. The corner-count half is
            # therefore dropped; the verdict half is kept, with one carve-out.
            #
            # The carve-out is 'no_evidence', the verdict's own name for "the score came out
            # low and nothing positive was found". With no corners there is no pose, no
            # reprojection, no ring/hole colour and no range-vs-size agreement, so that
            # branch is where a far emit lands by construction, not by judgement: MEASURED on
            # 0044 frames 1200-1500, 377 emits -> 370 'reject', of which 362 are
            # 'no_evidence' and 8 are 'no_hole'. Refusing them all would be refusing the
            # feature; refusing none would be publishing blobs the verdict positively
            # complained about. So an absence-of-evidence reject publishes and every other
            # reject ('no_hole' with its hard signs, 'sliver', an impossible pose) does not.
            #
            # What stands behind a published far emit is then the SEGMENTER's evidence, which
            # is real and was never withheld: min_area_px, the aspect bounds, the signage
            # rule, and panel_print_kill -- the last of which is the measured defence against
            # printing on a gate's own panel at exactly this apparent size (40-54 px dots,
            # gate_v2_core.hpp SegmentConfig). And the sighting it becomes is bearing-only,
            # so a wrong one costs a ray that associates with no mapped gate, not a bad range.
            return obs.verdict != 'reject' or obs.verdict_reason == 'no_evidence'
        return (obs.verdict != 'reject'
                and (bool(obs.pose_trusted) or int(obs.n_corners or 0) >= 2))
    if obs.corners_px is None and obs.method.endswith("+partial"):
        return DET_PUBLISH_PARTIAL and bool(obs.range_trusted)
    if obs.corners_px is None:
        return (DET_PUBLISH_BEARING and obs.opening_verified is not False
                and float(obs.area_px or 0.0) >= DET_BEARING_MIN_AREA_PX)
    return (obs.opening_verified is True) if DET_OPENING else True


def _v2_filter_view(o, g):
    """What the localize filter is handed for one v2 observation: its GateCorners, except that an
    x-ray candidate's pose is withheld, so the filter's tracks see what they saw with the arm off
    (publish_v2.cpp does the same)."""
    if o.method != 'v2+xray':
        return g
    import copy
    v = copy.copy(g)
    v.pose = None
    v.pose_trusted = False
    return v


def _chroma_hysteresis(seed, perm):
    """Grow `seed` into `perm`, bounded by the LOCKED squareness deficit.

    Both masks must already be CLOSED (see rationale above). Returns the union
    of the seed with every permissive component that touches it, clipped to the
    per-seed-component envelope.

    HOTPATH (2026-07-30): every step below is confined to the per-component
    ENVELOPE RECTANGLE instead of the full frame. The original form allocated a
    full 640x360 `env`, AND-ed the full `perm`, and ran a full-frame
    connectedComponents ONCE PER SEED COMPONENT -- 11 seed components on the
    spawn frame, 23.9 ms of the pass's 25.0 ms, which is exactly the
    GIL-starvation profile that collapses the control cadence near gates.

    The rewrite is EXACTLY equivalent, not an approximation: `cand` is zero
    everywhere outside the envelope rectangle by construction, so its connected
    components outside the rectangle are empty; and the seed component's own
    bounding box is contained in its envelope (dx, dy >= 0, and the clamps only
    ever grow the rectangle toward an image border the seed already sits
    inside), so `lab == i` is fully inside the crop and the `touched` label set
    is identical. Certified by test_c2_hysteresis_roi_equivalence.
    """
    n, lab, st, _ = cv2.connectedComponentsWithStats(seed, 8)
    if n <= 1:
        return seed
    h_img, w_img = seed.shape
    out = seed.copy()
    for i in range(1, n):
        x = int(st[i, cv2.CC_STAT_LEFT])
        y = int(st[i, cv2.CC_STAT_TOP])
        w = int(st[i, cv2.CC_STAT_WIDTH])
        h = int(st[i, cv2.CC_STAT_HEIGHT])
        # The gate's outer border is a locked SQUARE: a seed short in one
        # dimension is short by exactly what bloom ate. Zero on a square seed.
        deficit = max(w, h) - min(w, h)
        dx = deficit if w < h else 0
        dy = deficit if h < w else 0
        r0, r1 = max(y - dy, 0), min(y + h + dy, h_img)
        c0, c1 = max(x - dx, 0), min(x + w + dx, w_img)
        cand = np.ascontiguousarray(perm[r0:r1, c0:c1])
        if not cand.any():
            continue
        n2, lab2 = cv2.connectedComponents(cand, 8)
        if n2 <= 1:
            continue
        touched = lab2[lab[r0:r1, c0:c1] == i]
        touched = np.unique(touched[touched > 0])
        if touched.size == 0:
            continue
        sel = np.zeros(n2, bool)
        sel[touched] = True
        grown = np.where(sel[lab2], np.uint8(255), np.uint8(0))
        np.bitwise_or(out[r0:r1, c0:c1], grown, out=out[r0:r1, c0:c1])
    return out


_K5 = np.ones((5, 5), np.uint8)     # HOTPATH: the ring-bridging close kernel,
                                    # rebuilt every frame before 2026-07-30.

_RED_MASK_FASTPATH = (_RED_DOM_MARGIN >= 1 and _RED_DOM_MIN_R >= 1)


def _red_gate_mask(img_bgr, hsv=None):
    """Brightness-invariant red-gate mask (see rationale above).

    hsv: optional pre-computed cv2.cvtColor(img_bgr, COLOR_BGR2HSV) result, to
    avoid recomputing it when a caller already has it for this exact img_bgr.
    """
    if _RED_MASK_FASTPATH and not (DET_C2SEG or DET_C2HYST or DET_C2BLOOM):
        b8, g8, r8 = cv2.split(img_bgr)
        mask = cv2.bitwise_and(
            cv2.compare(cv2.subtract(r8, cv2.max(g8, b8)),
                        _RED_DOM_MARGIN - 1, cv2.CMP_GT),
            cv2.compare(r8, _RED_DOM_MIN_R - 1, cv2.CMP_GT))
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV) if hsv is None else hsv
        mask = cv2.bitwise_or(mask, _hsv_mask(hsv, _BRIGHT_RED_RANGES))
        return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _K5)
    if _RED_MASK_FASTPATH:
        b8, g8, r8 = cv2.split(img_bgr)
        dom8 = cv2.subtract(r8, cv2.max(g8, b8))
        keep = cv2.bitwise_and(
            cv2.compare(dom8, _RED_DOM_MARGIN - 1, cv2.CMP_GT),
            cv2.compare(r8, _RED_DOM_MIN_R - 1, cv2.CMP_GT))
        perm_keep = keep
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV) if hsv is None else hsv
        bright_raw = _hsv_mask(hsv, _BRIGHT_RED_RANGES)
        if DET_C2SEG:
            keep = cv2.bitwise_and(
                keep, cv2.compare(dom8.astype(np.float32),
                                  _RED_CHROMA_MIN * r8.astype(np.float32),
                                  cv2.CMP_GE))
            bright = cv2.bitwise_and(bright_raw, keep)
        else:
            bright = bright_raw
        mask = cv2.morphologyEx(cv2.bitwise_or(keep, bright),
                                cv2.MORPH_CLOSE, _K5)
        if (DET_C2SEG and DET_C2HYST) or DET_C2BLOOM:
            perm = cv2.bitwise_or(perm_keep, bright_raw)
            if DET_C2BLOOM:
                perm = cv2.bitwise_or(
                    perm, cv2.compare(cv2.min(cv2.min(b8, g8), r8),
                                      _BLOWN_MIN - 1, cv2.CMP_GT))
            perm = cv2.morphologyEx(perm, cv2.MORPH_CLOSE, _K5)
            mask = _chroma_hysteresis(mask, perm)
        return mask
    b = img_bgr[:, :, 0].astype(np.int16)
    g = img_bgr[:, :, 1].astype(np.int16)
    r = img_bgr[:, :, 2].astype(np.int16)
    dom = r - np.maximum(g, b)
    keep = (dom >= _RED_DOM_MARGIN) & (r >= _RED_DOM_MIN_R)
    perm_keep = keep
    if DET_C2SEG:
        # Ratio form of the same test (see above): reject warm-but-not-red
        # pixels that clear the absolute margin only because they are bright.
        keep = keep & (dom.astype(np.float32)
                       >= _RED_CHROMA_MIN * np.maximum(r, 1).astype(np.float32))
    mask = keep.astype(np.uint8) * 255
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV) if hsv is None else hsv
    bright = _hsv_mask(hsv, _BRIGHT_RED_RANGES)
    if DET_C2SEG:
        # The bright-red OR-catch is an ABSOLUTE-floor path (V>=120) and would
        # re-admit exactly the bright warm pixels the chromaticity gate just
        # removed, so it has to carry the same condition.
        bright = cv2.bitwise_and(bright, mask)
    mask = cv2.bitwise_or(mask, bright)
    # Bridge thin cuts in the ring (the blue targeting beam severs the active
    # gate's ring into a C-arc) before contouring, so the external contour is
    # the full square again.
    k5 = _K5
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k5)
    if (DET_C2SEG and DET_C2HYST) or DET_C2BLOOM:
        # Recover bloom-washed ring bars the chroma gate dropped. Connectivity
        # is evaluated on the CLOSED permissive mask -- the close is part of
        # the baseline segmentation law and bridges the 2-3 px gaps that
        # otherwise strand a washed segment from its own seed.
        perm = cv2.bitwise_or(perm_keep.astype(np.uint8) * 255,
                              _hsv_mask(hsv, _BRIGHT_RED_RANGES))
        if DET_C2BLOOM:
            # BLOWN-OUT material: achromatic by construction (channels clipped
            # at the imaging ceiling), so invisible to every colour rule. Only
            # ever PERMISSIVE, never a seed -- it is admitted solely when it is
            # connected to confident red inside the locked-squareness envelope.
            blown = (np.minimum(np.minimum(b, g), r) >= _BLOWN_MIN)
            perm = cv2.bitwise_or(perm, blown.astype(np.uint8) * 255)
        perm = cv2.morphologyEx(perm, cv2.MORPH_CLOSE, k5)
        mask = _chroma_hysteresis(mask, perm)
    return mask
# Inner icon: pixel-sampled hue~90 (cyan) cluster inside the gate at spawn --
# NOT white as initially guessed by eye. Kept loose since exact hue may vary.
_MARKER_HSV_RANGES = [((70, 60, 60), (110, 255, 255))]
_MIN_CONTOUR_AREA = 10
# Ring-vs-solid test (see _hsv_contours): blobs at least this big must have a
# dark opening (red fill fraction of the external contour below the max) or
# they are rejected as solid non-gate objects (ceiling direction arrows).
_RING_TEST_MIN_AREA_PX = 400.0
# Blobs above this red-fill fraction are suspected solid arrows -- but the
# ACTIVE gate's marker (thick red border, small blue core) reaches ~0.86-0.95
# under motion blur and flickered out of detection at exactly this test
# (captured frames), so high-fill blobs are RESCUED when their core
# contains blue pixels (see _hsv_contours); arrows are solid red throughout.
_RING_MAX_FILL_FRAC = 0.85

# --------------------------------------------------------------------------------------
# Geometric sanity filters on candidate gate blobs (robustness against
# spurious/merged/reflection blobs and far background gates).
#
# These were the source of the live "range jumps to 82-93m, once a 207m gate0"
# pollution: tiny thin blobs (glow slivers, reflections, partial far gates)
# pass a bare area>=10 threshold and back-project to huge/absurd ranges. All
# thresholds below were chosen empirically so they keep EVERY real gate in the
# validated spawn frame (min real: area=23, min-dim=8px, aspect=1.33, range
# 109m) while dropping the demonstrably-spurious blobs seen in the probe
# frames (area 11 & 13, a 4px-tall sliver, and a blob back-projecting to 174m).
#
# _GATE_MIN_AREA_PX: real spawn gates bottom out at area=23 (gate4, ~109m);
#   the two spurious probe blobs were area 11 and 13. 18 sits between with
#   margin on both sides.
# _GATE_MIN_DIM_PX: min(w,h) of the blob. The whole 165m course means the
#   farthest possible gate is ~5.3px wide (2.72m * FX / 165m), so 5 is the
#   physical floor; it also kills a 4px-tall reflection sliver. Anything
#   thinner is a streak/reflection, not a gate.
# _GATE_MAX_ASPECT: a square gate, even at a steep viewing incidence, projects
#   to at most ~3:1 before it is effectively edge-on (and its range estimate
#   meaningless). Real spawn gates are <=1.33:1. This is equivalent to
#   requiring the width- and height-based range estimates to agree within 3x.
# MAX_PLAUSIBLE_RANGE_M: the course is ~165m end-to-end, so no gate can be
#   farther than that from the drone. 180m leaves margin for the near-spawn
#   geometry while rejecting the 207m "gate0" and 174m false fixes outright.
# _MAX_REPROJ_ERR_PX: IPPE_SQUARE forces a true-square solution, so a genuine
#   gate marker reprojects tightly (real spawn gates: 0.2-0.25px). A blob that
#   is not actually a square (merged pair, L-shaped reflection) fits poorly;
#   above this we distrust the pose and fall back to bbox range-only.
_GATE_MIN_AREA_PX = 18
_GATE_MIN_DIM_PX = 5
_GATE_MAX_ASPECT = 3.0
MAX_PLAUSIBLE_RANGE_M = 180.0
_MAX_REPROJ_ERR_PX = 8.0

# RELIABLE_RANGE_M: beyond this the gate subtends too few pixels for the
# range/pose to be trustworthy (2.72m * FX / 80m ~= 11px wide; below ~11px the
# quad/pose fit and even the bbox width are dominated by pixel quantization).
# Detections past this are still EMITTED (a receding-chain member is a real
# gate worth tracking as it approaches) but flagged reliable=False so the
# consumer can down-weight or ignore their range instead of letting a far
# chain member flicker the active-gate channel. Validated near gates (spawn
# gate1/gate2 at 23/47m) sit well inside this; the noisy fails (gate3 at 76m)
# sit right at the boundary.
RELIABLE_RANGE_M = 80.0

APPARENT_PX_FLOOR = 16.3    # measured: gates at 76 m and 138 m BOTH read 16.3 px
APPARENT_PX_SIGMA = 2.0     # px: quantization + glow bleed on the edge estimate
# A range is meaningful only if the measured edge stands clear of the floor by
# more than its own noise -- otherwise the true size (hence the range) could be
# anything smaller (larger). 18.3 px == floor + sigma; gate 1 at 47 m (18.7 px)
# still passes, everything at/below the floor is rejected.
RANGE_TRUSTED_MIN_PX = APPARENT_PX_FLOOR + APPARENT_PX_SIGMA


def apparent_edge_px(area_px):
    """Apparent gate edge length in px from the detected contour area (see
    APPARENT_PX_FLOOR). The measurement the range is actually derived from."""
    return math.sqrt(max(float(area_px or 0.0), 0.0))


def range_sigma_frac(area_px):
    """Fractional range uncertainty implied by the apparent-size measurement --
    ONE continuous law, from the measured floor, no thresholds or regimes.

    range = S*fx/px  =>  d(range)/range = d(px)/px. The edge estimate carries
    ~APPARENT_PX_SIGMA of noise, but it also cannot read below APPARENT_PX_FLOOR,
    so as the measured edge approaches the floor the TRUE size (and hence the
    range) becomes unbounded above. Both effects are captured by scaling the
    noise against the MARGIN above the floor:

        sigma_range / range  =  sigma_px / (edge_px - floor_px)

    which yields 9% at 23 m (37.6 px), 23% at 35 m, 83% at 47 m, and diverges to
    bearing-only at the ~53 m floor. Returns inf when the margin is within the
    noise (the range carries no information). This is why the near gate anchors
    the along-track while far gates contribute bearings only -- and why the
    handover is automatic: as gate 0 clips out of frame, gate 1 has closed to
    ~25 m and has become the trusted anchor on its own."""
    margin = apparent_edge_px(area_px) - APPARENT_PX_FLOOR
    if margin <= APPARENT_PX_SIGMA:
        return float('inf')
    return APPARENT_PX_SIGMA / margin

_MAX_GATE_NORMAL_TILT_Z = 0.45

# --gate-upright (DET_GATE_UPRIGHT, gate_upright.py): the frame the upright tests read the normal
# in. Built HERE, at the import, so an unknown name stops the worker (and PREFLIGHT's import)
# before any frame. `upright_for` is what the vision worker calls once a frame, with the attitude
# the frame carries; its result goes to detect() / observe_all() as an ARGUMENT (None = the flown
# body-frame test, which is all `body` ever returns).
import gate_upright as _gate_upright   # noqa: E402
GATE_UPRIGHT = params.get('DET_GATE_UPRIGHT')
GATE_UPRIGHT_TEST = _gate_upright.build(GATE_UPRIGHT)


def frame_brightness(img_bgr, stride=4):
    """DET_V3_EXPOSURE_NORM's brightness: the mean of max(B, G, R) over rows and columns 0, stride, 2 stride, ...
    (native/detector_v2/exposure_norm.cpp frame_brightness, the same integer sum and one division)."""
    if img_bgr is None or img_bgr.size == 0:
        return 0.0
    v = img_bgr[::stride, ::stride].max(axis=2)
    return float(int(v.sum(dtype=np.int64))) / float(v.size)


def smoothed_peak(img_bgr, sigma_px=60.0):
    """The peak of exposure_normalise's local brightness map (native exposure_norm.cpp smoothed_peak)."""
    H, W = img_bgr.shape[:2]
    v = img_bgr.max(axis=2).astype(np.float32)
    small = cv2.resize(v, ((W + 4) // 8, (H + 4) // 8), interpolation=cv2.INTER_AREA)
    return float(cv2.GaussianBlur(small, (0, 0), sigma_px / 8.0).max())


# DET_V3_WARM_FALLBACK never takes these rows from the recoloured frame: both fit the ring's OUTER edge, which the
# recolouring moves outward (the bloom round a clipped ring is warm-clipped too and turns red with it). Measured on the
# 24 lighting variants (docs/V3_EXPOSURE.md section 7): with them, of the 112 offending rows on the new wrong frames,
# 95 were classical full-quad fits and 10 v2 outer fits. The C++ twin is frame_driver.cpp's warm_outer_method.
WARM_OUTER_METHODS = frozenset({'hsv+solvepnp', 'v2+pnp+trusted+outer'})


def warm_recolour(img_bgr, above, sigma_px=60.0, r_min=250, g_min=150, gb_min=80):
    """DET_V3_WARM_FALLBACK's frame (the Python reference of exposure_norm.cpp warm_recolour): on a frame whose
    smoothed brightness peaks above `above`, every pixel with R >= r_min, G >= g_min and G - B >= gb_min (the red ring
    clipped to yellow or orange) gets G := B, so it reads red again; (that frame, True), else (the frame itself, False)."""
    if img_bgr is None or not (smoothed_peak(img_bgr, sigma_px) > above):
        return img_bgr, False
    b, g, r = (img_bgr[..., i].astype(np.int16) for i in range(3))
    m = (r >= r_min) & (g >= g_min) & (g - b >= gb_min)
    if not m.any():
        return img_bgr, False
    out = img_bgr.copy()
    out[..., 1][m] = img_bgr[..., 0][m]
    return out, True


def exposure_normalise(img_bgr, ref, local=True, sigma_px=60.0, stride=4, above=0.0, below=0.0):
    """(the frame divided by max(1, brightness / ref), else the frame object itself when nothing is brighter than
    ref; the smallest gain). The Python reference of native/detector_v2/exposure_norm.cpp (the header has the two
    modes); flight_client/test_exposure_norm.py holds the two equal byte for byte under one OpenCV. The flight path
    calls the C++ (GateDetector._expo), so the worker and the ROS node's FrameDriver cannot differ."""
    if img_bgr is None or not (ref > 0.0):
        return img_bgr, 1.0
    if below > 0.0 and not (frame_brightness(img_bgr, stride) < below):   # DET_V3_EXPOSURE_NORM_BELOW
        return img_bgr, 1.0
    if not local:
        b = frame_brightness(img_bgr, stride)
        if not (b > ref) or not (b > above):
            return img_bgr, 1.0
        g = ref / b
        lut = np.array([min(255, max(0, int(math.floor(v * g + 0.5)))) for v in range(256)], np.uint8)
        return cv2.LUT(img_bgr, lut), g
    H, W = img_bgr.shape[:2]
    v = img_bgr.max(axis=2).astype(np.float32)
    small = cv2.resize(v, ((W + 4) // 8, (H + 4) // 8), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sigma_px / 8.0)
    ref32 = np.float32(ref)
    if not (np.float32(small.max()) > ref32) or not (float(small.max()) > above):
        return img_bgr, 1.0
    gs = np.minimum(np.float32(1.0), ref32 / small)
    gl = cv2.resize(gs, (W, H), interpolation=cv2.INTER_LINEAR)
    out = (img_bgr.astype(np.float32) * gl[..., None] + np.float32(0.5)).astype(np.uint8)
    return out, float(gl.min())


def _ukw(upright):
    """The keyword a call passes an Upright down with: none at all under `body` (upright None), so the
    flown path makes exactly the calls it always made (and a stand-in method without the argument,
    as the routing tests use, still works)."""
    return {} if upright is None else {"upright": upright}


def upright_for(roll, pitch, tilt_delta_rad=0.0):
    """This frame's gate_upright.Upright from its roll, pitch at capture (rad), or None.

    `tilt_delta_rad`: the camera-pitch correction the pad measured (METHOD 5.4, up-positive, added to the
    calibration file's tilt: start_sequence._pitch), 0 until it is measured and under `--camera-pitch file`.
    WHY AN ARGUMENT. The camera-frame vertical (Upright.down_cv) is the body's down turned through the
    mount's tilt. With the FILE's tilt alone it is off by the pad's correction: Gollum 0185 measured +3.49 deg on
    the file's -2.20, so every attitude-vertical fit (DET_V3_PARTIAL_UPRIGHT, DET_V3_GRAVITY_POSE) solved with a
    vertical 3.5 deg wrong in pitch, and ranged the gates high above the axis (gate 9's top frame) 1 m short
    (diagnostics/2026-10-16_v3_hardening_failure_cases, section 9)."""
    return GATE_UPRIGHT_TEST.upright(roll, pitch, CAMERA_TILT + float(tilt_delta_rad))


def _upright_ok(normal_body, upright):
    """The horizontality guard on a body-frame normal: within _MAX_GATE_NORMAL_TILT_Z of horizontal,
    in the body (upright None, the flown test) or levelled (gate_upright)."""
    return _gate_upright.tilt_body(normal_body, upright) <= _MAX_GATE_NORMAL_TILT_Z

# Close-range / clipped-gate detection ---------------------------------------
# On final approach the gate nearly fills or exceeds the camera frame, so only
# part of the red border ring is in view. The full 4-corner quad + solvePnP
# fit then fails (the external contour follows the frame edge, not the gate
# square) and the axis-aligned bbox is truncated -- exactly when the controller
# most needs a fix. Instead of going blind, fall back to tracking the CENTROID
# of the visible red pixels (an estimate of the gate-opening center -> accurate
# bearing) plus a coarse apparent-size range.
#
# A blob is treated as a close/clipped gate when its bbox touches the frame
# border (within _BORDER_MARGIN_PX) AND it is large (area >= _CLOSE_MIN_AREA_PX).
# The large-area requirement separates a genuine NEAR gate -- which subtends
# thousands of px when it clips (a 2.72m gate fills the 360px frame height at
# ~2.4m range) -- from a distant gate that merely nicks the frame edge (tiny
# area, already handled by the normal path). Clipped blobs are exempted from
# the square-aspect plausibility filter, since a partially-visible ring
# legitimately projects to a non-square strip.
_BORDER_MARGIN_PX = 2
_CLOSE_MIN_AREA_PX = 400


def _bbox_touches_border(bbox_xyxy, img_w, img_h, margin=_BORDER_MARGIN_PX):
    """True if the bbox reaches (within `margin` px of) any frame edge -- the
    signature of a gate whose ring is clipped by the field of view."""
    x1, y1, x2, y2 = bbox_xyxy
    return (x1 <= margin or y1 <= margin
            or x2 >= img_w - 1 - margin or y2 >= img_h - 1 - margin)


def _bbox_border_dist(bbox_xyxy, img_w, img_h):
    """Minimum px distance from the bbox to ANY frame edge. `clipped` is exactly
    (dist <= _BORDER_MARGIN_PX); the hysteresis (DET_HYST) reads the continuous
    distance to open a release deadband above that onset."""
    x1, y1, x2, y2 = bbox_xyxy
    return min(x1, y1, img_w - 1 - x2, img_h - 1 - y2)


DET_HYST = params.get('DET_HYST')
# Release margin (px): a CLIPPED blob's bbox must retreat at least this far from
# every frame edge before it reverts to the unclipped OUTER regime. > the onset
# _BORDER_MARGIN_PX (2) by enough to span the per-frame border jitter measured in
# the 3-8 m band (bbox-edge swing ~4-10 px), below the ring's own edge thickness
# so a decisively-receding gate still releases promptly. Env-overridable.
_HYST_RELEASE_MARGIN_PX = params.get('DET_HYST_RELEASE_PX')
# Per-blob memory: nearest bbox-center match radius, and frames a track survives
# unseen before it is dropped (a gate leaving frame / a dropout).
_HYST_TRACK_MATCH_PX = 110.0
_HYST_TRACK_MISS = 4


def _contour_centroid(contour):
    """Centroid of the region enclosed by a contour (cv2 image moments).
    For a red gate RING, findContours(RETR_EXTERNAL) returns the OUTER square
    boundary, so this centroid is the gate-opening center when the whole ring
    is in view, and the visible-region centroid (biased toward the in-frame
    side, but still a usable bearing) when the ring is clipped by the frame
    edge. Falls back to the bounding-rect center for a degenerate contour."""
    m = cv2.moments(contour)
    if abs(m["m00"]) > 1e-6:
        return m["m10"] / m["m00"], m["m01"] / m["m00"]
    x, y, w, h = cv2.boundingRect(contour)
    return x + w / 2.0, y + h / 2.0


def _plausible_gate_blob(bbox_xyxy, area,
                         min_area=_GATE_MIN_AREA_PX,
                         min_dim=_GATE_MIN_DIM_PX,
                         max_aspect=_GATE_MAX_ASPECT):
    """Cheap geometric sanity check on a candidate gate blob BEFORE any
    back-projection. Returns True if the blob could plausibly be a real gate
    (a near-square, non-degenerate patch), False for streaks/slivers/specks
    that would otherwise back-project to spurious ranges. See the threshold
    rationale above."""
    x1, y1, x2, y2 = bbox_xyxy
    w, h = x2 - x1, y2 - y1
    if w <= 0 or h <= 0:
        return False
    if area < min_area:
        return False
    if min(w, h) < min_dim:
        return False
    if max(w, h) / float(min(w, h)) > max_aspect:
        return False
    return True


@dataclass
class Detection:
    bbox_xyxy: tuple  # (x1, y1, x2, y2) pixel coords
    confidence: float
    label: str
    area: float = None
    contour: np.ndarray = None  # cv2 contour points, if available (hsv backend)
    clipped: bool = False       # blob bbox touches a frame edge => gate ring is clipped (near/close approach)
    mask: np.ndarray = None     # DET_SHAPEOK: the full-frame red mask this blob was contoured from. The gate's
                                # OPENING is a hole in the segmented ring, so testing it needs mask pixels --
                                # and the ring-gap bridge (which re-closes a beam-severed C-ring before the
                                # opening is measured) has to operate on those pixels, not on the contour.
    holes: list = None          # DET_SHAPEOK: the blob's child/hole contours, captured from the RETR_CCOMP
                                # hierarchy at contour time. The gate's OPENING is the load-bearing feature of
                                # annulus_consistency and it CANNOT be recovered later from the external
                                # contour alone (re-filling it obliterates the hole), so it has to travel here.
    opening_ok: bool = None     # DET_OPENING tri-state (see its block): True = this blob HAS the opening a gate
                                # must have; False = it is big enough that an opening would have been resolvable
                                # and there is NONE (solid red furniture -- the venue's standpipes/hydrants);
                                # None = no information (test off, blob clipped, or too small to resolve).
                                # A FLAG, never a rejection: nearest_observation demotes False, nothing drops it.


@dataclass
class GateObservation:
    range_m: float
    bearing_az_rad: float   # camera-frame azimuth, right-positive
    bearing_el_rad: float   # camera-frame elevation, down-positive
    pos_body_xyz: np.ndarray  # (fwd, right, down) meters, relative to drone body origin
    bbox_used: tuple
    method: str
    normal_body_xyz: np.ndarray = None    # gate-plane normal in body frame, only set when a quad/pose fit succeeded
    corners_px: np.ndarray = None          # 4x2 ordered pixel corners (TL,TR,BR,BL), if quad-fit succeeded
    reproj_error_px: float = None          # solvePnP reprojection error, sanity check on the pose fit
    area_px: float = None                  # detected blob pixel area -- the most robust nearness cue (bigger = nearer)
    reliable: bool = True                  # False => apparent size too small (range beyond ~RELIABLE_RANGE_M);
                                           # still emitted so a chain member can be tracked over time, but the
                                           # consumer should NOT treat its range/pose as trustworthy (few-pixel noise)
    range_trusted: bool = True             # deliverable B: the BEARING (az/el/pos_body direction) is always
                                           # usable, but the back-projected RANGE is only trustworthy when this
                                           # is True. False => bearing-only (fuse with ~infinite radial noise, or
                                           # use for steering direction only). Clipped detections are NEVER
                                           # range-trusted (the visible sliver's apparent size is meaningless).
                                           # Kept in sync with `reliable`; a separate name so the intent is
                                           # explicit at every consumer.
    stale: bool = False                    # deliverable D: this observation was COASTED (odometry-reprojected
                                           # from the last real sighting through a brief dropout), not detected
                                           # in the current frame. Bearing is extrapolated; treat as steering-only.
    opening_center: bool = False           # NEAR-FIELD REGIME: True iff center_px / the bearing MEASURES THE
                                           # GATE-OPENING CENTER (solvepnp on the ring, inner-solvepnp on the
                                           # opening, or an nf-* geometric construction from visible inner/outer
                                           # edges + the known gate dimensions). False for blob centroids and
                                           # bbox centers, whose "center" is the visible-red sliver, not the
                                           # opening -- the terminal steering law should route on THIS flag
                                           # instead of area/method heuristics.
    nf_feature: str = None                 # near-field regime only: which geometric feature produced the center
                                           # ('pair', 'corner-inner', 'corner-outer', 'strip-beam', 'edge-beam').
    nf_scale_src: str = None               # near-field regime only: where the px/m scale came from --
                                           # 'gap' (measured 1.5 m opening span, best), 'strip' (measured 0.61 m
                                           # member width), or 'area' (coarse single-member area law, worst).
    shape_ok: bool = True                  # DET_SHAPEOK: the blob passed the SQUARE-ANNULUS consistency test
                                           # (exactly one opening, of the locked relative size, concentric, and
                                           # a convex un-notched outer boundary). False => the apparent SIZE is
                                           # corrupted -- merged with another gate, cut by an obstacle, or not a
                                           # gate -- so range_trusted is cleared and only the BEARING is usable.
                                           # POSE-FREE by construction: computed from the blob's own contour
                                           # against LOCKED metric gate geometry, never from an estimated pose or
                                           # a predicted projection, so a drifting state estimate cannot silently
                                           # tighten or loosen it (no self-confirmation path exists).
    shape_reason: str = None               # why shape_ok is what it is: 'ok', 'unresolved' (blob too small for
                                           # the opening to be resolvable -- absence carries no information),
                                           # 'no-opening', 'split-opening', 'hole-frac', 'eccentric', 'notched'.
                                           # An associator can read this to distinguish "I see a gate but cannot
                                           # measure it" from "I see something that is not a gate" -- i.e. to
                                           # leave a gate UNBOUND rather than bind it to whatever else is in frame.
    range_sigma_m: float = None            # DET8: conditioning-derived range 1-sigma (m) from the IPPE fit's
                                           # reprojection covariance (sigma_px^2 (J^T J)^-1 propagated to |t|).
                                           # Set only on a range-trusted DET8 fit; None otherwise. A consumer may
                                           # use it as the honest per-fit radial R (gated behind DET8_COVR in
                                           # vision_rx) so a well-conditioned multi-corner concentric fit earns a
                                           # much tighter range R than a bare side-trapezoid (~29x at 3 m).
    center_px: tuple = None                # TERMINAL IBVS: (u, v) pixel center of the detected gate blob/quad
                                           # in the ORIGINAL frame. Quad-fit -> mean of the ordered corners;
                                           # centroid/bbox path -> the visible-red centroid / bbox center. This
                                           # is the image-space servo input -- the BEARING made explicit in pixels
                                           # (never routed through the world estimate). None only if no detection.
    opening_verified: bool = None          # DET_OPENING, carried through from the source Detection.opening_ok
                                           # (see that field and the DET_OPENING block). False means the blob is
                                           # solid where a gate would be hollow; nearest_observation ranks any
                                           # not-disproven blob (True or None) above a False one, so red scene
                                           # furniture can no longer be selected as the active gate. Advisory:
                                           # the observation is still emitted, and no other consumer is gated
                                           # on it -- an associator may still use the bearing.
    # ---------------------------------------------------------------- DET_CORNERS_V2
    # All None on every observation the classical path emits, so nothing else
    # in the codebase sees a change; set only by detect_and_observe_v2.
    uv8: np.ndarray = None                 # (8,2) float32 DISTORTED pixels, NaN where the corner
                                           # is absent. SLOT ORDER IS gate_corners_v2's, NOT this
                                           # module's: 0-3 INNER opening TL,TR,BR,BL then 4-7
                                           # OUTER border TL,TR,BR,BL (_PNP8_OBJ_8 here is
                                           # outer-first -- anything crossing between the two
                                           # must reorder). `corners_px` carries whichever of the
                                           # two squares is COMPLETE, so it stays a plain 4x2 in
                                           # this module's TL,TR,BR,BL order for every consumer
                                           # that already reads it.
    vis8: np.ndarray = None                # (8,) 0 absent / 1 unconfirmed / 2 confirmed
    pose_trusted: bool = None              # v2's own pose QA (enough corners in general position,
                                           # reprojection inside its bar, normal near horizontal).
                                           # Distinct from `range_trusted`, which additionally
                                           # requires the range to be inside reliable_range_m.
    verdict: str = None                    # gate_verdict_v2.judge_all: 'gate'/'uncertain'/'reject'.
                                           # 'reject' is NOT dropped -- the observation is still
                                           # returned, just not published (_observation_verified).
                                           # 'gate' when that module is not installed yet.
    verdict_score: float = None            # the verdict's score; NaN when there is no judge.
    verdict_reason: str = None             # the verdict's FIRST reason -- the head of the rule
                                           # that fired ('opening_ok', 'no_evidence', 'sliver',
                                           # 'no_hole', ...). Carried because WHY a detection was
                                           # rejected decides whether a far bearing-only emit may
                                           # still be published (_observation_verified): an
                                           # absence-of-evidence reject is not a judgement.
    n_corners: int = None                  # how many of the 8 slots are present (finite uv8).
                                           # THE headline number of this path: 2 is a result.
    reproj_max_px: float = None            # the subset fit's MAX residual (D-23), the statistic
                                           # v2's own trust bar reads. `reproj_error_px` carries
                                           # the fit's RMS (since 2026-09-19; the max before), the
                                           # regime-1 kind of number the pad rule and the fuser's
                                           # reprojection bars were set on.
    merged_junk: bool = None               # segmentation flag: this candidate is a merged blob
                                           # whose outer boundary is partly another gate's.
    split_from: int = None                 # candidate id this one was split off, else None.
    far_bearing: bool = False              # DET_V2_FAR_BEARING: this is a FAR v2 candidate whose
                                           # corners were deliberately never extracted (the speed
                                           # prune / area cap). `uv8` is all-NaN and there is no
                                           # pose by construction, so `n_corners` is 0 and
                                           # `pose_trusted` False -- which is why
                                           # `_observation_verified` has to know: the absence of
                                           # corner evidence here is a choice this path made, not
                                           # a judgement about the blob. `center_px` is the
                                           # candidate's hole/mask centroid and the bearing is
                                           # built from it; the range is size-implied and
                                           # `range_trusted` is always False.
    localize_reason: str = None            # DET_V2_LOCALIZE_FILTER: what
                                           # gate_localize_filter_v2 said about this v2
                                           # candidate's POSE -- 'ok hits=N' when it may
                                           # localize, else the refusal ('range=54.2',
                                           # 'size_range_disagree 51.0 vs 27.3',
                                           # 'centre_obstructed clear=0.41',
                                           # 'persistence hits=1', 'duplicate', ...).
                                           # A refusal has already cleared
                                           # `range_trusted` and dropped the normal by
                                           # the time anyone reads this; the string is
                                           # here so a log can say WHY a sighting went
                                           # out as a bearing. None = the filter did not
                                           # run (a classical observation, or it is off).
    partial_range_sigma_m: float = None    # DET_V3_PARTIAL_RANGE_CONDITIONING: the partial fit's range 1-sigma (m)
                                           # from its own line errors (partial_range_sigma), set on EVERY partial
                                           # fit while the arm is on, kept or demoted; inf = a draw had no
                                           # solution. None: not a partial, or the arm is off.
    corner_conf8: np.ndarray = None        # the learned net's keypoint score of each of the 8 slots (nan: absent), set only
                                           # on a sighting the net made: pose_uncertainty's NetCornerNoise reads it


def backproject_bbox(bbox_xyxy, fx=FX, fy=FY, cx=CX, cy=CY,
                      known_size_m=GATE_OUTER_SIZE_M, camera_tilt_rad=CAMERA_TILT):
    """Pinhole back-projection: pixel bbox -> (range, az, el, pos_body_xyz).

    Range comes from apparent size vs known real size (similar triangles).
    Bearing comes from pixel offset from the principal point.
    The body-frame point applies the inverse of the body->camera tilt rotation
    used in drone_env.py (a rotation about the body y/right axis by CAMERA_TILT),
    then the VIS_CAM_OFFSET_M camera-to-body lever arm (default 0,0,0 = the old
    "camera sits at the body origin" assumption, byte-identical).

    Returns (range_m, az_rad, el_rad, pos_body_xyz np.ndarray[3]).
    """
    x1, y1, x2, y2 = bbox_xyxy
    # Rectify the box against the measured lens before ANY of the pinhole math
    # below: distortion moves the corners, so it biases the apparent size (and
    # hence the range) as well as the bearing. No-op when uncalibrated.
    if _DIST_ACTIVE:
        (x1, y1), (x2, y2) = undistort_px([(x1, y1), (x2, y2)])
    w_px = max(x2 - x1, 1e-6)
    h_px = max(y2 - y1, 1e-6)
    u_c = (x1 + x2) / 2.0
    v_c = (y1 + y2) / 2.0

    range_w = known_size_m * fx / w_px
    range_h = known_size_m * fy / h_px
    # average the two independent size-based range estimates
    range_m = 0.5 * (range_w + range_h)

    az = math.atan2(u_c - cx, fx)   # right-positive
    el = math.atan2(v_c - cy, fy)   # down-positive

    # unit ray in camera frame (x=forward/optical axis, y=right, z=down)
    ray = np.array([1.0, (u_c - cx) / fx, (v_c - cy) / fy])
    ray_unit = ray / np.linalg.norm(ray)
    point_cam = range_m * ray_unit

    # camera -> body: inverse of the body->camera tilt rotation
    # (body->camera was: cam_x = ct*body_x - st*body_z; cam_z = st*body_x + ct*body_z)
    ct, st = math.cos(camera_tilt_rad), math.sin(camera_tilt_rad)
    body_x = ct * point_cam[0] + st * point_cam[2]
    body_y = point_cam[1]
    body_z = -st * point_cam[0] + ct * point_cam[2]

    pos_body_xyz = np.array([body_x, body_y, body_z])
    # VIS_CAM_OFFSET_M lever arm (default 0,0,0 -> this block is skipped and the
    # returns are byte-identical). `range_m` becomes the BODY-origin range; note
    # that with a zero offset |pos_body| == range_m identically (the tilt is a
    # rotation), so this is a pure lever-arm change. az/el stay the CAMERA-frame
    # optical bearings this function has always returned -- exact from pixels,
    # and the lever arm is a position quantity, not a pixel one.
    if _CAM_OFFSET_ACTIVE:
        pos_body_xyz = _apply_cam_offset(pos_body_xyz)
        range_m = float(np.linalg.norm(pos_body_xyz))
    return range_m, az, el, pos_body_xyz


# --------------------------------------------------------------------------
# DET_SHAPEOK: square-annulus consistency (occlusion / merge / distractor test)
# --------------------------------------------------------------------------
# WHY THE EXISTING POSE GUARDS CANNOT DO THIS. observe() already rejects a bad
# pose on reprojection error (_MAX_REPROJ_ERR_PX = 8.0). Measured on the
# course-2 spawn frame, that test is ANTI-DISCRIMINATING:
#
#     blob                                   reproj err   verdict
#     gates 1+2 MERGED into one contour        0.545 px   PASSES -> trusted,
#                                                         range 20.51 m vs a
#                                                         true 28.25 m (-27%)
#     gate 0, correct, range within -1.7%      7.591 px   barely passes
#
# The CORRECT detection reprojects 14x WORSE than the merged one. That is not
# a threshold that needs tuning -- it is the wrong statistic. IPPE_SQUARE is
# *told* the target is a square, so it will happily explain any convex quad as
# a square viewed obliquely; a merged pair of gates is still a convex quad, so
# it fits beautifully and lies confidently. Reprojection error measures "is
# this a quadrilateral", not "is this A GATE".
#
# THE TEST THAT DOES WORK USES THE GATE'S OWN GEOMETRY. A gate is not a square,
# it is a SQUARE ANNULUS: a 2.72 m outer border with a 1.50 m opening. Both
# numbers are LOCKED, and their ratio gives scale-free, colour-free, fully
# course-independent invariants of any genuine, unoccluded gate:
#
#   1. It has EXACTLY ONE hole (the opening).
#   2. hole_area / outer_contour_area = (1.50/2.72)^2 = 0.3041. Both shapes are
#      coplanar, so a homography scales them by the same local Jacobian and the
#      RATIO is stable under viewing angle -- it is not a fronto-parallel-only
#      quantity.
#   3. The hole is CONCENTRIC with the outer square.
#   4. The outer boundary is convex, so contour_area/convex_hull_area ~ 1.
#
# Every failure mode the course-2 environment introduces violates one of these
# WITHOUT reference to any colour or lighting constant:
#   - two gates overlapping along the view ray: the far gate's ring fills the
#     near gate's opening -> the hole is destroyed (measured: gates 1+2 merged,
#     nholes = 0)
#   - a PYLON or structure cutting across the gate: an INTERIOR notch -> the
#     solidity drops, and/or the opening is split into two holes
#   - a solid red distractor (signage, a lit panel): no hole at all
#   - the yellow-streak merge: hole present but the outer area is inflated, so
#     the hole fraction collapses below the band
#
# CRITICALLY, THIS IS AN INTERIOR TEST. The existing clipping machinery
# (_bbox_touches_border, DET_CLIPCOV) keys on truncation AT THE FRAME EDGE,
# which is a predictable image boundary. Occlusion by scene geometry is
# interior and arbitrary, so nothing keyed to the frame border can see it.
# Solidity and the hole test are computed on the contour itself and are
# indifferent to where the truncation occurred.
#
# WHAT FAILURE MEANS: **the observation is NEVER dropped.** A gate that fails
# is still emitted with its BEARING intact -- only `range_trusted` is cleared
# and `shape_ok=False` is set. This is deliberate: a bearing from a partly
# occluded gate is still good (the blob centroid moves far less than its
# apparent size does), whereas its apparent size -- and therefore its range --
# is corrupted, and would be corrupted CONFIDENTLY via the solvepnp path. It
# also gives the consumer a cheap, explicit way to say "I can see something
# there but I cannot measure it", which is what an associator needs in order
# to leave a gate UNASSIGNED rather than bind it to whatever else is available.
#
# TOLERANCES -- derived from the locked ratio, widened by MEASURED spread:
#   hole fraction band 0.15 - 0.55 around the locked 0.3041. In linear terms
#   that is an opening-to-outer side ratio of 0.39 - 0.74 against the locked
#   0.5515, i.e. -29%/+34%. Measured: course-1 gate 0.283, course-2 gate 0
#   0.362 (its outer is chroma-eroded, inflating the ratio), corpus medians
#   0.287 (c1) / 0.149 (c2 -- the low tail IS the merged/occluded population
#   this test exists to catch).
#   concentricity <= 0.15 of the blob's larger side. Measured: 0.034 (c1
#   gate), 0.093 (c2 gate 0), corpus p75 0.06 (c1) / 0.19 (c2).
#   solidity >= 0.85. A convex square gives 1.0; measured 0.953 (c1 gate),
#   0.929 (c2 gate 0), against 0.780 for the merged pair.
#
# APPLICABILITY FLOOR. The opening can only be resolved if it spans enough
# pixels: hole side = 0.5515 * outer side. Below that the absence of a hole is
# a RESOLUTION limit, not evidence of occlusion, and must not be read as a
# failure. The floor is not a new tuned constant -- it is taken from the
# existing trust boundary: range_trusted already requires
# apparent_edge_px >= range_trusted_min_px, so the test is applied exactly
# where trust would otherwise be granted, and stays silent everywhere else.
# Measured justification: a 41 px course-1 gate resolves its hole (0.283); 22
# and 25 px ones do not (nholes=0) and would be wrongly failed.
DET_SHAPEOK = params.get('DET_SHAPEOK')
_SHAPEOK_HOLE_FRAC_LO = params.get('DET_SHAPEOK_HOLE_LO')
_SHAPEOK_HOLE_FRAC_HI = params.get('DET_SHAPEOK_HOLE_HI')
_SHAPEOK_CONC_MAX = params.get('DET_SHAPEOK_CONC')
_SHAPEOK_SOLIDITY_MIN = params.get('DET_SHAPEOK_SOLIDITY')
# Minimum apparent outer side (px) at which the opening is resolvable enough
# that its ABSENCE is informative. From the locked ratio: a hole side of ~8 px
# is the smallest that survives morphology + JPEG, so 8/0.5515 = 14.5 px; the
# measured non-resolving course-1 gates sit at 22-25 px, so use 30 px, which is
# the smallest width at which a hole was actually observed (41 px resolved,
# 25 px did not) with margin. Below this the test returns ok=True, "unresolved".
_SHAPEOK_MIN_OUTER_PX = params.get('DET_SHAPEOK_MIN_PX')
# Locked-geometry expectation, for reference/tests.
GATE_HOLE_AREA_FRAC = (GATE_INNER_SIZE_M / GATE_OUTER_SIZE_M) ** 2   # 0.3041
# Ring bar width as a fraction of the outer side, from LOCKED geometry:
# (2.72 - 1.50)/2 / 2.72. Scale-free, so it converts an apparent outer size in
# pixels into the bar width in pixels at any range. Used to size the ring-gap
# bridging kernel (see annulus_consistency) -- NOT a tuned constant.
_GATE_BAR_FRAC = ((GATE_OUTER_SIZE_M - GATE_INNER_SIZE_M) / 2.0) / GATE_OUTER_SIZE_M  # 0.2243
_SHAPEOK_BRIDGE = params.get('DET_SHAPEOK_BRIDGE')

# --------------------------------------------------------------------------
# DET_SHAPE2: cut DET_SHAPEOK's FALSE-REJECTION FLOOR
# --------------------------------------------------------------------------
# THE PROBLEM. On a 665-scene course-1 control -- a course with NO
# view-blocking obstacles, so EVERY rejection is by construction FALSE --
# DET_SHAPEOK rejected 34.6% of testable blobs. That floor is comparable to the
# occlusion rate it is supposed to measure, which makes it useless both as a
# trust gate (it would throw away a third of good range fixes) and as an
# instrument (an occlusion estimate cannot be read off it). It is also
# INHERENT to the annulus test, not induced by segmentation: the rate is
# identical with and without DET_C2SEG/DET_C2HYST (40 vs 39 `notched`, 26 vs
# 26 `hole-frac`).
#
# Two independent causes were localised by rendering the rejections at FULL
# RESOLUTION (never thumbnails), and DET_SHAPE2 fixes both. Neither fix
# introduces a tuned constant; both are derived from the LOCKED geometry.
#
# (a) ORDERING BUG -- convexity was measured on the UNBRIDGED ring.
#     See the comment at the solidity test in annulus_consistency.
#     `notched` 39 -> 23.
#
# (b) THE HOLE-FRACTION BAND WAS CENTRED ON AN UNREACHABLE IDEAL.
#     The band [0.15, 0.55] was placed around the locked ideal
#     (1.50/2.72)^2 = 0.3041. But that ideal assumes an infinitely thin
#     segmentation of the ring. Real gates are measured AFTER morphology: the
#     mask's 5x5 close plus the bar-width ring bridge thicken the ring INWARD,
#     shrinking the opening. A close with a k x k kernel eats ~k/2 off each
#     side of the hole, and k is the locked bar width, so the expected
#     POST-MORPHOLOGY opening is
#
#         (INNER_FRAC - BAR_FRAC/2) = 0.5515 - 0.1122 = 0.4393  (linear)
#         -> hole_frac = 0.4393^2 = 0.1930                      (area)
#
#     That is a PREDICTION from locked geometry, and it is confirmed on the
#     control: course-1 clean gates measure a hole_frac MEDIAN of 0.183-0.223
#     across every size band (23-44 blobs each) against the predicted 0.193 --
#     and, being driven by a kernel that scales with apparent size, the deficit
#     is correctly size-INDEPENDENT, which a constant-pixel bloom model would
#     not have produced. The old 0.15 floor sat just under a distribution
#     centred at 0.20, so it clipped its lower tail: 18.5% of CLEAN gates.
#
#     The new floor keeps the ORIGINAL's relative tolerance (its [0.15, 0.55]
#     is -29%/+34% in LINEAR terms about 0.5515) and re-centres it on the
#     corrected expectation: (0.4393 * 0.71)^2 = 0.097.
#
#     Not fitted: anything <= 0.12 gives an identical 14.1% course-1 floor, so
#     the derived value sits on a PLATEAU on the control course rather than a
#     knife edge. A separation-maximising choice (0.12, giving +28.6 pp instead
#     of +24.0) was REJECTED -- picking a threshold by course-2 outcome is
#     exactly the dev-course overfitting this campaign has been bitten by.
#     The UPPER bound is left untouched: it currently fires on 0.0% of course-1
#     blobs (0.45/0.55/0.65 give identical results), so there is no evidence to
#     move it on.
#
# MEASURED (real detector path, DET_C2SEG+DET_C2HYST on):
#                     course-1 FALSE floor   c1 trusted fixes   course-2 rej
#   DET_SHAPEOK              34.6%                 177             55.9%
#   + DET_SHAPE2             14.1%                 207             38.2%
#   course-2 minus course-1 separation: +21.4 pp -> +24.0 pp
# DEFAULT-OFF, byte-identical when off.
DET_SHAPE2 = params.get('DET_SHAPE2')
# Post-morphology hole-fraction floor, DERIVED (see above) -- never a literal.
_SHAPE2_HOLE_LO = float(params.get(
    'DET_SHAPE2_HOLE_LO',
    derived=((GATE_INNER_SIZE_M / GATE_OUTER_SIZE_M - _GATE_BAR_FRAC / 2.0) * 0.71) ** 2))


def _bridged_blob(contour, mask, close_k):
    """The blob's own region, ring-gap-bridged, as (contour, area).

    Used by DET_SHAPE2 so convexity is measured on the REPAIRED ring. Returns
    None when the blob cannot be isolated. Pose-free: pixels and locked
    geometry only.
    """
    if mask is None or contour is None:
        return None
    x, y, w, h = cv2.boundingRect(contour)
    pad = max(4, close_k + 2)
    y0, y1 = max(y - pad, 0), min(y + h + pad, mask.shape[0])
    x0, x1 = max(x - pad, 0), min(x + w + pad, mask.shape[1])
    if y1 <= y0 or x1 <= x0:
        return None
    own = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.drawContours(own, [(contour.reshape(-1, 2) - np.array([x0, y0])
                            ).reshape(-1, 1, 2).astype(np.int32)], -1, 255, -1)
    sub = cv2.bitwise_and(mask[y0:y1, x0:x1], own)
    br = cv2.morphologyEx(sub, cv2.MORPH_CLOSE,
                          np.ones((close_k, close_k), np.uint8))
    cs, _ = cv2.findContours(br, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea)
    return c, float(cv2.contourArea(c))


def annulus_consistency(contour, holes=None, mask=None, bridge=None):
    """Square-annulus consistency test (see rationale above).

    contour: the OUTER (top-level) contour of the candidate blob.
    holes:   iterable of child/hole contours belonging to it. If None and a
             `mask` is given, the holes are recovered by re-contouring the
             blob's own filled region (used when the caller only kept the
             external contour).

    Returns (ok: bool, reason: str, stats: dict). `ok` is True when the blob is
    consistent with a genuine square annulus of the LOCKED gate geometry, or
    when the blob is too small for the test to mean anything ("unresolved").
    A False result means the blob's APPARENT SIZE is untrustworthy -- merged,
    occluded, or not a gate -- and its range must not be trusted.
    """
    stats = {"nholes": 0, "hole_frac": 0.0, "conc": float("nan"),
             "solidity": float("nan"), "outer_px": 0.0}
    if contour is None or len(contour) < 4:
        return False, "no-contour", stats
    area = float(cv2.contourArea(contour))
    if area <= 0.0:
        return False, "degenerate", stats
    x, y, w, h = cv2.boundingRect(contour)
    outer_px = float(max(w, h))
    stats["outer_px"] = outer_px

    hull = cv2.convexHull(contour)
    hull_area = float(cv2.contourArea(hull))
    solidity = area / max(hull_area, 1e-9)
    stats["solidity"] = solidity

    # Below the resolvability floor the opening simply cannot be seen, so its
    # absence carries no information. Report ok (with the reason recorded) and
    # let the existing apparent-size trust floor do its job.
    if outer_px < _SHAPEOK_MIN_OUTER_PX:
        return True, "unresolved", stats

    # DET_SHAPE2 (a): MEASURE CONVEXITY ON THE BRIDGED RING.
    # The solidity test below was evaluated on the RAW contour while the
    # locked-geometry ring-gap bridge ran ~20 lines LATER and fed only hole
    # detection. So a blob was called "notched" on the UNBRIDGED ring -- and
    # the two things that break the ring are exactly what the bridge exists to
    # repair: a bloom-washed top bar (measured on course 1: clean gates at
    # 24-26 m whose top bar renders near-WHITE, R~=G~=B, and drops out of the
    # red-dominance mask, leaving a U) and the cyan targeting beam cutting the
    # ring at close range. Bridging first collapses `notched` 39 -> 23 on a
    # 665-scene course-1 control that contains NO occluders, i.e. where every
    # rejection is by construction FALSE.
    # The kernel is unchanged (the locked bar width), so no new constant is
    # introduced, and the risk that it also seals a GENUINE occlusion was
    # measured rather than assumed: course-2 rejections move only 55.9% ->
    # 55.3% under (a) alone, so real occluders are wider than the bar and
    # survive.
    if DET_SHAPE2 and mask is not None:
        _k = max(3, int(round(_GATE_BAR_FRAC * outer_px)) | 1)
        _br = _bridged_blob(contour, mask, _k)
        if _br is not None:
            _bc, _ba = _br
            if _ba > 0:
                _bh = float(cv2.contourArea(cv2.convexHull(_bc)))
                solidity = _ba / max(_bh, 1e-9)
                stats["solidity"] = solidity

    # INTERIOR TRUNCATION: a pylon/structure cutting the blob leaves a notch,
    # which a convex square cannot have. Frame-edge clipping is handled
    # elsewhere; this catches the interior case that no border test can see.
    if solidity < _SHAPEOK_SOLIDITY_MIN:
        return False, "notched", stats

    # RING-GAP BRIDGING BEFORE THE OPENING IS TESTED. The mask's fixed 5x5
    # close bridges the blue targeting beam at the size it was tuned for, but
    # the beam's width in PIXELS scales with apparent gate size, so on a near
    # gate the cut survives, the ring renders as a C, and its interior connects
    # to the background -- there is then no enclosed hole at all. Measured on
    # the course-1 archive that is 13 of 14 rejections, and they are CLEAN,
    # UNOCCLUDED gates (nholes=0, solidity 0.49-0.55): a false-rejection class,
    # and it hits exactly the near-approach gates whose range matters most.
    #
    # Bridge with a kernel scaled from LOCKED geometry rather than a tuned
    # constant: the ring's bar width is (2.72-1.50)/2 = 0.61 m, i.e.
    # 0.61/2.72 = 0.224 of the outer side, at ANY range. A gap narrower than
    # the bar cannot be a real opening -- the opening is 1.5 m wide, 2.5x the
    # bar -- so closing at ~the bar width restores the ring without ever
    # sealing a genuine 1.5 m opening. This is scale-free and course-free.
    use_bridge = _SHAPEOK_BRIDGE if bridge is None else bridge
    if use_bridge and mask is not None:
        k = int(round(_GATE_BAR_FRAC * outer_px))
        k = max(3, k | 1)                       # odd, >=3
        bridged = _holes_of(contour, mask, close_k=k)
        # Bridging can only ADD/enlarge an opening, never invent one where the
        # ring is genuinely absent, so prefer it when it finds anything.
        if bridged:
            holes = bridged
    if holes is None:
        holes = _holes_of(contour, mask)
    hs = []
    for hc in (holes or ()):
        ha = float(cv2.contourArea(hc))
        if ha > _HOLE_MIN_FRAC * area:
            hs.append((ha, hc))
    hs.sort(key=lambda t: -t[0])
    stats["nholes"] = len(hs)

    if not hs:
        # The opening is resolvable in principle but absent: the ring is filled
        # by an overlapping gate, blocked by an obstacle, or this is a solid
        # non-gate object.
        return False, "no-opening", stats
    if len(hs) > 1:
        # A single opening cannot render as two disjoint holes unless something
        # crosses it (obstacle) or two gates' rings interleave.
        return False, "split-opening", stats

    ha, hc = hs[0]
    frac = ha / area
    stats["hole_frac"] = frac
    lo_frac = _SHAPE2_HOLE_LO if DET_SHAPE2 else _SHAPEOK_HOLE_FRAC_LO
    if not (lo_frac <= frac <= _SHAPEOK_HOLE_FRAC_HI):
        # The opening is the wrong size relative to the border: the outer
        # contour has been inflated by a merge, or eroded/occluded.
        return False, "hole-frac", stats

    m = cv2.moments(contour)
    oc = (m["m10"] / m["m00"], m["m01"] / m["m00"]) if abs(m["m00"]) > 1e-9 \
        else (x + w / 2.0, y + h / 2.0)
    mh = cv2.moments(hc)
    if abs(mh["m00"]) > 1e-9:
        hcen = (mh["m10"] / mh["m00"], mh["m01"] / mh["m00"])
        conc = math.hypot(hcen[0] - oc[0], hcen[1] - oc[1]) / max(outer_px, 1.0)
        stats["conc"] = conc
        if conc > _SHAPEOK_CONC_MAX:
            return False, "eccentric", stats
    return True, "ok", stats


def _holes_of(contour, mask=None, close_k=0):
    """Recover a blob's hole (opening) contours from the RED MASK.

    The opening is a hole in the SEGMENTED RING, so it has to be measured on
    the mask -- the blob's external contour cannot supply it (re-filling that
    contour obliterates the hole; re-stroking it just re-encloses the whole
    outer square). `mask` is the full-frame red mask; the blob's own bbox
    region is cropped out, optionally closed with a `close_k` kernel to bridge
    ring gaps (see the caller), and re-contoured with RETR_CCOMP.
    Returns [] when no mask is available.
    """
    if mask is None:
        return []
    x, y, w, h = cv2.boundingRect(contour)
    pad = max(4, close_k + 2)
    y0, y1 = max(y - pad, 0), min(y + h + pad, mask.shape[0])
    x0, x1 = max(x - pad, 0), min(x + w + pad, mask.shape[1])
    if y1 <= y0 or x1 <= x0:
        return []
    # Isolate THIS blob: keep only mask pixels inside its own filled outline,
    # so a neighbouring blob's pixels cannot seal or fake an opening.
    own = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.drawContours(own, [(contour.reshape(-1, 2) - np.array([x0, y0])
                            ).reshape(-1, 1, 2).astype(np.int32)], -1, 255, -1)
    sub = cv2.bitwise_and(mask[y0:y1, x0:x1], own)
    if close_k >= 3:
        sub = cv2.morphologyEx(sub, cv2.MORPH_CLOSE,
                               np.ones((close_k, close_k), np.uint8))
    cs, hi = cv2.findContours(sub, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hi is None:
        return []
    hi = hi[0]
    return [c + np.array([x0, y0]).reshape(1, 1, 2)
            for i, c in enumerate(cs) if hi[i][3] != -1]


def _order_quad_tl_tr_br_bl(pts):
    """Order 4 unordered 2D points as (top-left, top-right, bottom-right,
    bottom-left) using the standard sum/difference trick: TL has the
    smallest (u+v), BR the largest (u+v), TR the largest (u-v), BL the
    smallest (u-v). Works for axis-aligned and moderately rotated/skewed
    quads (parallelograms/trapezoids), which is what an off-angle square
    gate projects to."""
    pts = np.asarray(pts, dtype=np.float64).reshape(4, 2)
    s = pts.sum(axis=1)
    d = pts[:, 0] - pts[:, 1]
    idx = (np.argmin(s), np.argmax(d), np.argmax(s), np.argmin(d))
    if len(set(idx)) != 4:        # a thin or ~45-deg quad: one vertex won twice, a corner is missing
        return None
    return pts[list(idx)]


def quad_corners_from_contour(contour, min_area=_MIN_AREA_FOR_QUAD):
    """Fit a 4-corner quadrilateral (general parallelogram/trapezoid, not
    forced to axis-aligned) to a contour via polygon approximation, for
    off-angle gates where the true projection isn't a rectangle. Returns
    ordered (TL,TR,BR,BL) 4x2 array, or None if the contour is too small for
    a meaningful corner fit or doesn't reduce to a clean quad."""
    area = cv2.contourArea(contour)
    if area < min_area:
        return None
    peri = cv2.arcLength(contour, True)
    if peri <= 0:
        return None
    hull = cv2.convexHull(contour)
    for eps_frac in (0.02, 0.03, 0.05, 0.08, 0.12, 0.18):
        approx = cv2.approxPolyDP(hull, eps_frac * peri, True)
        # Require a convex quad: a real gate square always projects convex;
        # a non-convex/self-intersecting 4-gon indicates a merged or partial
        # blob whose "corners" don't correspond to the gate square, which would
        # give IPPE_SQUARE a garbage pose. (hull is already convex, so this is
        # a cheap belt-and-suspenders guard against a degenerate approx.)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            quad = _order_quad_tl_tr_br_bl(approx.reshape(-1, 2))
            if quad is not None:
                return quad
    return None


# --------------------------------------------------------------------------
# LINE/EDGE-BASED SUB-PIXEL CORNER EXTRACTION (deliverable 2)
# --------------------------------------------------------------------------
# The gate is a square RING. approxPolyDP (quad_corners_from_contour) picks
# corners from ACTUAL CONTOUR VERTICES, so every corner carries the full
# quantization + glow-bleed noise of a single pixel, and a corner that is
# rounded off by blur/JPEG simply is not in the point set. That noise is what
# makes the pose fit flip between the solvepnp / inner / bbox methods frame to
# frame (observed: range jumping 13.8 <-> 16.8 <-> 17.5 m on one approach).
#
# The objective fix is the standard one for square fiducials (it is what ArUco's
# CORNER_REFINE_CONTOUR does): a corner is not a pixel, it is the INTERSECTION
# OF TWO EDGE LINES. Each edge of the ring is tens of contour points; fitting a
# line to all of them averages their independent noise down by ~sqrt(N) and
# yields a sub-pixel corner, INCLUDING corners that blur rounded off entirely.
#
# It also degrades correctly under clipping, which is the point: an edge that
# runs off the frame still fits a line from the part that remains, so the
# corner where two such lines meet is recoverable even though NEITHER the blob
# extent nor the bbox can see it. Edges lying ALONG the frame border are not
# gate edges at all (they are the FOV cutting the ring), so they are detected
# and rejected -- fitting them would drag the quad onto the image boundary.
#
# Falls back to the contour path when fewer than 4 real edges are recoverable.
_LINE_FIT_MIN_AREA = 200      # below this the ring is too few px for 4 line fits
_LINE_FIT_MIN_PTS = 4         # min contour points to fit one edge line
_LINE_BORDER_MARGIN_PX = 2    # an edge this close to the frame edge is the FOV, not the gate
_LINE_MAX_CORNER_SHIFT_PX = 6.0   # sanity: refined corner must stay near the coarse one


def _fit_line_tls(pts):
    """Total-least-squares line through 2D points -> (point_on_line, unit_dir).

    TLS (via the centroid + the principal eigenvector of the scatter matrix),
    NOT y=mx+b least squares: a gate edge can be vertical, where the slope form
    is singular. Returns None for a degenerate/collinear-free point set."""
    p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    if len(p) < 2:
        return None
    c = p.mean(axis=0)
    u, s, vt = np.linalg.svd(p - c)
    if s[0] < 1e-9:
        return None
    d = vt[0]
    n = np.linalg.norm(d)
    if n < 1e-9:
        return None
    return c, d / n


def _line_intersect(l1, l2, min_sin=0.15):
    """Intersection of two lines given as (point, unit_dir). None when they are
    near-parallel (min_sin ~ 8.6 deg): a near-parallel intersection is
    numerically unbounded, and two edges of a square never project that close
    to parallel unless the fit is wrong."""
    (p1, d1), (p2, d2) = l1, l2
    cross = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(cross) < min_sin:
        return None
    dp = p2 - p1
    t = (dp[0] * d2[1] - dp[1] * d2[0]) / cross
    return p1 + t * d1


def _on_frame_border(pt, img_w, img_h, margin=_LINE_BORDER_MARGIN_PX):
    return (pt[0] <= margin or pt[1] <= margin
            or pt[0] >= img_w - 1 - margin or pt[1] >= img_h - 1 - margin)


def quad_corners_from_lines(contour, img_shape, coarse_corners=None,
                            min_area=_LINE_FIT_MIN_AREA):
    """Sub-pixel (TL,TR,BR,BL) corners by fitting a LINE to each of the ring's
    four edges and intersecting adjacent lines. See the rationale above.

    Returns None (caller falls back to quad_corners_from_contour) when the ring
    is too small, an edge has too few non-border points, or a refined corner
    lands implausibly far from the coarse one (a sign the point->edge
    assignment was wrong).
    """
    if contour is None or cv2.contourArea(contour) < min_area:
        return None
    coarse = (coarse_corners if coarse_corners is not None
              else quad_corners_from_contour(contour))
    if coarse is None:
        return None
    coarse = np.asarray(coarse, dtype=np.float64).reshape(4, 2)
    h_img, w_img = img_shape[:2]
    pts = np.asarray(contour, dtype=np.float64).reshape(-1, 2)
    if len(pts) < 4 * _LINE_FIT_MIN_PTS:
        return None

    # Assign every contour point to the coarse edge it lies closest to. Points
    # near a coarse CORNER are ambiguous between two edges and are the most
    # blur-corrupted, so they are excluded from both fits (standard practice).
    edges = [(coarse[i], coarse[(i + 1) % 4]) for i in range(4)]
    buckets = [[] for _ in range(4)]
    for p in pts:
        best_i, best_d, best_t = None, float("inf"), 0.0
        for i, (a, b) in enumerate(edges):
            ab = b - a
            L2 = float(ab @ ab)
            if L2 < 1e-9:
                continue
            t = float(np.clip((p - a) @ ab / L2, 0.0, 1.0))
            d = float(np.linalg.norm(p - (a + t * ab)))
            if d < best_d:
                best_i, best_d, best_t = i, d, t
        if best_i is None:
            continue
        # Drop the corner-adjacent 20% of each edge (ambiguous assignment) and
        # any point sitting on the FRAME border (that is the FOV cutting the
        # ring, not a gate edge -- fitting it would pull the quad to the border).
        if best_t < 0.2 or best_t > 0.8:
            continue
        if _on_frame_border(p, w_img, h_img):
            continue
        buckets[best_i].append(p)

    lines = []
    for b in buckets:
        if len(b) < _LINE_FIT_MIN_PTS:
            return None
        ln = _fit_line_tls(b)
        if ln is None:
            return None
        lines.append(ln)

    # Adjacent edges (i, i+1) share coarse corner i+1; intersect them.
    refined = []
    for i in range(4):
        p = _line_intersect(lines[i], lines[(i + 1) % 4])
        if p is None:
            return None
        refined.append(p)
    # refined[i] is the corner shared by edge i and edge i+1 == coarse[(i+1)%4].
    refined = np.array([refined[3], refined[0], refined[1], refined[2]])
    if np.max(np.linalg.norm(refined - coarse, axis=1)) > _LINE_MAX_CORNER_SHIFT_PX:
        return None
    if not np.all(np.isfinite(refined)):
        return None
    return refined


# --------------------------------------------------------------------------------------
# DET_EDGE_REFINE -- corners from the IMAGE's edges, not the mask's boundary
# --------------------------------------------------------------------------------------
# DEFAULT ON with a real calibration, OFF for the sim pinhole (2026-09-16).
#
# Measured on Bilbo's 2026-09-15 logs (tools/replay/pnp_audit.py, 962 clean
# outer-border fits at 4-40 m): PnP on the outer border and PnP on the inner
# opening -- two independent ranges to the same gate -- disagreed by 3.3 %, and
# the disagreement scaled with 1/size_px: about 2.5 px per edge on top of a 1.5 %
# constant. That is the signature of a segmentation bias, not a wrong gate
# dimension. The red mask's threshold (R - max(G,B) >= 30) sits low in the
# blurred transition (4:2:0 chroma, motion, encoder), so the ring is measured
# fat -- the outer square too big, the hole too small -- and approxPolyDP's
# vertices cut the blur-rounded corners. The published outer-border range was
# biased short by ~5 px / side_px: 1.4 % at 10 m, 3 % at 20 m.
#
# The fix locates each edge where the image says it is: sample the red-dominance
# signal D = R - max(G,B) along the outward normal of each coarse edge, take the
# HALF-CONTRAST crossing between the inside and outside plateaus (unbiased under
# any symmetric blur, independent of the threshold level; two passes, the second
# centred on the first crossing so a displaced coarse edge cannot bias the
# level), fit a line through those sub-pixel edge points over the straight
# middle of the edge (corners excluded, so corner rounding cannot bite; in the
# undistorted image, so a lens-bowed edge is still a line), and intersect
# adjacent lines. Works for the outer ring (red inside the quad) and for the
# opening (red outside it). Rejects an edge whose contrast is too low or whose
# crossing is ambiguous, and the whole quad if a corner moves implausibly far.
#
# Measured on the same blobs (audit section G): the pixel term falls from
# -2.49 to -0.64 px per edge, the two ranges agree to 0.3 % (median), the range
# noise of one fit halves, 4.2 -> 1.8 cm at 8-20 m (0.2 % of range), and the
# joint 8-corner solve's reprojection drops 2.8 -> 2.0 px. The +1.1 % constant
# left is the physical dimensions (2.72/1.50 against the spec's 2.70/1.50) and
# only a tape measure settles it. The gate NORMAL does not improve: the loose
# fits (4-8 px reprojection) that carry a tilted normal are bad blobs, and the
# other IPPE solution is no better on them. Cost: 4-8 ms per refined gate on a
# laptop, so it runs only for a blob that already fits as a plausible gate.
# flight_client/test_edge_refine.py checks it on rendered rings (0.2-0.4 px).
DET_EDGE_REFINE = params.get('DET_EDGE_REFINE', derived=bool(CALIB_SOURCE))   # null = the calibration decides
_EDGE_REFINE_HALF_W_PX = 8.0       # search window either side of the coarse edge
_EDGE_REFINE_STEP_PX = 0.5         # sample spacing along the normal
_EDGE_REFINE_SAMPLES = 24          # profiles per edge, over its middle 60 %
_EDGE_REFINE_MIN_CONTRAST = 25.0   # D units between the two plateaus, else no edge
_EDGE_REFINE_MIN_PTS = 8           # edge points needed for a line
_EDGE_REFINE_RESID_PX = 1.5        # outlier bar on the line fit
_EDGE_REFINE_MAX_SHIFT_PX = 8.0    # refined corner must stay near the coarse one ...
_EDGE_REFINE_MAX_SHIFT_FRAC = 0.04  # ... or within this fraction of the side (the real
                                    # gates' corners are radiused, so the line
                                    # intersection sits outside the rounded vertex)


def _redistort_px(points_px):
    """Ideal-pinhole pixel points -> observed (distorted) pixel points, the
    inverse of undistort_px. Identity when no distortion is loaded."""
    pts = np.asarray(points_px, dtype=np.float64).reshape(-1, 2)
    if not _DIST_ACTIVE:
        return pts
    xn = (pts[:, 0] - CX) / FX
    yn = (pts[:, 1] - CY) / FY
    obj = np.stack([xn, yn, np.ones_like(xn)], axis=1)
    K = np.array([[FX, 0.0, CX], [0.0, FY, CY], [0.0, 0.0, 1.0]])
    proj, _ = cv2.projectPoints(obj, np.zeros(3), np.zeros(3), K, DIST_COEFFS)
    return proj.reshape(-1, 2)


def red_dominance_f32(img_bgr):
    """R - max(G,B) as float32, the signal the mask thresholds (negative allowed)."""
    b, g, r = cv2.split(img_bgr)
    return cv2.subtract(r.astype(np.float32), cv2.max(g, b).astype(np.float32))


def refine_quad_edges(img_bgr, corners, red_inside=True, dom=None):
    """Sub-pixel (TL,TR,BR,BL) corners from the half-contrast edge crossings of
    the red-dominance image. `corners` is the coarse quad (image coords);
    `red_inside` says which side of each edge is the red ring (True for the
    outer border, False for the opening). Returns a (4,2) float array or None
    when the image does not support a refinement (the caller keeps the coarse
    corners). `dom` may be the full-frame red_dominance_f32 image (the audit
    shares one per frame); without it only the quad's neighbourhood is
    converted, so a call costs the quad, not the frame."""
    if img_bgr is None or corners is None:
        return None
    coarse = np.asarray(corners, dtype=np.float64).reshape(4, 2)
    if not np.all(np.isfinite(coarse)):
        return None
    h_img, w_img = img_bgr.shape[:2]
    if dom is None:
        m = int(_EDGE_REFINE_HALF_W_PX + 2)
        x0 = max(0, int(np.floor(coarse[:, 0].min())) - m)
        y0 = max(0, int(np.floor(coarse[:, 1].min())) - m)
        x1 = min(w_img, int(np.ceil(coarse[:, 0].max())) + m + 1)
        y1 = min(h_img, int(np.ceil(coarse[:, 1].max())) + m + 1)
        if x1 - x0 < 8 or y1 - y0 < 8:
            return None
        dom = red_dominance_f32(img_bgr[y0:y1, x0:x1])
        origin = np.array([x0, y0], dtype=np.float64)
    else:
        origin = np.zeros(2)
    centre = coarse.mean(axis=0)
    ts = np.linspace(0.2, 0.8, _EDGE_REFINE_SAMPLES)
    offs = np.arange(-_EDGE_REFINE_HALF_W_PX, _EDGE_REFINE_HALF_W_PX + 1e-6, _EDGE_REFINE_STEP_PX)
    n_in = max(2, int(round(0.5 * _EDGE_REFINE_HALF_W_PX / _EDGE_REFINE_STEP_PX)))
    lines = []
    for i in range(4):
        a, b = coarse[i], coarse[(i + 1) % 4]
        d = b - a
        L = float(np.linalg.norm(d))
        if L < 4.0:
            return None
        d = d / L
        n = np.array([d[1], -d[0]])
        if np.dot(n, a + 0.5 * (b - a) - centre) < 0.0:   # outward = away from the centre
            n = -n
        base = a[None, :] + ts[:, None] * (b - a)[None, :]
        edge_pts = []
        # Two passes: the first crossing is found in a window centred on the
        # coarse edge, then each profile is re-sampled centred on that crossing,
        # so both plateaus are measured the same distance from the edge and a
        # displaced coarse edge cannot bias the half level (a plateau window
        # that reaches into the other side's blur pulls the level over).
        shift = np.zeros(len(ts))
        for _pass in range(2):
            centres = base + shift[:, None] * n[None, :]
            pts = centres[:, None, :] + offs[None, :, None] * n[None, None, :]
            if (pts[..., 0].min() < 0 or pts[..., 1].min() < 0
                    or pts[..., 0].max() > w_img - 1 or pts[..., 1].max() > h_img - 1):
                return None                                 # edge too near the frame border
            prof = cv2.remap(dom, (pts[..., 0] - origin[0]).astype(np.float32),
                             (pts[..., 1] - origin[1]).astype(np.float32),
                             cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            # plateau levels: the median of each end of the window (sorted
            # small arrays; np.median's overhead dominated the whole call)
            si = np.sort(prof[:, :n_in], axis=1)             # towards the centre
            so = np.sort(prof[:, -n_in:], axis=1)
            inside = 0.5 * (si[:, (n_in - 1) // 2] + si[:, n_in // 2])
            outside = 0.5 * (so[:, (n_in - 1) // 2] + so[:, n_in // 2])
            contrast = (inside - outside) if red_inside else (outside - inside)
            half = 0.5 * (inside + outside)
            # signed profile: positive on the inside of the quad, negative outside
            sp = (prof - half[:, None]) * (1.0 if red_inside else -1.0)
            cross = (sp[:, :-1] > 0.0) & (sp[:, 1:] <= 0.0)             # inside -> outside
            cost = np.where(cross, np.abs(offs[:-1])[None, :], np.inf)
            j = np.argmin(cost, axis=1)                                 # nearest the window centre
            rows = np.arange(len(ts))
            found = np.isfinite(cost[rows, j]) & (contrast >= _EDGE_REFINE_MIN_CONTRAST)
            if found.sum() < _EDGE_REFINE_MIN_PTS:
                return None
            s0, s1 = sp[rows, j], sp[rows, np.minimum(j + 1, sp.shape[1] - 1)]
            f = np.where(found, s0 / np.where(s0 - s1 != 0.0, s0 - s1, 1.0), 0.0)
            shift = np.where(found, shift + offs[j] + f * _EDGE_REFINE_STEP_PX, np.nan)
        for k in range(len(ts)):
            if np.isfinite(shift[k]):
                edge_pts.append(base[k] + shift[k] * n)
        if len(edge_pts) < _EDGE_REFINE_MIN_PTS:
            return None
        # A straight gate edge is only straight in the IDEAL image: fit and
        # intersect after removing the lens distortion, then put it back on
        # the corners, since solvePnP is handed the distortion coefficients.
        e = undistort_px(np.asarray(edge_pts))
        ln = _fit_line_tls(e)
        if ln is None:
            return None
        p0, dirn = ln
        resid = np.abs((e - p0) @ np.array([dirn[1], -dirn[0]]))
        keep = resid <= _EDGE_REFINE_RESID_PX
        if keep.sum() < _EDGE_REFINE_MIN_PTS:
            return None
        if keep.sum() < len(e):
            ln = _fit_line_tls(e[keep])
            if ln is None:
                return None
        lines.append(ln)
    refined = []
    for i in range(4):
        p = _line_intersect(lines[i], lines[(i + 1) % 4])
        if p is None:
            return None
        refined.append(p)
    refined = np.array([refined[3], refined[0], refined[1], refined[2]])
    if not np.all(np.isfinite(refined)):
        return None
    refined = _redistort_px(refined)
    side = float(np.mean(np.linalg.norm(np.roll(coarse, -1, axis=0) - coarse, axis=1)))
    max_shift = max(_EDGE_REFINE_MAX_SHIFT_PX, _EDGE_REFINE_MAX_SHIFT_FRAC * side)
    if np.max(np.linalg.norm(refined - coarse, axis=1)) > max_shift:
        return None
    if not cv2.isContourConvex(refined.astype(np.float32).reshape(-1, 1, 2)):
        return None
    return refined


# DET_PNP_POLISH -- refine each IPPE_SQUARE solution with one iterative pass
# (default ON, 2026-09-16; see the note inside estimate_pose_solvepnp). Off keeps
# the closed-form IPPE poses and their reprojection errors exactly as before.
DET_PNP_POLISH = params.get('DET_PNP_POLISH')


def estimate_pose_solvepnp(corners_px, fx=FX, fy=FY, cx=CX, cy=CY,
                            half_size=GATE_HALF_SIZE_M):
    """Full planar pose (position + orientation) of a known half_size square
    from its 4 ordered (TL,TR,BR,BL) image corners, via cv2.solvePnP's
    IPPE_SQUARE solver (purpose-built for exactly this: a square marker of
    known size).

    Object frame: square lies in its own local Z=0 plane, local +Z is the
    gate normal (pointing toward the camera, by construction of the
    TL/TR/BR/BL<->object-corner correspondence below); local X/Y are the
    in-plane axes. Returns a dict with:
      pos_cam: gate-center position in camera frame (fwd,right,down), meters
      rotation_cam: 3x3 rotation, object frame -> camera frame
      normal_cam: gate-plane normal, expressed in camera frame
      reproj_error_px: solvePnP's reported reprojection error (lower=better fit)
    or None if solvePnP fails.

    NOTE: the local-frame "up" convention here is a bookkeeping choice, not
    verified against the world quaternion convention in
    course_map_pq1.json -- normal_cam's sign/rotation-about-normal
    should be treated as approximate until cross-checked against known gate
    orientations (see score_all_gates.py).
    """
    obj_pts = np.array([
        [-half_size, half_size, 0.0],   # TL
        [half_size, half_size, 0.0],    # TR
        [half_size, -half_size, 0.0],   # BR
        [-half_size, -half_size, 0.0],  # BL
    ])
    img_pts = np.asarray(corners_px, dtype=np.float64).reshape(4, 2)
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])

    ok, rvecs, tvecs, errors = cv2.solvePnPGeneric(
        obj_pts, img_pts, K, _dist(), flags=cv2.SOLVEPNP_IPPE_SQUARE
    )
    if not ok or not rvecs:
        return None
    errs_flat = np.asarray(errors).reshape(-1)
    if DET_PNP_POLISH:
        # IPPE is closed-form, not the least-squares optimum: on a perfect
        # square seen near head-on it leaves 1-2 px of reprojection error that
        # one Levenberg-Marquardt pass from the same seed takes to ~0.1 px
        # (measured on a rendered 636 px opening: 2.2 -> 0.17 px). Polish each
        # solution from its own seed -- LM stays in that solution's basin, so
        # the two-fold choice is still made here, by the polished error -- and
        # keep a polish only if it lowered the error.
        rvecs, tvecs = list(rvecs), list(tvecs)
        for k in range(len(rvecs)):
            try:
                ok_k, rv_k, tv_k = cv2.solvePnP(
                    obj_pts, img_pts, K, _dist(),
                    rvec=np.asarray(rvecs[k], np.float64).reshape(3, 1).copy(),
                    tvec=np.asarray(tvecs[k], np.float64).reshape(3, 1).copy(),
                    useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
            except cv2.error:
                continue
            if not ok_k:
                continue
            proj_k, _ = cv2.projectPoints(obj_pts, rv_k, tv_k, K, _dist())
            err_k = float(np.mean(np.linalg.norm(proj_k.reshape(-1, 2) - img_pts, axis=1)))
            if np.isfinite(err_k) and err_k < errs_flat[k]:
                rvecs[k], tvecs[k], errs_flat[k] = rv_k, tv_k, err_k
    i = int(np.argmin(errs_flat))
    R, _ = cv2.Rodrigues(rvecs[i])
    # solvePnP works in OpenCV's camera convention (X=right, Y=down,
    # Z=forward/optical axis) -- NOT this module's camera-frame convention
    # (X=fwd, Y=right, Z=down, matching backproject_bbox/_camera_to_body).
    # Remap (right,down,fwd) -> (fwd,right,down) = (Z,X,Y) before returning.
    def _to_module_cam_frame(v_opencv):
        return np.array([v_opencv[2], v_opencv[0], v_opencv[1]])

    pos_cam = _to_module_cam_frame(tvecs[i].reshape(3))
    normal_cam = _to_module_cam_frame(R @ np.array([0.0, 0.0, 1.0]))
    return {
        "pos_cam": pos_cam,
        "rotation_cam": R,
        "normal_cam": normal_cam,
        "reproj_error_px": float(errs_flat[i]),
    }


_PNP8_OBJ_8 = np.array([
    [-GATE_HALF_SIZE_M,  GATE_HALF_SIZE_M, 0.0],   # outer TL
    [ GATE_HALF_SIZE_M,  GATE_HALF_SIZE_M, 0.0],   # outer TR
    [ GATE_HALF_SIZE_M, -GATE_HALF_SIZE_M, 0.0],   # outer BR
    [-GATE_HALF_SIZE_M, -GATE_HALF_SIZE_M, 0.0],   # outer BL
    [-GATE_INNER_HALF_M,  GATE_INNER_HALF_M, 0.0],  # inner TL
    [ GATE_INNER_HALF_M,  GATE_INNER_HALF_M, 0.0],  # inner TR
    [ GATE_INNER_HALF_M, -GATE_INNER_HALF_M, 0.0],  # inner BR
    [-GATE_INNER_HALF_M, -GATE_INNER_HALF_M, 0.0],  # inner BL
], dtype=np.float64)


def _pnp8_refine_regime1(outer_corners, img_bgr, bbox_xyxy,
                         max_reproj_err_px=_MAX_REPROJ_ERR_PX,
                         fx=FX, fy=FY, cx=CX, cy=CY):
    """Joint 8-corner pose refinement for a fully-visible (unclipped) gate whose
    inner opening is also cleanly segmentable.

    Reimplements the competitor pattern (outer + inner corners into one
    solvePnP, ayushc121/AndurilGP survey) as a REFINEMENT of the baseline
    outer-square pose: the IPPE_SQUARE fit on the 4 outer corners seeds
    cv2.SOLVEPNP_ITERATIVE (useExtrinsicGuess) over all 8 concentric corners.
    The redundant, differently-sized inner square adds a depth/scale constraint
    the single outer square lacks -- the mechanism by which it can sharpen the
    vertical (z) component of the pose.

    Returns a pose dict in THIS module's camera frame (same keys as
    estimate_pose_solvepnp: pos_cam[fwd,right,down], rotation_cam, normal_cam,
    reproj_error_px) or None to DEFER to the IPPE-only pose whenever the inner
    opening is not reliably available (too small / clipped / not enclosed) or the
    joint fit fails its redundancy (reprojection) gate. The IPPE two-fold
    normal-sign ambiguity is unchanged: the returned normal is still only
    determined up to sign, measured downstream as angle-to-+/-axis.
    """
    if img_bgr is None:
        return None
    # Inner opening corners (the gate's 1.5 m through-hole). _inner_opening_corners
    # returns None unless the hole is ENCLOSED, in-frame (not itself clipped), and
    # large enough for a reliable quad -- so this naturally engages only in the
    # mid/near band where the second square genuinely resolves, and defers in the
    # far field (opening below the segmentation floor) and when clipped.
    inner = _inner_opening_corners(img_bgr, bbox_xyxy)
    if inner is None:
        return None
    outer = np.asarray(outer_corners, dtype=np.float64).reshape(-1, 2)
    inner = np.asarray(inner, dtype=np.float64).reshape(-1, 2)
    if outer.shape[0] != 4 or inner.shape[0] != 4:
        return None
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])
    # 1) IPPE_SQUARE seed on the OUTER square -> OpenCV rvec/tvec extrinsic guess
    #    (the same solver/model the baseline regime-1 pose uses).
    try:
        ok, rvecs, tvecs, errs = cv2.solvePnPGeneric(
            _PNP8_OBJ_8[:4], outer, K, _dist(), flags=cv2.SOLVEPNP_IPPE_SQUARE)
    except cv2.error:
        return None
    if not ok or not len(rvecs):
        return None
    errs_flat = np.asarray(errs).reshape(-1)
    seed_i, seed_err = None, float('inf')
    for i in range(len(rvecs)):
        if float(np.asarray(tvecs[i]).reshape(3)[2]) > 0.3 and errs_flat[i] < seed_err:
            seed_err, seed_i = float(errs_flat[i]), i
    if seed_i is None:
        return None
    rvec_seed = np.asarray(rvecs[seed_i], dtype=np.float64).reshape(3, 1).copy()
    tvec_seed = np.asarray(tvecs[seed_i], dtype=np.float64).reshape(3, 1).copy()
    # 2) ITERATIVE (Levenberg-Marquardt) refine over all 8 corners, seeded by the
    #    IPPE extrinsic. useExtrinsicGuess=True is what makes this a refinement of
    #    the validated fit rather than an independent (re-ambiguating) solve.
    all_img = np.vstack([outer, inner])
    try:
        ok2, rvec_r, tvec_r = cv2.solvePnP(
            _PNP8_OBJ_8, all_img, K, _dist(),
            rvec=rvec_seed, tvec=tvec_seed,
            useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
    except cv2.error:
        return None
    if not ok2 or float(np.asarray(tvec_r).reshape(3)[2]) <= 0.3:
        return None
    proj, _ = cv2.projectPoints(_PNP8_OBJ_8, rvec_r, tvec_r, K, _dist())
    reproj = float(np.mean(np.linalg.norm(
        proj.reshape(-1, 2) - all_img.reshape(-1, 2), axis=1)))
    # REDUNDANCY GATE: a true concentric pair co-fits at low reprojection; a
    # spurious inner hole (a different structure, or the wrong gate's opening)
    # cannot reproject all 8 corners under this bar -> reject, keep IPPE-only.
    if reproj > max_reproj_err_px:
        return None
    R, _ = cv2.Rodrigues(rvec_r)

    def _to_module_cam_frame(v_opencv):   # (right,down,fwd) -> (fwd,right,down)
        return np.array([v_opencv[2], v_opencv[0], v_opencv[1]])

    return {
        "pos_cam": _to_module_cam_frame(np.asarray(tvec_r).reshape(3)),
        "rotation_cam": R,
        "normal_cam": _to_module_cam_frame(R @ np.array([0.0, 0.0, 1.0])),
        "reproj_error_px": reproj,
    }


def _camera_to_body(vec_cam, camera_tilt_rad=CAMERA_TILT):
    """Rotate a camera-frame vector (x=fwd/optical axis, y=right, z=down)
    into the body frame, inverse of the body->camera tilt rotation (see
    backproject_bbox)."""
    ct, st = math.cos(camera_tilt_rad), math.sin(camera_tilt_rad)
    x, y, z = vec_cam
    return np.array([ct * x + st * z, y, -st * x + ct * z])


def _camera_pos_to_body(pos_cam, camera_tilt_rad=CAMERA_TILT):
    """Camera-frame gate POSITION -> body frame, INCLUDING the VIS_CAM_OFFSET_M
    camera-to-body lever arm. Use this (not `_camera_to_body`) for every point;
    `_camera_to_body` remains the pure rotation for DIRECTIONS (gate normals,
    bearing rays). Identity vs `_camera_to_body` at the default 0,0,0."""
    return _apply_cam_offset(_camera_to_body(pos_cam, camera_tilt_rad))


# --------------------------------------------------------------------------
# ELEVATION-DEPENDENT MEASUREMENT CORRECTION ("DET_ELCAL", 2026-07-19,
#)
# --------------------------------------------------------------------------
# WHAT: the single-elevation spawn calibration (CAMERA_TILT=1.45, FX=FY=320,
# both LOCKED) is exact only where it was fit -- gate 0 viewed at world-
# elevation ~0 deg. The reference corpus ( H2, refit here by
#) shows the detector's VERTICAL residual grows off that
# elevation: the gate is read progressively TOO HIGH as |world-elevation|
# increases (mid-range 8-30 m, latency-removed, grouped by TRUE gate identity:
# ~0.5 m at el~0 -> 1-3 m by |el| 10-20 deg). It is EVEN in elevation (the gate
# reads too high at BOTH +el and -el), so the correction is a downward push
# growing with el^2, forced to ZERO at el=0 -- which is exactly why it cannot be
# folded into the locked constant CAMERA_TILT (a constant would break the el~0
# spawn scorer). Held-out (10 train / 6 test flights): solvepnp mid-range
# |vert| 0.975 -> 0.874 m, median vertical DC 0.867 -> 0.558 m.
#
# WHY WORLD ELEVATION, NOT CAMERA/PIXEL ELEVATION: the residual does NOT track
# camera-frame elevation (el_det, the pixel row) -- binned by it the residual is
# a near-constant ~1 m (no through-origin signature). It tracks WORLD elevation
# (el_geom ~ drone_pitch - camera_el). So this is NOT a pure lens/principal-point
# term; it is a tilt/attitude-coupled camera-model residual that the single
# scalar CAMERA_TILT cannot capture across the pitch range the drone flies.
# Because world elevation needs the attitude estimate, the correction is APPLIED
# in vision_rx's observation ingest (which has R_cap); this module owns the
# MODEL. See the design notes for the honest caveat (much of the in-corpus
# benefit is a near-constant DC that el_geom proxies since the course is flown at
# ~constant negative elevation -- the SHADOW A/B is the arbiter).
#
# PHYSICAL FORM: dphi(el) = c * el^2  (even, C0 at el=0), c<0 (push down). One
# parameter, fit on the primary solvepnp mid-range path. CLAMPED in |el| and in
# |dphi| so a large-elevation near-field observation cannot rotate wildly.
# DEFAULT-OFF: DET_ELCAL unset -> elcal_correct_world_vec is an exact identity
# (byte-identical baseline). GATED to the validated pose/metric methods only.
#
# !!! 2026-07-20 -- READ BEFORE ENABLING.
# The fit above was contaminated. compared the detector against
# the RAW course_map.json z (the sim map), but that column is the opening's BOTTOM
# EDGE; the detector measures the CENTRE (centre_z = csv_z - 0.75). That injected
# a phantom +0.75 m vertical DC into every record. Refit with the corrected
# convention, the constant halves (-1.29 -> -0.6283) AND the model stops helping:
#   held-out dth_rmse   RAW 4.03 deg  ->  evenquad/el_geom 4.37 deg  (WORSE)
#   held-out |vert|_med RAW 0.479 m   ->  evenquad/el_geom 0.565 m   (WORSE)
#   raw vertical DC was +0.867 m (phantom) and is really +0.113 m -- i.e. the
#   "~1 m mid-range vertical DC" this term was built to remove DID NOT EXIST.
# The constant below is updated to the honest value so nothing carries the
# artifact, but DET_ELCAL SHOULD BE RETIRED, NOT SHIPPED: on the corrected data
# it is a nuisance-absorber that now makes the primary path worse on held-out
# data. The design notes' own confession ("a near-constant DC that el_geom
# proxies") was the tell. Do not enable without re-deriving from scratch.
DET_ELCAL = params.get('DET_ELCAL')
# c [rad per rad^2], evenquad fit, full-corpus solvepnp mid-range (elcal_fit.py),
# refit 2026-07-20 with the corrected survey z convention. Inert (DET_ELCAL is
# default-off); kept honest so an enable-trial starts from the right number.
_ELCAL_C = params.get('DET_ELCAL_C')
_ELCAL_EL_CLAMP = math.radians(22.0)     # fit-domain edge; clamp |el| beyond it
_ELCAL_DPHI_CLAMP = math.radians(10.0)   # never rotate elevation more than this
# Methods the correction is validated for (trusted pose/metric paths). Bearing-
# only / near-field methods (bbox-only, nf-*, centroid, coast) are left
# untouched -- their range is untrusted and they were not fit here.
_ELCAL_METHODS = frozenset({'hsv+solvepnp', 'hsv+solvepnp+mframe',
                            'hsv+chamfer', 'hsv+inner-solvepnp'})


def elcal_delta_rad(el_world_rad):
    """Elevation-correction angle dphi (rad) to ADD to the observation's WORLD
    up-elevation. Physically-motivated even, C0-at-zero form c*el^2, clamped.
    Returns 0.0 at el=0 exactly (no-op preserves the locked spawn calibration)."""
    el = max(-_ELCAL_EL_CLAMP, min(_ELCAL_EL_CLAMP, float(el_world_rad)))
    dphi = _ELCAL_C * el * el
    return max(-_ELCAL_DPHI_CLAMP, min(_ELCAL_DPHI_CLAMP, dphi))


def elcal_correct_world_vec(w_world, method=None):
    """Apply the elevation-dependent correction to a WORLD-frame drone->gate
    vector (NED, z down-positive). Rotates the vector in its own vertical plane
    (preserving range and azimuth exactly) by elcal_delta_rad(world-elevation).

    EXACT identity when DET_ELCAL is unset, when `method` is not a gated method,
    or at world-elevation 0 (elcal_delta_rad -> 0). Returns a np.ndarray(3)."""
    w = np.asarray(w_world, dtype=float)
    if not DET_ELCAL or (method is not None and method not in _ELCAL_METHODS):
        return w
    wx, wy, wz = float(w[0]), float(w[1]), float(w[2])
    h = math.hypot(wx, wy)
    r = math.sqrt(wx * wx + wy * wy + wz * wz)
    if h < 1e-9 or r < 1e-9:
        return w                       # straight up/down: elevation ill-defined
    el = math.atan2(-wz, h)            # world up-elevation
    dphi = elcal_delta_rad(el)
    if dphi == 0.0:
        return w
    el2 = el + dphi
    h2 = r * math.cos(el2)
    return np.array([h2 * wx / h, h2 * wy / h, -r * math.sin(el2)])


def _hsv_mask(hsv_img, ranges):
    mask = None
    for lo, hi in ranges:
        m = cv2.inRange(hsv_img, lo, hi)
        mask = m if mask is None else cv2.bitwise_or(mask, m)
    return mask


# --------------------------------------------------------------------------
# DET_SEGGUARD -- OFF-WIDTH APPENDAGE
# TRIM. Blob post-processing, no calibration touched.
# --------------------------------------------------------------------------
# THE DEFECT. At the course-2 spawn the red-dominance mask (R - max(G,B) >= 30,
# LOCKED) legitimately fires on the bright AMBER BEAM rendered directly under
# gate 0 -- amber is red-dominant. The beam fuses to the gate blob, so a gate
# whose ring is ~81 px wide x ~81 px tall is reported as a 101 x 155 px bbox:
#
#     rows 133-214   width ~81 px    the gate ring itself (square, has the hole)
#     rows 214-222   width ~101 px   the portal's wider base flare
#     rows 222-288   width ~20 px    the BEAM stalk
#
# Since backproject_bbox derives range from BOTH the apparent width and the
# apparent height of a known SQUARE, the inflated height drags the averaged
# range from ~11 m to 7.1 m (36.1% error on the detector scorer) and
# pulls the bbox centre down ~30 px = 5.5 deg of false elevation. The quad fit
# fails on the L-shaped silhouette, so it degrades to bbox-only.
#
# NOT A REGRESSION -- MEASURED, NOT ASSUMED. The archived frame
# a captured frame from the 76.4 s 17/17 run carries the SAME
# contamination, slightly worse (114 x 155, quad FAIL, range 6.63 m). The 17/17
# flight therefore ran WITH this defect, which is why it must be fixed
# conservatively: the shipping configuration tolerates it today (the blob is
# range_trusted=False, so the bad range never seeds a landmark; only the
# bearing error leaks).
#
# THE FIX. For a target known to be SQUARE, the dominant CONSTANT-WIDTH row
# band is the square; rows markedly NARROWER (a beam stalk) or WIDER (a base
# flare) than that mode are appendages. Keep the longest contiguous run of rows
# whose width is within DET_SEGGUARD_TOL of the blob's MEDIAN row width, then
# re-extract the contour/holes from the trimmed pixels so every downstream
# consumer (quad fit, holes, area, bbox) sees one coherent blob. This is the
# adjacent case to the existing solid-AND-wide signage rejection, and it is
# pure blob post-processing -- CAMERA_TILT/FX/FY/the red-dominance threshold
# are untouched.
#
# Measured on the two frames above (expected range 10.98 m):
#     spawn_frame  7.12 m (-35.2%) -> 10.31 m (-6.1%)   aspect 0.652 -> 1.061
#     c40_1 f0001  6.63 m           -> 10.44 m          aspect 0.735 -> 1.087
# The two agree to 0.13 m, i.e. the trim reads the same scene the same way in
# both, which is the invariance the fix is really claiming.
#
# SCOPE, STATED EXACTLY. Applies ONLY to gate-mode blobs that are (a) large
# enough for the ring test, and (b) NOT clipped by the frame edge. A clipped
# blob legitimately has an arbitrary row profile (the FOV cuts it), and the
# near-field clipped cascade is what the 17/17 configuration actually flies --
# it is deliberately left alone. Every trim must ALSO make the silhouette more
# square and must retain most of the blob, or it is refused (see the guards in
# _segguard_trim), so a legitimately non-square blob is never shredded.
DET_SEGGUARD = params.get('DET_SEGGUARD')
# Row is "on-mode" when |w - w_median| <= TOL * w_median. 0.15 sits with margin
# below the measured flare ratio (101/81 = 1.25) and above ring-edge jitter
# (81 vs 83 = 0.02); the beam stalk is 0.25x, nowhere near.
_SEGGUARD_TOL = params.get('DET_SEGGUARD_TOL')
# Refuse the trim unless the kept band is at least this fraction of the rows
# (never shred a blob)...
_SEGGUARD_MIN_KEEP = params.get('DET_SEGGUARD_MIN_KEEP')
#... and unless it actually removes at least this fraction (else it is a no-op
# and we keep the original object identity//allocation).
_SEGGUARD_MIN_TRIM = params.get('DET_SEGGUARD_MIN_TRIM')
_SEGGUARD_MIN_PX = params.get('DET_SEGGUARD_MIN_PX')


def _segguard_trim(mask, contour, bbox, holes=None, tol=None,
                   min_keep=None, min_trim=None):
    """Trim an off-width appendage (beam stalk / base flare) off a gate blob.

    Returns (bbox, area, contour, holes) for the trimmed blob, or None when no
    trim is warranted or the guards refuse it (caller keeps the original).
    See the DET_SEGGUARD block above for the mechanism."""
    tol = _SEGGUARD_TOL if tol is None else tol
    min_keep = _SEGGUARD_MIN_KEEP if min_keep is None else min_keep
    min_trim = _SEGGUARD_MIN_TRIM if min_trim is None else min_trim
    x1, y1, x2, y2 = bbox
    w0, h0 = x2 - x1, y2 - y1
    if min(w0, h0) < _SEGGUARD_MIN_PX:
        return None                      # profile below the resolution floor
    # The trim's premise is "a square RING carrying an appendage". A blob with
    # no resolvable through-hole is not a ring (it is a solid patch, a merged
    # pair, or a distant smear) and the modal-width logic has no anchor there.
    # Measured: 18 of the 43 unfloored firings on the ac41_9 corpus had NO hole
    # at all. The real gate-0 spawn blob's hole is 21% of its area.
    if not holes:
        return None
    a_out = abs(cv2.contourArea(contour))
    if a_out <= 0 or max(abs(cv2.contourArea(h)) for h in holes) < \
            _HOLE_MIN_FRAC * a_out:
        return None

    # Isolate THIS blob's pixels (a neighbouring blob can overlap the bbox).
    local = np.zeros((h0, w0), np.uint8)
    cv2.drawContours(local, [contour], -1, 255, cv2.FILLED, offset=(-x1, -y1))
    local = cv2.bitwise_and(local, mask[y1:y2, x1:x2])
    if not local.any():
        return None

    # Per-row horizontal extent of the SILHOUETTE (holes do not split a row's
    # extent -- min..max column is what the apparent width means here).
    widths = np.zeros(h0, dtype=np.int32)
    for r in range(h0):
        cols = np.flatnonzero(local[r])
        if cols.size:
            widths[r] = cols[-1] - cols[0] + 1
    nz = widths[widths > 0]
    if nz.size < 4:
        return None
    w_med = float(np.median(nz))
    if w_med < 3.0:
        return None

    keep = np.abs(widths.astype(float) - w_med) <= tol * w_med
    dom = max(holes, key=lambda z: abs(cv2.contourArea(z)))
    hx, hy, hw, hh = cv2.boundingRect(dom)
    hole_mid = int(round(hy + hh / 2.0)) - y1     # blob-local row

    runs, cur_start = [], None
    for i, k in enumerate(keep):
        if k and cur_start is None:
            cur_start = i
        elif not k and cur_start is not None:
            runs.append((cur_start, i - 1))
            cur_start = None
    if cur_start is not None:
        runs.append((cur_start, h0 - 1))
    runs = [r for r in runs if r[0] <= hole_mid <= r[1]]
    if not runs:
        return None                      # no on-mode band owns the opening
    r0, r1 = max(runs, key=lambda r: r[1] - r[0])
    best_len = r1 - r0 + 1
    if best_len < max(3, int(min_keep * h0)):
        return None                      # would shred the blob -- refuse
    if best_len > (1.0 - min_trim) * h0:
        return None                      # nothing meaningful to remove
    band = local[r0:r1 + 1]
    cols = np.flatnonzero(band.any(axis=0))
    if cols.size < 2:
        return None

    # Squareness must IMPROVE (the target is a known square). This is the guard
    # that stops the trim from "fixing" a blob that was never contaminated.
    def _off(w, h):
        return abs(max(w, h) / float(max(min(w, h), 1)) - 1.0)
    new_w = int(cols[-1] - cols[0] + 1)
    new_h = int(best_len)
    if _off(new_w, new_h) >= _off(w0, h0):
        return None

    # Re-extract contour + holes from the trimmed pixels so the quad fit, the
    # hole hierarchy, the area and the bbox all describe ONE coherent blob.
    crop = np.zeros_like(band)
    crop[:, cols[0]:cols[-1] + 1] = band[:, cols[0]:cols[-1] + 1]
    cs, hier = cv2.findContours(crop, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if not cs or hier is None:
        return None
    hier = hier[0]
    tops = [i for i in range(len(cs)) if hier[i][3] == -1]
    if not tops:
        return None
    bi = max(tops, key=lambda i: cv2.contourArea(cs[i]))
    off = np.array([[x1, y1 + r0]], dtype=cs[bi].dtype)
    new_c = cs[bi] + off.reshape(1, 1, 2)
    new_holes = []
    j = hier[bi][2]
    while j != -1:
        new_holes.append(cs[j] + off.reshape(1, 1, 2))
        j = hier[j][0]
    nx, ny, nw, nh = cv2.boundingRect(new_c)
    return ((nx, ny, nx + nw, ny + nh), cv2.contourArea(new_c), new_c, new_holes)


def _hsv_contours(img_bgr, ranges=None, min_area=_MIN_CONTOUR_AREA,
                  with_holes=False, hsv=None, mask=None,
                  plausible_min_area=None, plausible_min_dim=None,
                  plausible_max_aspect=None):
    """Return [(bbox_xyxy, area, contour), ...] for all sufficiently large
    red-gate contours, sorted largest-first. contour is the raw cv2 contour
    (pixel coords relative to img_bgr), kept so callers can fit a quad/pose
    (see quad_corners_from_contour) rather than just the axis-aligned bbox.

    ranges: None or _RED_HSV_RANGES => the pulse/blur-invariant gate mask
    (_red_gate_mask) plus the signage/arrow rejection below. Any OTHER ranges
    (e.g. the marker/cyan band) use the plain HSV path with no gate rejection.

    hsv, mask: optional pre-computed cv2.cvtColor(img_bgr, COLOR_BGR2HSV) /
    red-gate mask for this exact img_bgr, to avoid recomputing work a caller
    already did this frame.

    plausible_min_area/min_dim/max_aspect: when all given (gate_mode only),
    reject a contour via the cheap _plausible_gate_blob() test right after its
    bounding rect is known, before the more expensive signage/hole work below.
    None (the default) skips this early check entirely -- byte-identical to
    before for any caller that doesn't pass these.
    """
    gate_mode = ranges is None or ranges is _RED_HSV_RANGES
    if gate_mode:
        mask = _red_gate_mask(img_bgr, hsv=hsv) if mask is None else mask
    else:
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV) if hsv is None else hsv
        mask = _hsv_mask(hsv, ranges)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    # RETR_CCOMP so a hollow ring's opening shows up as a child (hole) contour:
    # the hole is the strongest gate-vs-signage cue (a solid banner/arrow has
    # none). Top-level contours have hierarchy[i][3] == -1.
    #
    # CHAIN_APPROX_NONE, not _SIMPLE: _SIMPLE compresses a straight run of
    # boundary pixels down to its two endpoints, which is exactly the data the
    # edge-line fit (quad_corners_from_lines, deliverable 2) averages over --
    # under _SIMPLE the gate-0 ring keeps 34 points instead of 148, and each
    # edge is left with too few to fit. Everything else here is unaffected:
    # contourArea/boundingRect/convexHull/approxPolyDP all give identical
    # results either way (approxPolyDP is strictly better fed the full boundary).
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    out = []
    if hierarchy is None:
        return out
    hierarchy = hierarchy[0]
    for i, c in enumerate(contours):
        if hierarchy[i][3] != -1:      # child/hole contour -- not a gate itself
            continue
        area = cv2.contourArea(c)
        if area < min_area:
            continue
        x, y, w, h = cv2.boundingRect(c)
        touches_border = _bbox_touches_border((x, y, x + w, y + h),
                                              img_bgr.shape[1], img_bgr.shape[0])
        # Reject spurious streaks/slivers/specks that would back-project to
        # bogus ranges (the live 82-93m/207m false-fix source), ahead of the
        # signage/hole work below since most of what this drops never needed
        # it. Only applied to gate blobs, not the marker icon (plausible_*
        # args are None for that caller, so this block never fires there).
        #
        # EXCEPTION: a LARGE blob running off the frame edge is not noise --
        # it is a gate on close approach whose ring is clipped, and it fails
        # the square-aspect test precisely because only part of the ring is
        # visible. Keep it (flagged via touches_border) so observe()'s
        # inner-opening / centroid paths can still yield a bearing instead of
        # going blind on final approach.
        #
        # DET_SEGGUARD's trim (below) can still shrink/reshape a blob AFTER
        # this point, so a blob eligible for that trim must not be rejected
        # here on its pre-trim geometry -- segguard_eligible mirrors exactly
        # the condition the trim itself uses.
        if plausible_min_area is not None:
            segguard_eligible = (DET_SEGGUARD and gate_mode
                                 and area >= _RING_TEST_MIN_AREA_PX
                                 and not touches_border)
            if not segguard_eligible and not _plausible_gate_blob(
                    (x, y, x + w, y + h), area, plausible_min_area,
                    plausible_min_dim, plausible_max_aspect):
                if not (touches_border and area >= _CLOSE_MIN_AREA_PX):
                    continue
        # SIGNAGE/ARROW rejection (deliverable C). A real gate is a hollow,
        # near-square RING. Ceiling direction-arrows and the "AI-GP" banner are
        # SOLID; the banner is also WIDE. Reject a large blob only when it is
        # both solid (no significant through-hole) AND wide -- this keeps every
        # near-square marker (a real gate whose thin ring blurred/pulsed into a
        # solid patch is still square) and every hollow ring, while dropping the
        # banner and arrows. Small blobs (far gates) can't resolve a hole and
        # are exempt via area. (The old fill-fraction + blue-core rescue was
        # dropped: the blue targeting beam sweeps across the banner too, so it
        # rescued the banner, and it rejected near-square near gates whose ring
        # blurred solid -- the actual cause of the near-gate dropouts.)
        if gate_mode and area >= _RING_TEST_MIN_AREA_PX:
            has_hole = False
            j = hierarchy[i][2]        # first child
            while j != -1:
                if cv2.contourArea(contours[j]) > _HOLE_MIN_FRAC * area:
                    has_hole = True
                    break
                j = hierarchy[j][0]    # next sibling
            aspect = max(w, h) / float(max(min(w, h), 1))
            near_clipped = (area >= _NF_MIN_AREA_PX and touches_border)
            # CLIPCOV (default-OFF): the rescue above only fires inside ~4.6 m
            # (that is what area >= _NF_MIN_AREA_PX means). Between ~4.6 m and
            # ~12 m a clipped gate is a real, informative sighting that the
            # signage test discards outright -- 38% of all 4-11 m dropouts.
            # Extend the rescue on physical member geometry instead of area.
            if DET_CLIPCOV and gate_mode and not near_clipped:
                near_clipped = _clipcov_admit(c, (x, y, x + w, y + h),
                                              img_bgr.shape[1], img_bgr.shape[0])
            if not has_hole and aspect > _GATE_SOLID_ASPECT_LIMIT \
                    and not near_clipped:
                continue
        # Collect this blob's hole contours once -- needed by with_holes callers
        # and by the SEGGUARD trim below (which re-derives them after trimming).
        hl = []
        j = hierarchy[i][2]
        while j != -1:
            hl.append(contours[j])
            j = hierarchy[j][0]

        bx = (x, y, x + w, y + h)
        # DET_SEGGUARD (default-OFF): strip an off-width appendage (the amber
        # under-gate beam, a base flare) before anything fits corners to this
        # blob. Restricted to unclipped gate blobs above the ring-test size --
        # see the flag's block above for why the clipped near-field cascade is
        # deliberately excluded. OFF -> this block is skipped entirely ->
        # byte-identical.
        if (DET_SEGGUARD and gate_mode and area >= _RING_TEST_MIN_AREA_PX
                and not _bbox_touches_border(bx, img_bgr.shape[1],
                                             img_bgr.shape[0])):
            trimmed = _segguard_trim(mask, c, bx, holes=hl)
            if trimmed is not None:
                bx, area, c, hl = trimmed

        if with_holes:
            # The RETR_CCOMP hierarchy is the ONLY place the opening (child)
            # contours are available -- an external contour cannot be re-filled
            # to recover them (filling it obliterates the hole). Carry them out
            # so annulus_consistency can test the gate's opening. Callers that
            # do not ask keep the original 3-tuple shape (byte-identical).
            out.append((bx, area, c, hl))
        else:
            out.append((bx, area, c))
    out.sort(key=lambda t: t[1], reverse=True)
    return out


def _hsv_refine(img_bgr, bbox_xyxy, pad_frac=0.2):
    """Tighten a coarse bbox using the red HSV threshold within a padded
    crop. Returns the refined bbox, or None if nothing found."""
    h_img, w_img = img_bgr.shape[:2]
    x1, y1, x2, y2 = bbox_xyxy
    bw, bh = x2 - x1, y2 - y1
    px, py = bw * pad_frac, bh * pad_frac
    cx1 = max(0, int(x1 - px))
    cy1 = max(0, int(y1 - py))
    cx2 = min(w_img, int(x2 + px))
    cy2 = min(h_img, int(y2 + py))
    if cx2 <= cx1 or cy2 <= cy1:
        return None
    crop = img_bgr[cy1:cy2, cx1:cx2]
    found = _hsv_contours(crop, _RED_HSV_RANGES)
    if not found:
        return None
    (rx1, ry1, rx2, ry2), _area, _contour = found[0]
    return (cx1 + rx1, cy1 + ry1, cx1 + rx2, cy1 + ry2)


def backproject_centroid(centroid_px, apparent_px, known_size_m=GATE_INNER_SIZE_M, **kw):
    """Coarse back-projection for a clipped / very-close gate: bearing from the
    visible red centroid (accurate -- this is the point), range from a single
    apparent pixel size (coarse -- when the ring is clipped the visible extent
    underestimates the true projected size, so the range is an over-estimate).
    Reuses backproject_bbox by synthesizing a square bbox of side `apparent_px`
    centered on the centroid, keeping all camera math in one place. Defaults to
    the INNER opening size since this path only fires for a near/close gate."""
    cxp, cyp = centroid_px
    half = max(apparent_px, 1.0) / 2.0
    synth_bbox = (cxp - half, cyp - half, cxp + half, cyp + half)
    return backproject_bbox(synth_bbox, known_size_m=known_size_m, **kw)


def _inner_opening_corners(img_bgr, bbox_xyxy, pad_frac=0.15,
                           ranges=None, min_area=_MIN_AREA_FOR_QUAD):
    """Locate the gate OPENING (inner 1.5 m square = the dark through-hole
    bounded by the red ring) for a NEAR gate whose outer border is clipping
    off-frame. Returns ordered (TL,TR,BR,BL) corners in full-image coords, or
    None.

    Uses the red-ring contour hierarchy: with RETR_CCOMP, the opening is the
    ring's HOLE (a child contour, parent != -1). This is preferred over the
    outer boundary up close because the outer border runs off-frame while the
    opening stays enclosed and in view. Returns None (caller then falls to the
    centroid path) when no enclosed hole exists -- i.e. the opening itself is
    also clipped by the frame edge, or the ring is too broken to enclose it."""
    if ranges is None:
        ranges = _RED_HSV_RANGES
    h_img, w_img = img_bgr.shape[:2]
    x1, y1, x2, y2 = bbox_xyxy
    bw, bh = x2 - x1, y2 - y1
    px, py = bw * pad_frac, bh * pad_frac
    cx1 = max(0, int(x1 - px))
    cy1 = max(0, int(y1 - py))
    cx2 = min(w_img, int(x2 + px))
    cy2 = min(h_img, int(y2 + py))
    if cx2 <= cx1 or cy2 <= cy1:
        return None
    crop = img_bgr[cy1:cy2, cx1:cx2]
    # Pulse/blur-invariant red mask (same segmentation as the main path) so the
    # opening stays enclosed through the active gate's dim pulse phase.
    mask = _red_gate_mask(crop)
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hierarchy is None:
        return None
    hierarchy = hierarchy[0]
    best, best_area = None, 0.0
    for i, hy in enumerate(hierarchy):
        if hy[3] == -1:          # top-level contour (outer border) -- skip; want holes
            continue
        a = cv2.contourArea(contours[i])
        if a < min_area or a <= best_area:
            continue
        best, best_area = contours[i], a
    if best is None:
        return None
    # The opening must be fully within the FRAME (not itself clipped) for its
    # measured size to be trustworthy; otherwise defer to the centroid path.
    gx, gy, gw, gh = cv2.boundingRect(best)
    fx1, fy1 = cx1 + gx, cy1 + gy
    if _bbox_touches_border((fx1, fy1, fx1 + gw, fy1 + gh), w_img, h_img):
        return None
    corners = quad_corners_from_contour(best, min_area=min_area)
    if corners is None:
        return None
    corners = corners.astype(np.float64).copy()
    corners[:, 0] += cx1
    corners[:, 1] += cy1
    if DET_EDGE_REFINE:
        # the opening: red is OUTSIDE the quad
        refined = refine_quad_edges(img_bgr, corners, red_inside=False)
        if refined is not None:
            corners = refined
    return corners


# --------------------------------------------------------------------------
# NEAR-FIELD OPENING-CENTER REGIME ("nf", 2026-07-16)
# --------------------------------------------------------------------------
# THE PROBLEM (measured across the 12-run terminal-centering campaign): inside
# ~2-3 m the ring clips off-image, the visible-red centroid becomes a partial-
# blob center biased toward the in-frame side (up to +-1.9 m implied lateral
# swing at 6 m for slivers), and inside ~1.5 m it is SELF-REFERENTIAL -- it
# sits near the frame center regardless of where the drone is (run center_11
# f0082-89: pby frozen while the drone translated 0.5 m). The terminal law had
# to REJECT those observations (bbox-only bar, >80k px FOV-filling bar) and fly
# blind on a stale anchor precisely in the last metres.
#
# THE FIX: when the ring no longer fits in frame, the OPENING CENTER is still
# geometrically determined by the visible STRAIGHT EDGES of the ring plus the
# known gate dimensions (outer 2.72 m, opening 1.5 m, member width 0.61 m).
# Extract the blob's FREE BOUNDARY (contour points NOT on the frame border --
# border runs are the FOV cutting the ring, not gate edges), split it into
# straight segments, and read the opening center from whichever geometric
# feature is visible, in order of decreasing information:
#
#   'pair'          two INNER edges facing each other across a dark gap =
#                   the 1.5 m opening seen directly: the gap midline IS the
#                   opening center on that axis, and the gap span in px over
#                   1.5 m is a MEASURED px/m scale.
#   'corner-inner'  a concave junction of two perpendicular free edges (red
#                   OUTSIDE the corner wedge) = a corner of the OPENING:
#                   center = corner + INNER_HALF * (d1 + d2) * scale, where
#                   d1,d2 are the unit edge directions pointing away from the
#                   corner (for a projected right angle this is the exact
#                   (+-0.75, +-0.75) m diagonal).
#   'corner-outer'  a convex junction (red INSIDE the wedge) = a corner of the
#                   OUTER square: center = corner + OUTER_HALF*(d1+d2)*scale.
#                   This is what the f0044 blind-window frames show (top bar
#                   only, in the corner of the image).
#   'strip-beam'    two ANTI-parallel edges with red between = ONE member
#                   (post/bar) seen alone; its width is 0.61 m (measured
#                   scale), and the opening lies half-member + half-opening =
#                   1.055 m from the strip centerline -- on WHICH side is told
#                   by the sim's blue targeting beam (rendered through the
#                   ACTIVE opening; blue-dominance mirror of the red law).
#   'edge-beam'     a single lone free edge: the opening is 0.75 m from it on
#                   its non-red side -- accepted only when the beam agrees
#                   (a lone OUTER edge has its non-red side pointing AWAY
#                   from the opening; beam agreement rejects that trap).
#
# px/m SCALE: preferred from a measured feature (gap span / strip width);
# otherwise from the COARSE SINGLE-MEMBER AREA LAW: when the regime engages
# (ring overflows the frame) the visible red is of order ONE ring member,
# whose true area is ((2.72-1.5)/2)*2.72 = 1.659 m^2, so
# range ~= sqrt(1.659*FX*FY / area_px). Validated on the corpus: f0082
# (area 195988 -> 0.93 m, live label r1), f0044 (~20k -> ~2.9 m, known
# 2-2.5 m), f0119 gate blob (12058 -> 3.75 m, known ~2-3 m slant). The scale
# only sets the metric OFFSET GAIN (0.75/1.36 m in px); the terminal law's
# own contract already treats near-field range as a bounded gain, never a
# direction.
#
# HONESTY: every nf observation is reliable=False, range_trusted=False,
# method='hsv+nf-<feature>', opening_center=True, nf_scale_src recorded.
# The center CAN legitimately fall outside the image (opening out of FOV --
# "steer hard that way"); az/el stay well-defined.
#
# All constants below are DERIVED from the locked gate geometry + focal
# length, not tuned:
_NF_MEMBER_W_M = (GATE_OUTER_SIZE_M - GATE_INNER_SIZE_M) / 2.0        # 0.61 m
_NF_MEMBER_AREA_M2 = _NF_MEMBER_W_M * GATE_OUTER_SIZE_M              # 1.659 m^2
_NF_AREA_RANGE_K = _NF_MEMBER_AREA_M2 * FX * FY                      # px^2 * m^2
# Engagement area (shared with regimes 2/3, see near_clip_min_area_px): 8000
# px^2. Under the area law that bounds the regime's design range:
_NF_MIN_AREA_PX = 8000.0
_NF_MAX_RANGE_M = math.sqrt(_NF_AREA_RANGE_K / _NF_MIN_AREA_PX)      # ~4.6 m
_NF_MIN_RANGE_M = 0.3          # closer than this the plane is effectively crossed
# Minimum informative edge: a quarter of the opening's minimum subtense at the
# regime's maximum design range (1.5 m * 320 / 4.6 m / 4 ~= 26 px). Shorter
# free segments are corner-rounding / JPEG debris, not gate edges.
_NF_MIN_EDGE_PX = GATE_INNER_SIZE_M * FX / _NF_MAX_RANGE_M / 4.0
# Corner tolerances: the 5x5 morphological close + glow rounds true corners by
# a few px and approxPolyDP (eps 3 px) may bridge them with short dropped
# pieces; two kept segments whose facing endpoints are within half the shorter
# segment still meet at one physical corner. A projected square corner stays
# within [40, 140] deg for any non-degenerate view.
_NF_CORNER_ANG_LO = math.radians(40.0)
_NF_CORNER_ANG_HI = math.radians(140.0)
# Parallel-pair test: within 30 deg of parallel (a square's opposite edges
# project near-parallel until extreme obliquity, where no range/scale is
# meaningful anyway).
_NF_PARALLEL_COS = math.cos(math.radians(30.0))
# Blue targeting-beam mask: exact mirror of the red-dominance gate law (the
# beam is the scene's blue analogue of the gate's red -- same renderer, same
# margins apply). Minimum pixel count: the beam is a multi-px-wide column
# spanning a large part of the near-field frame; corpus measures 619-7552 px
# in every terminal frame of run center_11 -- require at least 200 (a ~2 px
# wide, 100 px long sliver) so isolated blue speckle can't vote.
_NF_BEAM_MIN_PX = 200

# --------------------------------------------------------------------------
# CLIPCOV -- CLOSE-RANGE CLIPPED-GATE COVERAGE (DET_CLIPCOV, DEFAULT-OFF)
# --------------------------------------------------------------------------
# THE DEFECT. On final approach
# the gate slides off a frame edge (corpus: 67% off the BOTTOM, the drone
# approaching but aimed above it). Long before it is gone the SIGNAGE/ARROW
# rejection in _hsv_contours kills it: a partly-visible ring is "solid" (its
# opening has been cut by the frame edge, so there is no enclosed child contour)
# AND "wide" (a single visible member is elongated), and the near-field rescue
# that would have saved it demands area >= _NF_MIN_AREA_PX = 8000 px^2 -- a full
# ring member only reaches that inside ~4.6 m. Between ~4.6 m and ~12 m a
# clipped gate is therefore DISCARDED ENTIRELY.
#
# Measured on an 8908-frame capture corpus (49 flights):
#   * 4-11 m dropout 16.6%; of that, 6.3 points is this rejection (38% of all
#     dropouts in the band) -- the rest is the gate genuinely out of frame.
#   * conditional recall given a >=400 px^2 red blob is present: 92.0% at
#     4-11 m vs 99.2% at 20-40 m.
# And on a reference-scored synthetic-clip sweep (real frames translated so the
# gate exits the bottom by a known amount, so the true opening centre is known
# exactly) recall collapses with visible fraction:
#   vis>0.95 100% | 0.80-0.95 100% | 0.65-0.80 85% | 0.50-0.65 66%
#   | 0.35-0.50 16% | 0.20-0.35 5%
#
# THE RESCUE. Admit a border-touching blob that fails the signage test when it
# is a plausible NEAR GATE RING MEMBER. All three tests are physical, derived
# from the locked gate geometry + focal length, and carry no course knowledge:
#   * _CLIPCOV_MIN_THICK_PX -- the minAreaRect SHORT side is the member's
#     projected width. A member is _NF_MEMBER_W_M = 0.61 m across, so thickness
#     t px implies range 0.61*FX/t. 20 px => <= 9.8 m: only a genuinely near
#     object can present a member that thick, which is what bounds this rescue
#     to the near field without any appeal to a specific track.
#   * _CLIPCOV_MIN_AREA_PX -- a member at ~11 m subtends ~1400 px^2; 1000 keeps
#     margin while staying far above the glow-sliver debris the signage test
#     was built to drop.
#   * _CLIPCOV_MAX_ASPECT -- a face-on member is at most
#     GATE_OUTER_SIZE_M/_NF_MEMBER_W_M = 4.46:1 and obliquity only SHORTENS it;
#     12 leaves room for glow bleed and beam-merged shapes while rejecting the
#     long thin floor/structure streaks (a corpus example measured 18.8:1).
# PRECISION, measured not assumed: the rule newly admits 126 blobs across the
# whole corpus. Every one was rendered and inspected (montage_new_*.jpg in the
# findings) and every one is a real race gate clipped by a frame edge -- zero
# signage/arrow/structure false positives. Note the corpus's "top-border banner"
# blobs, which look like signage at a glance, are gates clipped at the TOP edge
# (their cyan opening marker is visible when zoomed) -- that mislabel was caught
# during this work and is why the precision check was done by rendering rather
# than by reasoning.
_CLIPCOV_MIN_AREA_PX = 1000.0
_CLIPCOV_MIN_THICK_PX = 20.0
_CLIPCOV_MAX_ASPECT = 12.0
# Engagement bound for the opening-centre CONSTRUCTION (not for admission). The
# defect being fixed lives at 4-11 m; without a bound the construction also
# fired on gates out to 43 m that merely brushed a frame edge, which is a
# different situation (they are barely clipped, the baseline already handles
# them, and the width-based range runs ~1.3-2.4 m short). Beyond this range the
# regime declines and the blob falls through to the untouched baseline cascade,
# so the fix's blast radius stays on the band it was justified against. 15 m
# covers the blackout band with margin.
_CLIPCOV_MAX_RANGE_M = 15.0
DET_CLIPCOV = params.get('DET_CLIPCOV')


def _clipcov_member_stats(contour, bbox, img_w, img_h, margin=_BORDER_MARGIN_PX):
    """minAreaRect geometry of a candidate clipped ring member, plus which frame
    borders its bbox touches. Returns None for a degenerate contour."""
    rect = cv2.minAreaRect(contour)
    (rcx, rcy), (rw, rh), ang = rect
    thick, length = min(rw, rh), max(rw, rh)
    if thick <= 1.0 or length <= 1.0:
        return None
    a = math.radians(ang)
    # unit vector along the rect's WIDTH axis; the long axis is whichever of the
    # two sides is longer, so pick the matching direction.
    ew = (math.cos(a), math.sin(a))
    eh = (-math.sin(a), math.cos(a))
    e_long = ew if rw >= rh else eh
    e_perp = eh if rw >= rh else ew
    x1, y1, x2, y2 = bbox
    borders = []
    if x1 <= margin:
        borders.append((-1.0, 0.0))
    if x2 >= img_w - 1 - margin:
        borders.append((1.0, 0.0))
    if y1 <= margin:
        borders.append((0.0, -1.0))
    if y2 >= img_h - 1 - margin:
        borders.append((0.0, 1.0))
    return dict(center=(float(rcx), float(rcy)), thick=float(thick),
                length=float(length), aspect=float(length / thick),
                e_long=e_long, e_perp=e_perp, borders=borders)


def _clipcov_admit(contour, bbox, img_w, img_h):
    """True iff this border-touching blob is a plausible near clipped gate ring
    member and should survive the signage/arrow rejection (see rationale
    above). Pure geometry -- no course knowledge, no tuned magic."""
    st = _clipcov_member_stats(contour, bbox, img_w, img_h)
    if st is None or not st['borders']:
        return False
    if cv2.contourArea(contour) < _CLIPCOV_MIN_AREA_PX:
        return False
    if st['thick'] < _CLIPCOV_MIN_THICK_PX:
        return False
    if st['aspect'] > _CLIPCOV_MAX_ASPECT:
        return False
    return True


def _clipcov_opening_center(det, img_w, img_h):
    """Read a clipped gate's OPENING CENTRE and range from the two measurements
    that a single-border clip CANNOT corrupt.

    Why a construction is needed at all: when the gate is exiting the bottom,
    the visible red is the TOP of the ring, so any centroid/bbox centre sits
    well ABOVE the opening centre -- and the bias grows as the gate leaves. The
    reference-scored synthetic-clip sweep measures exactly that in the baseline:
    vertical bias -0.28 m at 65-80% visible, -0.57 m at 50-65%, -1.15 m at
    20-35%. Handing that to the estimator as an opening centre is the "a wrong
    pose is worse than no pose" failure, so the geometry is done explicitly.

    THE INVARIANTS. Let n be the outward normal of the ONE frame border the blob
    touches and t the along-border direction. Then:
      * the blob's extent along t is the gate's full OUTER width (2.72 m): the
        clip is on the n axis, so the left/right outer edges are both in frame;
      * the blob's extreme extent in -n is the gate's OUTER edge on the far
        side, for the same reason.
    The gate is square, so the opening centre lies GATE_HALF_SIZE_M in from that
    outer edge -- which, expressed in pixels, is simply HALF THE MEASURED WIDTH:
        centre_n = outer_edge_n + width_px / 2
        centre_t = midpoint of the blob's t extent
    Both anchors are independent of how deeply the gate is clipped, which is the
    whole point -- an earlier version of this anchored on the member centreline
    plus a fixed 1.055 m and overshot by +2.57 m when more than one member was
    visible, because that anchor is NOT clip-invariant.

    Range likewise comes from the clip-invariant width:
        range = GATE_OUTER_SIZE_M * FX / width_px.

    Returns None when the blob touches more than one border (n is ambiguous and
    the width is no longer the full outer width) or when the implied range is
    not physically near; the caller then degrades to the bearing-only centroid
    path rather than guessing. The range is NEVER marked trusted -- a clipped
    ring's size is bearing-grade evidence only.
    """
    if det.contour is None:
        return None
    st = _clipcov_member_stats(det.contour, det.bbox_xyxy, img_w, img_h)
    if st is None or len(st['borders']) != 1:
        return None
    nx, ny = st['borders'][0]          # outward normal of the clipping border
    tx, ty = -ny, nx                   # along-border direction
    pts = np.asarray(det.contour, dtype=float).reshape(-1, 2)
    pn = pts[:, 0] * nx + pts[:, 1] * ny
    pt = pts[:, 0] * tx + pts[:, 1] * ty
    width_px = float(pt.max() - pt.min())
    if width_px < _CLIPCOV_MIN_THICK_PX:
        return None
    range_m = GATE_OUTER_SIZE_M * FX / width_px
    if not (_NF_MIN_RANGE_M <= range_m <= _CLIPCOV_MAX_RANGE_M):
        return None
    outer_n = float(pn.min())          # extreme extent AWAY from the border
    centre_n = outer_n + width_px / 2.0
    centre_t = float(pt.min() + pt.max()) / 2.0
    cx = centre_n * nx + centre_t * tx
    cy = centre_n * ny + centre_t * ty
    return dict(center_px=(float(cx), float(cy)), range_m=float(range_m),
                width_px=width_px, aspect=st['aspect'])


def _beam_mask(img_bgr):
    """Blue-dominance mask for the active-gate targeting beam (mirror of
    _red_gate_mask's red-dominance law -- brightness-invariant for the same
    reason)."""
    b = img_bgr[:, :, 0].astype(np.int16)
    g = img_bgr[:, :, 1].astype(np.int16)
    r = img_bgr[:, :, 2].astype(np.int16)
    dom = b - np.maximum(g, r)
    return ((dom >= _RED_DOM_MARGIN) & (b >= _RED_DOM_MIN_R))


def _nf_free_segments(contour, mask, img_w, img_h):
    """Straight FREE-boundary segments of a clipped blob: contour runs that do
    not lie on the frame border, broken at corners, each with its 'open-side'
    unit normal (pointing away from red, sampled from the mask). Returns a
    list of dicts: {a, b, mid, d (unit a->b), n_open, L}."""
    pts = contour.reshape(-1, 2).astype(np.float64)
    n = len(pts)
    if n < 10:
        return []
    m = _LINE_BORDER_MARGIN_PX
    onb = ((pts[:, 0] <= m) | (pts[:, 1] <= m)
           | (pts[:, 0] >= img_w - 1 - m) | (pts[:, 1] >= img_h - 1 - m))
    free = ~onb
    if not free.any():
        return []
    # rotate the cyclic contour so a border point (if any) starts, so free
    # runs are contiguous slices
    order = np.roll(np.arange(n), -int(np.argmax(onb))) if onb.any() else np.arange(n)
    runs, cur = [], []
    for j in order:
        if free[j]:
            cur.append(j)
        else:
            if len(cur) >= 8:
                runs.append(cur)
            cur = []
    if len(cur) >= 8:
        runs.append(cur)

    segs = []
    for run in runs:
        rp = pts[run]
        ap = cv2.approxPolyDP(rp.astype(np.float32).reshape(-1, 1, 2), 3.0, False)
        ap = ap.reshape(-1, 2).astype(np.float64)
        for k in range(len(ap) - 1):
            a, b = ap[k], ap[k + 1]
            L = float(np.linalg.norm(b - a))
            if L < _NF_MIN_EDGE_PX:
                continue
            d = (b - a) / L
            nrm = np.array([-d[1], d[0]])
            # open-side normal: sample the mask a few px to each side along
            # the segment interior; red lives on one side by construction
            def _red_frac(side):
                hits, cnt = 0, 0
                for t in np.linspace(0.2, 0.8, 7):
                    p = a + t * (b - a) + side * 4.0 * nrm
                    xx, yy = int(round(p[0])), int(round(p[1]))
                    if 0 <= xx < img_w and 0 <= yy < img_h:
                        hits += 1 if mask[yy, xx] else 0
                        cnt += 1
                return hits / max(cnt, 1)
            fp, fm = _red_frac(+1.0), _red_frac(-1.0)
            if fp == fm:        # ambiguous polarity -- not a clean edge
                continue
            n_open = nrm if fp < fm else -nrm
            segs.append({"a": a, "b": b, "mid": (a + b) / 2.0, "d": d,
                         "n_open": n_open, "L": L, "run": id(run)})
    return segs


def _nf_red_frac_between(mask, p1, p2, img_w, img_h):
    """Fraction of red-mask pixels sampled along the straight line p1->p2."""
    hits, cnt = 0, 0
    for t in np.linspace(0.15, 0.85, 15):
        p = p1 + t * (p2 - p1)
        xx, yy = int(round(p[0])), int(round(p[1]))
        if 0 <= xx < img_w and 0 <= yy < img_h:
            hits += 1 if mask[yy, xx] else 0
            cnt += 1
    return hits / max(cnt, 1)


def _nf_opening_center(img_bgr, det, mask=None):
    """Near-field regime core: opening center (px) + px/m scale from the
    visible free-boundary structure of a clipped near blob. Returns
    {center_px, scale, range_m, feature, scale_src} or None. See the module
    comment above for the geometry of each feature."""
    if det.contour is None or img_bgr is None:
        return None
    h_img, w_img = img_bgr.shape[:2]
    if mask is None:
        mask = _red_gate_mask(img_bgr)
    segs = _nf_free_segments(det.contour, mask, w_img, h_img)
    if not segs:
        return None

    area = float(det.area or 0.0)
    r_area = (math.sqrt(_NF_AREA_RANGE_K / area) if area > 0 else None)

    def _mk(center, scale, feature, scale_src):
        rng = FX / scale
        if not (_NF_MIN_RANGE_M <= rng <= 2.0 * _NF_MAX_RANGE_M):
            return None
        return {"center_px": (float(center[0]), float(center[1])),
                "scale": float(scale), "range_m": float(rng),
                "feature": feature, "scale_src": scale_src}

    # ---- feature 'pair': two inner edges facing each other across the dark
    # opening. Open normals point TOWARD each other, gap midline non-red.
    best_pair = None
    for i in range(len(segs)):
        for j in range(i + 1, len(segs)):
            s1, s2 = segs[i], segs[j]
            if abs(float(s1["d"] @ s2["d"])) < _NF_PARALLEL_COS:
                continue
            sep = s2["mid"] - s1["mid"]
            gap = abs(float(sep @ s1["n_open"]))
            if gap < _NF_MIN_EDGE_PX:
                continue
            facing = (float(s1["n_open"] @ sep) > 0
                      and float(s2["n_open"] @ -sep) > 0)
            if not facing:
                continue
            if _nf_red_frac_between(mask, s1["mid"], s2["mid"],
                                    w_img, h_img) > 0.5:
                continue
            score = min(s1["L"], s2["L"])
            if best_pair is None or score > best_pair[0]:
                best_pair = (score, s1, s2, gap)
    if best_pair is not None:
        _, s1, s2, gap = best_pair
        scale = gap / GATE_INNER_SIZE_M               # measured px/m
        center = (s1["mid"] + s2["mid"]) / 2.0
        # perpendicular inner edge (open normal pointing into the gap region)
        # fixes the along-gap axis; else keep the midpoint of the pair's mids
        axis = s1["d"] if s1["L"] >= s2["L"] else s2["d"]
        for s3 in segs:
            if s3 is s1 or s3 is s2:
                continue
            if abs(float(s3["d"] @ axis)) > math.cos(_NF_CORNER_ANG_LO):
                continue
            to_gap = center - s3["mid"]
            if float(s3["n_open"] @ to_gap) <= 0:
                continue
            # opening center sits half the opening from that inner edge
            proj = s3["mid"] + s3["n_open"] * (GATE_INNER_HALF_M * scale)
            along = axis / np.linalg.norm(axis)
            center = center + along * float((proj - center) @ along)
            break
        got = _mk(center, scale, "pair", "gap")
        if got:
            return got

    # ---- feature 'strip': one member (post/bar) seen alone -- two
    # anti-parallel edges, red between, open normals pointing APART. Its width
    # measures the scale even when the corner path below also fires (a corner
    # prefers a measured scale over the area law).
    strip = None
    for i in range(len(segs)):
        for j in range(i + 1, len(segs)):
            s1, s2 = segs[i], segs[j]
            if abs(float(s1["d"] @ s2["d"])) < _NF_PARALLEL_COS:
                continue
            sep = s2["mid"] - s1["mid"]
            wid = abs(float(sep @ s1["n_open"]))
            if wid < _NF_MIN_EDGE_PX / 2.0:
                continue
            apart = (float(s1["n_open"] @ sep) < 0
                     and float(s2["n_open"] @ -sep) < 0)
            if not apart:
                continue
            if _nf_red_frac_between(mask, s1["mid"], s2["mid"],
                                    w_img, h_img) < 0.5:
                continue
            # A ring member is 4.5x longer (2.72 m) than wide (0.61 m), so a
            # genuine both-flanks sighting shows flanks AT LEAST as long as
            # the width -- even heavily clipped. Rejects the measured f0044
            # failure mode (a bar's 55-67 px end-notch edges read as a 236 px
            # "width", poisoning the scale 3x).
            if min(s1["L"], s2["L"]) < wid:
                continue
            score = min(s1["L"], s2["L"])
            if strip is None or score > strip[0]:
                strip = (score, s1, s2, wid)
    scale_strip = (strip[3] / _NF_MEMBER_W_M) if strip is not None else None

    # coarse scale for corner/edge features: measured strip width if
    # available, else the single-member area law
    scale_coarse = scale_strip
    src_coarse = "strip"
    if scale_coarse is None:
        if r_area is None or not (_NF_MIN_RANGE_M <= r_area
                                  <= 2.0 * _NF_MAX_RANGE_M):
            scale_coarse = None
        else:
            scale_coarse, src_coarse = FX / r_area, "area"

    # ---- feature 'corner': junction of two perpendicular-ish free edges.
    # Concave (red outside the wedge) = OPENING corner, offset INNER_HALF;
    # convex (red inside) = OUTER-square corner, offset OUTER(GATE)_HALF.
    if scale_coarse is not None:
        best_c = None
        for i in range(len(segs)):
            for j in range(len(segs)):
                if i == j:
                    continue
                s1, s2 = segs[i], segs[j]
                # facing endpoints: end of s1 near start of s2 (contour order)
                gapv = s2["a"] - s1["b"]
                if float(np.linalg.norm(gapv)) > 0.5 * min(s1["L"], s2["L"]):
                    continue
                corner = (s1["b"] + s2["a"]) / 2.0
                d1 = -s1["d"]           # away from corner along s1
                d2 = s2["d"]            # away from corner along s2
                ang = math.acos(max(-1.0, min(1.0, float(d1 @ d2))))
                if not (_NF_CORNER_ANG_LO <= ang <= _NF_CORNER_ANG_HI):
                    continue
                bis = d1 + d2
                bl = float(np.linalg.norm(bis))
                if bl < 1e-6:
                    continue
                # red inside the wedge (along the bisector) => convex/outer
                probe = corner + (bis / bl) * 6.0
                xx, yy = int(round(probe[0])), int(round(probe[1]))
                inside_red = (0 <= xx < w_img and 0 <= yy < h_img
                              and bool(mask[yy, xx]))
                half = GATE_HALF_SIZE_M if inside_red else GATE_INNER_HALF_M
                feature = "corner-outer" if inside_red else "corner-inner"
                score = min(s1["L"], s2["L"])
                if best_c is None or score > best_c[0]:
                    best_c = (score, corner, bis, half, feature)
        if best_c is not None:
            _, corner, bis, half, feature = best_c
            center = corner + bis * (half * scale_coarse)
            got = _mk(center, scale_coarse, feature, src_coarse)
            if got:
                return got

    # ---- feature 'strip-beam': lone member, opening side from the targeting
    # beam (rendered through the ACTIVE opening).
    beam = _beam_mask(img_bgr)
    ys, xs = np.nonzero(beam)
    beam_c = (np.array([xs.mean(), ys.mean()])
              if len(xs) >= _NF_BEAM_MIN_PX else None)
    if strip is not None and beam_c is not None:
        _, s1, s2, wid = strip
        mid = (s1["mid"] + s2["mid"]) / 2.0
        nrm = s1["n_open"]                       # perpendicular to the strip
        side = 1.0 if float((beam_c - mid) @ nrm) > 0 else -1.0
        off = (_NF_MEMBER_W_M / 2.0 + GATE_INNER_HALF_M) * scale_strip
        center = mid + side * nrm * off
        got = _mk(center, scale_strip, "strip-beam", "strip")
        if got:
            return got

    # ---- feature 'edge-beam': one lone inner edge; accept its open side only
    # when the beam agrees (rejects the lone-OUTER-edge polarity trap).
    if beam_c is not None and scale_coarse is not None and segs:
        s1 = max(segs, key=lambda s: s["L"])
        if float((beam_c - s1["mid"]) @ s1["n_open"]) > 0:
            center = s1["mid"] + s1["n_open"] * (GATE_INNER_HALF_M
                                                 * scale_coarse)
            got = _mk(center, scale_coarse, "edge-beam", src_coarse)
            if got:
                return got
    return None


def _nf_backproject(center_px, range_m, fx=FX, fy=FY, cx=CX, cy=CY,
                    camera_tilt_rad=CAMERA_TILT):
    """(az, el, pos_body) for a pixel point at a given range -- the same
    pinhole + camera->body tilt math as backproject_bbox, for a point that
    may legitimately lie outside the image bounds."""
    u_c, v_c = center_px
    if _DIST_ACTIVE:
        u_c, v_c = undistort_px([(u_c, v_c)])[0]
    az = math.atan2(u_c - cx, fx)
    el = math.atan2(v_c - cy, fy)
    ray = np.array([1.0, (u_c - cx) / fx, (v_c - cy) / fy])
    point_cam = range_m * (ray / np.linalg.norm(ray))
    # VIS_CAM_OFFSET_M lever arm on the POSITION only (identity at the default).
    return az, el, _apply_cam_offset(_camera_to_body(point_cam, camera_tilt_rad))


# --------------------------------------------------------------------------
# NEAR-FIELD SUBSET-OF-8 CONCENTRIC-SQUARES PnP ("P8" / candidate C1, 2026-07-17)
# --------------------------------------------------------------------------
# THE PROBLEM:
# inside ~2.5 m the outer ring clips off-frame and there is no enclosed hole,
# so the nf-* geometric-construction cascade below (nf-corner-inner / -outer /
# edge-beam...) fires. Those constructions place the "opening center" from a
# single visible corner/edge + an assumed scale, and when the visible sub-square
# is degenerate they emit GEOMETRICALLY GARBAGE bearings: obs_az = +185, -474,
# -2650 deg (opening projected off-frame or behind the camera). A garbage
# bearing fed to the resection is far more dangerous than an honest bearing-only
# fix.
#
# THE FIX (C1): the gate is TWO known coplanar concentric squares -- the outer
# 2.72 m border and the inner 1.5 m opening. Whatever SUBSET of their 8 corners
# is resolvable in the clipped frame (outer border corners from the ring
# contour; inner opening corners from the enclosed hole when it exists) is fed
# to a single generic planar solvePnP against the true 3D concentric-square
# object model. The gate center is then the PROJECTION of the object origin --
# geometrically determined by every corner used, and well-defined even when it
# falls outside the image ("steer hard that way"). This degrades gracefully as
# corners clip (8 -> 4 pts) and replaces the garbage r<2.5 m bearings with sane
# opening centers, while AGREEING with the validated regime-1 solvePnP to <1 px
# where both apply (measured: f0004-0014, npts=8, center within 0.8 px, reproj
# 1-2 px).
#
# SOLVER = SOLVEPNP_ITERATIVE (not IPPE): both give the same bearing to ~5 px at
# npts=4 and are byte-identical at npts=8, but ITERATIVE reports consistently
# LOWER reprojection error on the degenerate near-field subsets (measured f0125:
# 19.8 vs IPPE 50 px; f0126: 39.9 vs 87.8 px), giving a cleaner range-trust
# signal. IPPE_SQUARE is NOT usable here -- it needs exactly 4 symmetric points;
# a mixed inner+outer subset is a general coplanar set. ITERATIVE handles the
# coplanar case (homography init) at npts=4..8.
#
# RANGE TRUST: at low npts / high reprojection error the subset is
# near-degenerate -- the BEARING is good but the RANGE is not (findings measured
# 20-90 px reproj on the clipped subsets). range_trusted is granted ONLY on a
# clean full-8-corner fit (npts>=8 AND reproj<=_MAX_REPROJ_ERR_PX). No other
# trust heuristic is used. In the clipped near-field this is almost always
# False -- exactly the honest bearing-only contract the nf regime already had.
#
# All object points are DERIVED from the LOCKED gate geometry (2.72 / 1.5 m) and
# focal length; no track-specific constants, no per-gate tuning. Env-gated,
# DEFAULT-OFF (DET_P8=1) so OFF is byte-identical to the baseline.
# DET_PRIOR: DIRECT
# MODEL-TO-MASK (chamfer) pose refinement. In the near/clipped band, seed a
# coarse pose from whatever corners resolve (outer quad, else inner opening),
# then refine the TRANSVERSE (lateral/vertical) gate-center placement by
# minimizing the red-mask edge distance-transform of the projected known
# two-square model -- using ALL visible edge pixels, handling FOV clipping
# natively, sub-pixel by construction. Depth (along-range) is held at the
# size-based seed (weakly observable + concentric-square scale ambiguity; see
# gate_prior). SELF-CONFIRMATION GUARD: the converged pose is PIXEL-DRIVEN (cost
# is the mask DT only; the seed just initializes) and is emitted only when the
# mask actually constrained it (chamfer_accept: median DT + inlier frac +
# in-frame count).
# DEFAULT-ON after the chamab live A/B landed GREEN: graze-mode
# est_err 0.94->0.21 m (target <0.3 MET), bearing-only in-band obs 20->1, kill
# criterion cleared, ship recommendation accepted ( chamab
# section). Unset env -> chamfer path ACTIVE; DET_PRIOR=0 cleanly disables it.
DET_PRIOR = params.get('DET_PRIOR')
DET_PRIOR_MIN_RANGE_M = params.get('DET_PRIOR_MIN_RANGE_M')
DET_MFRAME = params.get('DET_MFRAME')

DET_P8 = params.get('DET_P8') or params.get('DET_POSE8')
# DET_POSE8 is the user-facing name for the same 8-point path (accepted as an
# alias of DET_P8). When ON, observe() runs the concentric-squares subset PnP
# FIRST in the near-field (ahead of the hardcoded-untrusted inner-solvepnp / nf
# regimes), so a clipped-but-inner-visible gate that co-fits both squares gets a
# REDUNDANCY-GATED TRUSTED metric range instead of a bearing-only fix -- the
# "still get good drone-vs-gate position even with obscured/clipped gates" win.
# OFF is byte-identical to the baseline (the block is guarded by DET_P8).

# --------------------------------------------------------------------------
# DET8: IPPE-GROUNDED subset-of-8 concentric-squares pose.
# --------------------------------------------------------------------------
# SUPERSEDES the DET_P8 SOLVER (not its corner-labeling). Operator constraint
# (binding): DET8 must be a faithful upgrade grounded in the SAME literature the
# detector's pose path is already built on -- Collins & Bartoli 2014,
# "Infinitesimal Plane-based Pose Estimation" (IJCV 109:252-286, DOI
# 10.1007/s11263-014-0725-5; PDF at repo root Collins_Bartoli_2014_IPPE.pdf).
# The unclipped pose path is cv2.SOLVEPNP_IPPE_SQUARE -- the 4-point square
# specialisation of IPPE. The correct generalisation to a VISIBLE SUBSET of the
# 8 coplanar model corners is cv2.SOLVEPNP_IPPE, the GENERAL planar variant from
# the SAME paper (n>=4 coplanar points). DET8 uses IPPE on the labeled subset
# and keeps IPPE_SQUARE for a full single square (bit-identical there).
#
# WHY DET_P8's SOLVER IS SUPERSEDED (audit, per operator directive): DET_P8's
# `_p8_solve_subset` used cv2.SOLVEPNP_ITERATIVE (n>=4, a Levenberg-Marquardt
# refinement seeded from a homography -- NOT IPPE, iterative, and does NOT
# expose the paper's two-fold planar ambiguity) with a bespoke leave-worst-out
# IRLS pass, and cv2.SOLVEPNP_AP3P (n==3). None of that is the IPPE grounding.
# DET8 replaces the solver with IPPE/IPPE_SQUARE and handles the two-fold
# ambiguity the paper's way (Sec 2.1.3: the planar pose "is always two-fold
# ambiguous, except in the special case when the plane is fronto-parallel" --
# IPPE returns BOTH solutions ordered by reprojection error; the correct one is
# the smallest-reprojection pose, and near-equal reprojection errors flag an
# ambiguous configuration whose range/normal must NOT be trusted). DET_P8 is
# left intact and default-off for regression comparison; DET8 is the path to
# ship. for the full audit + citations.
# DEFAULT-OFF: unset -> the near-field cascade is byte-identical to baseline.
DET8 = params.get('DET8')
DET8_REGIME = params.get('DET8_REGIME')
DET8_EDGE = params.get('DET8_EDGE')
DET_PNP8 = params.get('DET_PNP8')
# Two-fold-ambiguity resolution bar (Collins & Bartoli Sec 2.1.3): the lower-
# reprojection IPPE solution is accepted as UNAMBIGUOUS only when it clears the
# second solution by this ratio (err0 <= ratio * err1). When the two solutions'
# reprojection errors are close (err0 > ratio*err1) the configuration is near
# fronto-parallel-degenerate / weakly-observable -- the range and gate normal
# are then NOT trusted (bearing-only), exactly the honest contract DET_P8
# already carried on degenerate subsets. Derived from the paper's disambiguation
# rule, not tuned to this track.
_DET8_AMBIG_RATIO = 0.6
_DET8_COV_SAFETY = 3.5     # measured MC/Jacobian sigma_range ratio ceiling (--cov)


def _det8_range_sigma(obj, imgp, K, rvec, tvec, reproj_px):
    """Honest range sigma (m) from the IPPE fit's reprojection covariance:
    sigma_px^2 (J^T J)^-1 propagated to |tvec|. sigma_px is the fit's OWN
    reprojection RMS (the measured per-fit pixel noise), so a poorly-conditioned
    subset yields a large sigma and a full concentric fit a small one -- the
    conditioning-scaled, derived R the reprojection scalar cannot provide.
    Returns None on a singular/degenerate Jacobian."""
    try:
        obj = np.asarray(obj, dtype=np.float64).reshape(-1, 3)
        _, J = cv2.projectPoints(obj, rvec, tvec, K, _dist())
        J6 = np.asarray(J, dtype=np.float64)[:, :6]     # d/d[rvec(3), tvec(3)]
        JtJ = J6.T @ J6
        sig_px = max(float(reproj_px), 0.5)             # measured per-fit noise
        cov = (sig_px ** 2) * np.linalg.pinv(JtJ)
        covt = cov[3:6, 3:6]
        tvf = np.asarray(tvec, dtype=np.float64).reshape(3)
        r = float(np.linalg.norm(tvf))
        if r < 1e-6:
            return None
        g = tvf / r
        var = float(g @ covt @ g)
        if not math.isfinite(var) or var < 0.0:
            return None
        return _DET8_COV_SAFETY * math.sqrt(var)
    except Exception:
        return None

# Object model: the two concentric squares in a shared local Z=0 plane, ordered
# (TL, TR, BR, BL) per family to match estimate_pose_solvepnp's convention
# (local +Y up, local +Z the gate normal toward the camera).
_P8_OBJ_OUTER = np.array([[-GATE_HALF_SIZE_M,  GATE_HALF_SIZE_M, 0.0],
                          [ GATE_HALF_SIZE_M,  GATE_HALF_SIZE_M, 0.0],
                          [ GATE_HALF_SIZE_M, -GATE_HALF_SIZE_M, 0.0],
                          [-GATE_HALF_SIZE_M, -GATE_HALF_SIZE_M, 0.0]])
_P8_OBJ_INNER = np.array([[-GATE_INNER_HALF_M,  GATE_INNER_HALF_M, 0.0],
                          [ GATE_INNER_HALF_M,  GATE_INNER_HALF_M, 0.0],
                          [ GATE_INNER_HALF_M, -GATE_INNER_HALF_M, 0.0],
                          [-GATE_INNER_HALF_M, -GATE_INNER_HALF_M, 0.0]])
# --------------------------------------------------------------------------
# P8 OCCLUSION UPGRADE: EXPLICIT PER-CORNER LABELING + VALID-SUBSET
# --------------------------------------------------------------------------
# THE WEAKNESS this closes (user directive): the original P8 always fed COMPLETE
# 4-corner families (outer via quad_corners_from_contour, inner via
# _inner_opening_corners) with FIXED TL/TR/BR/BL correspondence. On a clipped
# view the outer "corners" are FRAME-EDGE ARTIFACTS -- points where the ring
# exits the FOV -- yet they were matched to REAL model corners. The bearing
# survived by least squares but the wrong correspondences pulled the projected
# origin off; measured on the corpus (p8_diag): the FOV-filling center11 frames
# have ALL FOUR outer "corners" ON the frame border (nreal=0) and the old P8
# emitted a confident az=+4.5 deg while the opening was actually LEFT (az<-15,
# read correctly by the nf beam). center4/f0038 fed npts=8 with 2 frame-edge
# artifacts poisoning a clean 6-real-point fit.
#
# THE FIX: LABEL each of the 8 model corners REAL vs ARTIFACT, then solve with
# ONLY the validated subset at its CORRECT model correspondence:
#  (a) frame-edge test  -- a fitted quad corner within a few px of the image
#      border, or whose adjacent CONTOUR predominantly runs along the border,
#      is the FOV cut, not a gate corner  (_p8_valid_outer).
#  (b) consistency test -- after an initial subset solve, a corner whose
#      reprojection residual is a robust outlier (> K * median, IRLS-style) is
#      dropped and the fit repeated  (_p8_solve_subset). This catches a corner
#      that passed (a) but is a mid-scene-occlusion T-junction.
# The inner opening family already self-rejects a border-clipped hole, so its 4
# are all real. Correspondence for the surviving OUTER corners is preserved from
# quad_corners_from_contour's TL/TR/BR/BL ordering (verified correct on the
# near-fronto-parallel approach: the real corners keep their slots while the
# frame-edge points sort to the off-frame slots -- p8_diag f0044).
#
# GRACEFUL DEGRADATION by validated-corner count:
#   >=4 pts -> generic planar solvePnP (ITERATIVE) + IRLS outlier rejection.
#    3 pts  -> SOLVEPNP_AP3P (P3P) + disambiguation (tv_z>0, in-band, projected
#              origin closest to the blob-centroid bearing; reproj is ~0 for all
#              P3P roots so it cannot disambiguate).
#    2 pts  -> LABELED bearing-only from the two corners' known geometry: a
#              DIAGONAL pair's midpoint IS the square center (exact); an ADJACENT
#              pair gives the edge midpoint + a perpendicular offset toward the
#              ring interior (blob centroid side) of HALF*measured-scale. Range
#              is coarse (single foreshortened edge) -> NEVER trusted.
#    <=1 pt -> None: too little geometry; defer to the nf cascade / centroid so
#              the beam-based opening read (which owns the FOV-filling case) is
#              not overridden by a guess.
#
# RANGE TRUST (measured, not magic): granted only on a well-CONDITIONED PnP fit
# -- valid_npts >= _P8_TRUST_MIN_NPTS AND reproj <= max_reproj AND the validated
# image points SPAN both axes (min/max singular-value ratio >= _P8_TRUST_MIN_
# SPREAD, so a near-colinear one-edge set -- range-unobservable -- stays
# untrusted even at low reproj). A gate NORMAL is emitted only on a range-trusted
# fit, so a degenerate near-field subset can never seed a landmark normal.
# All constants DERIVED from LOCKED gate geometry + FX; no per-track tuning.
_P8_TRUST_MIN_NPTS = 6         # a validated inner+outer (>=2 outer + 4 inner) fit
_P8_BORDER_MARGIN_PX = 3       # corner within this of a frame edge == FOV cut
_P8_ADJ_RADIUS_PX = 14.0       # contour neighbourhood for the adjacency test
_P8_ADJ_BORDER_FRAC = 0.6      # >this fraction of the neighbourhood on-border -> artifact
_P8_IRLS_MIN_RESID_PX = 6.0    # only consider dropping a corner whose resid clears this
_P8_IRLS_IMPROVE = 0.5         # ...and only if re-solving without it cuts reproj by >this
_P8_IRLS_MAX_DROPS = 2         # never drop more than this (border test owns frame-edge cuts)
_P8_TRUST_MIN_SPREAD = 0.18    # min 2D conditioning (sing-val ratio) for range trust

# outer-corner model index -> adjacency: {0:TL,1:TR,2:BR,3:BL}; edges (0,1)(1,2)(2,3)(3,0)
_P8_OUTER_DIAG_PAIRS = (frozenset({0, 2}), frozenset({1, 3}))


def _p8_side_label(outer_idxs, n_inner):
    """Human-readable label of which side/half of the outer square the
    validated corners cover (for logging/tests)."""
    s = set(outer_idxs)
    if not s:
        return ("inner" if n_inner else "none")
    named = {frozenset({0, 1}): "top", frozenset({2, 3}): "bottom",
             frozenset({0, 3}): "left", frozenset({1, 2}): "right",
             frozenset({0, 2}): "diag", frozenset({1, 3}): "diag",
             frozenset({0, 1, 2, 3}): "full"}
    base = named.get(frozenset(s))
    if base is None:
        base = "+".join(str(i) for i in sorted(s))
    return base + ("+inner" if n_inner else "")


def _p8_valid_outer(det, w_img, h_img, margin=_P8_BORDER_MARGIN_PX):
    """Label the 4 outer-border corners REAL vs frame-edge ARTIFACT. Returns a
    list of (outer_model_idx, (u,v)) for the REAL corners only, preserving the
    TL/TR/BR/BL correspondence from quad_corners_from_contour. Empty when the
    contour cannot be fit or every corner is a FOV cut."""
    oc = quad_corners_from_contour(det.contour)
    if oc is None:
        return []
    oc = np.asarray(oc, dtype=np.float64).reshape(4, 2)
    cpts = (np.asarray(det.contour, dtype=np.float64).reshape(-1, 2)
            if det.contour is not None else None)

    def _on_border(p):
        return (p[0] <= margin or p[1] <= margin
                or p[0] >= w_img - 1 - margin or p[1] >= h_img - 1 - margin)

    valid = []
    for i in range(4):
        c = oc[i]
        if _on_border(c):
            continue
        # Adjacency test: a corner pulled a few px inside the border while its
        # ring edge hugs the frame edge is still a FOV cut, not a gate corner.
        if cpts is not None and len(cpts):
            d = np.linalg.norm(cpts - c, axis=1)
            near = cpts[d <= _P8_ADJ_RADIUS_PX]
            if len(near) >= 4:
                on = np.mean([_on_border(p) for p in near])
                if on > _P8_ADJ_BORDER_FRAC:
                    continue
        valid.append((i, (float(c[0]), float(c[1]))))
    return valid


def _p8_spread_ratio(imgp):
    """2D conditioning of a point set: ratio of the smaller to the larger
    principal spread (SVD singular values of the centered points). ~1 for a
    square, ~0 for a colinear (single-edge) set whose scale/range is
    unobservable."""
    p = np.asarray(imgp, dtype=np.float64).reshape(-1, 2)
    if len(p) < 3:
        return 0.0
    s = np.linalg.svd(p - p.mean(axis=0), compute_uv=False)
    if s[0] < 1e-9:
        return 0.0
    return float(s[-1] / s[0])


def _p8_solve_subset(obj, imgp, K, prior_center=None):
    """Solve planar pose from a validated labeled subset. >=4 -> ITERATIVE PnP
    with a leave-worst-out consistency pass (drop a corner only if re-solving
    without it markedly cuts reprojection; <=_P8_IRLS_MAX_DROPS drops); ==3 ->
    AP3P disambiguated against prior_center. Returns
    (rvec, tvec, reproj, used_mask) or None."""
    obj = np.asarray(obj, dtype=np.float64).reshape(-1, 3)
    imgp = np.asarray(imgp, dtype=np.float64).reshape(-1, 2)
    n = len(obj)
    if n < 3:
        return None
    if n == 3:
        try:
            retv, rvecs, tvecs = cv2.solveP3P(obj, imgp, K, _dist(),
                                              cv2.SOLVEPNP_AP3P)
        except cv2.error:
            return None
        if not retv or not len(rvecs):
            return None
        best, best_key = None, None
        pc = (np.asarray(prior_center, dtype=np.float64).reshape(2)
              if prior_center is not None else imgp.mean(axis=0))
        for rv, tv in zip(rvecs, tvecs):
            tvf = np.asarray(tv, dtype=np.float64).reshape(3)
            if tvf[2] <= 0.0:
                continue
            o2, _ = cv2.projectPoints(np.zeros((1, 3)), rv, tv, K, _dist())
            d = float(np.linalg.norm(o2.reshape(2) - pc))
            if best_key is None or d < best_key:
                best_key, best = d, (rv, tv)
        if best is None:
            return None
        rv, tv = best
        proj, _ = cv2.projectPoints(obj, rv, tv, K, _dist())
        reproj = float(np.mean(np.linalg.norm(proj.reshape(-1, 2) - imgp,
                                              axis=1)))
        return rv, tv, reproj, np.ones(3, bool)

    def _fit(mask):
        try:
            ok, rv, tv = cv2.solvePnP(obj[mask], imgp[mask], K, _dist(),
                                      flags=cv2.SOLVEPNP_ITERATIVE)
        except cv2.error:
            return None
        if not ok:
            return None
        pr, _ = cv2.projectPoints(obj, rv, tv, K, _dist())
        res = np.linalg.norm(pr.reshape(-1, 2) - imgp, axis=1)
        return rv, tv, res

    used = np.ones(n, bool)
    fit = _fit(used)
    if fit is None:
        return None
    rvec, tvec, resid = fit
    # CONSISTENCY (leave-worst-out): a planar PnP SMEARS a single outlier across
    # all points (its residual only rises modestly above the median), so a plain
    # residual-vs-median cut misses it. Instead test INFLUENCE: drop the worst
    # corner only if re-solving without it markedly cuts the reprojection. That
    # discriminates a true outlier (removing it collapses reproj) from ordinary
    # noise (removing the worst barely moves it). The frame-edge/border artifacts
    # are already gone by labeling; this catches a mid-scene-occlusion T-junction
    # that slipped through.
    for _drop in range(_P8_IRLS_MAX_DROPS):
        if used.sum() <= 4:
            break
        reproj = float(np.mean(resid[used]))
        worst = int(np.argmax(np.where(used, resid, -1.0)))
        if resid[worst] <= _P8_IRLS_MIN_RESID_PX:
            break
        trial = used.copy()
        trial[worst] = False
        tfit = _fit(trial)
        if tfit is None:
            break
        t_reproj = float(np.mean(tfit[2][trial]))
        if t_reproj < _P8_IRLS_IMPROVE * reproj:
            used = trial
            rvec, tvec, resid = tfit
            continue
        break
    reproj = float(np.mean(resid[used]))
    return rvec, tvec, reproj, used


def _p8_two_corner_center(valid_outer, det, fx, fy, cx, cy, camera_tilt_rad):
    """Labeled bearing-only opening center from exactly TWO validated outer
    corners + the known outer square geometry. Diagonal pair -> midpoint is the
    center (exact); adjacent pair -> edge midpoint + perpendicular HALF-offset
    toward the ring interior. Range is coarse (foreshortened) and NEVER
    trusted."""
    (ia, pa), (ib, pb) = valid_outer
    pa = np.asarray(pa, dtype=np.float64)
    pb = np.asarray(pb, dtype=np.float64)
    if frozenset({ia, ib}) in _P8_OUTER_DIAG_PAIRS:
        center = 0.5 * (pa + pb)
        d_px = float(np.linalg.norm(pa - pb))
        if d_px < 1e-6:
            return None
        scale = d_px / (GATE_OUTER_SIZE_M * math.sqrt(2.0))   # px per metre
        kind = "outer-diag2"
    else:
        m = 0.5 * (pa + pb)
        e = pb - pa
        L = float(np.linalg.norm(e))
        if L < 1e-6:
            return None
        scale = L / GATE_OUTER_SIZE_M
        n_hat = np.array([-e[1], e[0]]) / L
        cxc, cyc = _contour_centroid(det.contour)
        if float((np.array([cxc, cyc]) - m) @ n_hat) < 0.0:
            n_hat = -n_hat
        center = m + n_hat * (GATE_HALF_SIZE_M * scale)
        kind = "outer-edge2"
    if scale <= 1e-6:
        return None
    range_m = fx / scale
    if not (_NF_MIN_RANGE_M <= range_m <= 2.0 * _NF_MAX_RANGE_M):
        return None
    center_px = (float(center[0]), float(center[1]))
    az, el, pos_body = _nf_backproject(center_px, range_m, fx, fy, cx, cy,
                                       camera_tilt_rad)
    return {"center_px": center_px, "range_m": range_m, "pos_body": pos_body,
            "az": az, "el": el, "normal_body": None, "reproj_err": None,
            "npts": 2, "valid_npts": 2, "range_trusted": False,
            "visible_side": _p8_side_label([ia, ib], 0), "solve_kind": kind}


def _p8_opening_center(img_bgr, det, fx=FX, fy=FY, cx=CX, cy=CY,
                       camera_tilt_rad=CAMERA_TILT,
                       max_reproj_err_px=_MAX_REPROJ_ERR_PX):
    """Near-field opening center + pose from the VALIDATED subset of the 8
    concentric-square corners (per-corner labeling; see the module comment).
    Returns a dict {center_px, range_m, pos_body, az, el, normal_body,
    reproj_err, npts, valid_npts, visible_side, solve_kind, range_trusted} or
    None when too few validated corners resolve / the solve is degenerate."""
    if det is None or det.contour is None:
        return None
    w_img = img_bgr.shape[1] if img_bgr is not None else IMG_W
    h_img = img_bgr.shape[0] if img_bgr is not None else IMG_H

    # (1) LABEL: keep only the REAL outer corners (drop frame-edge artifacts),
    # preserving their TL/TR/BR/BL model correspondence; the inner opening (when
    # an enclosed in-frame hole exists) contributes 4 guaranteed-real corners.
    valid_outer = _p8_valid_outer(det, w_img, h_img)
    inner = (_inner_opening_corners(img_bgr, det.bbox_xyxy)
             if img_bgr is not None else None)
    n_inner = 4 if inner is not None else 0
    n_outer = len(valid_outer)
    n_valid = n_outer + n_inner
    if n_valid == 0:
        return None

    # (2a) Too little geometry for a pose: 2 outer corners -> labeled bearing-
    # only; <=1 -> defer (None) so the nf beam read owns the FOV-filling case.
    if n_valid < 3:
        if n_outer == 2 and n_inner == 0:
            return _p8_two_corner_center(valid_outer, det, fx, fy, cx, cy,
                                         camera_tilt_rad)
        return None

    # (2b) LABELED-SUBSET PnP over the validated correspondences only.
    objs, imgs, outer_idxs = [], [], []
    for i, pt in valid_outer:
        objs.append(_P8_OBJ_OUTER[i])
        imgs.append(pt)
        outer_idxs.append(i)
    if inner is not None:
        for k in range(4):
            objs.append(_P8_OBJ_INNER[k])
            imgs.append(inner[k])
    obj = np.asarray(objs, dtype=np.float64).reshape(-1, 3)
    imgp = np.asarray(imgs, dtype=np.float64).reshape(-1, 2)
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])
    prior = None
    if det.contour is not None:
        prior = _contour_centroid(det.contour)
    sol = _p8_solve_subset(obj, imgp, K, prior_center=prior)
    if sol is None:
        return None
    rvec, tvec, reproj, used = sol
    used_outer = [outer_idxs[j] for j in range(len(outer_idxs)) if used[j]]
    valid_npts = int(used.sum())
    tv = np.asarray(tvec, dtype=np.float64).reshape(3)
    if tv[2] <= 0.0:               # gate solved behind the camera -> degenerate
        return None
    # OpenCV cam frame (x=right, y=down, z=fwd) -> module cam frame
    # (x=fwd, y=right, z=down) = (z, x, y); then camera->body tilt.
    pos_cam = np.array([tv[2], tv[0], tv[1]])
    # VIS_CAM_OFFSET_M lever arm (identity at the default); range/az/el below are
    # derived from pos_body, so they follow the correction automatically.
    pos_body = _camera_pos_to_body(pos_cam, camera_tilt_rad)
    range_m = float(np.linalg.norm(pos_body))
    if not (_NF_MIN_RANGE_M <= range_m <= 2.0 * _NF_MAX_RANGE_M):
        return None
    az = math.atan2(pos_body[1], pos_body[0])
    el = math.atan2(pos_body[2], pos_body[0])
    o2, _ = cv2.projectPoints(np.zeros((1, 3)), rvec, tvec, K, _dist())
    o2 = o2.reshape(2)
    center_px = (float(o2[0]), float(o2[1]))
    R, _ = cv2.Rodrigues(rvec)
    n_ocv = R @ np.array([0.0, 0.0, 1.0])
    normal_cam = np.array([n_ocv[2], n_ocv[0], n_ocv[1]])
    normal_body = _camera_to_body(normal_cam, camera_tilt_rad)
    spread = _p8_spread_ratio(imgp[used])
    range_trusted = (valid_npts >= _P8_TRUST_MIN_NPTS
                     and reproj <= max_reproj_err_px
                     and spread >= _P8_TRUST_MIN_SPREAD)
    n_inner_used = valid_npts - len(used_outer)
    return {"center_px": center_px, "range_m": range_m, "pos_body": pos_body,
            "az": az, "el": el,
            "normal_body": (normal_body if range_trusted else None),
            "reproj_err": reproj, "npts": valid_npts, "valid_npts": valid_npts,
            "visible_side": _p8_side_label(used_outer, n_inner_used),
            "solve_kind": ("pnp3" if valid_npts == 3 else "pnp"),
            "range_trusted": range_trusted}


# DET8 mixed-square subset support. The 8
# concentric corners are ONE coplanar model, so ANY n>=4 in general position is
# IPPE-valid -- including MIXED subsets (e.g. 2 outer + 2 inner of the same
# side), the archetypal close-range one-side-in-frame trapezoid the per-square
# extractors miss. To form them we need the INNER opening's corners even when the
# hole is border-clipped (the all-or-none `_inner_opening_corners` returns None
# there), plus a DEGENERACY GUARD: the same-diagonal corners (outerTL, innerTL,
# innerBR, outerBR) are exactly COLLINEAR through the gate centre, so a subset
# containing any 3 of them is rank-deficient for the planar homography and must
# be rejected by a NUMERIC collinearity test, not by enumeration assumptions.
_DET8_COLLINEAR_MIN = 0.02     # min normalised triangle area (2 * area / scale^2)
#                                below which 3 points count as collinear. A pure
#                                numeric tolerance, not a track constant.
_DET8_SOLVE_MIN_SPREAD = 0.06  # hard 2D-conditioning floor for even attempting a
#                                pose (below this the subset is a near-line ->
#                                IPPE is numerically unstable; defer). Trust needs
#                                the higher _P8_TRUST_MIN_SPREAD on top of this.


def _det8_label_corners(contour, w_img, h_img, margin=_P8_BORDER_MARGIN_PX):
    """Label a fitted 4-corner quad REAL vs frame-edge ARTIFACT, preserving
    TL/TR/BR/BL model correspondence. Shared by the outer ring AND the inner
    opening (both are quads of the concentric model). Returns [(idx,(u,v))] for
    the in-frame (REAL) corners only. Same frame-edge + adjacency logic as
    `_p8_valid_outer`, factored so the inner opening can be labeled the same way
    when its hole is border-clipped."""
    if contour is None:
        return []
    oc = quad_corners_from_contour(contour)
    if oc is None:
        return []
    oc = np.asarray(oc, dtype=np.float64).reshape(4, 2)
    cpts = np.asarray(contour, dtype=np.float64).reshape(-1, 2)

    def _on_border(p):
        return (p[0] <= margin or p[1] <= margin
                or p[0] >= w_img - 1 - margin or p[1] >= h_img - 1 - margin)

    valid = []
    for i in range(4):
        c = oc[i]
        if _on_border(c):
            continue
        if len(cpts):
            d = np.linalg.norm(cpts - c, axis=1)
            near = cpts[d <= _P8_ADJ_RADIUS_PX]
            if len(near) >= 4 and np.mean([_on_border(p) for p in near]) \
                    > _P8_ADJ_BORDER_FRAC:
                continue
        valid.append((i, (float(c[0]), float(c[1]))))
    return valid


def _det8_partial_inner(img_bgr, bbox_xyxy, w_img, h_img, pad_frac=0.15,
                        min_area=_MIN_AREA_FOR_QUAD):
    """Labeled IN-FRAME corners of the inner opening, INCLUDING the case where
    the hole is clipped by the frame edge (unlike `_inner_opening_corners`, which
    returns None there). Returns [(inner_model_idx,(u,v))] for the real corners,
    so a one-side-in-frame view contributes its 2 inner corners to a mixed
    subset. The frame-edge corners of a clipped hole are dropped by the same
    labeling as the outer ring."""
    if img_bgr is None:
        return []
    x1, y1, x2, y2 = bbox_xyxy
    bw, bh = x2 - x1, y2 - y1
    px, py = bw * pad_frac, bh * pad_frac
    cx1 = max(0, int(x1 - px)); cy1 = max(0, int(y1 - py))
    cx2 = min(w_img, int(x2 + px)); cy2 = min(h_img, int(y2 + py))
    if cx2 <= cx1 or cy2 <= cy1:
        return []
    crop = img_bgr[cy1:cy2, cx1:cx2]
    mask = _red_gate_mask(crop)
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP,
                                           cv2.CHAIN_APPROX_NONE)
    if hierarchy is None:
        return []
    hierarchy = hierarchy[0]
    best, best_area = None, 0.0
    for i, hy in enumerate(hierarchy):
        if hy[3] == -1:            # top-level (outer border) -- want holes
            continue
        a = cv2.contourArea(contours[i])
        if a < min_area or a <= best_area:
            continue
        best, best_area = contours[i], a
    if best is None:
        return []
    full = best.astype(np.float32).reshape(-1, 2).copy()
    full[:, 0] += cx1
    full[:, 1] += cy1
    return _det8_label_corners(full.reshape(-1, 1, 2), w_img, h_img)


def _det8_edge_inner(img_bgr, det, w_img, h_img, valid_outer, mask=None):
    """DET8_EDGE: labeled INNER-opening corners read from the ring's INNER
    free-boundary on the EXTERNAL contour of a NON-ENCLOSED (C/L-shaped) clipped
    ring -- the case `_det8_partial_inner` misses because a one-side view does not
    ENCLOSE the opening (RETR_CCOMP finds no child/hole contour). Operator-endorsed
    prior art: `_nf_opening_center` already reads the opening's geometry off these
    same free edges; here we intersect adjacent perpendicular INNER edges for
    sub-pixel inner corners and label them by model index.

    Pipeline (all numeric on the actual pixels):
      1. Free-boundary straight segments of the clipped blob (`_nf_free_segments`),
         each carrying its open-side normal (points away from red).
      2. Estimate the gate CENTRE from the >=2 labeled outer corners (a diagonal
         outer pair's midpoint IS the centre; an adjacent pair -> edge midpoint
         pushed inward GATE_HALF along the interior normal, scale from the measured
         outer edge). Contour centroid orients the interior side.
      3. Classify each segment INNER iff its open normal points TOWARD that centre
         (the opening is interior); OUTER edges point away and are discarded.
      4. Inner CORNERS = intersections of two ~perpendicular inner segments whose
         near endpoints meet (a real ring corner), via `_line_intersect` on the
         segment lines -- sub-pixel, and recoverable even if blur rounded the
         vertex. A corner ON the frame border is an ARTIFACT (the FOV cut), dropped.
      5. LABEL each corner with the TL/TR/BR/BL model index of the NEAREST labeled
         outer corner (concentric squares put inner-X nearest outer-X, ~member-width
         away, vs a full edge-length to any other outer corner); require the corner
         to lie strictly INTERIOR to that outer anchor (closer to the centre) so a
         misclassified outer junction cannot masquerade as an inner corner. One
         corner per model index (closest wins).

    Returns [(inner_model_idx,(u,v))] for the REAL inner corners (0..2 for the
    typical one-side view), or [] when none recover / <2 outer corners. Never emits
    a corner at an already-present outer index's geometry -- inner and outer indices
    are distinct object points. Requires >=2 labeled outer corners."""
    if det is None or det.contour is None or img_bgr is None:
        return []
    if len(valid_outer) < 2:
        return []
    if mask is None:
        mask = _red_gate_mask(img_bgr)
    segs = _nf_free_segments(det.contour, mask, w_img, h_img)
    if len(segs) < 2:
        return []

    # (2) Gate-centre estimate from two labeled outer corners.
    (ia, pa), (ib, pb) = valid_outer[0], valid_outer[1]
    # prefer a diagonal pair anywhere in valid_outer (its midpoint is the exact
    # centre) over an adjacent pair (which needs the inward-normal construction).
    diag = None
    for m in range(len(valid_outer)):
        for k in range(m + 1, len(valid_outer)):
            if frozenset({valid_outer[m][0], valid_outer[k][0]}) in _P8_OUTER_DIAG_PAIRS:
                diag = (valid_outer[m], valid_outer[k])
                break
        if diag is not None:
            break
    if diag is not None:
        (ia, pa), (ib, pb) = diag
        center = 0.5 * (np.asarray(pa, float) + np.asarray(pb, float))
    else:
        pa = np.asarray(pa, float)
        pb = np.asarray(pb, float)
        edge_mid = 0.5 * (pa + pb)
        e = pb - pa
        L = float(np.linalg.norm(e))
        if L < 1e-6:
            return []
        scale = L / GATE_OUTER_SIZE_M                 # px per metre
        n_in = np.array([-e[1], e[0]]) / L
        cxc, cyc = _contour_centroid(det.contour)
        if float((np.array([cxc, cyc]) - edge_mid) @ n_in) < 0.0:
            n_in = -n_in
        center = edge_mid + n_in * (GATE_HALF_SIZE_M * scale)

    # (3) INNER segments: open normal points toward the gate centre.
    inner_segs = [s for s in segs
                  if float((center - s["mid"]) @ s["n_open"]) > 0.0]
    if len(inner_segs) < 2:
        return []

    # (4) Inner corners = intersections of near-perpendicular inner segments whose
    # facing endpoints meet.
    perp_cos = math.cos(_NF_CORNER_ANG_LO)            # ~cos 40deg = perpendicular-ish
    cands = []                                        # (corner_xy, min_endpoint_gap)
    for i in range(len(inner_segs)):
        for j in range(i + 1, len(inner_segs)):
            s1, s2 = inner_segs[i], inner_segs[j]
            if abs(float(s1["d"] @ s2["d"])) > perp_cos:
                continue                              # not perpendicular -> not a corner
            # nearest endpoints must meet at one physical corner
            gap = min(float(np.linalg.norm(p - q))
                      for p in (s1["a"], s1["b"]) for q in (s2["a"], s2["b"]))
            if gap > 0.5 * min(s1["L"], s2["L"]) + _NF_MIN_EDGE_PX:
                continue
            c = _line_intersect((s1["mid"], s1["d"]), (s2["mid"], s2["d"]))
            if c is None or not np.all(np.isfinite(c)):
                continue
            if _on_frame_border(c, w_img, h_img):     # frame-edge pseudo-corner = ARTIFACT
                continue
            # the intersection must sit near where the two segments actually meet
            near1 = min(float(np.linalg.norm(c - s1["a"])),
                        float(np.linalg.norm(c - s1["b"])))
            near2 = min(float(np.linalg.norm(c - s2["a"])),
                        float(np.linalg.norm(c - s2["b"])))
            if max(near1, near2) > 0.5 * max(s1["L"], s2["L"]) + _NF_MIN_EDGE_PX:
                continue
            cands.append((np.asarray(c, float), max(near1, near2)))
    if not cands:
        return []

    # (5) LABEL by nearest labeled outer corner; require strict interiority.
    outer_pts = {i: np.asarray(p, float) for i, p in valid_outer}
    d_center_outer = {i: float(np.linalg.norm(center - p))
                      for i, p in outer_pts.items()}
    best = {}                                          # idx -> (corner_xy, key)
    for c, _gap in cands:
        # nearest labeled outer corner
        idx = min(outer_pts, key=lambda i: float(np.linalg.norm(c - outer_pts[i])))
        # interiority: an inner corner is CLOSER to the centre than its outer anchor
        if float(np.linalg.norm(center - c)) >= d_center_outer[idx] - 1e-6:
            continue
        key = float(np.linalg.norm(c - outer_pts[idx]))
        if idx not in best or key < best[idx][1]:
            best[idx] = (c, key)
    return [(idx, (float(c[0]), float(c[1]))) for idx, (c, _k) in best.items()]


def _det8_collinear_free(pts):
    """True iff NO 3 of the given 2D points are (near-)collinear. Numeric test on
    the actual points (projection preserves collinearity, so this catches the
    same-diagonal inner+outer trap on the image just as on the model). Rejects a
    subset before it reaches IPPE with a rank-deficient point configuration."""
    p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    n = len(p)
    if n < 3:
        return True
    # characteristic scale^2 for normalising triangle area
    span = float(np.max(np.linalg.norm(p - p.mean(axis=0), axis=1)))
    scale2 = max(span * span, 1e-9)
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                area2 = abs((p[j, 0] - p[i, 0]) * (p[k, 1] - p[i, 1])
                            - (p[k, 0] - p[i, 0]) * (p[j, 1] - p[i, 1]))
                if area2 / scale2 < _DET8_COLLINEAR_MIN:
                    return False
    return True


def _det8_solve_subset(obj, imgp, K, prior_center=None, full_square=False):
    """Planar pose from a validated coplanar corner subset via IPPE
    (Collins & Bartoli 2014). SUPERSEDES `_p8_solve_subset`'s ITERATIVE/AP3P.

    n>=4 -> cv2.SOLVEPNP_IPPE (the GENERAL planar variant). IPPE returns the
    paper's TWO-FOLD planar ambiguity (Sec 2.1.3: unique only when the plane is
    fronto-parallel), as two poses ordered by reprojection error. We drop any
    behind-camera solution (tv_z<=0), pick the lowest-reprojection valid pose,
    tie-broken by the projected model origin nearest `prior_center` (the blob
    centroid), and report whether the two errors are near-equal (`ambiguous`, per
    _DET8_AMBIG_RATIO) so the caller can withhold range/normal trust.

    full_square=True (a complete single square of 4 corners) -> the 4-point
    specialisation cv2.SOLVEPNP_IPPE_SQUARE, so DET8 is the SAME algorithm the
    baseline unclipped pose path (estimate_pose_solvepnp) uses on a full square.

    n==3 -> cv2.SOLVEPNP_AP3P. This is NOT IPPE (IPPE requires n>=4) and is an
    explicitly-documented DEGENERATE fallback that is NEVER range-trusted; it
    only sharpens the bearing when a single square shows exactly 3 corners.

    Returns (rvec, tvec, reproj, used_mask, ambiguous) or None."""
    obj = np.asarray(obj, dtype=np.float64).reshape(-1, 3)
    imgp = np.asarray(imgp, dtype=np.float64).reshape(-1, 2)
    n = len(obj)
    if n < 3:
        return None
    pc = (np.asarray(prior_center, dtype=np.float64).reshape(2)
          if prior_center is not None else imgp.mean(axis=0))

    if n == 3:
        # DEGENERATE fallback (not IPPE): AP3P, disambiguated by tv_z>0 and the
        # projected origin nearest the prior. Never trusted downstream.
        try:
            retv, rvecs, tvecs = cv2.solveP3P(obj, imgp, K, _dist(),
                                              cv2.SOLVEPNP_AP3P)
        except cv2.error:
            return None
        if not retv or not len(rvecs):
            return None
        best, best_key = None, None
        for rv, tv in zip(rvecs, tvecs):
            tvf = np.asarray(tv, dtype=np.float64).reshape(3)
            if tvf[2] <= 0.0:
                continue
            o2, _ = cv2.projectPoints(np.zeros((1, 3)), rv, tv, K, _dist())
            d = float(np.linalg.norm(o2.reshape(2) - pc))
            if best_key is None or d < best_key:
                best_key, best = d, (rv, tv)
        if best is None:
            return None
        rv, tv = best
        proj, _ = cv2.projectPoints(obj, rv, tv, K, _dist())
        reproj = float(np.mean(np.linalg.norm(proj.reshape(-1, 2) - imgp,
                                              axis=1)))
        # 3-point -> always "ambiguous" for trust purposes (single under-
        # determined edge/corner triple).
        return rv, tv, reproj, np.ones(3, bool), True

    flag = cv2.SOLVEPNP_IPPE_SQUARE if (full_square and n == 4) \
        else cv2.SOLVEPNP_IPPE
    try:
        retval, rvecs, tvecs, errs = cv2.solvePnPGeneric(obj, imgp, K, _dist(),
                                                         flags=flag)
    except cv2.error:
        return None
    if not retval or not len(rvecs):
        return None
    # Collect the valid (in-front) solutions with their reprojection errors.
    sols = []
    for i in range(retval):
        tv = np.asarray(tvecs[i], dtype=np.float64).reshape(3)
        if tv[2] <= 0.0:
            continue
        e = float(np.ravel(errs[i])[0]) if errs is not None else float('nan')
        if not math.isfinite(e):
            proj, _ = cv2.projectPoints(obj, rvecs[i], tvecs[i], K, _dist())
            e = float(np.mean(np.linalg.norm(proj.reshape(-1, 2) - imgp,
                                             axis=1)))
        o2, _ = cv2.projectPoints(np.zeros((1, 3)), rvecs[i], tvecs[i], K, _dist())
        d = float(np.linalg.norm(o2.reshape(2) - pc))
        sols.append((e, d, rvecs[i], tvecs[i]))
    if not sols:
        return None
    # Primary key: reprojection error (the paper's disambiguation criterion);
    # secondary: agreement with the blob-centroid prior (breaks a near-tie).
    sols.sort(key=lambda s: (s[0], s[1]))
    e0 = sols[0][0]
    # Two-fold ambiguity (Sec 2.1.3): near-equal reprojection errors => the
    # configuration cannot be disambiguated from a single frame; withhold trust.
    e1 = sols[1][0] if len(sols) > 1 else float('inf')
    ambiguous = (e1 <= 1e-9) or (e0 > _DET8_AMBIG_RATIO * e1)
    rvec, tvec = sols[0][2], sols[0][3]
    return rvec, tvec, e0, np.ones(n, bool), ambiguous


def _det8_opening_center(img_bgr, det, fx=FX, fy=FY, cx=CX, cy=CY,
                         camera_tilt_rad=CAMERA_TILT,
                         max_reproj_err_px=_MAX_REPROJ_ERR_PX):
    """IPPE-grounded near-field opening center + pose from the VALIDATED subset
    of the 8 concentric-square corners -- INCLUDING MIXED-square subsets (the 8
    corners are one coplanar model, so any n>=4 in general position is IPPE-
    valid). The archetypal close-range view (one side of the ring in frame) gives
    2 outer + 2 inner corners of that side -- a solvable trapezoid the per-square
    extractors miss; `_det8_partial_inner` supplies the inner corners even when
    the opening is border-clipped. Pipeline: (1) label the in-frame outer + inner
    corners at their model indices; (2) DEGENERACY GUARD -- numerically drop
    points until no 3 are collinear (`_det8_collinear_free`), which excludes the
    same-diagonal inner+outer trap (outerTL,innerTL,innerBR,... are collinear
    through the gate centre); (3) IPPE (`_det8_solve_subset`, IPPE_SQUARE for a
    full single square). Range trust is CONDITIONING-SCALED and cross-scale-
    gated: it needs BOTH squares present (>=2 outer AND >=2 inner -> two known
    edge lengths pin depth), a well-conditioned 2D spread (`_p8_spread_ratio` --
    the homography-conditioning proxy; an ill-conditioned single-side trapezoid
    fails this and stays bearing-grade, i.e. its range gets ~infinite radial R,
    never a flat constant), low reproj, and an UNAMBIGUOUS IPPE disambiguation.
    Normal emitted only on a trusted fit. Same dict shape as `_p8_opening_center`,
    or None."""
    if det is None or det.contour is None:
        return None
    w_img = img_bgr.shape[1] if img_bgr is not None else IMG_W
    h_img = img_bgr.shape[0] if img_bgr is not None else IMG_H

    # (1) LABEL: in-frame outer corners + in-frame inner-opening corners (partial:
    # the one-side view contributes its 2 inner corners even with a clipped hole),
    # each at its TL/TR/BR/BL model index.
    valid_outer = _p8_valid_outer(det, w_img, h_img)
    valid_inner = _det8_partial_inner(img_bgr, det.bbox_xyxy, w_img, h_img) \
        if img_bgr is not None else []
    # DET8_EDGE (#21): when the hole-hierarchy extractor found NO inner corners
    # (a NON-ENCLOSED C/L-shaped ring has no child hole) but >=2 real outer corners
    # are present (trust is reachable), recover the inner-opening corners off the
    # ring's inner free-boundary. PURELY ADDITIVE to valid_inner and gated on the
    # flag -> byte-identical when DET8_EDGE is unset; cannot touch a frame the hole
    # path already served (only fires on len(valid_inner)==0).
    if DET8_EDGE and img_bgr is not None and not valid_inner \
            and len(valid_outer) >= 2:
        valid_inner = _det8_edge_inner(img_bgr, det, w_img, h_img, valid_outer)
    n_outer = len(valid_outer)
    n_inner = len(valid_inner)
    n_valid = n_outer + n_inner
    if n_valid == 0:
        return None

    # (2a) Too little geometry for an IPPE pose (IPPE needs n>=4). 2 outer corners
    # -> labeled bearing-only (never trusted); anything else <3 -> defer to nf.
    if n_valid < 3:
        if n_outer == 2 and n_inner == 0:
            return _p8_two_corner_center(valid_outer, det, fx, fy, cx, cy,
                                         camera_tilt_rad)
        return None

    # (2b) Assemble the labeled MIXED subset (tag each point outer/inner + index).
    objs, imgs, tags = [], [], []
    for i, pt in valid_outer:
        objs.append(_P8_OBJ_OUTER[i]); imgs.append(pt); tags.append(('o', i))
    for i, pt in valid_inner:
        objs.append(_P8_OBJ_INNER[i]); imgs.append(pt); tags.append(('i', i))

    obj = np.asarray(objs, dtype=np.float64).reshape(-1, 3)
    imgp = np.asarray(imgs, dtype=np.float64).reshape(-1, 2)
    # (2c) DEGENERACY GUARD. The concentric model INHERENTLY has collinear
    # quadruples (each diagonal: outerTL,innerTL,innerBR,outerBR), and that is
    # harmless for a well-spread n>=5 set (IPPE/DLT only need SOME 4 points in
    # general position). The genuine trap is the MINIMAL case: a 4-point subset
    # whose points are the diagonal-only set (any 3 collinear) is rank-deficient
    # for the planar homography. So: for n==4 require no-3-collinear
    # (`_det8_collinear_free`, numeric on the actual pixels -- catches the
    # same-diagonal inner+outer trap); for any n require the 2D spread to clear a
    # hard conditioning floor (a globally near-line set is IPPE-unstable). Both
    # are numeric tests on the real points, per the directive.
    if len(imgp) == 4 and not _det8_collinear_free(imgp):
        if n_outer == 2 and n_inner == 0:
            return _p8_two_corner_center(valid_outer, det, fx, fy, cx, cy,
                                         camera_tilt_rad)
        return None
    if _p8_spread_ratio(imgp) < _DET8_SOLVE_MIN_SPREAD:
        if n_outer == 2 and n_inner == 0:
            return _p8_two_corner_center(valid_outer, det, fx, fy, cx, cy,
                                         camera_tilt_rad)
        return None
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])
    prior = _contour_centroid(det.contour) if det.contour is not None else None
    n_o_kept = sum(1 for t in tags if t[0] == 'o')
    n_i_kept = len(tags) - n_o_kept
    # A full single square uses the IPPE_SQUARE specialisation (baseline algo).
    full_square = ((n_o_kept == 4 and n_i_kept == 0)
                   or (n_i_kept == 4 and n_o_kept == 0))
    sol = _det8_solve_subset(obj, imgp, K, prior_center=prior,
                             full_square=full_square)
    if sol is None:
        return None
    rvec, tvec, reproj, used, ambiguous = sol
    valid_npts = int(used.sum())
    used_outer = [tags[j][1] for j in range(len(tags))
                  if used[j] and tags[j][0] == 'o']
    n_inner_used = int(sum(1 for j in range(len(tags))
                           if used[j] and tags[j][0] == 'i'))
    tv = np.asarray(tvec, dtype=np.float64).reshape(3)
    if tv[2] <= 0.0:
        return None
    # OpenCV cam frame (x=right, y=down, z=fwd) -> module cam frame
    # (x=fwd, y=right, z=down) = (z, x, y); then camera->body tilt.
    pos_cam = np.array([tv[2], tv[0], tv[1]])
    # VIS_CAM_OFFSET_M lever arm (identity at the default); range/az/el below are
    # derived from pos_body, so they follow the correction automatically.
    pos_body = _camera_pos_to_body(pos_cam, camera_tilt_rad)
    range_m = float(np.linalg.norm(pos_body))
    if not (_NF_MIN_RANGE_M <= range_m <= 2.0 * _NF_MAX_RANGE_M):
        return None
    az = math.atan2(pos_body[1], pos_body[0])
    el = math.atan2(pos_body[2], pos_body[0])
    o2, _ = cv2.projectPoints(np.zeros((1, 3)), rvec, tvec, K, _dist())
    o2 = o2.reshape(2)
    center_px = (float(o2[0]), float(o2[1]))
    R, _ = cv2.Rodrigues(rvec)
    n_ocv = R @ np.array([0.0, 0.0, 1.0])
    # Resolve the planar normal-sign two-fold: point it toward the camera
    # (n. (-t) > 0). The consumer measures angle-to-+-axis, so this is a
    # convention pick, not a claim about front/back.
    if float(n_ocv @ (-tv)) < 0.0:
        n_ocv = -n_ocv
    normal_cam = np.array([n_ocv[2], n_ocv[0], n_ocv[1]])
    normal_body = _camera_to_body(normal_cam, camera_tilt_rad)
    spread = _p8_spread_ratio(imgp[used])
    # CONDITIONING-SCALED, CROSS-SCALE-GATED TRUST: both squares must contribute
    # an edge (>=2 outer AND >=2 inner -> the 2.72 m and 1.5 m scales are both
    # measured, so depth is observable even from a partial view), the 2D spread
    # must clear the conditioning bar (an ill-conditioned trapezoid fails here and
    # stays bearing-grade -> ~infinite radial R, the honest conditioning scaling),
    # reproj must be low, and the IPPE two-fold must be unambiguous.
    range_trusted = (n_o_kept >= 2 and n_i_kept >= 2
                     and len(used_outer) >= 2 and n_inner_used >= 2
                     and reproj <= max_reproj_err_px
                     and spread >= _P8_TRUST_MIN_SPREAD
                     and not ambiguous)
    # CONDITIONING-DERIVED range sigma (m) from the fit's reprojection covariance
    # -- the honest, per-corner-count range R (see _det8_range_sigma). Emitted
    # only on a trusted fit (an untrusted subset is bearing-only anyway).
    range_sigma_m = (_det8_range_sigma(obj, imgp, K, rvec, tvec, reproj)
                     if range_trusted else None)
    return {"center_px": center_px, "range_m": range_m, "pos_body": pos_body,
            "az": az, "el": el,
            "normal_body": (normal_body if range_trusted else None),
            "reproj_err": reproj, "npts": valid_npts, "valid_npts": valid_npts,
            "visible_side": _p8_side_label(used_outer, n_inner_used),
            "solve_kind": ("ippe3" if valid_npts == 3
                           else ("ippe_sq" if full_square else "ippe")),
            "range_trusted": range_trusted, "range_sigma_m": range_sigma_m}



# ============================================================ partial fit ====
# A clipped ring's opening from its edges (METHOD 6.6 item 3): inside ~4 m the outer
# square never fits in the 46 deg field, so the opening's members are fitted as lines
# and the known 1.5 m opening gives the range. Built for the gate hold (gate_hold.py,
# 106/106 fits at 4.56 m on run 0008's floor view) and moved here 2026-09-17 so the
# published stream carries a RANGED near fit instead of a bearing (map_fusion coasted
# through every passage). The geometry is pose-free; the hold path adds the roll/pitch
# vertical check on top.
PARTIAL_MIN_AREA_PX = 3000.0     # a ring blob counts from here (gate_hold's min_area_px)
PARTIAL_LINE_MIN_PX = 150.0      # at the native width; scaled by FRAME_SCALE
PARTIAL_LINE_INLIER_PX = 3.0
PARTIAL_REGION_MIN_FRAC = 0.02
DET_PUBLISH_PARTIAL = params.get('DET_PUBLISH_PARTIAL', derived=bool(CALIB_SOURCE))   # null = the calibration decides


def partial_lines(img_bgr, dets, min_area_px=PARTIAL_MIN_AREA_PX, line_min_px=PARTIAL_LINE_MIN_PX,
                  line_inlier_px=PARTIAL_LINE_INLIER_PX, region_min_frac=PARTIAL_REGION_MIN_FRAC):
    """({'L','R','T','B'} -> line fits on the opening region's boundary, or None; the
    region chosen as (how, size_px, n_candidates) or None).

    The opening region is a non-red connected component bounded by the NEAR
    RING's red: every red blob that touches the frame border and is at least
    a quarter of the largest, drawn from the detections' own contours and
    holes (no second segmentation) -- with neither horizontal member in frame
    the ring is two separate bands, one per member, so the largest blob alone
    would bound one side only. Which component: one the ring bounds on BOTH
    sides, i.e. touching neither the left nor the right frame border (the
    members have to be in frame for the fit anyway; the region OUTSIDE the
    ring always reaches a side border, and it is what run 0008 fitted as an
    "opening" on the members' outer edges), at least `region_min_frac` of the
    frame -- the one holding the principal point when it qualifies, else the
    largest. In flight the principal point is in the opening; on a pad 2.5 m
    out it is on the ring's bottom member and the opening is the component
    above, open to the top border. Red seen THROUGH the opening (the course's
    other gates) is whole and small and so does not bound the region, unless
    it merges with a member, where the robust fit tolerates the notch. The
    region's boundary pixels off the frame border are the ring's inner edges;
    each is classed by the local tangent (within 30 deg of vertical -> L/R by
    side of the region's centroid, of horizontal -> T/B) and fitted on the
    UNDISTORTED points: Huber, then the inliers within `line_inlier_px`
    refitted, kept when at least `line_min_px` long. Each fit is {'p0','v'
    (px, undistorted), 'rms', 'n', 'len'}."""
    import cv2
    h_img, w_img = img_bgr.shape[:2]
    a_max = max(float(d.area or 0.0) for d in dets)
    ring = [d for d in dets if d.clipped and float(d.area or 0.0) >= max(0.25 * a_max, min_area_px)]
    if not ring:
        return None, None
    blob = np.zeros((h_img, w_img), np.uint8)
    cv2.drawContours(blob, [d.contour for d in ring], -1, 1, thickness=cv2.FILLED)
    holes = [h for d in ring for h in (d.holes or ())]
    if holes:
        cv2.drawContours(blob, holes, -1, 0, thickness=cv2.FILLED)
    # the opening region: a non-blob component that reaches neither side border
    # (label 0 is the blob itself) and is big enough; the principal point's if
    # that qualifies, else the largest
    free = 1 - blob
    n_free, flab = cv2.connectedComponents(free, connectivity=4)
    sizes = np.bincount(flab.ravel(), minlength=n_free)
    side = set(np.unique(flab[:, 0]).tolist()) | set(np.unique(flab[:, -1]).tolist())
    cands = [k for k in range(1, n_free)
             if k not in side and sizes[k] >= region_min_frac * h_img * w_img]
    if not cands:
        return None, None
    cx, cy = int(round(CX)), int(round(CY))
    cx, cy = min(max(cx, 0), w_img - 1), min(max(cy, 0), h_img - 1)
    k_pp = int(flab[cy, cx])
    k = k_pp if k_pp in cands else max(cands, key=lambda i: sizes[i])
    region_info = ("principal" if k == k_pp else "largest", int(sizes[k]), len(cands))
    region = (flab == k).astype(np.uint8)
    contours, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None, region_info
    c = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(np.float64)
    if len(c) < 50:
        return None, region_info
    m = cv2.moments(region, binaryImage=True)
    if m["m00"] <= 0:
        return None, region_info
    gx, gy = m["m10"] / m["m00"], m["m01"] / m["m00"]
    # local tangent from the contour's neighbours (closed, so wrap)
    k = 8
    tang = np.roll(c, -k, axis=0) - np.roll(c, k, axis=0)
    ang = np.arctan2(tang[:, 1], tang[:, 0])            # image y down
    vert = np.abs(np.abs(np.sin(ang))) > math.cos(math.radians(30.0))
    horz = np.abs(np.cos(ang)) > math.cos(math.radians(30.0))
    border = 3.0
    inside = ((c[:, 0] > border) & (c[:, 0] < w_img - 1 - border)
              & (c[:, 1] > border) & (c[:, 1] < h_img - 1 - border))
    groups = {"L": inside & vert & (c[:, 0] < gx), "R": inside & vert & (c[:, 0] >= gx),
              "T": inside & horz & (c[:, 1] < gy), "B": inside & horz & (c[:, 1] >= gy)}
    out = {}
    for name, sel in groups.items():
        pts = c[sel]
        if len(pts) < 30:
            continue
        fit = fit_line_robust(undistort_px(pts), line_inlier_px)
        # the floor is set at the calibration's native width and follows the tap
        # (--gate-tap-width 960 halves every length: the pad's ~200 px members are 100)
        if fit is None or fit["len"] < line_min_px * float(FRAME_SCALE):
            continue
        out[name] = fit
    return (out or None), region_info


def fit_line_robust(pts, line_inlier_px=PARTIAL_LINE_INLIER_PX):
    """A robust line through (N,2) points: Huber, then the inliers within
    `line_inlier_px` refitted by least squares. None when fewer than 60 % stay."""
    import cv2
    p32 = pts.astype(np.float32).reshape(-1, 1, 2)
    vx, vy, x0, y0 = cv2.fitLine(p32, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
    v, p0 = np.array([vx, vy], float), np.array([x0, y0], float)
    dist = np.abs((pts - p0) @ np.array([-v[1], v[0]]))
    inl = dist < line_inlier_px
    if inl.sum() < max(30, 0.6 * len(pts)):
        return None
    vx, vy, x0, y0 = cv2.fitLine(p32[inl], cv2.DIST_L2, 0, 0.01, 0.01).ravel()
    v, p0 = np.array([vx, vy], float), np.array([x0, y0], float)
    dist = (pts[inl] - p0) @ np.array([-v[1], v[0]])
    along = (pts[inl] - p0) @ v
    return {"p0": p0, "v": v, "rms": float(np.sqrt(np.mean(dist * dist))), "n": int(inl.sum()),
            "len": float(along.max() - along.min()), "a0": float(along.min()), "a1": float(along.max())}


def plane_from_line(fit):
    """The unit normal, camera frame (fwd, right, down), of the plane through the
    optical centre containing the image line, pointing toward the principal
    point's ray (into the opening)."""
    p0, v = fit["p0"], fit["v"]
    pa, pb = p0, p0 + 100.0 * v

    def ray(p):
        return np.array([1.0, (p[0] - CX) / FX, (p[1] - CY) / FY])
    m = np.cross(ray(pa), ray(pb))
    m /= max(np.linalg.norm(m), 1e-12)
    if float(m @ np.array([1.0, 0.0, 0.0])) < 0.0:
        m = -m
    return m


def partial_solve(planes, dv, half):
    """The opening centre and the gate normal (camera frame) from the members'
    planes, a horizontal edge's plane and the vertical `dv`: the edge direction
    e = m_T x dv (image-right), the normal n = dv x e (toward the camera), and C
    from m_L.(C - h e) = 0, m_R.(C + h e) = 0, m_T.(C -/+ h dv) = 0 (top/bottom)."""
    mT = planes.get("T", planes.get("B"))
    e = np.cross(mT, dv)
    if np.linalg.norm(e) < 1e-6:
        return None, None
    e /= np.linalg.norm(e)
    if e[1] < 0.0:
        e = -e
    n = np.cross(dv, e)
    n /= max(np.linalg.norm(n), 1e-12)
    if n[0] > 0.0:
        n = -n
    A = [planes["L"], planes["R"]]
    b = [half * float(planes["L"] @ e), -half * float(planes["R"] @ e)]
    if "T" in planes:
        A.append(planes["T"])
        b.append(half * float(planes["T"] @ dv))
    if "B" in planes:
        A.append(planes["B"])
        b.append(-half * float(planes["B"] @ dv))
    A, b = np.array(A), np.array(b)
    C, _res, rank, _sv = np.linalg.lstsq(A, b, rcond=None)
    if rank < 3 or C[0] <= 0.0:
        return None, None
    return C, n


def partial_geometry(planes):
    """The members' vanishing direction (the world vertical as the camera sees it)
    from the L and R planes, unit, downward; None when they are parallel."""
    dv = np.cross(planes["L"], planes["R"])
    if np.linalg.norm(dv) < 1e-6:
        return None
    dv /= np.linalg.norm(dv)
    return -dv if dv[2] < 0.0 else dv


def partial_edge_overrun(lines):
    """DET_V3_PARTIAL_EDGE_ENDS: how far the horizontal edges (T, B) of a partial fit's lines run PAST its members
    (L, R), as a fraction of the members' span: for each edge, its inlier points' two ends along the line (a0, a1),
    the left end's shortfall of the L line and the right end's excess over the R line at those rows, over
    x_R - x_L at the left end's row (floored at 1 px); the larger over both edges. Negative when every edge ends
    inside the members, as the opening's own edges do.

    WHY. The opening region is bounded by the near ring's red, and red seen THROUGH the opening that merges with
    a member bounds it too: a gate behind, its outer edge vertical like a member's, then wins the R (or L) fit, the
    opening's own bottom edge runs on past it to the real member, and the solve reads the narrowed span as range
    (the rendered line at full pace, gate 6 at 4.5 m with gate 5 in its opening: 7.9-8.9 m, 6.5-7.1 m levelled,
    the edge 41-60 % of the span past R). On 0185's 690 published partial fits the most is 3.1 % (9.8 px)."""
    L, R = lines["L"], lines["R"]

    def x_at(f, y):
        return f["p0"][0] + (y - f["p0"][1]) * f["v"][0] / (f["v"][1] if abs(f["v"][1]) > 1e-6 else 1e-6)
    worst = -math.inf
    for k in ("T", "B"):
        f = lines.get(k)
        if f is None:
            continue
        xa, ya = f["p0"][0] + f["a0"] * f["v"][0], f["p0"][1] + f["a0"] * f["v"][1]
        xb, yb = f["p0"][0] + f["a1"] * f["v"][0], f["p0"][1] + f["a1"] * f["v"][1]
        if xb < xa:
            xa, ya, xb, yb = xb, yb, xa, ya
        span = max(x_at(R, ya) - x_at(L, ya), 1.0)
        worst = max(worst, max(x_at(L, ya) - xa, xb - x_at(R, yb)) / span)
    return worst


def partial_vertical(planes, upright=None):
    """The world vertical the partial fit solves with, in this module's camera frame (fwd, right, down),
    unit, downward; None when there is none.

    Flown (and with DET_V3_PARTIAL_UPRIGHT off, or no upright: --gate-upright body): the members'
    vanishing direction, partial_geometry. DET_V3_PARTIAL_UPRIGHT with a frame's Upright (--gate-upright
    level): the world's down at the frame's capture, from the attitude the frame carries (Upright.down_cv,
    OpenCV right/down/fwd -> fwd/right/down).

    WHY. The vanishing direction is L x R, two planes through the camera that are nearly one plane when
    the members are short and the opening is narrow in angle: at 6-10 m a member line's orientation
    error of a fraction of a degree turns the vertical by 2-8 deg and the range by 15-20 %
    (diagnostics/2026-10-14_rendered_racing_line_detectors: gate 7 lap 2 at full pace, 9.73 m for a
    truth of 8.04 m at 0.33 px of line fit). 0185 has it too: against v2's fit of the same ring the
    vanishing solve reads +8 % at 7-10 m and +58 % past 10 m, the attitude's +3 % and +13 %, with the
    pad-measured mount tilt; inside 5 m the two agree to 0.1 %. The attitude's own error (the FC's
    level) does not grow with range."""
    if V3_PARTIAL_UPRIGHT and upright is not None:
        c = upright.down_cv
        dv = np.array([c[2], c[0], c[1]], dtype=float)
        n = np.linalg.norm(dv)
        if n < 1e-6:
            return None
        dv /= n
        return -dv if dv[2] < 0.0 else dv
    return partial_geometry(planes)


def partial_range_of(lines, upright=None):
    """The range (m) the partial fit publishes for these fitted lines: observe_partial's solve (plane_from_line,
    partial_vertical, partial_solve, the camera-to-body move) and nothing else; None when it has no solution."""
    planes = {k: plane_from_line(v) for k, v in lines.items()}
    dv = partial_vertical(planes, upright)
    if dv is None:
        return None
    pos_cam, _n = partial_solve(planes, dv, GATE_INNER_HALF_M)
    if pos_cam is None:
        return None
    return float(np.linalg.norm(_camera_pos_to_body(pos_cam)))


def _line_moved(f, d_theta, d_perp):
    """The fitted line `f` turned by d_theta (rad) about its centroid p0 and shifted d_perp (px) along its normal."""
    c, s = math.cos(d_theta), math.sin(d_theta)
    vx, vy = float(f["v"][0]), float(f["v"][1])
    return {"p0": np.array([float(f["p0"][0]) - d_perp * vy, float(f["p0"][1]) + d_perp * vx]),
            "v": np.array([c * vx - s * vy, s * vx + c * vy])}


PARTIAL_RANGE_DRAWS = 16        # the sigma-point set below: the rows of a 16 x 16 Walsh-Hadamard matrix


def partial_range_sigma(lines, upright=None, end_px=None, frame_scale=None):
    """DET_V3_PARTIAL_RANGE_CONDITIONING: (range, sigma) in m of the partial fit's range, from the fitted lines' own
    uncertainty carried through the solve; (None, None) when the fit has no solution.

    A PURE FUNCTION of the fitted lines (partial_lines' dicts: p0, v, len), the upright (None: the members'
    vanishing direction is the vertical) and the two numbers below -- it touches no observation, no map and no
    state, so a consumer that wants a fix's covariance (the fusion) can call it on any partial fit's lines.

    THE LINE MODEL. A fitted line is uncertain by e = `end_px` (1 sigma, px at the calibration's native width,
    scaled by `frame_scale`, FRAME_SCALE by default, to the working width) at each of its two ends, independently. About its centroid that is
    an orientation error sigma_theta = sqrt(2) e / len (rad) and an offset error sigma_d = e / sqrt(2) (px, along
    its normal); the four lines' eight errors are independent.

    THE PROPAGATION. 16 sigma points: draw i moves error k by +sigma_k or -sigma_k, the sign being
    (-1)^popcount(i & (k + 1)) -- the rows of a Walsh-Hadamard matrix, so the eight columns are orthogonal and
    every error is moved at once. The solve is run on each draw and sigma is the root mean square of
    (range_i - range_0). For a linear solve that is exactly sqrt(sum (J_k sigma_k)^2), the first-order
    propagation; because every error moves together, it also sees the solve's nonlinearity, which a one-error-at-a-time
    Jacobian at one sigma misses (the solve has cliffs, the vertical is L x R and the edge direction T x vertical,
    each a cross product of nearly parallel vectors). No random numbers: the same draws in the C++
    (frame_v2.cpp) and on every run. The solve is the one observe_partial runs, so the vertical comes from
    whichever source the flight uses (partial_vertical: the members' vanishing direction, or the attitude's under
    DET_V3_PARTIAL_UPRIGHT). A draw with no solution gives sigma = inf.

    WHY. The vertical the flown fit derives is L x R, two planes through the camera that are nearly one plane:
    a sub-degree line error is a 1-8 degree vertical error and 5-18 % of range per degree at 5-6 m
    (diagnostics/2026-10-16_sim_against_0185_at_pq1_settings, section 13)."""
    e = (V3_PARTIAL_RANGE_LINE_END_PX if end_px is None else float(end_px)) * float(FRAME_SCALE if frame_scale is None else frame_scale)
    r0 = partial_range_of(lines, upright)
    if r0 is None:
        return None, None
    errs = []
    for name in "LRTB":
        f = lines.get(name)
        if f is None:
            continue
        errs.append((name, 0, math.sqrt(2.0) * e / max(float(f["len"]), 1.0)))      # orientation, rad
        errs.append((name, 1, e / math.sqrt(2.0)))                                  # offset, px
    var = 0.0
    for i in range(PARTIAL_RANGE_DRAWS):
        move = {name: [0.0, 0.0] for name in lines}
        for k, (name, kind, sd) in enumerate(errs):
            move[name][kind] += -sd if bin(i & (k + 1)).count("1") & 1 else sd
        drawn = {name: _line_moved(f, move[name][0], move[name][1]) for name, f in lines.items()}
        r = partial_range_of(drawn, upright)
        if r is None:
            return r0, math.inf
        var += (r - r0) * (r - r0)
    return r0, math.sqrt(var / PARTIAL_RANGE_DRAWS)


def partial_condition_demote(o, lines, upright=None):
    """DET_V3_PARTIAL_RANGE_CONDITIONING: demote the partial fit `o` (made from `lines`) to bearing-only when its
    predicted range sigma passes DET_V3_PARTIAL_RANGE_SIGMA_MAX of its range -- range_trusted and reliable cleared,
    the gate normal dropped, the reason in localize_reason, as the far bound and the stacked-pair rule do. The
    bearing, the centre and the range itself stay on the observation. True when it demoted."""
    r0, sigma = partial_range_sigma(lines, upright)
    if sigma is None:
        return False
    o.partial_range_sigma_m = sigma
    if not r0 > 0.0 or sigma <= V3_PARTIAL_RANGE_SIGMA_MAX * r0:
        return False
    o.range_trusted = False
    o.reliable = False
    o.normal_body_xyz = None
    o.localize_reason = 'partial range sigma %.0f%% >%.0f%%' % (100.0 * sigma / r0, 100.0 * V3_PARTIAL_RANGE_SIGMA_MAX)
    return True


def subset_centre(uv8, present):
    """DET_V3_SUBSET_CENTRE: the gate's centre in the image from an INCOMPLETE set of its eight corners
    (uv8 rows 0-3 the opening's TL, TR, BR, BL, 4-7 the outer border's): the least-squares map of the gate's
    own square corners onto the present ones, evaluated at the square's centre. AFFINE (the two axes scaled
    apart: a gate turned about its upright shrinks across, not up) when three or more present corners are not
    on one line of the model; else the SIMILARITY (one scale, a rotation, a shift), all two corners can fix.
    None with fewer than two corners.

    WHY. A pose-less v2 sighting's bearing is its centre, and the centre was the MEAN of the present
    corners -- the opening centre only when the corners are a whole square. A gate clipped by the frame
    keeps the corners on one side, and their mean is that side's midpoint: on the rendered hover the far
    gate cut by the picture's bottom edge kept its two top corners every frame and was fused 2.9 deg high
    (half the gate's angular height at 29 m); 0185 publishes 97 such sightings that the map accepted
    (a right-clipped gate 3 at 22-29 m on its left edge alone). A similarity has no foreshortening, so a
    gate turned by theta is placed off by (1 - cos theta) of its half-width -- 13 % at 30 deg, against
    100 % for the mean; from two corners on a horizontal edge it is short by (1 - cos theta) of the gate's
    half-height (the hover's gate 3, seen 65 deg off its axis: 7.6 px left of 23.7). With three corners the
    affine map sees the foreshortening. Against the labels' own centres (the rendered sets, 0185, 0019, 0044,
    0077, 0138): the mean is off by a median 39-151 px on these rows, the similarity 8-25 px, affine-or-similarity
    4-23 px, better than the mean on 1167 of 1178 rows.

    Plain float arithmetic in a fixed order (publish_v2.cpp subset_centre does the same sums)."""
    hi, ho = float(GATE_INNER_HALF_M), 0.5 * float(GATE_OUTER_SIZE_M)
    sq = ((-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0))
    pts = []
    for i in range(8):
        if present[i]:
            h = hi if i < 4 else ho
            pts.append((sq[i % 4][0] * h, sq[i % 4][1] * h, float(uv8[i][0]), float(uv8[i][1])))
    if len(pts) < 2:
        return None
    n = float(len(pts))
    mx = my = px = py = 0.0
    for a, b, u, v in pts:
        mx += a
        my += b
        px += u
        py += v
    mx, my, px, py = mx / n, my / n, px / n, py / n
    sxx = syy = sxy = sux = suy = svx = svy = 0.0
    for a, b, u, v in pts:
        a0, b0, u0, v0 = a - mx, b - my, u - px, v - py
        sxx += a0 * a0
        syy += b0 * b0
        sxy += a0 * b0
        sux += u0 * a0
        suy += u0 * b0
        svx += v0 * a0
        svy += v0 * b0
    ss = sxx + syy
    if ss <= 0.0:
        return None
    det = sxx * syy - sxy * sxy
    if len(pts) >= 3 and det > 1e-9 * ss * ss:
        # affine: p - p_mean = A (m - m_mean), A = (P0^T M0)(M0^T M0)^-1; the centre is A(0 - m_mean) + p_mean
        a11, a12 = (syy * sux - sxy * suy) / det, (sxx * suy - sxy * sux) / det
        a21, a22 = (syy * svx - sxy * svy) / det, (sxx * svy - sxy * svx) / det
        return (px - (a11 * mx + a12 * my), py - (a21 * mx + a22 * my))
    # similarity: p = [[ka, -kb], [kb, ka]] m + t; at the means t = p_mean - R m_mean, the model origin's image
    ka, kb = (sux + svy) / ss, (svx - suy) / ss
    return (px - (ka * mx - kb * my), py - (kb * mx + ka * my))


def _loose_fit_yield(v2_pub, first):
    """DET_V3_LOOSE_FIT_YIELDS: the classical rows of `first` that yield their blob to v2, removed.

    A classical row yields when it is a range-trusted CORNER fit (not the partial fit, whose
    `reproj_error_px` is a line-fit rms) whose reprojection error is past DET_V3_LOOSE_FIT_PX, and a
    published, range-trusted, pose-trusted FLOWN v2 sighting (not a V3 segmentation's, not x-ray)
    overlaps it by more than MERGE_IOU. The row is REMOVED, not demoted: v2's sighting of the same blob
    is then published by _merge_v2_into's "a blob the classical stage never saw" branch, so the blob
    still has one ranged sighting, the tighter one. A demoted twin would be a second bearing on the
    blob for map_fusion's joint assignment, carrying nothing v2's does not.

    WHY. The classical cascade fits ONE quad to a red blob; when a far gate stands behind a near one
    the blob merges them and the quad takes corners from both (rendered 0.85 pace f540: gate 6's three
    corners and gate 10's right one, 16.8 m at 6.5 px for a gate at 15.1 m, which the map then took for
    gate 10 at 27 m). v2 segments the same pixels into the two gates and fits the near one at 1.7 px.
    The V1pV2 merge drops v2's fit whenever the classical row is range-trusted. The bar is v2's own
    trust bar on its MAX residual (gate_corners_v2.CornerConfig.trusted_reproj_px, 4.0: "past 4 px the
    errors are metres"); the classical number is a MEAN residual, so a row past it is a fit v2 would
    refuse. Measured over the 61 flights in tools/learned/data/v1pv2: 2227 rows qualify; on the 259 a
    label ranges, the classical fit is 0.48 m off the label's range (median, p90 0.86) and v2's 0.12 m
    (p90 0.15), v2 the closer on 233. On 0185 f3165-3178 a near gate merged with gate 8 behind it read
    9.0 m at 7.3-7.7 px; v2 and the label read 10.0 m."""
    drop = set()
    for o in v2_pub:
        if not (getattr(o, 'range_trusted', False) and getattr(o, 'pose_trusted', False)):
            continue
        if _v3_chroma(o) or _v3_union(o) or _v3_cref(o) or getattr(o, 'bbox_used', None) is None:
            continue
        for i, p in enumerate(first):
            if i in drop or _is_v2_observation(p) or not getattr(p, 'range_trusted', False):
                continue
            if str(getattr(p, 'method', '') or '').endswith('+partial'):
                continue
            rp = getattr(p, 'reproj_error_px', None)
            if rp is None or not float(rp) > V3_LOOSE_FIT_PX:
                continue
            if _bbox_iou(o.bbox_used, p.bbox_used) > MERGE_IOU:
                drop.add(i)
    if not drop:
        return first
    return [p for i, p in enumerate(first) if i not in drop]


# ====================================================== DET_CORNERS_V2 ======
# Mapping helpers for the corner-centric path (see the DET_CORNERS_V2 block at
# the top of the module). Everything here is dead code with the flag off.

def _cv_cam_to_module_cam(v_opencv):
    """OpenCV camera frame (X=right, Y=down, Z=forward/optical axis) -> THIS
    module's camera frame (X=fwd, Y=right, Z=down).

    The same remap as `estimate_pose_solvepnp`'s nested `_to_module_cam_frame`:
    (right,down,fwd) -> (fwd,right,down) = (Z,X,Y). `gate_corners_v2` solves
    with cv2.solvePnP and so returns tvec/normal_cam in the OpenCV convention,
    exactly like solvePnPGeneric there, so a v2 pose has to come through here
    before `_camera_pos_to_body` / `_camera_to_body`."""
    v = np.asarray(v_opencv, dtype=float).reshape(3)
    return np.array([v[2], v[0], v[1]])


def _v2_judge(gcs, img_bgr=None, K=None):
    """gate_verdict_v2.judge_all over one frame's GateCorners, as
    [(label, score, first_reason), ...].

    Imported LAZILY: that module is the gate/not-gate scorer and may not be
    installed. With no judge every detection is a 'gate' with a NaN score --
    i.e. the corner path publishes on its own evidence and the verdict is
    purely additive when it arrives.

    The FIRST reason comes along because it is the head of the rule that fired,
    and DET_V2_FAR_BEARING needs to tell 'no_evidence' (nothing was measured)
    from a positive complaint about the blob. Absent judge -> None."""
    if not gcs:
        return []
    none3 = [('gate', float('nan'), None)] * len(gcs)
    try:
        import gate_verdict_v2 as _gv
    except ImportError:
        return none3
    try:
        verdicts = _gv.judge_all(gcs, img_bgr=img_bgr, K=K)
    except Exception:   # noqa: BLE001 -- QA must never take the corners down
        return none3
    out = []
    for i in range(len(gcs)):
        v = verdicts[i] if verdicts is not None and i < len(verdicts) else None
        if v is None:
            out.append(('gate', float('nan'), None))
        else:
            rs = getattr(v, 'reasons', None) or ()
            out.append((str(getattr(v, 'label', 'gate')),
                        float(getattr(v, 'score', float('nan'))),
                        str(rs[0]) if len(rs) else None))
    return out


# --------------------------------------------------------------------------
# DET_RS_CORRECT: the rolling-shutter correction of the frame's sightings
# (flight_client/rolling_shutter.py has the model; docs/architecture/vision.md "Rolling shutter")
# --------------------------------------------------------------------------
def rs_enabled():
    """The switch, read live (a run yaml or --param sets it per run)."""
    return bool(params.get('DET_RS_CORRECT', live=True))


def _rs_native():
    """The C++ kernels when the v2 C++ is the detector in force (gate_v2_native installed, the same
    test _v2_detect makes), else None: the Python reference runs."""
    import gate_corners_v2 as _gc2
    if getattr(_gc2.detect_gates_v2, "__module__", "") != "gate_v2_native":
        return None
    try:
        import _gate_v2_native as n
    except ImportError:
        return None
    return n if hasattr(n, 'rs_pose_delta') else None


# The methods whose observation carries v2's GateCorners and pose: v2's own, and the learned mode's
# (gate_net.LearnedStage tags its sightings 'v2+pnp...' -> 'v2+net+pnp...' after the publish chain).
_RS_POSED_PREFIXES = ('v2+pnp', 'v2+net+pnp')


def _rs_pose_of(o, K, dist):
    """(obj, uv, rvec, tvec) the observation's pose was fitted on, or None for a sighting without
    corners. v2 (and every arm built on its GateCorners): the subset the fit used, its own pose.
    v1: its 4 corners on the outer (or, '+inner-solvepnp', the inner) square, seeded with the IPPE
    twin whose normal is the observation's (a v1 observation does not keep its pose).
    The learned mode's sightings are v2's GateCorners and pose under the tag 'v2+net+pnp...'
    (gate_net.NET_METHOD): the same posed correction, not the single-point one."""
    import gate_corners_v2 as g2
    method = str(getattr(o, 'method', '') or '')
    g = getattr(o, '_v2_gc', None)
    if g is not None and getattr(g, 'pose', None) is not None and method.startswith(_RS_POSED_PREFIXES):
        pose = g.pose
        used = np.asarray(pose.used_mask, bool).reshape(8)
        cfg = g2.CornerConfig()
        obj = g2._obj_gate8(cfg.inner_m, cfg.outer_m)[used]
        uv = np.asarray(g.uv8, np.float64).reshape(8, 2)[used]
        if obj.shape[0] < 4 or not np.all(np.isfinite(uv)):
            return None
        return obj, uv, np.asarray(pose.rvec, np.float64).reshape(3), np.asarray(pose.tvec, np.float64).reshape(3)
    corners = getattr(o, 'corners_px', None)
    if corners is None or not method.endswith('+solvepnp') or '+pnp8' in method:
        return None
    size = GATE_INNER_SIZE_M if '+inner-solvepnp' in method else GATE_OUTER_SIZE_M
    uv = np.asarray(corners, np.float64).reshape(4, 2)
    if not np.all(np.isfinite(uv)):
        return None
    sols = g2._solve_square(uv, size, K, dist)
    if not sols:
        return None
    nb = getattr(o, 'normal_body_xyz', None)
    best = sols[0]
    if nb is not None and len(sols) > 1:
        import rolling_shutter as _rsm
        n_cv = np.asarray(_rsm.body_to_cv(nb, CAMERA_TILT))
        best = max(sols, key=lambda s: float(np.dot(np.asarray(s.normal_cam, float).reshape(3), n_cv)))
    return (g2._obj_square(size), uv, np.asarray(best.rvec, np.float64).reshape(3),
            np.asarray(best.tvec, np.float64).reshape(3))


def rs_correct_observations(obs, motion, img_shape):
    """Every observation of one frame moved to the frame's capture time (rolling_shutter.py): a
    posed one by the delta of its pose re-solved on corrected corners, the rest as one point at the
    row of its centre. Changes pos_body_xyz, normal_body_xyz, range_m (and range_sigma_m in
    proportion), bearing_az/el_rad; nothing else -- what is published or trusted was decided before.
    Returns the number of observations moved. A failure leaves that observation as it was."""
    import gate_corners_v2 as g2
    import rolling_shutter as rsm
    hint = rsm.MotionHint.from_tuple(motion)
    if hint is None or not obs:
        return 0
    h, w = int(img_shape[0]), int(img_shape[1])
    K = np.asarray(CAMERA_MATRIX, np.float64)
    dist = _dist()
    cam = g2._Cam(K, dist, w, h)
    lever = CAM_OFFSET_BODY if _CAM_OFFSET_ACTIVE else np.zeros(3)
    w_cv, v_cv = rsm.camera_motion(hint, CAMERA_TILT, lever)
    w_cv, v_cv = np.asarray(w_cv, np.float64), np.asarray(v_cv, np.float64)
    readout = float(params.get('DET_RS_READOUT_MS', live=True)) * 1e-3
    nat = _rs_native()
    dist_arg = None if cam.dist is None else np.asarray(cam.dist, np.float64).reshape(-1)
    moved = 0
    for o in obs:
        try:
            pb = getattr(o, 'pos_body_xyz', None)
            if pb is None or not np.all(np.isfinite(np.asarray(pb, float))):
                continue
            p_cv = np.asarray(rsm.body_to_cv(np.asarray(pb, float) - lever, CAMERA_TILT))
            nb = getattr(o, 'normal_body_xyz', None)
            n_cv = None if nb is None else np.asarray(rsm.body_to_cv(nb, CAMERA_TILT))
            posed = _rs_pose_of(o, K, dist)
            if posed is not None:
                obj, uv, rv, tv = posed
                if nat is not None:
                    Rd, td = nat.rs_pose_delta(obj, uv, rv, tv, K, dist_arg, w, h, w_cv, v_cv, readout, 2)
                else:
                    Rd, td = rsm.pose_delta(obj, uv, rv, tv, cam, w_cv, v_cv, readout)
                q = rsm.apply_rigid(Rd, td, p_cv)
                n_new = None if n_cv is None else rsm.apply_rigid(Rd, None, n_cv)
                VIS_OBSERVE_STATS['rs_pose'] = VIS_OBSERVE_STATS.get('rs_pose', 0) + 1
            else:
                c = getattr(o, 'center_px', None)
                c = None if c is None else np.asarray(c, np.float64).reshape(2)
                if nat is not None:
                    dR, q = nat.rs_point(p_cv, c, K, dist_arg, w, h, w_cv, v_cv, readout)
                else:
                    dR, q = rsm.point_motion(p_cv, c, cam, w_cv, v_cv, readout)
                n_new = None if n_cv is None else rsm.apply_rigid(dR, None, n_cv)
                VIS_OBSERVE_STATS['rs_point'] = VIS_OBSERVE_STATS.get('rs_point', 0) + 1
            q_mod = _cv_cam_to_module_cam(q)
            pos_body = _camera_pos_to_body(q_mod)
            r_old = getattr(o, 'range_m', None)
            if posed is not None:
                r_new = float(np.linalg.norm(pos_body))
                o.bearing_az_rad = math.atan2(pos_body[1], pos_body[0])
                o.bearing_el_rad = math.atan2(pos_body[2], pos_body[0])
            else:
                r_new = float(np.linalg.norm(q_mod))
                o.bearing_az_rad = math.atan2(q_mod[1], q_mod[0])
                o.bearing_el_rad = math.atan2(q_mod[2], q_mod[0])
            o.pos_body_xyz = pos_body
            if n_new is not None:
                o.normal_body_xyz = _camera_to_body(_cv_cam_to_module_cam(n_new))
            if r_old is not None and r_old == r_old and r_old > 0.0:
                if getattr(o, 'range_sigma_m', None) is not None:
                    o.range_sigma_m = float(o.range_sigma_m) * (r_new / float(r_old))
                o.range_m = r_new
            moved += 1
        except Exception:                    # noqa: BLE001  a failed correction leaves the sighting as it was
            VIS_OBSERVE_STATS['rs_error'] = VIS_OBSERVE_STATS.get('rs_error', 0) + 1
    return moved


# make_net_publisher's guard: the publisher instance must not build a LearnedStage of its own.
_NET_PUBLISHER_BUILD = [False]


def make_net_publisher(det):
    """A detector of det's own class and thresholds for the learned mode's publish chain: its
    _v2_published (verdict, localize filter, publish gate, cap -- in C++ under --native-det) runs
    on the net's GateCorners, with localize-filter tracks of its own so the fallback's v2 half and
    the net never share a 3-of-10 persistence window."""
    _NET_PUBLISHER_BUILD[0] = True
    try:
        sub = type(det)(backend=det.backend, refine=det.refine, max_area_frac=det.max_area_frac,
                        detect_marker=det.detect_marker, min_gate_area=det.min_gate_area,
                        min_gate_dim=det.min_gate_dim, max_gate_aspect=det.max_gate_aspect,
                        max_range_m=det.max_range_m, max_reproj_err_px=det.max_reproj_err_px,
                        reliable_range_m=det.reliable_range_m, range_trusted_min_px=det.range_trusted_min_px)
    finally:
        _NET_PUBLISHER_BUILD[0] = False
    sub.near_clip_min_area_px = det.near_clip_min_area_px
    return sub


class GateDetector:
    def __init__(self, backend="hsv", refine=False,
                 max_area_frac=0.9, detect_marker=False,
                 min_gate_area=_GATE_MIN_AREA_PX, min_gate_dim=_GATE_MIN_DIM_PX,
                 max_gate_aspect=_GATE_MAX_ASPECT, max_range_m=MAX_PLAUSIBLE_RANGE_M,
                 max_reproj_err_px=_MAX_REPROJ_ERR_PX, reliable_range_m=RELIABLE_RANGE_M,
                 range_trusted_min_px=RANGE_TRUSTED_MIN_PX):
        """max_area_frac: reject HSV contours covering more than this fraction
        of the frame area (guards against a threshold-flooding false positive
        swallowing the whole image, e.g. from a bright flash frame).
        detect_marker: whether to also look for the inner active-gate icon
        for disambiguating overlapping gates (see best_observation). Default
        OFF: the cyan hue band picks up large swaths of background wall
        (low-saturation grey reads as weakly cyan) and actively picked the
        WRONG gate in testing. The red gate markers are visually distinct
        enough on their own -- largest-area red contour is the active gate."""
        self.backend = backend
        self.refine = refine
        self.max_area_frac = max_area_frac
        self.detect_marker = detect_marker
        # Geometric/pose sanity thresholds (see _plausible_gate_blob and the
        # constants above). Exposed so they can be tuned live without editing
        # the module.
        self.min_gate_area = min_gate_area
        self.min_gate_dim = min_gate_dim
        self.max_gate_aspect = max_gate_aspect
        self.max_range_m = max_range_m
        self.max_reproj_err_px = max_reproj_err_px
        self.reliable_range_m = reliable_range_m
        self.range_trusted_min_px = range_trusted_min_px
        # Min blob area (px^2) for the clipped NEAR regimes (inner-solvepnp /
        # centroid) to engage; below this a clipped gate is mid-range sliding
        # out of frame, not a point-blank approach (see observe()).
        self.near_clip_min_area_px = 8000.0
        # DET_HYST: per-blob regime-selection memory (nearest bbox-center tracks
        # carrying the last-frame `clipped` state). Unused when DET_HYST is off.
        self._hyst_tracks = []
        # DET_CORNERS_V2 per-frame memo, so the call pattern
        # `dets = det.detect(img); obs = det.observe_all(dets, img)`
        # (vision_rx.py:1940) runs the v2 detector ONCE. The frame array itself
        # is kept alive alongside it precisely so `is` is an exact identity
        # test -- an id() alone could be recycled onto a different array.
        # Unused when DET_CORNERS_V2 is off.
        self._v2_frame = None
        self._v2_gcs = None
        # SPEED.md row 15: the classical `_red_gate_mask(img_bgr)` of the LAST frame this
        # detector computed it for (by _detect_hsv or, under DET_CORNERS_V2/DET_V2_NATIVE,
        # by the v2 segmenter on the same frame object) -- see `_shared_strong`.
        self._strong_frame = None
        self._strong_mask = None
        # DET_V2_LOCALIZE_FILTER: the stateful gate_localize_filter_v2.LocalizeFilter and
        # its frame counter (the 3-of-10 persistence window counts in FRAMES, so the
        # counter advances once per frame this detector filters, in order).
        self._v2_filter_obj = None
        self._v2_filter_err = None
        self._v2_filter_k = 0
        if backend != "hsv":
            raise ValueError(f"unknown backend: {backend!r}")
        # --gate-detector learned (gate_net.LearnedStage): the net and its publish chain, built
        # HERE so an unbuildable model (no engine, a bad sha, a wrong decoder) is refused when the
        # detector is made -- PREFLIGHT's `learned detector` check on the board -- never at the
        # first frame. Not on the instance make_net_publisher builds for the stage itself.
        self._learned = None
        if detector_mode() == 'learned' and not _NET_PUBLISHER_BUILD[0]:
            import gate_net
            self._learned = gate_net.LearnedStage(self)

    @property
    def last_netdet(self):
        """The last frame's netdet record (gate_net.NETDET_FIELDS) in learned mode, else None."""
        return None if self._learned is None else self._learned.last

    def detect(self, img_bgr, upright=None) -> list:
        """`upright`: this frame's gate_upright.Upright (upright_for), or None for the flown test; it
        reaches v2's corner stage (pose_trusted), the only part of detection that reads a normal."""
        if DET_CORNERS_V2 and detector_mode() == 'learned':
            # the net runs in observe_all, which ignores the detections in every v2 mode; the
            # stubs below would cost a v2 detection on every frame for nothing (the fallback's
            # classical stage makes its own, _classical_dets)
            return []
        if DET_CORNERS_V2:
            # Lightweight stubs so `main.py`/`vision_rx.py`'s detect-then-
            # observe_all pattern still works: observe_all IGNORES the list and
            # re-reads the memo below, so these only have to describe the
            # candidates (bbox/area/clipped/opening) for any consumer that
            # looks at detections directly. No contour/mask/holes: the v2 path
            # never routes a Detection back through observe().
            return [Detection(bbox_xyxy=tuple(g.cand.bbox),
                              confidence=min(1.0, float(g.cand.area_px or 0.0) / 2000.0),
                              label=GATE_LABEL, area=float(g.cand.area_px or 0.0),
                              clipped=bool(g.cand.clipped),
                              opening_ok=g.cand.opening_ok)
                    for g in self._v2_detect(self._expo(img_bgr), **_ukw(upright))]
        return self._detect_hsv(img_bgr)

    def _expo(self, img_bgr):
        """DET_V3_EXPOSURE_NORM: the frame the V1pV2 branch reads -- scaled down to DET_V3_EXPOSURE_NORM_REF when it is
        brighter (exposure_normalise), else the frame object itself. Memoised on the frame's identity, so detect() and
        observe_all() of one frame read ONE array (v2's memo, _v2_frame, is keyed on it). V1pV2 and the learned mode's
        V1pV2 fallback only: the other modes' stages are not all behind it."""
        if not V3_EXPOSURE_NORM or img_bgr is None or detector_mode() not in ('V1pV2', 'learned'):
            return img_bgr
        if getattr(self, '_expo_src', None) is img_bgr:
            return self._expo_out
        local = V3_EXPOSURE_NORM_MODE == 'local'
        fn = getattr(self, '_expo_native', None)
        if fn is None:                 # the C++ when it is built (the ROS node's FrameDriver runs the same function)
            try:
                import gate_v2_native
                fn = gate_v2_native._native_module().exposure_normalise
            except (ImportError, AttributeError):
                fn = False             # a laptop without the module: the Python reference below
            self._expo_native = fn
        if fn:
            out, gain = fn(img_bgr, V3_EXPOSURE_NORM_REF, local, V3_EXPOSURE_NORM_SIGMA_PX, 4, V3_EXPOSURE_NORM_ABOVE,
                           V3_EXPOSURE_NORM_BELOW)
        else:
            out, gain = exposure_normalise(img_bgr, V3_EXPOSURE_NORM_REF, local, V3_EXPOSURE_NORM_SIGMA_PX, 4,
                                           V3_EXPOSURE_NORM_ABOVE, V3_EXPOSURE_NORM_BELOW)
        self._expo_src, self._expo_out, self.expo_gain = img_bgr, out, float(gain)
        return out

    # ------------------------------------------------------ DET_CORNERS_V2 --
    def _v2_detect(self, img_bgr, upright=None):
        """One frame through `gate_corners_v2.detect_gates_v2`, memoised on the
        frame object (see `_v2_frame`). K/dist are THIS module's, not
        camera_model's re-read: they already carry FRAME_SCALE and every
        DET_* override, so v2's pixels and ours are in the same camera."""
        if self._v2_frame is img_bgr and self._v2_gcs is not None:
            return self._v2_gcs
        import gate_corners_v2 as _gc2
        # DET_V2_NATIVE installs a `detect_gates_v2` from gate_v2_native, which shares this
        # frame's classical strong mask both ways (SPEED.md row 15): pass ours in when we
        # already have it, and pick up its own afterwards for _detect_hsv to reuse (see
        # `_shared_strong`, gate_hold.measure()'s v2-then-classical fallback on one frame).
        # The frozen Python `detect_gates_v2` has no `strong_mask` kwarg and must be called
        # exactly as before.
        native = getattr(_gc2.detect_gates_v2, "__module__", "") == "gate_v2_native"
        kwargs = {}
        if native and self._strong_frame is img_bgr:
            kwargs["strong_mask"] = self._strong_mask
        if upright is not None:
            # passed only when there is one: the body test is the call exactly as it was
            kwargs["upright"] = upright
        gcs = _gc2.detect_gates_v2(img_bgr, K=CAMERA_MATRIX, dist=DIST_COEFFS, **kwargs)
        self._v2_frame, self._v2_gcs = img_bgr, gcs
        if native:
            import gate_v2_native
            last = getattr(gate_v2_native, "last_strong_mask", None)
            if last is not None:
                m = last(img_bgr)
                if m is not None:
                    self._strong_frame, self._strong_mask = img_bgr, m
        return gcs

    def _shared_strong(self, img_bgr):
        """This frame's `_red_gate_mask`, when some earlier call on the SAME frame object
        already computed it this call (identity, like `_v2_frame`) -- SPEED.md row 15's one
        strong mask per frame shared between the classical and v2 detectors. None otherwise:
        the caller computes and memoises it as before, byte-identical."""
        return self._strong_mask if self._strong_frame is img_bgr else None

    def _v2_observation(self, g, verdict='gate', score=float('nan'), verdict_reason=None, upright=None):
        """One `gate_corners_v2.GateCorners` -> one GateObservation, in the
        SAME body-frame conventions regime 1 emits (`_observe_impl`): the pose
        comes back from v2 in the OpenCV camera frame, goes through
        `_cv_cam_to_module_cam` to this module's (fwd,right,down), then
        `_camera_pos_to_body` for the POSITION (lever arm included) and
        `_camera_to_body` for the NORMAL (a direction: rotation only)."""
        cand = g.cand
        uv8 = np.asarray(g.uv8, dtype=np.float32).reshape(8, 2)
        vis8 = np.asarray(g.vis8).reshape(8)
        present = np.isfinite(uv8).all(axis=1)
        n_corners = int(present.sum())
        bbox = tuple(float(v) for v in cand.bbox)
        area_px = float(cand.area_px or 0.0)

        # corners_px keeps its existing contract for every consumer that already
        # reads it (vision_rx, pnp_audit, autoseed_pnpobs): a 4x2 TL,TR,BR,BL
        # square. Prefer the OUTER border -- that is the 2.72 m square the
        # locked FX/CAMERA_TILT calibration was fitted against -- and fall back
        # to the complete INNER opening. A mix of the two is NOT a square and
        # must not be handed over as one.
        inner4, outer4 = uv8[0:4].astype(float), uv8[4:8].astype(float)
        if present[4:8].all():
            corners_px, square = outer4, "+outer"
        elif present[0:4].all():
            corners_px, square = inner4, "+inner"
        else:
            corners_px, square = None, "+mixed"

        xray = bool(g.reasons and g.reasons[0] == _V2_XRAY_TAG)
        if xray:                             # evidence for its gates, never published
            corners_px = None
        pose = None if xray else g.pose
        pose_trusted = bool(g.pose_trusted) and not xray
        # DET_V2_FAR_BEARING: a candidate the C++ speed prune kept out of the extractor and
        # gave a cheap centre to instead (gate_v2_core.hpp SpeedConfig::far_bearing_only).
        # The tag is always reasons[0], so this is O(1) per detection and costs nothing with
        # the flag off (no GateCorners ever carries it then).
        far_bearing = bool(DET_V2_FAR_BEARING and g.reasons
                           and g.reasons[0] == _V2_FAR_BEARING_TAG) or xray
        method = ("v2+xray" if xray else "v2+farbearing" if far_bearing else
                  "v2+" + ("pnp" if pose is not None else "corners")
                  + ("+trusted" if pose_trusted else "") + square)
        center_px = (tuple(float(c) for c in uv8[present].mean(axis=0))
                     if n_corners else None)
        if xray:
            # the arm's centre: the opening centroid, or the gates' median centre (the C++ sets it)
            cu = getattr(g, "centre_uv", None)
            center_px = ((float(cu[0]), float(cu[1]))
                         if cu is not None and all(math.isfinite(float(c)) for c in cu) else None)
        elif far_bearing and center_px is None:
            # The centre the C++ measured: the admitted opening's contour centroid, else the
            # candidate's mask centroid, else its bbox centre (helpers_v2.cpp
            # candidate_centre). Attached by gate_v2_native.py as a plain attribute -- the
            # frozen gate_corners_v2.GateCorners dataclass has no such field -- so a
            # GateCorners the pure-Python path built simply has none.
            cu = getattr(g, "centre_uv", None)
            if cu is not None and all(math.isfinite(float(c)) for c in cu):
                center_px = (float(cu[0]), float(cu[1]))

        # DET_V3_SUBSET_CENTRE: a pose-less sighting's bearing IS its centre, and the mean of an incomplete
        # corner set is not the gate's (subset_centre). Off: the mean, as flown.
        if (V3_SUBSET_CENTRE and pose is None and not xray and not far_bearing and corners_px is None
                and n_corners >= 2):
            c = subset_centre(uv8, present)
            if c is not None:
                center_px = c

        normal_body = None
        reproj = reproj_max = None
        if pose is not None:
            pos_cam = _cv_cam_to_module_cam(pose.tvec)
            pos_body = _camera_pos_to_body(pos_cam)
            normal_body = _camera_to_body(_cv_cam_to_module_cam(pose.normal_cam))
            range_m = float(np.linalg.norm(pos_body))
            az = math.atan2(pos_body[1], pos_body[0])
            el = math.atan2(pos_body[2], pos_body[0])
            # reproj_error_px is the RMS over the fitted corners, the same kind of
            # number regime 1 puts there (its mean of the 8 corner residuals,
            # _fit_8pt_pose), so every consumer that bars on it -- the pad start
            # rule's 1.0 px (map_fusion.pad_candidate), the fuser's 2.0 px
            # candidate window (replay_vision.candidates) -- reads v2 like v1.
            # The MAX residual (D-23), v2's own trust statistic, goes out as
            # reproj_max_px. Until 2026-09-19 both carried the max, and on 0077
            # a clean gate-1 fit from the pad read 1.8-2.3 px against v1's 0.7
            # for the same corners: v2 never passed the pad rule (1 frame of
            # 1089, LOST for 36 s) and half its fits missed the 2 px window.
            reproj = float(pose.rms_px)
            reproj_max = float(pose.reproj_max_px)
            # Same horizontality guard as regime 1: a physically-vertical race
            # gate solves to a near-horizontal normal, so a tilted one is a
            # mis-fit and its RANGE must not be trusted (the bearing still is).
            normal_ok = _upright_ok(normal_body, upright)
            range_trusted = bool(pose_trusted and range_m <= self.reliable_range_m
                                 and normal_ok)
            # DET_V2_RING_SPAN: a fit that spans no ring (a 2+2 edge strip) is a bearing. Off: as flown.
            if V2_RING_SPAN and range_trusted and not ring_span_ok(getattr(pose, "used_mask", None)):
                range_trusted = False
            # DET_V2_FAR_BEARING, the Python half: past the localize window the RANGE is
            # not a measurement anyone uses -- gate_localize_filter_v2 refuses it outright
            # ("range=...") -- while the bearing is as good as it is at 10 m. Publish the
            # gate, keep its corners and its pose for anything that wants them, and say so
            # honestly: bearing-only. Without this the detector trusts it out to
            # RELIABLE_RANGE_M (80 m) and map_fusion fuses a radial measurement the filter
            # would have thrown away.
            if DET_V2_FAR_BEARING and range_m > _V2_FAR_BEARING_WINDOW_M:
                range_trusted = False
            # DET_V2_BEARING_NO_NORMAL: the fit's range refused -> its attitude too; the bearing alone goes out. Off: as flown.
            if V2_BEARING_NO_NORMAL and not range_trusted:
                normal_body = None
        else:
            # No pose: still a real sighting, so emit the BEARING. The range is
            # the coarse apparent-size back-projection and is never trusted.
            range_m, az, el, pos_body = backproject_bbox(bbox)
            if far_bearing:
                # The blob's own SIZE is the only range cue there is here (there are no
                # corners), and est_outer_side_px is the segmenter's estimate of the outer
                # square's apparent side -- the same quantity the C++ prune thresholded to
                # get here. It is not trusted and never will be; map_fusion consumes only
                # the DIRECTION of pos_body for a bearing-only sighting, but it does require
                # a finite, non-zero one, so the number has to be sane.
                side = float(cand.est_outer_side_px or 0.0)
                if side > 0.0:
                    range_m = FX * GATE_OUTER_SIZE_M / side
            if center_px is not None:
                az, el, pos_body = _nf_backproject(center_px, range_m)
            range_trusted = False

        # The apparent-size range law's own 1-sigma (range_sigma_frac): one
        # continuous law from the measured px floor, inf (-> None) when the
        # blob is so small the range carries no information.
        frac = range_sigma_frac(area_px)
        range_sigma_m = (float(frac * range_m)
                         if math.isfinite(frac) and math.isfinite(range_m) else None)

        return GateObservation(
            range_m=range_m, bearing_az_rad=az, bearing_el_rad=el,
            pos_body_xyz=pos_body, bbox_used=bbox, method=method,
            normal_body_xyz=normal_body,
            corners_px=corners_px,
            reproj_error_px=reproj,
            area_px=area_px,
            reliable=range_trusted,
            range_trusted=range_trusted,
            range_sigma_m=range_sigma_m,
            center_px=center_px,
            # The v2 corners are the GATE's own geometry (inner opening and
            # outer border), never a red-sliver centroid, so their mean IS the
            # opening centre whenever any corner is present.
            #
            # A far_bearing emit has no corners, and its centre is the candidate's hole
            # centroid when the segmenter admitted an opening -- which IS the opening
            # centre -- and otherwise the mask centroid of a complete, unclipped, unmerged
            # red ring, whose area centroid is that ring's centre. Those two cases claim it;
            # a clipped or merged blob's centroid is the visible sliver's, not the opening's,
            # and must not (the terminal steering law routes on this flag).
            opening_center=(bool(cand.hole_pts is not None
                                 or (not cand.clipped and not cand.merged_junk))
                            if far_bearing else bool(n_corners)),
            opening_verified=cand.opening_ok,
            uv8=uv8, vis8=vis8, pose_trusted=pose_trusted,
            verdict=verdict, verdict_score=score, verdict_reason=verdict_reason,
            n_corners=n_corners,
            reproj_max_px=reproj_max,
            merged_junk=bool(cand.merged_junk),
            split_from=cand.split_from,
            far_bearing=far_bearing,
            corner_conf8=getattr(g, "conf8", None),
        )

    def detect_and_observe_v2(self, img_bgr, upright=None) -> list:
        """DET_CORNERS_V2: the whole frame in one call -- segment, extract all
        eight corners per candidate, judge, and emit one GateObservation each,
        nearest(largest)-first like observe_all.

        Nothing is dropped: a 'reject' verdict and a pose-less 2-corner gate
        both come back, they are simply not `_observation_verified` /
        published. There is no wall-clock budget here (v1's exists because
        observe() ran a solvePnP cascade PER BLOB with no bound); v2 is one
        pass per frame, and its cost is measured in VIS_OBSERVE_STATS['v2_ms']
        so a budget can be set from data rather than guessed."""
        t0 = time.perf_counter()
        VIS_OBSERVE_STATS['calls'] += 1
        gcs = self._v2_detect(img_bgr, **_ukw(upright))
        verdicts = _v2_judge(gcs, img_bgr=img_bgr, K=CAMERA_MATRIX)
        # DET_V2_OBSERVE_BUDGET_MS: the same anytime rule _observe_all_classical has had
        # all along -- largest (= nearest) first, stop when the budget expires, return
        # what is finished. Largest-first is what makes a truncation safe: the far tail
        # goes, the active gate never does. The pairs are sorted HERE so the deadline and
        # the emission order agree; the list is re-sorted below, which is a no-op.
        pairs = sorted(zip(gcs, verdicts),
                       key=lambda gv: float(getattr(gv[0].cand, 'area_px', 0.0) or 0.0),
                       reverse=True)
        t_dead = (t0 + DET_V2_OBSERVE_BUDGET_MS * 1e-3) if DET_V2_OBSERVE_BUDGET_MS > 0.0 else None
        obs = []
        for k, (g, v) in enumerate(pairs):
            if t_dead is not None and k > 0 and time.perf_counter() > t_dead:
                VIS_OBSERVE_STATS['v2_truncated'] += 1
                if FLIGHT_TRACE:
                    print('[DET_V2_OBSERVE_BUDGET] truncated %d/%d candidates (budget %.0f ms)'
                          % (k, len(pairs), DET_V2_OBSERVE_BUDGET_MS), flush=True)
                break
            o = self._v2_observation(g, v[0], v[1], v[2] if len(v) > 2 else None, **_ukw(upright))
            # The GateCorners this observation came from, for the acceptance filter in
            # `_v2_localize` -- which is fed GateCorners, not GateObservations. Set here,
            # where the pairing is exact, rather than recovered later by matching bboxes.
            # An ATTRIBUTE and not a dataclass field: it is a live, frame-local object
            # (it holds the candidate's mask points) and must never travel to another
            # process on a Sighting.
            o._v2_gc = g
            obs.append(o)
        obs.sort(key=lambda o: o.area_px if o.area_px is not None else 0.0,
                 reverse=True)
        VIS_OBSERVE_STATS['v2_ms'] += (time.perf_counter() - t0) * 1000.0
        return obs

    def _detect_hsv(self, img_bgr) -> list:
        img_area = img_bgr.shape[0] * img_bgr.shape[1]
        detections = []
        # SPEED.md row 15: reuse this frame's classical strong mask if a same-frame call
        # already computed one (e.g. _v2_detect, on gate_hold.measure()'s v2-then-classical
        # fallback -- see _shared_strong), else compute it here exactly as before and
        # memoise it for a later same-frame call. In gate mode _hsv_contours never reads
        # `hsv` when `mask` is given (its docstring / the mask-is-None check), so the
        # cvtColor below is skipped too unless detect_marker's own pass still needs it.
        gate_mask = self._shared_strong(img_bgr)
        if gate_mask is None:
            hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
            gate_mask = _red_gate_mask(img_bgr, hsv=hsv)
            self._strong_frame, self._strong_mask = img_bgr, gate_mask
        elif self.detect_marker:
            hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        else:
            hsv = None
        for bbox, area, contour, holes in _hsv_contours(
                img_bgr, _RED_HSV_RANGES, with_holes=True, hsv=hsv, mask=gate_mask,
                plausible_min_area=self.min_gate_area,
                plausible_min_dim=self.min_gate_dim,
                plausible_max_aspect=self.max_gate_aspect):
            if area > img_area * self.max_area_frac:
                continue
            clipped = _bbox_touches_border(bbox, img_bgr.shape[1], img_bgr.shape[0])
            detections.append(Detection(bbox_xyxy=bbox, confidence=min(1.0, area / 2000.0),
                                         label=GATE_LABEL, area=area, contour=contour,
                                         clipped=clipped, holes=holes,
                                         mask=gate_mask,
                                         # DET_OPENING: recorded here, where the RETR_CCOMP
                                         # holes are in hand; consumed by nearest_observation.
                                         opening_ok=_opening_verdict(area, holes, clipped)))
        if self.detect_marker:
            for bbox, area, contour in _hsv_contours(img_bgr, _MARKER_HSV_RANGES, hsv=hsv):
                if area > img_area * self.max_area_frac:
                    continue
                detections.append(Detection(bbox_xyxy=bbox, confidence=min(1.0, area / 2000.0),
                                             label=MARKER_LABEL, area=area, contour=contour))
        if DET_HYST:
            self._apply_clip_hysteresis(detections, img_bgr.shape[1], img_bgr.shape[0])
        return detections

    def _apply_clip_hysteresis(self, detections, img_w, img_h):
        """DET_HYST: Schmitt-trigger each gate blob's `det.clipped` across frames
        so observe()'s outer-vs-inner regime selection stops flapping while a
        gate's bbox hovers at the frame border in the 3-8 m band (see the module
        comment). Onset is unchanged (_BORDER_MARGIN_PX); a clipped blob reverts
        to unclipped only once its bbox pulls _HYST_RELEASE_MARGIN_PX clear of
        every border. Per-blob identity is the nearest previous track by bbox
        center. Mutates det.clipped in place. Called once per frame, in temporal
        order, from _detect_hsv."""
        tracks = self._hyst_tracks
        for t in tracks:
            t['miss'] += 1
            t['used'] = False
        # Largest-first so the nearest (biggest) blob claims its track first when
        # two blobs contend for one track.
        gate_dets = sorted((d for d in detections if d.label in GATE_PROMPTS),
                           key=lambda d: (d.area or 0.0), reverse=True)
        for det in gate_dets:
            x1, y1, x2, y2 = det.bbox_xyxy
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            d_border = _bbox_border_dist(det.bbox_xyxy, img_w, img_h)
            raw = d_border <= _BORDER_MARGIN_PX
            best, best_d = None, _HYST_TRACK_MATCH_PX
            for t in tracks:
                if t['used']:
                    continue
                dd = math.hypot(cx - t['cx'], cy - t['cy'])
                if dd < best_d:
                    best, best_d = t, dd
            if best is None:
                eff = raw
                tracks.append({'cx': cx, 'cy': cy, 'clipped': eff,
                               'miss': 0, 'used': True})
            else:
                if best['clipped']:
                    # Hold clipped through the deadband; release only when the
                    # bbox is decisively clear of every border.
                    eff = d_border < _HYST_RELEASE_MARGIN_PX
                else:
                    eff = raw
                best.update(cx=cx, cy=cy, clipped=eff, miss=0, used=True)
            det.clipped = eff
        self._hyst_tracks = [t for t in tracks if t['miss'] <= _HYST_TRACK_MISS]
        return detections

    def refine_bbox(self, img_bgr, bbox_xyxy):
        refined = _hsv_refine(img_bgr, bbox_xyxy)
        return refined if refined is not None else bbox_xyxy

    def observe(self, det, img_bgr=None, upright=None):
        """Turn a single gate Detection into a GateObservation (see
        _observe_impl for the regime cascade), stamping the blob's DET_OPENING
        verdict onto it. Done in one place here rather than at each of the
        cascade's ~15 GateObservation constructions: the verdict is a property
        of the BLOB, identical whichever regime ends up measuring it. A regime
        that measures an opening directly (the unmerge split) sets the field
        itself and is left alone.

        DET_VERIFIED_ONLY (default on): returns None -- nothing is published
        for this detection -- unless the observation has a verified opening AND
        a corner fit. This is the one gate every consumer passes through
        (observe_all, best_observation, vision_rx, gate_projection); see the
        DET_VERIFIED_ONLY block for what that costs in the near field."""
        obs = self._observe_impl(det, img_bgr=img_bgr, **_ukw(upright))
        if obs is not None and obs.opening_verified is None:
            obs.opening_verified = det.opening_ok
        if obs is not None and DET_VERIFIED_ONLY and not _observation_verified(obs):
            return None
        return obs

    def _observe_impl(self, det, img_bgr=None, upright=None):
        """Turn a single gate Detection into a GateObservation. Tries a full
        4-corner quad + solvePnP pose (position AND orientation) first --
        this also handles off-angle gates that project as a general
        parallelogram/trapezoid, not just an axis-aligned rectangle. Falls
        back to the simpler bbox-width-based backproject_bbox (position
        only) when the contour is missing/too small for a reliable corner
        fit (tiny/distant gates -- see quad_corners_from_contour)."""
        bbox = det.bbox_xyxy
        method = f"{self.backend}"
        # Blob pixel area -- the most robust nearness cue (independent of the
        # noisy back-projected range). Prefer the true contour area; fall back
        # to bbox area for detections lacking a contour.
        bx1, by1, bx2, by2 = bbox
        area_px = det.area if det.area is not None else max(0.0, bx2 - bx1) * max(0.0, by2 - by1)

        # Regime 1 (FAR/mid): the whole outer border is in frame -> fit the
        # OUTER 2.72 m square. This is the validated default and covers every
        # gate in the spawn frame. Skipped when the blob is clipped (the outer
        # square runs off-frame, so its corners are frame edges, not the gate).
        if det.contour is not None and not det.clipped:
            corners = quad_corners_from_contour(det.contour)
            if corners is not None:
                # Deliverable 2: refine the approxPolyDP vertices into sub-pixel
                # corners by fitting a line to each ring edge and intersecting
                # adjacent lines. Averages each edge's per-pixel noise down by
                # ~sqrt(N) and recovers corners that blur rounded off entirely.
                # Returns None (keeping the contour corners) when fewer than 4
                # real, non-border edges are recoverable.
                if LINE_CORNERS and img_bgr is not None:
                    refined = quad_corners_from_lines(
                        det.contour, img_bgr.shape, coarse_corners=corners)
                    if refined is not None:
                        corners = refined
                        method += "+lines"
                pose = estimate_pose_solvepnp(corners, half_size=GATE_HALF_SIZE_M)
                # Reject an untrustworthy pose (fall through to bbox range-only):
                #  - gate behind the camera (pos_cam fwd <= 0): impossible for a
                #    gate we can see, signals a degenerate/ambiguous PnP fit.
                #  - range beyond the physical course length: a false/merged blob.
                #  - high reprojection error: the quad isn't really a square, so
                #    IPPE_SQUARE's pose is meaningless.
                if pose is not None and (
                    pose["pos_cam"][0] <= 0.0
                    or float(np.linalg.norm(pose["pos_cam"])) > self.max_range_m
                    or pose["reproj_error_px"] > self.max_reproj_err_px
                ):
                    pose = None
                # DET_EDGE_REFINE: move the corners from the mask boundary to the
                # image's half-contrast edges (see the flag's block) and re-solve.
                # Only for a blob that already fits as a plausible gate -- opening
                # not disproven, within the reliable range -- so the venue's
                # signage does not pay for it (a refinement costs 4-8 ms). Keeps
                # the coarse pose when the image does not support a refinement.
                if (DET_EDGE_REFINE and pose is not None and img_bgr is not None
                        and det.opening_ok is not False
                        and float(np.linalg.norm(pose["pos_cam"])) <= self.reliable_range_m):
                    refined = refine_quad_edges(img_bgr, corners, red_inside=True)
                    if refined is not None:
                        pose_r = estimate_pose_solvepnp(refined, half_size=GATE_HALF_SIZE_M)
                        if pose_r is not None and pose_r["pos_cam"][0] > 0.0                                 and pose_r["reproj_error_px"] <= self.max_reproj_err_px:
                            corners, pose = refined, pose_r
                            method += "+edges"
                if pose is not None:
                    # DET_PNP8 (default-OFF): refine the outer-square IPPE pose
                    # with a joint 8-corner (outer+inner) ITERATIVE solve seeded
                    # by the IPPE extrinsic, when the inner opening is cleanly
                    # segmentable. Defers (keeps the IPPE-only pose) otherwise.
                    # OFF -> this block is skipped -> byte-identical baseline.
                    if DET_PNP8:
                        _ref = _pnp8_refine_regime1(
                            corners, img_bgr, bbox, self.max_reproj_err_px)
                        if _ref is not None:
                            pose = _ref
                            method += "+pnp8"
                    # POSITION gets the VIS_CAM_OFFSET_M lever arm; the NORMAL is a
                    # direction and must stay on the pure rotation.
                    pos_body = _camera_pos_to_body(pose["pos_cam"])
                    normal_body = _camera_to_body(pose["normal_cam"])
                    range_m = float(np.linalg.norm(pos_body))
                    az = math.atan2(pos_body[1], pos_body[0])
                    el = math.atan2(pos_body[2], pos_body[0])
                    # Horizontality guard (see _MAX_GATE_NORMAL_TILT_Z): a
                    # physically-vertical race gate solves to a near-horizontal
                    # normal; a badly-tilted normal is a mis-fit / non-gate and
                    # must not be range-trusted (so it can't seed a landmark).
                    normal_ok = _upright_ok(normal_body, upright)
                    trusted = (range_m <= self.reliable_range_m) and normal_ok
                    # DET_SHAPEOK (default-OFF): the reprojection guard above
                    # cannot see a MERGED or OCCLUDED gate -- IPPE_SQUARE is
                    # told the target is a square, so it explains any convex
                    # quad as one and reports a small residual while the
                    # apparent size (hence the range) is corrupted. Measured on
                    # the course-2 spawn frame the guard is anti-discriminating:
                    # the merged gates-1+2 blob reprojects at 0.545 px and is
                    # trusted at -27% range, while the CORRECT gate-0 blob
                    # reprojects at 7.591 px. Test the square-ANNULUS geometry
                    # instead. Bearing is retained; only range trust is dropped.
                    shape_ok, shape_reason = True, None
                    if DET_SHAPEOK:
                        shape_ok, shape_reason, _st = annulus_consistency(
                            det.contour, holes=det.holes, mask=det.mask)
                    return GateObservation(
                        range_m=range_m, bearing_az_rad=az, bearing_el_rad=el,
                        pos_body_xyz=pos_body, bbox_used=bbox,
                        method=method + "+solvepnp",
                        normal_body_xyz=normal_body,
                        corners_px=corners,
                        reproj_error_px=pose["reproj_error_px"],
                        area_px=area_px,
                        reliable=trusted,
                        range_trusted=(trusted
                                       and apparent_edge_px(area_px)
                                       >= self.range_trusted_min_px
                                       and shape_ok),
                        shape_ok=shape_ok,
                        shape_reason=shape_reason,
                        center_px=tuple(float(c) for c in
                                        np.asarray(corners, dtype=float).mean(axis=0)),
                        opening_center=True,
                    )

        near_clip_ok = area_px >= self.near_clip_min_area_px

        if DET_CLIPCOV and det.clipped and not near_clip_ok \
                and det.contour is not None and img_bgr is not None:
            cc = _clipcov_opening_center(det, img_bgr.shape[1], img_bgr.shape[0])
            if cc is not None:
                az, el, pos_body = _nf_backproject(cc["center_px"], cc["range_m"])
                return GateObservation(
                    range_m=cc["range_m"], bearing_az_rad=az, bearing_el_rad=el,
                    pos_body_xyz=pos_body, bbox_used=bbox,
                    method=method + "+clipcov-member",
                    area_px=area_px,
                    # Bearing-grade only, by construction: a single member's
                    # size-based range is coarse and its ring is cut by the
                    # frame. Never seeds a landmark, never a trusted range.
                    reliable=False,
                    range_trusted=False,
                    center_px=cc["center_px"],
                    # The centre IS the geometrically-constructed opening
                    # centre (member centreline + the known 1.055 m offset),
                    # which is what opening_center asserts.
                    opening_center=True,
                    nf_feature="clipcov-member",
                    nf_scale_src="member-thickness",
                )

        if DET_PRIOR and det.clipped and img_bgr is not None:
            gpobs = self._chamfer_observe(det, img_bgr, bbox, area_px, method)
            if gpobs is not None:
                return gpobs

        if DET8 and det.clipped and near_clip_ok:
            d8 = _det8_opening_center(img_bgr, det)
            # REGIME-GATE (DET8_REGIME): emit ONLY in the winning regime -- a
            # range-TRUSTED both-squares concentric fit. An untrusted (bearing-
            # only) DET8 fit defers to the baseline cascade below (which emits its
            # own bearing-only read), so the broad mid-course firing that injects
            # the +8-9deg heading bias drops to ~0 while the concentric trusted
            # recovery is preserved. When DET8_REGIME is unset this condition is
            # False, so the guard is a no-op -> byte-identical to current DET8.
            if d8 is not None and not (DET8_REGIME and not d8["range_trusted"]):
                return GateObservation(
                    range_m=d8["range_m"], bearing_az_rad=d8["az"],
                    bearing_el_rad=d8["el"], pos_body_xyz=d8["pos_body"],
                    bbox_used=bbox, method=method + "+det8",
                    normal_body_xyz=d8["normal_body"],
                    reproj_error_px=d8["reproj_err"],
                    area_px=area_px,
                    reliable=d8["range_trusted"],
                    range_trusted=d8["range_trusted"],
                    range_sigma_m=d8.get("range_sigma_m"),
                    center_px=d8["center_px"],
                    opening_center=True,
                    nf_feature="det8-%s-%dpt" % (d8["visible_side"],
                                                 d8["valid_npts"]),
                    nf_scale_src=d8["solve_kind"],
                )

        if DET_P8 and det.clipped and near_clip_ok:
            p8 = _p8_opening_center(img_bgr, det)
            if p8 is not None:
                return GateObservation(
                    range_m=p8["range_m"], bearing_az_rad=p8["az"],
                    bearing_el_rad=p8["el"], pos_body_xyz=p8["pos_body"],
                    bbox_used=bbox, method=method + "+p8",
                    # Orientation is already gated to range-trusted fits inside
                    # _p8_opening_center (None otherwise), so a degenerate
                    # near-field subset can never seed a landmark normal.
                    normal_body_xyz=p8["normal_body"],
                    reproj_error_px=p8["reproj_err"],
                    area_px=area_px,
                    reliable=p8["range_trusted"],
                    range_trusted=p8["range_trusted"],
                    center_px=p8["center_px"],
                    opening_center=True,
                    # nf_feature carries the validated-subset signature: which
                    # side/half survived labeling + the validated point count;
                    # nf_scale_src the solve kind (pnp / pnp3 / outer-*2).
                    nf_feature="p8-%s-%dpt" % (p8["visible_side"],
                                               p8["valid_npts"]),
                    nf_scale_src=p8["solve_kind"],
                )

        # Regime 2 (NEAR, outer border clipping off-frame): the outer square is
        # gone but the inner OPENING (1.5 m through-hole) is still enclosed by
        # visible red. Fit that opening and solve with the INNER size, so the
        # pose/range stay correct on final approach. Needs the color image to
        # recover the ring's hole via the contour hierarchy.
        if det.clipped and near_clip_ok and img_bgr is not None:
            inner = _inner_opening_corners(img_bgr, bbox)
            if inner is not None:
                pose = estimate_pose_solvepnp(inner, half_size=GATE_INNER_HALF_M)
                if pose is not None and (
                    pose["pos_cam"][0] <= 0.0
                    or float(np.linalg.norm(pose["pos_cam"])) > self.max_range_m
                    or pose["reproj_error_px"] > self.max_reproj_err_px
                ):
                    pose = None
                if pose is not None:
                    # POSITION gets the VIS_CAM_OFFSET_M lever arm; the NORMAL is a
                    # direction and must stay on the pure rotation.
                    pos_body = _camera_pos_to_body(pose["pos_cam"])
                    normal_body = _camera_to_body(pose["normal_cam"])
                    range_m = float(np.linalg.norm(pos_body))
                    az = math.atan2(pos_body[1], pos_body[0])
                    el = math.atan2(pos_body[2], pos_body[0])
                    # DET_PUBLISH_INNER: a whole, quad-fit hole is the opening
                    # proof, and its range is the inner square's, trusted when the
                    # fit is plausible for a gate (see the DET_VERIFIED_ONLY block).
                    # The range error follows the hole's pixel size, delta_r / r =
                    # delta_px / px, with the fit's own reprojection RMS as the
                    # pixel noise and _DET8_COV_SAFETY on top.
                    ic = np.asarray(inner, dtype=float).reshape(4, 2)
                    hole_px = float(math.sqrt(max(1e-6, np.ptp(ic[:, 0]) * np.ptp(ic[:, 1]))))
                    plaus = (DET_PUBLISH_INNER
                             and range_m <= DET_INNER_MAX_RANGE_M
                             and hole_px >= DET_INNER_MIN_HOLE_FRAC * max(bx2 - bx1, by2 - by1)
                             and _upright_ok(normal_body, upright))
                    return GateObservation(
                        range_m=range_m, bearing_az_rad=az, bearing_el_rad=el,
                        pos_body_xyz=pos_body, bbox_used=bbox,
                        method=method + "+inner-solvepnp",
                        normal_body_xyz=normal_body,
                        corners_px=inner,
                        reproj_error_px=pose["reproj_error_px"],
                        area_px=area_px,
                        reliable=plaus,
                        range_trusted=plaus,
                        range_sigma_m=(max(0.03 * range_m, _DET8_COV_SAFETY * range_m
                                           * max(float(pose["reproj_error_px"]), 0.5) / hole_px)
                                       if plaus else None),
                        center_px=tuple(float(c) for c in ic.mean(axis=0)),
                        opening_center=True,
                        opening_verified=True if plaus else None,
                    )

        # Regime 2.5 (NEAR-FIELD OPENING-CENTER, 2026-07-16): no enclosed hole
        # (the ring and/or opening runs off-frame), but the visible straight
        # free edges of the ring + the known gate dimensions still determine
        # the OPENING CENTER geometrically (see the "nf" module comment).
        # This is the regime that replaces the biased/self-referential
        # centroid in the last ~1-3 m: it measures the opening, states which
        # feature produced it (method + nf_feature), and never claims a
        # trusted range.
        if det.clipped and near_clip_ok:
            nf = _nf_opening_center(img_bgr, det, mask=det.mask)
            if nf is not None:
                az, el, pos_body = _nf_backproject(nf["center_px"],
                                                   nf["range_m"])
                return GateObservation(
                    range_m=nf["range_m"], bearing_az_rad=az,
                    bearing_el_rad=el, pos_body_xyz=pos_body, bbox_used=bbox,
                    method=method + "+nf-" + nf["feature"],
                    area_px=area_px,
                    reliable=False,
                    range_trusted=False,
                    center_px=nf["center_px"],
                    opening_center=True,
                    nf_feature=nf["feature"],
                    nf_scale_src=nf["scale_src"],
                )

        # Regime 3 (VERY CLOSE): even the opening is clipped (no enclosed hole),
        # so no square edge can be measured. Track the visible-red CENTROID for
        # an accurate bearing (the gate-opening center) plus a coarse
        # apparent-size range (inner size). Flagged reliable=False: bearing is
        # trustworthy, range is only a rough near-field estimate.
        if det.clipped and near_clip_ok and det.contour is not None:
            cxp, cyp = _contour_centroid(det.contour)
            bx1, by1, bx2, by2 = bbox
            apparent_px = max(bx2 - bx1, by2 - by1, 1.0)
            range_m, az, el, pos_body = backproject_centroid((cxp, cyp), apparent_px)
            return GateObservation(
                range_m=range_m, bearing_az_rad=az, bearing_el_rad=el,
                pos_body_xyz=pos_body, bbox_used=bbox,
                method=method + "+centroid",
                area_px=area_px,
                reliable=False,
                range_trusted=False,
                center_px=(float(cxp), float(cyp)),
            )

        # ---------------------------------------------------------------
        # MERGEGUARD. A DRAGGED CENTROID
        # IS WORSE THAN A MISSED FRAME.
        #
        # Execution has reached here means every corner/pose fit refused this
        # blob. On a NEAR, UNCLIPPED blob that means the segmentation is
        # broken, not that the gate is small: the two measured breakages are
        # (a) the blue targeting beam's bloom washing the ring's TOP BAR out of
        # red-dominance, leaving a "U" whose bbox centre sits ~30 px low, and
        # (b) the marker merging rightward/downward into adjacent red scene
        # content (station sign, amber floor glow). Both emit a bbox centre
        # that is confidently, systematically WRONG -- measured 5.6-7.6 deg of
        # bearing error, 0.66-1.18 m cross-track at 11 m -- and the pre-flight
        # landmark map AVERAGES bearings, so it cannot reject an outlier it is
        # handed. Dropping the frame costs the map one sample out of hundreds.
        #
        # THE DISCRIMINANT IS SQUARENESS, and it is a physical constraint, not
        # a tuned heuristic: the gate's outer border is a LOCKED SQUARE, so an
        # unclipped view of it cannot project far from square. Measured bbox
        # aspect on the validated corpus -- genuine spawn gates <= 1.33
        # (the README's own figure for the real spawn blobs), every broken frame
        # 1.37 / 1.42 / 1.58 / 1.75. _MERGE_MAX_ASPECT sits in that gap.
        #
        # DELIBERATELY NARROW, so nothing that works today can regress:
        #   * only on the LAST-RESORT bbox-only path (a successful quad, inner,
        #     8-point, near-field or chamfer fit has already returned above);
        #   * only above _RING_TEST_MIN_AREA_PX, so far gates -- which cannot
        #     resolve corners and are BEARING SOURCES BY DESIGN -- are exempt;
        #   * only on UNCLIPPED blobs, so the near-field clipped-member
        #     cascade (a legitimately non-square single ring member seen
        #     point-blank) is untouched.
        # DEPENDENCY, measured: this guard's dropout rate rides on DET_SEGGUARD.
        # With SEGGUARD OFF, even a HEALTHY spawn blob keeps the amber
        # under-gate stalk fused to it (82x152, aspect 1.85) and is refused
        # here -- correct, since no corner fit accepts it either, but it means
        # the guard costs frames if the stalk trim is not running. Every flight
        # env sets DET_SEGGUARD=1; re-measure before flying without it.
        # (the unit tests section [2] pins both halves of this.)
        # NEEDS-COURSE-DATA: the 1.33/1.37 gap is measured on course 1's spawn
        # geometry; re-measure genuine unclipped near-blob aspect on the
        # competition course before trusting the margin there.
        if DET_MERGEGUARD and not det.clipped \
                and (area_px or 0.0) >= _RING_TEST_MIN_AREA_PX:
            gx1, gy1, gx2, gy2 = bbox
            gw, gh = gx2 - gx1, gy2 - gy1
            if min(gw, gh) > 0 and \
                    max(gw, gh) / float(min(gw, gh)) > _MERGE_MAX_ASPECT:
                return None

        if self.refine and img_bgr is not None:
            refined = self.refine_bbox(img_bgr, bbox)
            if refined != bbox:
                bbox = refined
                method += "+hsv-refine"
        range_m, az, el, pos_body = backproject_bbox(bbox)
        # A clipped blob's bbox measures the visible SLIVER, not the gate, so
        # its back-projected range is meaningless -- never mark it reliable
        # (the bearing is still logged/usable downstream).
        return GateObservation(
            range_m=range_m, bearing_az_rad=az, bearing_el_rad=el,
            pos_body_xyz=pos_body, bbox_used=bbox, method=method + "+bbox-only",
            area_px=area_px,
            center_px=(float((bbox[0] + bbox[2]) / 2.0), float((bbox[1] + bbox[3]) / 2.0)),
            reliable=(not det.clipped) and range_m <= self.reliable_range_m,
            # bbox-only carries NO corner fit -- its range is the noisy ~35%-of-
            # range kind (deliverable B's "poor corner quality => bearing-only").
            # Never range-trusted, regardless of `reliable` (which still governs
            # active-gate tracking of a far chain member). This also keeps small
            # signage specks near the banner from ever emitting a trusted range.
            range_trusted=False,
        )

    def _chamfer_observe(self, det, img_bgr, bbox, area_px, method):
        """DET_PRIOR near-field path: chamfer-refine a coarse seed pose against
        the red-mask edge DT and emit a metric TRANSVERSE GateObservation, or
        None (fall through to the baseline cascade) when no seed resolves or the
        refined fit is not mask-constrained (chamfer_accept False). Lazy import
        (gate_prior imports this module)."""
        import gate_prior as _gp
        # DET_PRIOR_MIN_RANGE_M
        # ------------------------------------------------------------------
        # The chamfer path's metric accuracy is RANGE-DEPENDENT and it is WORSE
        # than the cascade it preempts below ~14 m. Measured on the 16-flight reference
        # corpus, deduplicated (one record per distinct fix, not per tick it was
        # held) and compared against the pose at CAPTURE time, vertical DC with
        # bootstrap 95% CI of the median:
        #     r 14-20 m : chamfer -0.29 [-0.33,-0.19]  solvepnp +0.34 [+0.29,+0.38]
        #     r 10-14 m : chamfer +1.19 [+0.85,+1.50]  solvepnp +0.42 [+0.35,+0.58]
        #     r  6-10 m : chamfer +2.07 [+1.57,+2.48]  solvepnp +0.39 [+0.29,+0.61]
        # The CIs do not overlap below 14 m -- this is a real defect, not noise,
        # and it grows exactly into the terminal band the controller depends on.
        # A constant trim cannot fix a range-dependent bias.
        #
        # THRESHOLD SPACE (repo threshold law -- calibrate in the space of the
        # LIVE decision variable, never a proxy space): the gate below tests
        # the SEED's own measured range, which runs high (measured
        # rng_det/rng_map: 1.09 at 14-20 m mapped, 1.18 at 10-14, 1.23 at
        # 8-10). So a DETECTOR-range bar of ~16 m is ~14 m on the map.
        #
        # DEFAULT 0.0 = DISABLED = byte-identical to the shipping path. This is
        # a lever for the pre-registered A/B in the design notes, not a
        # unilateral default flip: the counterfactual for a rejected chamfer obs
        # is the bearing-only near-field cascade, not solvepnp, so only a live
        # A/B can settle whether a biased metric fix beats no metric fix.
        # Seed corners: prefer the outer quad (whole ring visible enough for a
        # 4-corner fit), else the inner opening (outer border clipped off-frame).
        seed_corners, seed_half = None, None
        oc = quad_corners_from_contour(det.contour) if det.contour is not None else None
        if oc is not None:
            seed_corners, seed_half = oc, GATE_HALF_SIZE_M
        else:
            inner = _inner_opening_corners(img_bgr, bbox)
            if inner is not None:
                seed_corners, seed_half = inner, GATE_INNER_HALF_M
        if seed_corners is None:
            return None
        mask = det.mask if det.mask is not None else _red_gate_mask(img_bgr)
        # `det` is passed so gate_prior can OPTIONALLY reseed the frozen depth
        # axis from the clip-invariant width (DET_PRIOR_CLIPCOV_DEPTH, default-
        # off -- see the CLIPCOV-SEEDED DEPTH block in gate_prior.py). When the
        # flag is unset gate_prior ignores `det` entirely and the seed, the
        # refinement and the emitted observation are byte-identical.
        res = _gp.refine_detection_pose(img_bgr, seed_corners, seed_half,
                                        mask=mask, det=det)
        if res is None or not res["accept"]:
            return None
        if (DET_PRIOR_MIN_RANGE_M > 0.0
                and float(res["range_m"]) < DET_PRIOR_MIN_RANGE_M):
            return None
        pos_body = res["pos_body"]
        return GateObservation(
            range_m=res["range_m"], bearing_az_rad=res["az"],
            bearing_el_rad=res["el"], pos_body_xyz=pos_body, bbox_used=bbox,
            method=method + "+chamfer",
            normal_body_xyz=res["normal_body"],
            reproj_error_px=res["median_dt"],
            area_px=area_px,
            # The TRANSVERSE placement is metric and mask-constrained; the RANGE
            # is the size seed and is never trusted on a clipped near gate (the
            # de-saturation curve / multi-frame solve own range).
            reliable=False,
            range_trusted=False,
            center_px=tuple(float(c) for c in res["center_px"]) if res.get("center_px") else None,
            opening_center=True,
            nf_feature="chamfer-md%.2f-if%.2f" % (res["median_dt"], res["inlier_frac"]),
            nf_scale_src="chamfer",
        )

    def observe_all(self, detections, img_bgr=None, upright=None):
        """Observation for every gate-labeled detection (not just the
        active one), sorted largest-area-first (nearest-first). Used when
        multiple gates are visible in one frame (see score_all_gates.py).
        `upright`: this frame's gate_upright.Upright (upright_for), passed to every
        upright test the frame's path runs; None = the flown body-frame tests."""
        # DET_CORNERS_V2 (default OFF): the corner-centric path replaces the
        # whole cascade below. `detections` is IGNORED -- detect() already
        # memoised this frame's v2 result and the stubs it returned carry no
        # contour to observe() anyway. Nothing under this branch runs with the
        # flag off, so the classical path is byte-identical.
        # --gate-detector: the same modes, in the same order, with the same
        # same-frame fall-through that `gate_hold.GateMeasurement.measure` applies to
        # the single gate -- so a mode means on a COURSE what it means on the box.
        # The one mode that is MAP-ONLY in its meaning is `V1pV2`: it is
        # per-BLOB, which needs a frame with several blobs to differ from
        # hybrid-v1-first, and the single gate has one. See `_merge_v2_into`.
        # Before 2026-09-19 night this was `if DET_CORNERS_V2: return
        # detect_and_observe_v2(img)`, i.e. v2 REPLACED the cascade and every
        # non-classical mode collapsed to plain v2 here.
        #
        # What is deliberately NOT copied from gate_hold: any filtering of v2's
        # output. `detect_and_observe_v2` returns everything it found, rejects
        # included, and that is what this path hands on -- map_fusion's own gating is
        # what stands behind it. The verdict and the trusted pose are read ONLY to
        # decide whether the other stage gets the frame, which is the one thing
        # gate_hold uses them for too (`_measure_v2`: the largest candidate not judged
        # 'reject' whose pose v2 trusts).
        if img_bgr is None:
            return self._observe_all_classical(detections, img_bgr=img_bgr, **_ukw(upright))
        mode = detector_mode()
        if mode == 'classical':
            return self._observe_all_classical(detections, img_bgr=img_bgr, **_ukw(upright))
        if mode == 'learned':
            # the net's sightings through v2's publish chain, the classical V1pV2 on the frames
            # DET_NET_FALLBACK names (gate_net.LearnedStage.observe)
            if self._learned is None:
                import gate_net
                self._learned = gate_net.LearnedStage(self)
            return self._learned.observe(self, detections, img_bgr, **_ukw(upright))
        if mode == 'V1pV2':
            return self._observe_all_v1pv2(detections, img_bgr, **_ukw(upright))
        if mode == 'hybrid-v1-first':
            # the classical fits first, byte for byte what mode 'classical' does.
            first = self._observe_all_classical(self._classical_dets(detections, img_bgr),
                                                img_bgr=img_bgr, **_ukw(upright))
            # hybrid-v1-first is per FRAME: v2 runs only when the classical stage
            # published nothing at all, so it never sees the far gate in a frame where
            # v1 fitted the near one. V1pV2 (above) is the per-BLOB form and is
            # what a map run should fly -- see _merge_v2_into.
            if first:
                return self._far_bound(first)
            return self._far_bound(self.detect_and_observe_v2(img_bgr, **_ukw(upright)))
        # 'v2' and 'hybrid-v2-first': v2 first. detect_and_observe_v2 returns every
        # candidate, rejects included ("returned but unpublished"); the publish gate
        # is the one observe() applies to the classical cascade and the replay before
        # offering (replay_vision.obs_row) -- without it the pad offered 28 sightings a
        # frame to the fusion (Frodo 0088_watch, 2026-09-20). _v2_accepted is a subset
        # of the verified, so the fall-through decision is unchanged by it.
        obs = self._v2_published(img_bgr, **_ukw(upright))
        if mode == 'v2' or _v2_accepted(obs):
            return self._far_bound(obs)
        # v2 has no trusted pose on this frame (the clipped ring, say), so the
        # classical fits run on the SAME frame. Theirs are returned when they found
        # anything -- as gate_hold returns the classical sighting there -- and v2's
        # own bearings when they did not, so the frame is not silenced outright.
        second = self._observe_all_classical(self._classical_dets(detections, img_bgr),
                                             img_bgr=img_bgr, **_ukw(upright))
        return self._far_bound(second if second else obs)

    def _observe_all_v1pv2(self, detections, img_bgr, upright=None):
        """observe_all's V1pV2 branch (a pure move out of observe_all, 2026-10-13, so the learned
        mode's fallback runs exactly it): the classical fits first, byte for byte what mode
        'classical' does, then v2 per blob (_merge_v2_into), the far bound LAST on the merged
        list -- it binds on the classical rows `_merge_v2_into` returns untouched as much as on
        v2's (FAR_PUBLISH_MAX_RANGE_M) -- the union dedup and the near-field pad rule."""
        img_raw = img_bgr
        img_bgr = self._expo(img_bgr)          # DET_V3_EXPOSURE_NORM: the frame itself when off or not bright
        first = self._observe_all_classical(self._classical_dets(detections, img_bgr, **_ukw(upright)),
                                            img_bgr=img_bgr, **_ukw(upright))
        out = union_dedup(self._far_bound(self._merge_v2_into(first, img_bgr, **_ukw(upright))))
        if V3_NF_CORNER_OUTER_WITHHOLD:
            out = [o for o in out if not nf_corner_outer_withheld(o)]
        if DET_V3_NF_PAD_SUPPRESS:
            drop = set(nf_pad_withheld(out, img_bgr.shape[0]))
            if drop:
                VIS_OBSERVE_STATS['nf_pad_withheld'] = VIS_OBSERVE_STATS.get('nf_pad_withheld', 0) + len(drop)
                out = [o for i, o in enumerate(out) if i not in drop]
        if V3_STACKED_RIGID:
            out = self.stacked_rigid(out, getattr(self, '_v2_frame_all', None), **_ukw(upright))
        if V3_WARM_FALLBACK and not getattr(self, '_warm_child', False):
            out = self._warm_fallback(img_raw, out, upright)
        return out

    def _warm_fallback(self, img_raw, out, upright=None):
        """DET_V3_WARM_FALLBACK: a frame whose red ring is clipped to yellow (warm_recolour) goes, recoloured, through
        V1pV2 on a detector of its own (make_net_publisher: its own v2 memo and localize-filter tracks, which see every
        frame that triggers); its range-trusted rows, less the outer-edge fits (WARM_OUTER_METHODS), replace this frame's
        list when that list has none. The C++ twin is FrameDriver::frame's warm_ block (test_frame_driver_native holds
        them equal)."""
        fn = getattr(self, '_warm_native', None)
        if fn is None:
            try:
                import gate_v2_native
                fn = gate_v2_native._native_module().warm_recolour
            except (ImportError, AttributeError):
                fn = False
            self._warm_native = fn
        args = (V3_WARM_ABOVE, V3_EXPOSURE_NORM_SIGMA_PX, V3_WARM_R_MIN, V3_WARM_G_MIN, V3_WARM_GB_MIN)
        rc, used = fn(img_raw, *args) if fn else warm_recolour(img_raw, *args)
        if not used:
            return out
        sub = getattr(self, '_warm_sub', None)
        if sub is None:
            sub = self._warm_sub = make_net_publisher(self)
            sub._warm_child = True
        alt = sub._observe_all_v1pv2([], rc, **_ukw(upright))
        VIS_OBSERVE_STATS['warm_ran'] = VIS_OBSERVE_STATS.get('warm_ran', 0) + 1
        if any(getattr(o, 'range_trusted', False) for o in out):
            return out
        t = [o for o in alt if getattr(o, 'range_trusted', False) and o.method not in WARM_OUTER_METHODS]
        if not t:
            return out
        VIS_OBSERVE_STATS['warm_used'] = VIS_OBSERVE_STATS.get('warm_used', 0) + 1
        return t

    def stacked_rigid(self, out, v2_all, upright=None):
        """DET_V3_STACKED_RIGID / DET_NET_STACKED_RIGID: the frame's published list with gate 9's joint sighting
        added and the rows it contradicts replaced (gate_nine_stage.apply). `v2_all`: the frame's v2
        observations, each carrying the GateCorners it was made of (`_v2_gc`), rejected ones included."""
        import gate_nine_stage
        gcs = [o._v2_gc for o in (v2_all or []) if getattr(o, '_v2_gc', None) is not None]
        return gate_nine_stage.apply(sys.modules[__name__], out, gcs, upright, suppress=STACKED_RIGID_SUPPRESS)

    def _far_bound(self, obs):
        """THE FAR BOUND (FAR_PUBLISH_MAX_RANGE_M, 18 m), on everything this frame publishes.

        Applied to the FINAL list of `observe_all`, so it reaches every sighting whatever
        made it -- v2's, and the classical rows `_merge_v2_into` hands through untouched.
        A sighting past the bound is DEMOTED, never deleted: the bearing is the half of it
        that was never in doubt, and deleting the row would cost a fix the mode is there to
        keep. `range_trusted` is cleared, `reliable` with it, the gate normal is dropped
        (map_fusion will not fuse attitude off an untrusted sighting) and the reason goes
        into `localize_reason` -- the same channel the acceptance filter's nine refusals
        use, which is why the quick-look prints it without knowing this rule exists.

        `range_m` itself is LEFT ON the observation. It is what the refusal is ABOUT, every
        consumer already reads `range_trusted` before reading it, and a log that has thrown
        the number away cannot say how far the gate it refused was.
        """
        for o in obs:
            # getattr, not attribute access: `observe_all`'s routing tests stand plain
            # objects in for observations, and a rule about ranges must not be what decides
            # whether a mode returns the right list.
            if not getattr(o, 'range_trusted', False):
                continue
            r = getattr(o, 'range_m', None)
            if r is None or r != r or r <= FAR_PUBLISH_MAX_RANGE_M:
                continue
            o.range_trusted = False
            o.reliable = False
            o.normal_body_xyz = None
            o.localize_reason = 'far %.0fm >%.0fm' % (r, FAR_PUBLISH_MAX_RANGE_M)
            VIS_OBSERVE_STATS['far_bound'] += 1
        return obs

    def rs_correct(self, obs, motion, img_shape):
        """DET_RS_CORRECT: this frame's published list moved to its capture time with the frame's
        `motion` (rolling_shutter.MotionHint, or its tuple; None = nothing to do), then -- in every
        mode that applies the far bound -- the far bound again on the corrected ranges (the first
        pass ran on the uncorrected ones inside observe_all, or in the C++ frame). The caller, the
        vision worker, passes the hint per frame; nothing here reads the estimator. Off, or with no
        hint, the list is returned untouched (the same object)."""
        if motion is None or not obs or not rs_enabled():
            return obs
        if rs_correct_observations(obs, motion, img_shape) and detector_mode() != 'classical':
            self._far_bound(obs)
        return obs

    def _stacked_pair_demote(self, v2_all, first):
        """A pair v2 has SPLIT must not be published as ONE gate by the classical stage.

        THE DEFECT, measured on 0134_auto f1572 (t = 52.4 s): the double gate is one red
        object two frames tall, and the classical cascade fits the TOP frame of it as a
        single square and reads 11.8 m, while v2's two halves read 22.4 m and 22.9 m and the
        pair really is ~66 px per gate. Half the true range is not caught by the far bound
        (FAR_PUBLISH_MAX_RANGE_M, 20 m) -- 11.8 is comfortably inside it -- and
        `_merge_v2_into`'s own rule then makes it worse: v1's row is range-trusted, so v2's
        correct halves are the ones dropped. A range wrong by 2x offered to map_fusion is
        the single worst thing this detector can emit.

        THE RULE. When v2 has split a component into a stacked pair -- two candidates
        flagged `stacked_half`, in the same columns, one above the other, taken from v2's
        list BEFORE the publish gate -- every CLASSICAL-origin pose whose blob lies mostly
        inside that pair's union is DEMOTED to bearing-only, exactly as `_far_bound`
        demotes a far one: `range_trusted`
        cleared, `reliable` with it, the gate normal dropped, and the reason in
        `localize_reason` so the renderer and the logs say why. The bearing is the half of
        v1's fit that was never in doubt, and nothing is deleted.

        WHY MOSTLY-INSIDE AND NOT IoU: v1's fit on ONE gate of the pair has IoU ~0.5 with
        the pair, which is under MERGE_IOU and is precisely the case to catch; the share of
        v1's OWN blob that lies in the pair is ~1 whether it fitted one frame or both.
        A majority (> 0.5) is the test -- a ratio, so it is scale-free.

        WHERE: inside `V1pV2` only, and BEFORE the merge rule runs, which is what
        makes the two halves publishable -- with v1's row no longer range-trusted, the
        "v1 saw it and could not range it" branch lets v2's ranged halves through, and
        v1's own row still goes out. Mode `classical` never calls this, so the classical
        detector on its own is untouched.

        THE SECOND RULE: A TALL BLOB v2 COULD NOT RESOLVE (0044_manual_fuck_wifi f1770).
        The rule above keys on v2 having SPLIT the pair, and v2 can fail on any given
        frame: at f1770 the pair's two openings were both refused by the halo test and
        carved out as nested gates, the split never fired, and the classical fit on the
        whole stack -- 14.4 m against a truth near 28 -- was published unopposed. The
        segmenter still SAW the object: one component 70 px wide and 129 tall, two gates
        tall for its width, that it could not turn into a pose.

        So: a CLASSICAL pose whose blob lies mostly inside a v2 candidate at least
        STACKED_TALL_MIN_HW times as tall as it is wide, which is not itself a stacked
        half and which v2 could not resolve, is demoted the same way, with
        `localize_reason` = 'tall blob: unresolved'. The user's rule, and the reason this
        is worth a lost fix: a v1 SINGLE fit on a TWO-GATE-TALL blob may never reach the
        map with a range. A bearing off it is fine and is what is left.

        COULD NOT RESOLVE is the guard that keeps a real tall gate safe. A single gate
        seen obliquely is genuinely tall -- at f1770 the near-left one is 69x234, h/w 3.4
        -- and v2 fits it at 9.66 m and trusts the range. So the blob is unresolved only
        when NEITHER it NOR any v2 candidate that mostly contains it carries a trusted
        range; one of v2's own trusted fits over that object is v2 resolving it, and
        nothing is demoted. At f1770 that leaves the near-left gate alone (v2's 9.66 m
        fit covers both of the tall strong-mask pieces inside it) and takes the stack,
        where the only v2 candidates are two pruned far-gate carvings with no pose.
        """
        halves = [o for o in v2_all
                  if _v2_stacked_half(o) and getattr(o, 'bbox_used', None) is not None]
        if len(halves) < 2:
            return first
        # Group the halves into pairs: two halves of one object share their columns. The
        # segmenter cut one bbox in two, so their x ranges are identical up to the pixels
        # each half actually holds; a majority overlap in x is the test, and it is a ratio.
        groups = []
        for h in halves:
            hx1, _, hx2, _ = (float(v) for v in h.bbox_used)
            for g in groups:
                gx1, _, gx2, _ = (float(v) for v in g[0].bbox_used)
                ov = min(hx2, gx2) - max(hx1, gx1)
                if ov > 0.5 * min(hx2 - hx1, gx2 - gx1):
                    g.append(h)
                    break
            else:
                groups.append([h])
        n = 0
        for g in groups:
            if len(g) < 2:
                continue                      # one half alone is not a pair
            bb = [[float(v) for v in o.bbox_used] for o in g]
            union = (min(b[0] for b in bb), min(b[1] for b in bb),
                     max(b[2] for b in bb), max(b[3] for b in bb))
            for o in first:
                if _is_v2_observation(o) or getattr(o, 'bbox_used', None) is None:
                    continue
                if not getattr(o, 'range_trusted', False):
                    continue                  # already bearing-only: nothing to refuse
                if _bbox_inside_frac(o.bbox_used, union) <= 0.5:
                    continue
                o.range_trusted = False
                o.reliable = False
                o.normal_body_xyz = None
                o.localize_reason = 'stacked pair: v2 split'
                n += 1
        VIS_OBSERVE_STATS['stacked_demote'] += n
        return self._tall_blob_demote(v2_all, first)

    def _tall_blob_demote(self, v2_all, first):
        """The second rule of `_stacked_pair_demote` -- see its docstring. A classical
        pose on a blob v2 saw as TWO GATES TALL and could not resolve is bearing-only."""
        tall, trusted = [], []
        for o in v2_all:
            bb = getattr(o, 'bbox_used', None)
            if bb is None:
                continue
            b = [float(v) for v in bb]
            if getattr(o, 'range_trusted', False):
                trusted.append(b)
            if _v2_stacked_half(o):
                continue              # the pair rule above owns these
            bw, bh = b[2] - b[0], b[3] - b[1]
            if bw > 0.0 and bh >= STACKED_TALL_MIN_HW * bw:
                tall.append((b, o))
        n = 0
        for b, o in tall:
            # v2 resolved it if IT carries a trusted range, or if one of v2's trusted fits
            # mostly contains it -- the near-left oblique single at f1770, whose two tall
            # strong-mask pieces both lie inside v2's own 9.66 m fit of the whole gate.
            if getattr(o, 'range_trusted', False):
                continue
            if any(_bbox_inside_frac(b, t) > 0.5 for t in trusted if t is not b):
                continue
            for p in first:
                if _is_v2_observation(p) or getattr(p, 'bbox_used', None) is None:
                    continue
                if not getattr(p, 'range_trusted', False):
                    continue          # already bearing-only: nothing to refuse
                if _bbox_inside_frac(p.bbox_used, b) <= 0.5:
                    continue
                p.range_trusted = False
                p.reliable = False
                p.normal_body_xyz = None
                p.localize_reason = 'tall blob: unresolved'
                n += 1
        VIS_OBSERVE_STATS['tall_demote'] += n
        return first

    def _merge_v2_into(self, first, img_bgr, upright=None):
        """`V1pV2`: every classical fit, plus v2 ONLY on blobs v1 did not fit.

        Per BLOB, not per frame. `first` is the classical stage's list, returned
        UNCHANGED and in full -- nothing v1 published can be displaced, reordered out of
        the largest-area-first contract, or dropped, so by construction this mode cannot
        lose a fix the `classical` mode would have made (the harness calls that FLOOR,
        and it is 0 for this mode by construction rather than by measurement).

        WHY, measured (tools/replay/reports/v2_flights_2026-09-19/board_vs_checkout.md
        SS2.3, runs 0122-0129):

        * `hybrid-v2-first` hands the WHOLE FRAME to v2 as soon as one candidate has a
          pose v2 trusts. On 0124 and 0126 that claimed 24.3 % and 46.3 % of frames for
          6.8 % and 8.1 % of the ranged fixes -- frames the classical cascade would have
          fitted. Those two runs, and 0127 (49.8 % of frames for 22.2 % of the fixes),
          are the three shortest runs of the session.
        * `hybrid-v1-first` cannot do that, but it is also per frame: a frame where v1
          fitted the near gate never reaches v2, so the far or occluded gate in the same
          frame is never seen. v2's whole reason to exist is the clipped and merged rings
          v1 drops (GATE_DETECTOR_V2.md), and those are usually NOT the largest blob.

        THE RULE, per blob, on the classical observations that overlap this v2 one by
        more than MERGE_IOU:

          * one of them is RANGE-TRUSTED -> drop v2's. v1 is the measured-good detector
            (POISON 700 / 8396 range-trusted emissions against v2's 1413 / 6005; corner
            jitter p90 7-9 px against 15-48 px; `reports/v1v2/summary.md`), and choosing
            between two poses by consistency is a later change that has to be measured
            first, not guessed at here.
          * they are all BEARING-ONLY and v2's is range-trusted -> publish v2 as well.
            v1 has said "there is a gate there and I cannot range it"; v2's range is the
            thing v1 is missing, and v1's own row still goes out untouched, so this
            cannot cost a fix. MEASURED: with these dropped too, V1pV2 scored
            GAIN 28 against hybrid-v1-first's 97 over the nine sessions -- it was
            throwing away most of what it exists to add (reports/v1v2_flightpath).
          * neither is range-trusted -> drop v2's. Two bearings on one blob is one more
            of map_fusion's four joint-assignment slots for no new information.

        Either way every classical observation is published, which is the FLOOR = 0
        guarantee; the rule only ever decides whether v2's copy joins it.

        Cost: both stages run on every frame, so this is the most expensive mode --
        classical ms + v2 ms. The two stages share this frame's strong red mask
        (`_shared_strong`, SPEED.md row 15), so the mask is paid for once, not twice.
        """
        obs = self._v2_published(img_bgr, **_ukw(upright))
        if not first:
            return obs
        # A STACKED PAIR v2 has split is not a blob v1 may publish as one gate. Run first,
        # so the rule below sees v1's row on such a pair as the bearing-only row it now is
        # and lets v2's two ranged halves through (`_stacked_pair_demote`).
        first = self._stacked_pair_demote(getattr(self, '_v2_frame_all', obs), first)
        if V3_LOOSE_FIT_YIELDS:
            first = _loose_fit_yield(obs, first)    # a loose classical corner fit yields to v2's
        add = []
        for o in obs:
            iou_same = V3_CHROMA_SAME_BLOB_IOU if _v3_chroma(o) else MERGE_IOU   # DET_V3_CHROMA_SAME_BLOB_IOU
            same = [p for p in first if _bbox_iou(o.bbox_used, p.bbox_used) > iou_same]
            if not same:
                add.append(o)                       # a blob the classical stage never saw
            elif o.range_trusted and not any(p.range_trusted for p in same):
                add.append(o)                       # v1 saw it and could not range it
        if not add:
            return first
        out = list(first) + add
        # observe_all's contract is largest-area-first (nearest-first); consumers that
        # take "the active gate" take out[0] (score_all_gates, map_fusion's joint cap).
        out.sort(key=lambda o: o.area_px if o.area_px is not None else 0.0, reverse=True)
        return out

    def _v2_published(self, img_bgr, upright=None):
        """v2's output for one frame as it goes on the wire, in the order the offline
        tools apply it: detect_and_observe_v2 -> the ACCEPTANCE FILTER -> the publish
        gate. Shared by every v2-bearing mode so they cannot drift apart."""
        obs = self.detect_and_observe_v2(img_bgr, **_ukw(upright))
        # Every candidate v2 found this frame, BEFORE the acceptance filter, the publish
        # gate and the cap. Only `_stacked_pair_demote` reads it, and it needs this list
        # rather than the published one: that a component is TWO GATES is a fact about the
        # image, and a half the publish gate withholds -- too far to range, too few
        # persistence hits -- does not make the pair one gate again.
        self._v2_frame_all = [o for o in obs if not _v3_chroma(o) and not _v3_union(o) and not _v3_cref(o)]   # flown candidates only
        obs = self._v2_localize(obs, img_bgr, **_ukw(upright))
        if DET_VERIFIED_ONLY:
            obs = [o for o in obs if _observation_verified(o)]
        return self._v2_cap(obs, **_ukw(upright))

    def _v2_cap(self, obs, upright=None):
        """What v2 may OFFER in one frame (see DET_V2_MAX_SIGHTINGS / DET_V2_MAX_BEARING).

        Three rules, applied to an already largest-area-first list:

        1. A bearing-only sighting on a blob that ALSO produced a range-trusted one is
           dropped. Two rows for one blob cost two of map_fusion's four joint-assignment
           slots and the second carries no range -- "bearing-only only where a trusted
           range was impossible".
        2. At most DET_V2_MAX_BEARING bearing-only sightings, largest first. 75 % of what
           the board offered was pose-less; the rays are useful, eleven of them are not.
           A STACKED HALF DOES NOT COUNT AGAINST THIS CAP, for the reason it is already
           exempt from the segmenter's candidate cap and its range prune
           (gate_v2_core.hpp GateCandidate::stacked_half): the pair is ONE object the
           segmenter has identified, and each half is half the size of it, so under a
           LARGEST-FIRST cap a pair is systematically the first thing dropped -- it loses
           to any single blob the same object's size. MEASURED at 0077_manual_flight
           f2040 and 0079_manual_flight_3 f2400: both halves pass the verdict as `gate`
           on their own ring (8 and 6 refiner-confirmed corners, ring fill 1.10-1.19),
           both are `_observation_verified`, and both are then cut here by two larger
           single bearings, so v2 draws and fuses NOTHING on a pair it read correctly.
           Past 20 m a half can only ever be a bearing, so this cap is the only thing
           between the split and the map; inside 20 m the halves are range-trusted and
           rule 2 never reaches them. The TOTAL cap (rule 3) still does.
        3. At most DET_V2_MAX_SIGHTINGS sightings in total, largest first -- so the
           nearest gates are what survive a cap, as they do under the classical budget.

        Range-trusted sightings are never dropped by rules 1 or 2; only the total cap can
        reach them, and only after every bearing-only one has already gone.
        """
        if not obs:
            return obs
        xr = [o for o in obs if o.method == 'v2+xray']       # the x-ray arm's: outside the caps
        if xr:
            obs = [o for o in obs if o.method != 'v2+xray']
        cr = [o for o in obs if _v3_cref(o)]                 # DET_V3_CREF's: outside the caps
        if cr:
            obs = [o for o in obs if not _v3_cref(o)]
        un = [o for o in obs if _v3_union(o)]                # DET_V3_UNION_ARMS': outside the caps
        if un:
            obs = [o for o in obs if not _v3_union(o)]
        ch = [o for o in obs if _v3_chroma(o)]               # DET_V3_SEG_CHROMA's: outside the caps
        if ch:
            obs = [o for o in obs if not _v3_chroma(o)]
        n0 = len(obs)
        ranged = [o for o in obs if o.range_trusted and not _v2_gravity_pose(o)]
        if ranged and DET_V2_MAX_BEARING != 0:
            boxes = [o.bbox_used for o in ranged]
            obs = [o for o in obs
                   if o.range_trusted
                   or not any(_bbox_iou(o.bbox_used, b) > MERGE_IOU for b in boxes)]
        if DET_V2_MAX_BEARING >= 0:
            kept, n_bear = [], 0
            for o in obs:                       # already largest-area-first
                if not o.range_trusted and not _v2_stacked_half(o):
                    if n_bear >= DET_V2_MAX_BEARING:
                        continue
                    n_bear += 1
                kept.append(o)
            obs = kept
        if DET_V2_MAX_SIGHTINGS > 0 and len(obs) > DET_V2_MAX_SIGHTINGS:
            obs = obs[:DET_V2_MAX_SIGHTINGS]
        if len(obs) != n0:
            VIS_OBSERVE_STATS['v2_capped'] += n0 - len(obs)
        # DET_V3_SEG_CHROMA: a chroma sighting goes out only where no published flown v2 sighting
        # (nor an earlier chroma one) is the same blob, IoU > MERGE_IOU (publish_v2.cpp, the same rule)
        s = cref_tilt_sin()
        n_flown = len(obs)
        for o in ch:
            if not any(_bbox_iou(o.bbox_used, q.bbox_used) > V3_CHROMA_SAME_BLOB_IOU
                       and not (s > 0.0 and i < n_flown and not _upright(q, s, upright)) for i, q in enumerate(obs)):
                obs.append(o)
        # DET_V3_CREF: blocked only by an UPRIGHT published sighting of the same blob (publish_v2.cpp)
        if s > 0.0:
            for o in cr:
                if not any(_bbox_iou(o.bbox_used, q.bbox_used) > MERGE_IOU and _upright(q, s, upright) for q in obs):
                    obs.append(o)
        # DET_V3_UNION_ARMS: the same rule after the chroma ones (publish_v2.cpp, the same order)
        for o in un:
            if not any(_bbox_iou(o.bbox_used, q.bbox_used) > MERGE_IOU for q in obs):
                obs.append(o)
        return obs + xr

    def _v2_localize(self, obs, img_bgr, upright=None):
        """DET_V2_LOCALIZE_FILTER: gate_localize_filter_v2 on the FLIGHT path (see the
        flag's block). Every v2 pose the nine tests or the 3-of-10 persistence refuse is
        DEMOTED to bearing-only in place -- range_trusted cleared and the gate normal
        dropped with it -- and the reason kept in `localize_reason`. Nothing is deleted
        here; the publish gate downstream is what deletes.

        The whole frame goes in, publishable or not, because the filter is stateful and
        its tracks must be built from what the detector saw, not from what survived a
        later screen. A failure to build or run it is said once and the frame passes
        through unfiltered: a detector fault must not silence the gate source in flight.
        """
        if not DET_V2_LOCALIZE_FILTER or not obs:
            return obs
        filt = self._v2_filter()
        if filt is None:
            return obs
        pairs = [(o, getattr(o, '_v2_gc', None)) for o in obs]
        pairs = [(o, g) for o, g in pairs if g is not None]
        if not pairs:
            return obs
        k = self._v2_filter_k
        self._v2_filter_k += 1
        # DET_V3_SEG_CHROMA's candidates go through their OWN filter (publish_v2.cpp): the flown
        # filter sees exactly the list it always saw.
        flown = [p for p in pairs if not _v3_chroma(p[0]) and not _v3_union(p[0]) and not _v3_cref(p[0])]
        chroma = [p for p in pairs if _v3_chroma(p[0]) and not _v3_union(p[0])]
        union = [p for p in pairs if _v3_union(p[0])]     # DET_V3_UNION_ARMS: a third filter
        cref = [p for p in pairs if _v3_cref(p[0])]       # DET_V3_CREF: a fourth
        out_pairs, out_res = [], []
        try:
            for part, f in ((flown, filt), (chroma, None), (union, None), (cref, None)):
                if part is chroma:
                    if not chroma:
                        continue
                    if getattr(self, '_v3_chroma_filter', None) is None:
                        import gate_localize_filter_v2 as glf
                        self._v3_chroma_filter = glf.LocalizeFilter(localize_config())
                    f = self._v3_chroma_filter
                if part is union:
                    if not union:
                        continue
                    if getattr(self, '_v3_union_filter', None) is None:
                        import gate_localize_filter_v2 as glf
                        self._v3_union_filter = glf.LocalizeFilter(localize_config())
                    f = self._v3_union_filter
                if part is cref:
                    if not cref:
                        continue
                    if getattr(self, '_v3_cref_filter', None) is None:
                        import gate_localize_filter_v2 as glf
                        self._v3_cref_filter = glf.LocalizeFilter(localize_config())
                    f = self._v3_cref_filter
                verdicts = [_V2Label(o.verdict or 'gate') for o, _ in part]
                ukw = {} if upright is None else {"upright": upright}   # the flown call, exactly, without one
                res = f.update(k, [_v2_filter_view(o, g) for o, g in part], verdicts, FX,
                               img_bgr=img_bgr, K=CAMERA_MATRIX, **ukw)
                out_pairs += part
                out_res += list(res)
        except Exception as e:                   # noqa: BLE001  never take the frame down
            if self._v2_filter_err != repr(e):
                self._v2_filter_err = repr(e)
                print('[DET_V2_LOCALIZE_FILTER] not run on this frame: %r' % (e,), flush=True)
            return obs
        for (o, _g), r in zip(out_pairs, out_res):
            ok, why = (bool(r[0]), str(r[1])) if isinstance(r, tuple) else (bool(r), '')
            o.localize_reason = why
            if ok or not o.range_trusted:
                continue
            # Refused. The BEARING is untouched -- it was never in doubt -- and the RANGE
            # and the ATTITUDE are. Dropping the normal here is what stops map_fusion
            # levering pitch off a pose this filter has just refused: H3, 1.5-4.3 deg of
            # ESKF-vs-FC pitch in every one of the seven 2026-09-19 runs while roll stayed
            # under 0.35 deg.
            o.range_trusted = False
            o.reliable = False
            o.normal_body_xyz = None
            VIS_OBSERVE_STATS['v2_demoted'] = VIS_OBSERVE_STATS.get('v2_demoted', 0) + 1
        return obs

    def _v2_filter(self):
        """The frame-to-frame LocalizeFilter, built once. None when the module will not
        import (said once, then the path runs unfiltered rather than going silent)."""
        if self._v2_filter_obj is not None:
            return self._v2_filter_obj
        if self._v2_filter_err is not None:
            return None
        try:
            import gate_localize_filter_v2 as glf
            self._v2_filter_obj = glf.LocalizeFilter(localize_config())
        except Exception as e:                   # noqa: BLE001
            self._v2_filter_err = repr(e)
            print('[DET_V2_LOCALIZE_FILTER] not available (%r); v2 poses are unfiltered'
                  % (e,), flush=True)
            return None
        return self._v2_filter_obj

    def _classical_dets(self, detections, img_bgr, upright=None):
        """The detections the classical stage runs on. Under DET_CORNERS_V2 `detect()`
        returns v2's contour-less stubs and the cascade needs contours, holes and the
        mask, so the frame goes through `_detect_hsv` -- exactly what
        `gate_hold.GateMeasurement.measure` does for the single gate, and sharing this
        frame's strong red mask with v2's segmentation (`_shared_strong`, SPEED.md row
        15), so it pays for the contours and not a second mask."""
        return self._detect_hsv(img_bgr) if DET_CORNERS_V2 else detections

    def _observe_all_classical(self, detections, img_bgr=None, upright=None):
        """`observe_all`'s classical (v1) cascade, exactly as it was -- split out
        under its own name for ONE reason: so the native detector
        (gate_native.NativeGateDetector) can replace the C++-backed cascade
        without overriding `observe_all` itself and thereby shadowing the
        DET_CORNERS_V2 dispatch above. That shadowing is what made `--gate-map`
        with a v2 mode and `--native detector/both` refuse at parse time: the map
        run's every-blob path is `observe_all`, and the native class's copy of it
        had no v2 branch. Nothing else moved; the flag-off path is byte-identical."""
        gate_dets = [d for d in detections if d.label in GATE_PROMPTS]
        gate_dets.sort(key=lambda d: d.area if d.area is not None else 0.0, reverse=True)
        # Wall-clock anytime budget (see VIS_OBSERVE_BUDGET_MS block above):
        # process nearest-first and stop when the budget expires, returning the
        # observations completed so far. The far tail is dropped, never the
        # active (largest) gate. "0" = unbounded legacy behaviour.
        VIS_OBSERVE_STATS['calls'] += 1
        budget_s = VIS_OBSERVE_BUDGET_MS * 1e-3
        t_dead = (time.perf_counter() + budget_s) if budget_s > 0.0 else None
        obs = []
        for k, d in enumerate(gate_dets):
            if t_dead is not None and k > 0 and time.perf_counter() > t_dead:
                VIS_OBSERVE_STATS['truncated'] += 1
                # Per-FRAME when the budget bites (RACE_DEFAULTS ships
                # VIS_OBSERVE_BUDGET_MS=25, so it is live), i.e. up to ~25 Hz
                # from the detector worker -- FLIGHT_TRACE-gated, default OFF.
                # Nothing is lost: VIS_OBSERVE_STATS['truncated'] above is the
                # durable count and is unconditional.
                if FLIGHT_TRACE:
                    print('[VIS_OBSERVE_BUDGET] truncated %d/%d detections '
                          '(budget %.0f ms)' % (k, len(gate_dets),
                                                VIS_OBSERVE_BUDGET_MS))
                break
            o = self.observe(d, img_bgr=img_bgr, **_ukw(upright))
            # observe() may REFUSE a blob outright (DET_MERGEGUARD: a near,
            # unclipped, non-square blob that no corner fit would accept is a
            # broken segmentation, and its bbox centroid is a confidently wrong
            # bearing -- see the firing site). A refusal is a dropped detection,
            # not an observation with missing fields.
            if o is not None:
                obs.append(o)
        # inside ~4 m the ring is clipped and nothing above ranges it: the opening's
        # edges as lines do (partial fit), one observation per frame, replacing the
        # largest clipped blob's bearing-only one
        if DET_PUBLISH_PARTIAL and img_bgr is not None and gate_dets and gate_dets[0].clipped \
                and float(gate_dets[0].area or 0.0) >= self.near_clip_min_area_px \
                and not any(o.range_trusted and o.bbox_used == tuple(gate_dets[0].bbox_xyxy) for o in obs):
            o = self.observe_partial(gate_dets, img_bgr, **_ukw(upright))
            if o is None and V3_PARTIAL_DIM:
                o = self.observe_partial_dim(gate_dets, img_bgr, **_ukw(upright))
            if o is not None:
                obs = [x for x in obs if x.bbox_used != tuple(gate_dets[0].bbox_xyxy)] + [o]
        # Final range sanity: drop any observation that still back-projects past
        # the physical course length (e.g. a bbox-only path on a small blob).
        return [o for o in obs if o.range_m <= self.max_range_m]

    def partial_dim_dets(self, gate_dets, img_bgr):
        """DET_V3_PARTIAL_DIM: the gate blobs of the widened mask (partial_dim_mask over the frame's own mask,
        gate_dets[0].mask), extracted as detect() does, largest first."""
        m = partial_dim_mask(img_bgr, gate_dets[0].mask)
        h, w = img_bgr.shape[:2]
        out = []
        for bbox, area, contour, holes in _hsv_contours(
                img_bgr, _RED_HSV_RANGES, with_holes=True, mask=m, plausible_min_area=self.min_gate_area,
                plausible_min_dim=self.min_gate_dim, plausible_max_aspect=self.max_gate_aspect):
            if area > h * w * self.max_area_frac:
                continue
            out.append(Detection(bbox_xyxy=bbox, confidence=min(1.0, area / 2000.0), label=GATE_LABEL, area=area,
                                 contour=contour, clipped=_bbox_touches_border(bbox, w, h), holes=holes, mask=m))
        out.sort(key=lambda d: d.area if d.area is not None else 0.0, reverse=True)
        return out

    def observe_partial_dim(self, gate_dets, img_bgr, upright=None):
        """DET_V3_PARTIAL_DIM: observe_partial on the widened mask's blobs, when its largest is clipped and at
        least (1 + DET_V3_PARTIAL_DIM_GROW) x the flown largest blob; nf_feature `partial-dim-<members>`."""
        dd = self.partial_dim_dets(gate_dets, img_bgr)
        if not dd or not dd[0].clipped:
            return None
        if float(dd[0].area or 0.0) < (1.0 + V3_PARTIAL_DIM_GROW) * float(gate_dets[0].area or 0.0):
            return None                     # the widened mask did not restore a ring: speckle, not a dim member
        o = self.observe_partial(dd, img_bgr, **_ukw(upright))
        if o is None:
            return None
        n = o.normal_body_xyz
        if abs(float(n[0])) < V3_PARTIAL_DIM_COS_MAX_OFF * math.sqrt(float(n[0]) ** 2 + float(n[1]) ** 2 + float(n[2]) ** 2):
            return None                     # an oblique fit: where the widened mask was wrong
        o.nf_feature = "partial-dim-" + o.nf_feature[len("partial-"):]
        return o

    def observe_partial(self, gate_dets, img_bgr, method="hsv", upright=None):
        """One partial observation for the frame from the clipped ring blobs, or None:
        both members (L, R) required; RANGED only with a horizontal edge, which fixes
        the height (two members alone give a head-on provisional position that the
        hold completes against its latched landmark, gate_hold.py -- nothing to
        complete it against here). The normal comes with it; the roll/pitch
        vertical check is the hold's (map_fusion's normal_tilted gate covers the map)."""
        lines, _region = partial_lines(img_bgr, gate_dets)
        if lines is None or "L" not in lines or "R" not in lines or not ("T" in lines or "B" in lines):
            return None
        if V3_PARTIAL_EDGE_ENDS and partial_edge_overrun(lines) > V3_PARTIAL_EDGE_ENDS_MAX:
            return None                     # a member is not the opening's side: red seen through it bounds it
        planes = {k: plane_from_line(v) for k, v in lines.items()}
        dv = partial_vertical(planes, upright)        # partial_geometry unless DET_V3_PARTIAL_UPRIGHT
        if dv is None:
            return None
        pos_cam, n_cam = partial_solve(planes, dv, GATE_INNER_HALF_M)
        if pos_cam is None:
            return None
        rms = math.sqrt(sum(v["rms"] ** 2 * v["n"] for v in lines.values()) / sum(v["n"] for v in lines.values()))
        p = _camera_pos_to_body(pos_cam)
        r = float(np.linalg.norm(p))
        # the members' separation at their mean row, in px: the range's lever (the
        # inner fit's hole_px), so the per-fit sigma has the same form
        L, R = lines["L"], lines["R"]
        y_mid = 0.5 * (L["p0"][1] + R["p0"][1])
        x_at = lambda f: f["p0"][0] + (y_mid - f["p0"][1]) * f["v"][0] / (f["v"][1] if abs(f["v"][1]) > 1e-6 else 1e-6)  # noqa: E731
        span_px = max(abs(x_at(R) - x_at(L)), 1.0)
        ring = max((d for d in gate_dets if d.clipped), key=lambda d: float(d.area or 0.0))
        o = GateObservation(
            range_m=r, bearing_az_rad=math.atan2(p[1], p[0]), bearing_el_rad=math.atan2(p[2], math.hypot(p[0], p[1])),
            pos_body_xyz=p, bbox_used=tuple(ring.bbox_xyxy), method=method + "+partial",
            normal_body_xyz=_camera_to_body(n_cam), corners_px=None, reproj_error_px=rms,
            area_px=float(ring.area or 0.0), reliable=True, range_trusted=True, opening_center=True,
            nf_feature="partial-" + "".join(sorted(lines)), opening_verified=True,
            range_sigma_m=max(0.03 * r, _DET8_COV_SAFETY * r * max(rms, 0.5) / span_px),
            center_px=(float(x_at(L) + x_at(R)) / 2.0, float(y_mid)))
        if V3_PARTIAL_RANGE_CONDITIONING:
            partial_condition_demote(o, lines, upright)    # an ill-conditioned range goes out bearing-only
        return o

    def nearest_observation(self, observations):
        """Pick the NEAREST (active) gate from a set of observations using
        apparent blob AREA as the nearness cue, NOT the back-projected range.

        Rationale (receding-gate chain): when many gates line up toward the
        vanishing point, back-projected range is the noisiest axis and makes
        the "nearest" pick flicker between the true near gate and a far chain
        member frame-to-frame. Apparent area is monotonic and far less noisy --
        the near gate is reliably the biggest blob.
        Returns a single GateObservation, or None if the list is empty.

        DET_OPENING (2026-09-15): area alone picked the venue's RED STANDPIPES
        over the gate -- solid red furniture is compact enough to clear every
        geometric filter, and once it is the biggest reliable blob in frame it
        IS the active gate as far as this function is concerned. So blobs whose
        opening was DISPROVEN (opening_verified False: big enough to resolve an
        opening, and hollow where a gate must be hollow) are considered only
        when nothing else is left. True and None rank together -- None is
        "unknown" (clipped/small/test off), never evidence against a gate, so a
        clipped near gate is not demoted below a distant verified one.

        RELIABILITY IS NO LONGER A FILTER, only a tie-break (2026-09-15). It
        used to select the pool before area was consulted, which INVERTS in the
        near field: a clipped near gate is reliable=False BY CONSTRUCTION (its
        visible sliver's apparent size is meaningless), so any small reliable
        blob outranked it. Measured on flight.mkv frame 2023, that handed the
        active-gate channel a 7058 px standpipe over a 1.2e6 px gate filling
        the frame. Area already encodes nearness -- a far, tiny, unreliable
        gate cannot out-area a near one -- so the filter only ever fired in the
        case where it was wrong.
        """
        if not observations:
            return None
        not_disproven = [o for o in observations if o.opening_verified is not False]
        pool = not_disproven if not_disproven else observations
        return max(pool, key=lambda o: (o.area_px if o.area_px is not None else 0.0,
                                        bool(o.reliable)))

    def best_observation(self, detections, img_bgr=None):
        """Pick the gate-labeled detection most likely to be the ACTIVE gate
        and turn it into a GateObservation (position + orientation when
        resolvable). Returns None if no gate detection.

        Gates can visually overlap/occlude one another from some angles (the
        track has multiple gates and preview markers in frame at once), so
        "largest bbox" alone is not a reliable active-gate discriminator --
        a farther gate could appear larger than a nearer one that's partially
        hidden behind, or a preview marker could be misjudged as the target.
        The observed frames show a distinct glowing icon rendered INSIDE the
        active gate only (other red markers are plain outlines, no icon) --
        so when marker icon is detected, prefer the gate candidate whose
        bbox center is closest to the marker's bbox center. Falls back to
        largest-area gate candidate if no marker icon is detected in this
        frame.
        """
        gate_dets = [d for d in detections if d.label in GATE_PROMPTS]
        if not gate_dets:
            return None

        def area(d):
            x1, y1, x2, y2 = d.bbox_xyxy
            return max(0.0, x2 - x1) * max(0.0, y2 - y1)

        def center(d):
            x1, y1, x2, y2 = d.bbox_xyxy
            return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

        marker_dets = [d for d in detections if d.label == MARKER_LABEL]
        if marker_dets:
            mark = max(marker_dets, key=lambda d: d.confidence)
            mcx, mcy = center(mark)
            best = min(gate_dets, key=lambda d: (center(d)[0] - mcx) ** 2 + (center(d)[1] - mcy) ** 2)
        else:
            best = max(gate_dets, key=area)

        obs = self.observe(best, img_bgr=img_bgr)
        if obs is not None and obs.range_m > self.max_range_m:
            return None
        return obs


# DET_NATIVE (default OFF): the live path above in C++ (native/detector, built by
# `native/build.sh detector`; flight_client/gate_native.py). With it on, GateDetector,
# partial_lines, _inner_opening_corners, refine_quad_edges and estimate_pose_solvepnp are the
# native ones -- same outputs (checked by tools/native/detector_equiv.py), several times
# faster; a default-off experiment flag that the native path does not implement makes the
# import fail naming it. Off: nothing changes.
DET_NATIVE = params.get('DET_NATIVE')
if DET_NATIVE:
    import sys as _sys
    import gate_native as _gate_native
    _gate_native.install(_sys.modules[__name__])
