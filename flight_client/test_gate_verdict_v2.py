"""Tests for `gate_verdict_v2`: one case per rule, each drawn from a MEASURED
detection on session 0044 (see the module docstring and `VerdictConfig`).

The fixtures are duck-typed stand-ins for `gate_corners_v2.GateCorners` and
`gate_segment_v2.GateCandidate` -- the verdict layer reads attributes, never
types, so the tests need neither a calibration nor a decoded frame. The
synthetic images are drawn the way the venue measures: a red ring,
BGR (0, 0, 220), on the hall's grey, BGR (40, 40, 40) (same palette as
`test_gate_segment_v2`), which is what makes the red-dominance statistics
come out on the gate side of the thresholds.
"""

import os

import params                                         # noqa: E402

if params.get("AIGP_DRONE", live=True) is None:       # was os.environ.setdefault: AIGP_DRONE is a parameter now
    params.override({"AIGP_DRONE": "gollum"}, "test: test_gate_verdict_v2")   # gollum: the one calibration in this repository

import cv2
import numpy as np
import pytest

import gate_verdict_v2 as gv

BG = (40, 40, 40)
RED = (0, 0, 220)
W, H = 1920, 1080
K = gv._CONCENTRIC_K            # 1.4986 / 2.69875, D-14
FX = 1267.531247318257          # gollum's fx, camera_model.CAMERA_MATRIX[0, 0] (calibration/gollum/camera_intrinsics.json;
                                # bilbo's 1270.73 until 2026-09-24, a calibration this repository does not carry)


# ---------------------------------------------------------------- fixtures --
class FakeCand(object):
    """`bbox` is (x1, y1, x2, y2), x2/y2 exclusive -- the convention of
    `gate_segment_v2.GateCandidate` (gate_segment_v2.py:685), NOT (x, y, w, h).
    """

    def __init__(self, **kw):
        self.cid = kw.pop("cid", 0)
        self.area_px = kw.pop("area_px", 0.0)
        self.hole_area_px = kw.pop("hole_area_px", 0.0)
        self.hole_pts = kw.pop("hole_pts", None)
        self.bbox = kw.pop("bbox", (0, 0, 1, 1))
        self.touches = kw.pop("touches", {"left": False, "right": False,
                                          "top": False, "bottom": False})
        self.clipped = kw.pop("clipped", False)
        self.opening_ok = kw.pop("opening_ok", None)
        self.est_outer_side_px = kw.pop("est_outer_side_px", 100.0)
        self.split_from = kw.pop("split_from", None)
        self.merged_junk = kw.pop("merged_junk", False)
        self.mask = kw.pop("mask", None)
        self.trace = []
        assert not kw, kw


class FakePose(object):
    def __init__(self, range_m=10.0, reproj_max_px=1.0, n_pts=8, facing=1.0):
        self.range_m = range_m
        self.reproj_max_px = reproj_max_px
        self.rms_px = reproj_max_px * 0.5
        self.n_pts = n_pts
        self.facing = facing
        self.normal_cam = np.array([0.0, 0.0, -1.0])


class FakeGC(object):
    def __init__(self, uv8, cand, pose=None, pose_trusted=False):
        self.uv8 = np.asarray(uv8, np.float32)
        self.vis8 = (np.all(np.isfinite(self.uv8), axis=1) * 2).astype(int)
        self.src8 = ["quad"] * 8
        self.pose = pose
        self.pose_trusted = pose_trusted
        self.demoted = []
        self.reasons = []
        self.cand = cand


def square(cx, cy, side):
    h = side / 2.0
    return np.array([[cx - h, cy - h], [cx + h, cy - h],
                     [cx + h, cy + h], [cx - h, cy + h]], float)


def uv8_of(cx, cy, side, n_inner=4, n_outer=4):
    """Slots 0-3 INNER, 4-7 OUTER (D-01), concentric at k (D-14)."""
    uv = np.full((8, 2), np.nan, float)
    inner, outer = square(cx, cy, side * K), square(cx, cy, side)
    uv[:n_inner] = inner[:n_inner]
    uv[4:4 + n_outer] = outer[:n_outer]
    return uv


def gate_like(side=300.0, cx=960.0, cy=540.0, ring_fill=1.0, range_m=None,
              opening_ok=True, clipped=False, reproj=1.0, n_pts=8, facing=1.0,
              touches=None, n_inner=4, n_outer=4, pose=True, area_px=None,
              hole=True, est_side=None):
    """A detection whose every number sits where a real gate's measures."""
    outer_area = side * side
    filled = outer_area * ring_fill if area_px is None else (area_px + (outer_area * K * K))
    hole_area = outer_area * K * K if hole else 0.0
    ring_area = (outer_area - hole_area) * ring_fill
    est = side if est_side is None else est_side
    rng = (FX * gv._OUTER_M / est) if range_m is None else range_m
    cand = FakeCand(area_px=ring_area, hole_area_px=hole_area,
                    hole_pts=np.zeros((8, 2)) if hole else None,
                    bbox=(cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2),
                    touches=touches or {"left": False, "right": False,
                                        "top": False, "bottom": False},
                    clipped=clipped, opening_ok=opening_ok,
                    est_outer_side_px=est)
    p = FakePose(rng, reproj, n_pts, facing) if pose else None
    return FakeGC(uv8_of(cx, cy, side, n_inner, n_outer), cand, p,
                  pose_trusted=(pose and reproj <= 2.0 and n_pts >= 4))


def draw_gate(cx=960, cy=540, side=300):
    img = np.full((H, W, 3), BG, np.uint8)
    h = side // 2
    cv2.rectangle(img, (cx - h, cy - h), (cx + h, cy + h), RED, -1)
    hi = int(side * K) // 2
    cv2.rectangle(img, (cx - hi, cy - hi), (cx + hi, cy + hi), BG, -1)
    return img


def draw_solid(cx=960, cy=540, side=300):
    img = np.full((H, W, 3), BG, np.uint8)
    h = side // 2
    cv2.rectangle(img, (cx - h, cy - h), (cx + h, cy + h), RED, -1)
    return img


def draw_band(y0, red=True):
    """A red mass welded to the bottom border: the near gate at 1-2 m, and the
    take-off pad the airframe rule was actually measured on."""
    img = np.full((H, W, 3), BG, np.uint8)
    if red:
        cv2.rectangle(img, (0, int(y0)), (W - 1, H - 1), RED, -1)
    return img


# ------------------------------------------------------------ the C++ path --
# `gate_v2_native.install()` replaces `judge_all` ONLY, and only when it is given a frame
# (gate_v2_native.py:287); the C++ also needs the REAL dataclasses, not these duck-typed
# fixtures. So a test that has to see the native verdict goes through `judged()`, which
# converts the fixture and calls judge_all. Everything else keeps calling `gv.judge`, which
# is the frozen Python on both settings.
import params  # noqa: E402
NATIVE = bool(params.get("DET_V2_NATIVE", live=True))   # --param DET_V2_NATIVE=1 / params.override before the imports


def as_real(gc):
    """FakeGC/FakeCand -> gate_segment_v2.GateCandidate / gate_corners_v2.GateCorners."""
    import gate_corners_v2 as gc2
    import gate_segment_v2 as gs2
    c = gc.cand
    x1, y1, x2, y2 = [float(v) for v in c.bbox]
    box = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], np.float32)
    cand = gs2.GateCandidate(
        cid=c.cid, outer_pts=box, outer_all_pts=box,
        hole_pts=None if c.hole_pts is None else np.asarray(c.hole_pts, np.float32),
        bbox=(int(x1), int(y1), int(x2), int(y2)), area_px=float(c.area_px),
        hole_area_px=float(c.hole_area_px), touches=dict(c.touches), clipped=bool(c.clipped),
        opening_ok=c.opening_ok, est_outer_side_px=float(c.est_outer_side_px),
        split_from=c.split_from, merged_junk=bool(c.merged_junk), mask=None, trace=[],
        nested_in=None)
    p = gc.pose
    if p is not None:
        p = gc2.SubsetSolution(
            rvec=np.zeros(3), tvec=np.array([0.0, 0.0, float(p.range_m)]), R=np.eye(3),
            normal_cam=np.array([0.0, 0.0, -1.0]), range_m=float(p.range_m),
            reproj_max_px=float(p.reproj_max_px), rms_px=float(p.rms_px), n_pts=int(p.n_pts),
            used_mask=np.ones(8, bool), residuals_px=np.zeros(8), facing=float(p.facing))
    return gc2.GateCorners(uv8=np.asarray(gc.uv8, np.float32), vis8=np.asarray(gc.vis8, int),
                           src8=list(gc.src8), pose=p, pose_trusted=bool(gc.pose_trusted),
                           demoted=[], reasons=[], cand=cand)


def judged(gc, img):
    """One detection's verdict from whichever implementation is installed."""
    if NATIVE:
        return gv.judge_all([as_real(gc)], img)[0]
    return gv.judge(gc, img)


# ======================================================================
# the accept rules
# ======================================================================

def test_resolved_opening_is_a_gate():
    """0044/98 #1 and every label-matched detection: opening_ok True."""
    v = gv.judge(gate_like(), draw_gate())
    assert v.label == gv.GATE
    assert "opening_ok" in v.reasons
    assert v.score >= gv.VerdictConfig().score_gate


def test_far_gate_without_the_image_is_still_a_gate():
    """No frame -> no red statistics; a resolved opening must still carry."""
    assert gv.judge(gate_like(side=90.0)).label == gv.GATE


def test_trusted_pose_agreeing_with_apparent_size_is_a_gate():
    """The far gate whose opening was never resolvable (side < 70 px, the
    segmenter's `opening_resolvable_side_px`) but that poses cleanly."""
    gc = gate_like(side=300.0, opening_ok=None, hole=True, reproj=1.2, n_pts=6)
    v = gv.judge(gc, draw_gate())
    assert v.label == gv.GATE
    assert any(r.startswith("pose_trusted_and_size_agrees") for r in v.reasons)


def test_trusted_pose_but_size_disagrees_is_not_accepted_by_that_rule():
    gc = gate_like(side=300.0, opening_ok=None, reproj=1.2, n_pts=6,
                   range_m=FX * gv._OUTER_M / 300.0 * 2.0)     # 100 % out
    v = gv.judge(gc, draw_gate())
    assert not any(r.startswith("pose_trusted_and_size_agrees") for r in v.reasons)


def test_big_clipped_blob_with_corners_is_a_near_gate():
    """0044/3626 #2, 0044/4016 #0: the near gate cut by the border. The pose
    is bad (12.9 and 20.2 px) and must not be able to revoke it."""
    gc = gate_like(side=600.0, opening_ok=None, clipped=True, reproj=12.9,
                   n_pts=4, facing=-1.0,
                   touches={"left": True, "right": False, "top": False, "bottom": False})
    v = gv.judge(gc, draw_gate(side=600))
    assert v.label == gv.GATE
    assert any(r.startswith("clipped_near_gate") for r in v.reasons)


def test_clipped_but_small_is_not_waved_through():
    """Below `clipped_gate_min_area_px` the clipped rule does not fire, and
    with no frame to read there are no red statistics to accept it either."""
    gc = gate_like(side=60.0, opening_ok=None, hole=False, clipped=True,
                   touches={"left": True, "right": False, "top": False, "bottom": False})
    v = gv.judge(gc)
    assert v.label != gv.GATE
    assert not any(r.startswith("clipped_near_gate") for r in v.reasons)


# ======================================================================
# physical impossibility -- the only thing that revokes a resolved opening
# ======================================================================

@pytest.mark.parametrize("range_m", [0.1, 250.0])
def test_impossible_range_rejects_even_with_an_opening(range_m):
    gc = gate_like(range_m=range_m, reproj=1.0)
    v = gv.judge(gc, draw_gate())
    assert v.label == gv.REJECT
    assert v.reasons[0].startswith("range_impossible")


def test_facing_away_rejects_when_the_pose_is_credible():
    v = gv.judge(gate_like(facing=-1.0, reproj=1.0), draw_gate())
    assert v.label == gv.REJECT and v.reasons == ["facing_away"]


def test_facing_away_from_an_incredible_pose_cannot_revoke_a_gate():
    """0044/3626 #2: the clipped left-edge gate fits at 12.9 px and comes out
    facing away. A fit that bad is not evidence of anything."""
    v = gv.judge(gate_like(facing=-1.0, reproj=12.9, n_pts=4), draw_gate())
    assert v.label == gv.GATE


# ======================================================================
# the reject classes, by name
# ======================================================================

def bottom_blob(area=531262.0, y0=757.0, n_corners=2):
    """The hole-less mass welded to the bottom border: 0044/98 #0 at 531 262 px
    and 0044/4670 #0 at 142 455 px, both the red take-off pad, and -- the case
    that matters -- a gate at 1-2 m whose opening has left the frame."""
    cand = FakeCand(area_px=area, hole_area_px=0.0, hole_pts=None,
                    bbox=(0.0, y0, 1920.0, 1080.0),
                    touches={"left": True, "right": True, "top": False, "bottom": True},
                    clipped=True, opening_ok=None, est_outer_side_px=1920.0)
    uv = np.full((8, 2), np.nan, float)
    if n_corners >= 1:
        uv[4] = (0.0, y0)
    if n_corners >= 2:
        uv[5] = (1919.0, y0)                 # 2 corners: the measured case
    return FakeGC(uv, cand)


def test_huge_holeless_bottom_blob():
    """The Python's airframe reject (its `_airframe`, :423) against the C++,
    which does not port it: the drone's own airframe is never visible in the
    camera image on any drone, so the rule had no subject, and what it threw
    away in flight was the gate being flown through (11 instances across five
    sessions, both drones -- xsession_2026-09-19 report, finding B)."""
    gc = bottom_blob()
    v = judged(gc, draw_band(757))
    if NATIVE:
        assert v.label != gv.REJECT
        assert not any(r.startswith("airframe") for r in v.reasons)
        # it reaches the clipped-near-gate rule, which is what it is
        assert any(r.startswith("clipped_near_gate") for r in v.reasons)
    else:
        assert v.label == gv.REJECT
        assert v.reasons[0].startswith("airframe")


def test_huge_holeless_bottom_blob_without_corners_is_not_a_gate():
    """No corners, so no clipped-near-gate rule and no evidence of any kind:
    `uncertain` is the most that may be said, never `gate`."""
    v = judged(bottom_blob(n_corners=0), draw_band(757))
    if NATIVE:
        assert v.label == gv.UNCERTAIN
        assert "big_clipped_no_evidence" in v.reasons
    else:
        assert v.label == gv.REJECT


def test_judge_all_does_not_name_a_largest_bottom_blob():
    """The Python's second pass over the frame (`judge_all`, :632) marks the
    largest such blob `largest_bottom_blob_in_frame`. The C++ has no second
    pass: judge_all is judge() per detection and nothing is named."""
    gcs = [bottom_blob(area=60000.0, y0=1000.0), bottom_blob()]
    if NATIVE:
        vs = gv.judge_all([as_real(g) for g in gcs], draw_band(757))
        assert all(v.label != gv.REJECT for v in vs)
        assert not any("largest_bottom_blob_in_frame" in v.reasons for v in vs)
    else:
        vs = gv.judge_all(gcs)
        assert [v.label for v in vs] == [gv.REJECT, gv.REJECT]
        assert "largest_bottom_blob_in_frame" in vs[1].reasons
        assert "largest_bottom_blob_in_frame" not in vs[0].reasons


def test_near_gate_on_the_bottom_border_is_not_the_airframe():
    """It brings its opening with it -- that is the whole difference."""
    gc = gate_like(side=900.0, clipped=True,
                   touches={"left": True, "right": False, "top": False, "bottom": True})
    assert judged(gc, draw_gate(side=900)).label == gv.GATE


def test_near_gate_on_the_bottom_border_without_its_opening_is_not_rejected():
    """The fly-through case the airframe rule cost us: the same near gate one
    metre later, its opening off the bottom of the frame, so the blob is
    hole-less -- but it is 810 000 px, clipped, and it produced corners."""
    gc = gate_like(side=900.0, opening_ok=None, hole=False, clipped=True,
                   touches={"left": True, "right": False, "top": False, "bottom": True})
    v = judged(gc, draw_solid(side=900))
    if NATIVE:
        assert v.label == gv.GATE
        assert any(r.startswith("clipped_near_gate") for r in v.reasons)
    else:
        assert v.label == gv.REJECT           # the frozen Python: "airframe"
        assert v.reasons[0].startswith("airframe")


def test_solid_red_blob_is_rejected():
    """The white-dot fragments inside a gate panel: the middle of the fitted
    square is as red as its ring (measured 94..149 vs a gate's -29..+28)."""
    gc = gate_like(side=40.0, opening_ok=None, hole=False, est_side=40.0,
                   range_m=170.0, reproj=1.0)
    v = gv.judge(gc, draw_solid(side=400))      # the blob sits in solid red
    assert v.label == gv.REJECT
    assert any(r.startswith("solid_red") for r in v.reasons)


def test_ring_that_is_not_red_is_rejected():
    """The white/grey venue furniture the hysteresis mask drags in
    (red-dominance 6..29 in the ring; gates measure 34..127)."""
    img = np.full((H, W, 3), (200, 200, 200), np.uint8)
    gc = gate_like(side=80.0, opening_ok=None, hole=False, est_side=80.0)
    v = gv.judge(gc, img)
    assert v.label == gv.REJECT
    assert any(r.startswith("ring_not_red") for r in v.reasons)


def test_hole_less_unclipped_high_aspect_is_rejected():
    """The venue signage / arrows rule (SegmentConfig.signage_aspect_no_hole)."""
    cand = FakeCand(area_px=6000.0, hole_area_px=0.0, hole_pts=None,
                    bbox=(600.0, 300.0, 900.0, 400.0), clipped=False,
                    opening_ok=None, est_outer_side_px=170.0)
    uv = np.full((8, 2), np.nan, float)
    uv[4:] = square(750.0, 350.0, 170.0)
    v = gv.judge(FakeGC(uv, cand, FakePose(20.0, 1.0, 8)))
    assert v.label == gv.REJECT
    assert any("aspect" in r for r in v.reasons)


RED_DIM = (10, 10, 45)      # red-dominance 35 (R - max(G,B)): red enough to be a gate
                            # ring (>= red_ring_min) but below red_margin_gate,
                            # so the dark-middle exemption cannot fire first


def _dim_ring(cx=960, cy=540, side=300):
    img = np.full((H, W, 3), BG, np.uint8)
    h = side // 2
    cv2.rectangle(img, (cx - h, cy - h), (cx + h, cy + h), RED_DIM, -1)
    hi = int(side * K) // 2
    cv2.rectangle(img, (cx - hi, cy - hi), (cx + hi, cy + hi), BG, -1)
    return img


def _thin_no_hole_cand(reproj=2.0, range_m=26.4):
    cand = FakeCand(area_px=7709.0, hole_area_px=0.0, hole_pts=None,
                    bbox=(1556.0, 248.0, 1718.0, 288.0), clipped=False,
                    opening_ok=False, est_outer_side_px=162.0)
    return FakeGC(uv8_of(960.0, 540.0, 300.0), cand,
                  FakePose(range_m, reproj, 7))


def test_thin_hole_less_gate_is_demoted_when_shape_is_the_only_complaint():
    """0044/4670 #2 and the edge-on far gates: aspect 4.02 with no hole is the
    signage reject on paper, but the ring is red (33), the middle is not (-1),
    the fit closes and the range matches the size. The consumer publishes
    everything that is not 'reject', so shape alone may not delete it."""
    v = gv.judge(_thin_no_hole_cand(), _dim_ring())
    assert v.label == gv.UNCERTAIN
    assert "but_shape_is_the_only_complaint" in v.reasons


def test_thin_hole_less_blob_is_still_rejected_when_another_sign_joins():
    """Aspect plus a fit that does not close is the signage/sliver reject."""
    v = gv.judge(_thin_no_hole_cand(reproj=9.0), _dim_ring())
    assert v.label == gv.REJECT
    assert any("reproj" in r for r in v.reasons)


def test_thin_hole_less_blob_with_a_pale_ring_is_still_rejected():
    """0044/2660 #3: red_ring 18 -- the mask caught the white side face, not a
    gate ring, so aspect is NOT the only complaint."""
    img = np.full((H, W, 3), (200, 200, 200), np.uint8)
    v = gv.judge(_thin_no_hole_cand(), img)
    assert v.label == gv.REJECT
    assert any(r.startswith("ring_not_red") for r in v.reasons)


def test_hole_less_unclipped_with_a_bad_fit_is_rejected():
    cand = FakeCand(area_px=6000.0, hole_area_px=0.0, hole_pts=None,
                    bbox=(600.0, 300.0, 770.0, 470.0), clipped=False,
                    opening_ok=None, est_outer_side_px=170.0)
    uv = np.full((8, 2), np.nan, float)
    uv[4:] = square(685.0, 385.0, 170.0)
    v = gv.judge(FakeGC(uv, cand, FakePose(20.0, 9.0, 8)))
    assert v.label == gv.REJECT
    assert any("reproj" in r for r in v.reasons)


def test_hole_less_unclipped_with_range_size_disagreement_is_rejected():
    cand = FakeCand(area_px=6000.0, hole_area_px=0.0, hole_pts=None,
                    bbox=(600.0, 300.0, 770.0, 470.0), clipped=False,
                    opening_ok=None, est_outer_side_px=170.0)
    uv = np.full((8, 2), np.nan, float)
    uv[4:] = square(685.0, 385.0, 170.0)
    size_range = FX * gv._OUTER_M / 170.0
    v = gv.judge(FakeGC(uv, cand, FakePose(size_range * 3.0, 1.0, 8)))
    assert v.label == gv.REJECT
    assert any("range_disagree" in r for r in v.reasons)


def test_edge_on_gate_without_a_hole_is_demoted_not_deleted():
    """0044/2606, /2634, /2708: a LABEL-MATCHED gate seen edge-on at ~16 m
    whose opening the segmenter did not cut. Aspect 3.2-3.5 with no hole is
    the signage reject -- but its ring is red and its middle is not
    (red_ring - red_hole = +54..+61, every junk blob measured negative), and
    no rule here may delete a real gate."""
    cand = FakeCand(area_px=20411.0, hole_area_px=0.0, hole_pts=None,
                    bbox=(600.0, 300.0, 938.0, 400.0), clipped=False,
                    opening_ok=False, est_outer_side_px=276.0)   # aspect 3.38
    uv = uv8_of(960.0, 540.0, 300.0)            # the fit sits on the drawn ring
    v = gv.judge(FakeGC(uv, cand, FakePose(15.1, 2.9, 8)), draw_gate(side=300))
    assert v.label == gv.UNCERTAIN
    assert any("dark_middle" in r for r in v.reasons)


def test_gate_filling_the_frame_is_still_a_gate():
    """0044/3460 and /3673, both label-matched: the drone is about to fly
    through, the panel fills the frame, and the DERIVED inner square lands on
    red (+106, +139). The red-hole veto must not reach the clipped rule; in the
    Python the airframe rule was the reason it could be spared, in the C++
    (which has no airframe rule) the ring's own redness is the whole guard."""
    cand = FakeCand(area_px=792879.0, hole_area_px=0.0, hole_pts=None,
                    bbox=(0.0, 0.0, 1594.0, 864.0),   # xyxy
                    touches={"left": True, "right": True, "top": True, "bottom": False},
                    clipped=True, opening_ok=None, est_outer_side_px=1594.0)
    uv = uv8_of(960.0, 540.0, 300.0)
    v = gv.judge(FakeGC(uv, cand, FakePose(3.4, 4.2, 8)), draw_solid(side=600))
    assert v.label == gv.GATE
    assert any(r.startswith("clipped_near_gate") for r in v.reasons)


def test_two_unsplit_gates_are_demoted_not_rejected():
    """0044/3250, LABEL-MATCHED: the near gate and the gate behind it come out
    as ONE hole-less blob of 100 868 px at aspect 2.84. That is the signage
    reject on paper -- and a gate in fact."""
    cand = FakeCand(area_px=100868.0, hole_area_px=0.0, hole_pts=None,
                    bbox=(590.0, 30.0, 1690.0, 418.0), clipped=False,
                    opening_ok=False, est_outer_side_px=506.0)
    uv = uv8_of(960.0, 540.0, 300.0)
    v = gv.judge(FakeGC(uv, cand, FakePose(7.5, 5.0, 4)), draw_gate(side=300))
    assert v.label == gv.UNCERTAIN
    assert any("big_and_red" in r or "dark_middle" in r for r in v.reasons)


def test_big_clipped_blob_with_no_evidence_is_uncertain_not_rejected():
    """0044/948 #2: a split piece of the near gate, 13 618 px, one corner, no
    pose, no hole. Nothing confirms it -- and nothing refutes it either."""
    cand = FakeCand(area_px=13618.0, hole_area_px=0.0, hole_pts=None,
                    bbox=(0.0, 0.0, 708.0, 464.0),   # xyxy
                    touches={"left": True, "right": False, "top": True, "bottom": False},
                    clipped=True, opening_ok=None, est_outer_side_px=464.0)
    uv = np.full((8, 2), np.nan, float)
    uv[4] = (0.0, 0.0)
    v = gv.judge(FakeGC(uv, cand, None))
    assert v.label == gv.UNCERTAIN
    assert "big_clipped_no_evidence" in v.reasons


def test_sliver_is_rejected():
    gc = gate_like(side=10.0, opening_ok=None, hole=False, est_side=10.0, pose=False)
    v = gv.judge(gc)
    assert v.label == gv.REJECT and v.reasons[0].startswith("sliver")


# ======================================================================
# the opening test is not a blank cheque
# ======================================================================

def test_lens_flare_is_demoted_not_rejected():
    """0044/4552 #2: an orange ellipse on the floor that PASSED the opening
    test. ring_fill 2.79 (the mask is 2.8x the ring its own corners enclose)
    and a 36 % range/size disagreement -- no gate measured both."""
    gc = gate_like(side=243.0, ring_fill=2.79, range_m=19.16,
                   est_side=243.11, reproj=3.6, n_pts=4)
    v = gv.judge(gc, draw_gate(side=243))
    assert v.label == gv.UNCERTAIN
    assert any("geometry_inconsistent" in r for r in v.reasons)


def test_sliver_with_an_opening_is_demoted():
    """0044/1676 #5: aspect 17.4 with opening_ok True."""
    cand = FakeCand(area_px=3638.0, hole_area_px=2860.0,
                    hole_pts=np.zeros((8, 2)),
                    bbox=(1753.0, 33.0, 1920.0, 42.6), clipped=False,
                    opening_ok=True, est_outer_side_px=115.25)
    uv = uv8_of(1836.0, 38.0, 115.25)
    v = gv.judge(FakeGC(uv, cand, FakePose(43.2, 1.6, 5)))
    assert v.label == gv.UNCERTAIN
    assert any("sliver_aspect" in r for r in v.reasons)


def test_opening_of_the_wrong_size_is_demoted():
    """A pinhole in a panel is not a 1.4986 m opening in a 2.69875 m border
    (the ratio makes hole_frac 0.308; gates measured 0.17..0.44)."""
    cand = FakeCand(area_px=90000.0, hole_area_px=1000.0,
                    hole_pts=np.zeros((8, 2)),
                    bbox=(800.0, 400.0, 1100.0, 700.0), clipped=False,
                    opening_ok=True, est_outer_side_px=300.0)
    v = gv.judge(FakeGC(uv8_of(950.0, 550.0, 300.0), cand, FakePose(11.4, 1.0, 8)))
    assert v.label == gv.UNCERTAIN
    assert any("hole_frac" in r for r in v.reasons)


def test_a_red_middle_demotes_an_opening_never_rejects_it():
    gc = gate_like(side=300.0)
    v = gv.judge(gc, draw_solid(side=600))
    assert v.label == gv.UNCERTAIN
    assert any("red_inside_hole" in r for r in v.reasons)


# ======================================================================
# invariants
# ======================================================================

def test_label_never_depends_on_corner_count_alone():
    """A 2-corner gate is a valid result (`gate_corners_v2`'s whole premise),
    and 8 corners on a junk blob buy nothing."""
    two = gate_like(n_inner=2, n_outer=2)
    eight = gate_like(n_inner=4, n_outer=4)
    img = draw_gate()
    assert gv.judge(two, img).label == gv.GATE
    assert gv.judge(eight, img).label == gv.GATE

    junk_uv = np.full((8, 2), np.nan, float)
    junk_uv[:4] = square(500.0, 300.0, 40.0 * K)
    junk_uv[4:] = square(500.0, 300.0, 40.0)
    junk = FakeCand(area_px=600.0, hole_area_px=0.0, hole_pts=None,
                    bbox=(480.0, 280.0, 520.0, 320.0), clipped=False,
                    opening_ok=None, est_outer_side_px=40.0)
    v = gv.judge(FakeGC(junk_uv, junk, FakePose(170.0, 1.0, 8)), draw_solid(side=400))
    assert v.label == gv.REJECT


def test_score_is_a_unit_interval_and_reasons_are_strings():
    for gc in (gate_like(), gate_like(opening_ok=None, hole=False),
               gate_like(side=10.0, hole=False)):
        v = gv.judge(gc, draw_gate())
        assert 0.0 <= v.score <= 1.0
        assert v.label in (gv.GATE, gv.UNCERTAIN, gv.REJECT)
        assert all(isinstance(r, str) for r in v.reasons)


def test_judge_all_is_one_verdict_per_detection():
    gcs = [gate_like(), gate_like(side=10.0, hole=False, opening_ok=None)]
    # with the native judge_all installed the C++ needs the real dataclasses (as_real);
    # without it, the duck-typed fixtures go straight through.
    vs = gv.judge_all([as_real(g) for g in gcs] if NATIVE else gcs, draw_gate())
    assert len(vs) == 2 and vs[0].label == gv.GATE and vs[1].label == gv.REJECT
    assert gv.judge_all([]) == []
    assert gv.judge_all(None) == []


def test_a_detection_with_no_pose_and_no_image_is_not_rejected_outright():
    """Absence of evidence is 'uncertain', not 'reject' -- unless a named
    reject class fires."""
    cand = FakeCand(area_px=9000.0, hole_area_px=4000.0,
                    hole_pts=np.zeros((8, 2)),
                    bbox=(800.0, 400.0, 120.0, 120.0), clipped=False,
                    opening_ok=None, est_outer_side_px=120.0)
    v = gv.judge(FakeGC(uv8_of(860.0, 460.0, 120.0), cand, None))
    assert v.label == gv.UNCERTAIN


def test_bbox_is_xyxy_not_xywh():
    """REGRESSION. `GateCandidate.bbox` is (x1, y1, x2, y2), x2/y2 exclusive
    (gate_segment_v2.py:685). Read as (x, y, w, h) it turns x2 into a width,
    and every aspect rule here then runs on a ratio of image COORDINATES: this
    400x400 gate at (1000, 300)-(1400, 700) read the wrong way gives
    1400/700 = 2.0 and trips the hole-less signage reject at 1.8."""
    cand = FakeCand(area_px=110000.0, hole_area_px=49000.0,
                    hole_pts=np.zeros((8, 2)),
                    bbox=(1000.0, 300.0, 1400.0, 700.0), clipped=False,
                    opening_ok=True, est_outer_side_px=400.0)
    f = gv.features(FakeGC(uv8_of(1200.0, 500.0, 400.0), cand, FakePose(8.5, 1.0, 8)),
                    None, None, gv.VerdictConfig())
    assert f["bbox"] == (1000.0, 300.0, 400.0, 400.0)
    assert f["aspect"] == pytest.approx(1.0)


def test_red_statistics_separate_a_ring_from_a_solid_panel():
    """The measurement the whole module leans on, on synthetic pixels."""
    cfg = gv.VerdictConfig()
    gc = gate_like(side=300.0)
    f_ring = gv.features(gc, draw_gate(side=300), None, cfg)
    f_solid = gv.features(gc, draw_solid(side=300), None, cfg)
    assert f_ring["red_ring"] >= cfg.red_ring_min
    assert f_ring["red_hole"] <= cfg.red_hole_max
    assert f_solid["red_hole"] >= cfg.red_hole_junk


def test_inner_square_is_derived_when_the_opening_slots_are_absent():
    """D-14: the two squares are concentric, so an outer-only detection still
    gets a hole statistic."""
    gc = gate_like(side=300.0, n_inner=0)
    f = gv.features(gc, draw_gate(side=300), None, gv.VerdictConfig())
    assert np.isfinite(f["red_hole"]) and np.isfinite(f["ring_fill"])
