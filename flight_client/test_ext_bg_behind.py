"""DET_V3_EXT_BG_BEHIND (det-fargate): the verdict's printed_on_red side test takes the red of a ring STANDING BEHIND the
candidate as background, and nothing else (gate_v2_core.hpp VerdictConfig::ext_bg_behind, verdict_v2.cpp judge_all).

Synthetic frames in test_gate_verdict_v2's palette (red ring on the hall's grey): a gate at 9 m bordered left and right by
two rings whose bars run through its exterior band. The C++ verdict is asked directly (a fresh native core per setting:
the core cache is keyed on the configs, so each case builds its own).
"""
import os

import params                                         # noqa: E402

if params.get("AIGP_DRONE", live=True) is None:
    params.override({"AIGP_DRONE": "gollum"}, "test: test_ext_bg_behind")

import cv2                                            # noqa: E402
import numpy as np                                    # noqa: E402
import pytest                                         # noqa: E402

gvn = pytest.importorskip("gate_v2_native")
try:
    gvn._native_module()
except Exception as e:                                # noqa: BLE001
    pytest.skip("native detector_v2 not built: %r" % (e,), allow_module_level=True)

import gate_corners_v2 as gc2                         # noqa: E402
import gate_segment_v2 as gs2                         # noqa: E402

BG, RED = (40, 40, 40), (0, 0, 220)
W, H = 1920, 1080
KC = 1.4986 / 2.69875
FX = 1267.531247318257


def square(cx, cy, side):
    h = side / 2.0
    return np.array([[cx - h, cy - h], [cx + h, cy - h], [cx + h, cy + h], [cx - h, cy + h]], float)


def draw_ring(img, cx, cy, side, colour=RED):
    o, i = square(cx, cy, side).astype(np.int32), square(cx, cy, side * KC).astype(np.int32)
    cv2.fillPoly(img, [o.reshape(-1, 1, 2)], colour)
    cv2.fillPoly(img, [i.reshape(-1, 1, 2)], BG)


def gc_of(cx, cy, side, range_m, pose=True):
    uv = np.vstack([square(cx, cy, side * KC), square(cx, cy, side)]).astype(np.float32)
    box = square(cx, cy, side).astype(np.float32)
    hole_area = (side * KC) ** 2
    cand = gs2.GateCandidate(
        cid=0, outer_pts=box, outer_all_pts=box, hole_pts=square(cx, cy, side * KC).astype(np.float32),
        bbox=(int(cx - side / 2), int(cy - side / 2), int(cx + side / 2), int(cy + side / 2)),
        area_px=float(side * side - hole_area), hole_area_px=float(hole_area),
        touches={"left": False, "right": False, "top": False, "bottom": False}, clipped=False, opening_ok=True,
        est_outer_side_px=float(side), split_from=None, merged_junk=False, mask=None, trace=[], nested_in=None)
    p = None
    if pose:
        p = gc2.SubsetSolution(rvec=np.zeros(3), tvec=np.array([0.0, 0.0, float(range_m)]), R=np.eye(3),
                               normal_cam=np.array([0.0, 0.0, -1.0]), range_m=float(range_m), reproj_max_px=0.5,
                               rms_px=0.3, n_pts=8, used_mask=np.ones(8, bool), residuals_px=np.zeros(8), facing=1.0)
    return gc2.GateCorners(uv8=uv, vis8=np.full(8, 2, int), src8=["net"] * 8, pose=p, pose_trusted=pose,
                           demoted=[], reasons=[], cand=cand)


def scene(nb_range, field=False):
    """The candidate (side 380 px = 9 m at gollum's fx) and two neighbours whose near bars run through its left and right
    exterior bands (the band is 0.3-1.0 of its bar = 25-85 px out). `field`: a red field round the candidate instead (a
    print), no neighbours."""
    side = FX * 2.69875 / 9.0
    img = np.full((H, W, 3), BG, np.uint8)
    cx, cy = 960, 540
    if field:
        cv2.rectangle(img, (cx - 420, cy - 120), (cx + 420, cy + 420), RED, -1)
        draw_ring(img, cx, cy, side)
        return img, [gc_of(cx, cy, side, 9.0)]
    ns = 200.0                                                  # neighbour outer side, px (its bar 44 px)
    off = side / 2 + 30 + ns / 2                                # its near outer edge 30 px outside the candidate's
    gcs = [gc_of(cx, cy, side, 9.0)]
    for sgn in (-1, 1):
        draw_ring(img, cx + sgn * off, cy, ns)
        gcs.append(gc_of(cx + sgn * off, cy, ns, nb_range))
    draw_ring(img, cx, cy, side)                                # the candidate in front of them
    return img, gcs


def judge(gcs, img, on):
    params.override({"DET_V3_EXT_BG_BEHIND": bool(on)}, "test_ext_bg_behind")
    try:
        import camera_model as cm
        c = gvn.core(cm.CAMERA_MATRIX, cm.DIST_COEFFS, W, H)
        return [gvn._verdict(t) for t in c.judge_all(gcs, gvn._img(img))]
    finally:
        params.override({"DET_V3_EXT_BG_BEHIND": False}, "test_ext_bg_behind")


def first(v):
    return v.reasons[0] if v.reasons else ""


def test_off_is_the_flown_rule():
    img, gcs = scene(30.0)
    v = judge(gcs, img, False)[0]
    assert v.label == "reject" and first(v).startswith("printed_on_red"), (v.label, v.reasons)


def test_rings_behind_are_background():
    img, gcs = scene(30.0)
    v = judge(gcs, img, True)[0]
    assert not first(v).startswith("printed_on_red"), v.reasons
    assert v.label != "reject" and first(v) == "ext_bg_behind", (v.label, v.reasons)


def test_nearer_rings_still_block():
    img, gcs = scene(5.0)
    v = judge(gcs, img, True)[0]
    assert v.label == "reject" and first(v).startswith("printed_on_red"), (v.label, v.reasons)


def test_rings_at_about_its_depth_still_block():
    img, gcs = scene(9.0 + 2.5)                                 # inside one outer width: not behind
    v = judge(gcs, img, True)[0]
    assert v.label == "reject" and first(v).startswith("printed_on_red"), (v.label, v.reasons)


def test_a_red_field_still_blocks():
    img, gcs = scene(0.0, field=True)
    v = judge(gcs, img, True)[0]
    assert v.label == "reject" and first(v).startswith("printed_on_red"), (v.label, v.reasons)


def test_no_pose_explains_nothing():
    img, gcs = scene(30.0)
    gcs = [gcs[0]] + [gc_of(g.uv8[4:].mean(0)[0], g.uv8[4:].mean(0)[1], float(np.ptp(g.uv8[4:, 0])), 30.0, pose=False)
                      for g in gcs[1:]]
    v = judge(gcs, img, True)[0]
    assert v.label == "reject" and first(v).startswith("printed_on_red"), (v.label, v.reasons)


def test_other_verdicts_unchanged():
    """The neighbours' own verdicts are the same with the flag on or off (only printed_on_red refusals are re-judged)."""
    for r in (30.0, 5.0):
        img, gcs = scene(r)
        a, b = judge(gcs, img, False), judge(gcs, img, True)
        for va, vb in zip(a[1:], b[1:]):
            if first(va).startswith("printed_on_red"):
                continue
            assert (va.label, va.reasons) == (vb.label, vb.reasons)


def judge2(gcs, img, through):
    params.override({"DET_V3_EXT_BG_BEHIND": True, "DET_V3_EXT_BG_BEHIND_THROUGH": bool(through)}, "test_ext_bg_behind")
    try:
        import camera_model as cm
        c = gvn.core(cm.CAMERA_MATRIX, cm.DIST_COEFFS, W, H)
        return [gvn._verdict(t) for t in c.judge_all(gcs, gvn._img(img))]
    finally:
        params.override({"DET_V3_EXT_BG_BEHIND": False, "DET_V3_EXT_BG_BEHIND_THROUGH": False}, "test_ext_bg_behind")


def test_through_keeps_a_nearer_bar_over_the_one_allowed_side():
    """D': rings behind on the left and right, and a NEARER bar (wider than the band) over the top edge. D frees it (one
    blocked side is allowed); with DET_V3_EXT_BG_BEHIND_THROUGH the top side is red through the band: refused."""
    img, gcs = scene(30.0)
    side = FX * 2.69875 / 9.0
    cv2.rectangle(img, (int(960 - side), int(540 - side / 2 - 140)), (int(960 + side), int(540 - side / 2) - 2), RED, -1)
    draw_ring(img, 960, 540, side)
    assert first(judge2(gcs, img, False)[0]) == "ext_bg_behind"
    v = judge2(gcs, img, True)[0]
    assert v.label == "reject" and first(v).startswith("printed_on_red:red_through"), (v.label, v.reasons)


def test_through_leaves_a_clean_freed_gate_alone():
    img, gcs = scene(30.0)
    assert first(judge2(gcs, img, True)[0]) == "ext_bg_behind"
