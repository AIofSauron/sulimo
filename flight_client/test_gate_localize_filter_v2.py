"""Unit tests for gate_localize_filter_v2 (passes_static, LocalizeFilter, _hole_clear_coverage).

Run from flight_client/:
    ../tools/learned/.venv/Scripts/python.exe -m pytest test_gate_localize_filter_v2.py -q

Synthetic stand-ins only (SimpleNamespace for GateCorners/pose/cand); the
hollow-centre tests render a real 1920x1080 BGR image and build uv8 from the
drawn quads, per the module's own convention: uv8[0:4] = inner quad,
uv8[4:8] = outer quad.
"""
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import gate_localize_filter_v2 as glf
import gate_verdict_v2 as gv2

DEFAULT_CFG = glf.LocalizeConfig()
FX = 800.0
OUTER_M = DEFAULT_CFG.outer_m
INNER_M = DEFAULT_CFG.inner_m


# --------------------------------------------------------------------------
# synthetic GateCorners builders
# --------------------------------------------------------------------------

def _quad(center, half):
    cx, cy = center
    return np.array(
        [[cx - half, cy - half], [cx + half, cy - half],
         [cx + half, cy + half], [cx - half, cy + half]], float)


def make_gc(range_m=10.0, fx=FX, side_px=None, facing=1.0, reproj=1.0,
            n_pts=8, normal_cam=(0.0, 0.0, 1.0), n_confirmed=8,
            center=(960.0, 540.0)):
    """A gc that passes every static check by default (no image given):
    an 8-point fit, reproj 1.0 px, normal facing the camera square-on,
    8 confirmed corners, range/size in exact agreement."""
    if side_px is None:
        side_px = fx * OUTER_M / range_m
    outer = _quad(center, side_px / 2.0)
    inner_half = (side_px / 2.0) * (INNER_M / OUTER_M)
    inner = _quad(center, inner_half)
    uv8 = np.vstack([inner, outer])
    vis8 = np.array([2] * n_confirmed + [0] * (8 - n_confirmed))
    pose = SimpleNamespace(range_m=range_m, reproj_max_px=reproj, facing=facing,
                            n_pts=n_pts, normal_cam=normal_cam)
    x1, y1 = center[0] - side_px / 2.0, center[1] - side_px / 2.0
    x2, y2 = center[0] + side_px / 2.0, center[1] + side_px / 2.0
    cand = SimpleNamespace(
        bbox=(x1, y1, x2, y2), area_px=side_px ** 2,
        hole_area_px=(2 * inner_half) ** 2, touches={}, clipped=False,
        opening_ok=True, est_outer_side_px=side_px, merged_junk=False,
        split_from=None)
    return SimpleNamespace(uv8=uv8, vis8=vis8, pose=pose, cand=cand)


def render_gate_image(bar_h=None, ring_color=(0, 0, 220), solid=False,
                       range_m=10.0, fx=FX, center=(960.0, 540.0)):
    """1920x1080 grey scene with a red ring around a grey opening, plus a gc
    (full pose/vis8/cand, all otherwise-passing) built from the same quads
    that were drawn, at the range/size the rest of the fields agree on."""
    side_px = fx * OUTER_M / range_m
    outer_half = side_px / 2.0
    inner_half = outer_half * (INNER_M / OUTER_M)
    img = np.full((1080, 1920, 3), (40, 40, 40), np.uint8)
    outer_q = _quad(center, outer_half)
    inner_q = _quad(center, inner_half)
    cv2.fillConvexPoly(img, outer_q.astype(np.int32), ring_color)
    cv2.fillConvexPoly(img, inner_q.astype(np.int32), (40, 40, 40))
    if solid:
        cv2.fillConvexPoly(img, outer_q.astype(np.int32), ring_color)
    if bar_h:
        y0, y1_ = int(center[1] - bar_h / 2), int(center[1] + bar_h / 2)
        x0, x1_ = int(center[0] - inner_half), int(center[0] + inner_half)
        cv2.rectangle(img, (x0, y0), (x1_, y1_), (0, 0, 220), -1)
    gc = make_gc(range_m=range_m, fx=fx, side_px=side_px, center=center)
    gc.uv8 = np.vstack([inner_q, outer_q])
    return img, gc


# --------------------------------------------------------------------------
# passes_static: each rejection, in the order the function checks them
# --------------------------------------------------------------------------

def test_reject_verdict_uncertain():
    ok, why = glf.passes_static(make_gc(), "uncertain", FX)
    assert (ok, why) == (False, "verdict=uncertain")


def test_reject_verdict_reject():
    ok, why = glf.passes_static(make_gc(), "reject", FX)
    assert (ok, why) == (False, "verdict=reject")


def test_reject_no_pose():
    gc = make_gc()
    gc.pose = None
    ok, why = glf.passes_static(gc, "gate", FX)
    assert (ok, why) == (False, "no_pose")


def test_reject_pose_untrusted_too_few_points():
    # n_pts < 4 rejects regardless of how good the residual looks
    gc = make_gc(n_pts=3, reproj=0.1)
    ok, why = glf.passes_static(gc, "gate", FX)
    assert (ok, why.split(" bar=")[0]) == (False, "pose_untrusted reproj=0.1 n=3")


def test_reject_pose_untrusted_reproj_over_4point_bar():
    # a 4-point fit with fewer than four refiner-confirmed corners is held to
    # the 2 px bar: 2.6 px fails it
    gc = make_gc(n_pts=4, reproj=2.6)
    gc.vis8 = np.array([2, 2, 2, 1, 1, 1, 1, 1])
    ok, why = glf.passes_static(gc, "gate", FX)
    assert (ok, why.split(" bar=")[0]) == (False, "pose_untrusted reproj=2.6 n=4")


def test_confirmed_4point_fit_gets_the_3px_bar():
    # all four fit corners refiner-confirmed: same 3 px bar as a 6-point fit
    gc = make_gc(n_pts=4, reproj=2.6)
    gc.vis8 = np.array([2, 2, 2, 2, 0, 0, 0, 0])
    ok, why = glf.passes_static(gc, "gate", FX)
    assert ok, why


def test_multi_point_fit_relaxes_the_reproj_bar():
    # a 7-point fit is held to the 3 px bar instead: 2.6 px now passes
    gc = make_gc(n_pts=7, reproj=2.6)
    ok, why = glf.passes_static(gc, "gate", FX)
    assert (ok, why) == (True, "ok")


def test_reject_normal_tilt():
    gc = make_gc(normal_cam=(0.0, 0.6, 0.8))  # |normal_cam[1]| > 0.45
    ok, why = glf.passes_static(gc, "gate", FX)
    assert (ok, why) == (False, "normal_tilt 0.60")


def test_reject_facing_away():
    gc = make_gc(facing=0.0)
    ok, why = glf.passes_static(gc, "gate", FX)
    assert (ok, why) == (False, "facing_away")


def test_reject_too_few_confirmed_corners():
    # reproj held > strong_fit_px so the strong-fit bypass cannot apply
    gc = make_gc(n_confirmed=3, reproj=2.0)
    ok, why = glf.passes_static(gc, "gate", FX)
    assert (ok, why) == (False, "confirmed=3")


def test_strong_fit_bypasses_min_confirmed():
    # only 3 confirmed corners, but a 7-point fit at 1.2 px is strong enough
    gc = make_gc(n_confirmed=3, n_pts=7, reproj=1.2)
    ok, why = glf.passes_static(gc, "gate", FX)
    assert (ok, why) == (True, "ok")


def test_reject_range_too_close():
    gc = make_gc(range_m=0.5, side_px=FX * OUTER_M / 0.5)
    ok, why = glf.passes_static(gc, "gate", FX)
    assert (ok, why) == (False, "range=0.5")


def test_reject_range_too_far():
    """Past the window, whatever the window is.

    The window moved twice on 2026-09-20 (20 m -> RELIABLE_RANGE_M 80 m -> 20 m, the last
    one as the flight path's own far bound on every sighting). The range is taken from the
    config so the test states the rule and not the number.
    """
    far = glf.LocalizeConfig().range_max_m * 1.2
    gc = make_gc(range_m=far, side_px=FX * OUTER_M / far)
    ok, why = glf.passes_static(gc, "gate", FX)
    assert (ok, why) == (False, "range=%.1f" % far)


def test_reject_size_range_disagree():
    # apparent size says 14 m, pose says 10 m: a 40% disagreement (> 25% frac)
    gc = make_gc(range_m=10.0, side_px=FX * OUTER_M / 14.0)
    ok, why = glf.passes_static(gc, "gate", FX)
    assert (ok, why) == (False, "size_range_disagree 14.0 vs 10.0")


def test_order_verdict_checked_before_pose():
    """Two things are wrong at once; the earlier check in the function wins."""
    gc = make_gc()
    gc.pose = None
    ok, why = glf.passes_static(gc, "reject", FX)
    assert (ok, why) == (False, "verdict=reject")


def test_passes_static_ok_without_image():
    ok, why = glf.passes_static(make_gc(), "gate", FX)
    assert (ok, why) == (True, "ok")


def test_colour_check_skipped_with_dom_only_no_img_bgr():
    # a solid-red candidate would fail centre_not_clear if the colour test
    # ran, but passing only `dom` (no img_bgr) skips the colour test entirely
    img, gc = render_gate_image(solid=True)
    dom = gv2.red_dominance_f32(img)
    ok, why = glf.passes_static(gc, "gate", FX, dom=dom)
    assert (ok, why) == (True, "ok")
    # confirm it would indeed have failed had img_bgr been supplied
    ok_with_img, why_with_img = glf.passes_static(gc, "gate", FX, img_bgr=img)
    assert ok_with_img is False and why_with_img.startswith("centre_not_clear")


# --------------------------------------------------------------------------
# _hole_clear_coverage directly
# --------------------------------------------------------------------------

def test_hole_clear_coverage_clear_opening():
    img, gc = render_gate_image()
    dom = gv2.red_dominance_f32(img)
    cover = glf._hole_clear_coverage(gc, dom, DEFAULT_CFG.hole_shrink)
    assert cover > 0.97


def test_hole_clear_coverage_nan_without_full_inner_quad():
    img, gc = render_gate_image()
    gc.uv8[0] = [np.nan, np.nan]
    dom = gv2.red_dominance_f32(img)
    cover = glf._hole_clear_coverage(gc, dom, DEFAULT_CFG.hole_shrink)
    assert np.isnan(cover)


def test_hole_clear_coverage_gate_behind_is_an_island():
    # another gate visible through the opening: a red square island well inside
    # the hole leaves the non-red surround connected, so the opening still counts
    img, gc = render_gate_image()
    c = gc.uv8[:4].mean(axis=0).astype(int)
    side = int(0.3 * np.linalg.norm(gc.uv8[1] - gc.uv8[0]))
    cv2.rectangle(img, (c[0] - side // 2, c[1] - side // 2), (c[0] + side // 2, c[1] + side // 2), (0, 0, 220), -1)
    dom = gv2.red_dominance_f32(img)
    cover = glf._hole_clear_coverage(gc, dom, DEFAULT_CFG.hole_shrink)
    assert cover > 0.8
    ok, why = glf.passes_static(gc, "gate", FX, img_bgr=img)
    assert ok, why


# --------------------------------------------------------------------------
# hollow-centre, end to end through passes_static
# --------------------------------------------------------------------------

def test_hollow_centre_clear_opening_passes():
    img, gc = render_gate_image()
    ok, why = glf.passes_static(gc, "gate", FX, img_bgr=img)
    assert (ok, why) == (True, "ok")


def test_hollow_centre_red_bar_centre_obstructed_even_though_mean_stays_low():
    img, gc = render_gate_image(bar_h=5)
    mean_red_hole = gv2.features(gc, img, None, None)["red_hole"]
    assert mean_red_hole < DEFAULT_CFG.hole_red_max  # the mean alone looks clear
    ok, why = glf.passes_static(gc, "gate", FX, img_bgr=img)
    assert ok is False
    assert why.startswith("centre_obstructed clear=")


def test_hollow_centre_solid_red_fails_centre_not_clear():
    img, gc = render_gate_image(solid=True)
    ok, why = glf.passes_static(gc, "gate", FX, img_bgr=img)
    assert (ok, why) == (False, "centre_not_clear red_hole=220")


def test_hollow_centre_pale_ring_fails_ring_not_red():
    img, gc = render_gate_image(ring_color=(150, 150, 180))
    ok, why = glf.passes_static(gc, "gate", FX, img_bgr=img)
    assert (ok, why) == (False, "ring_not_red red_ring=30")


# --------------------------------------------------------------------------
# LocalizeFilter: persistence and dedup
# --------------------------------------------------------------------------

def test_persistence_needs_min_hits_across_frames():
    filt = glf.LocalizeFilter()
    gc = make_gc()
    for k in range(DEFAULT_CFG.min_hits - 1):
        ok, why = filt.update(k, [gc], ["gate"], FX)[0]
        assert ok is False
        assert why == "persistence hits=%d" % (k + 1)
    k = DEFAULT_CFG.min_hits - 1
    ok, why = filt.update(k, [gc], ["gate"], FX)[0]
    assert (ok, why) == (True, "ok hits=%d" % DEFAULT_CFG.min_hits)


def test_persistence_short_gap_does_not_fully_reset():
    filt = glf.LocalizeFilter()
    gc = make_gc()
    last_k = DEFAULT_CFG.min_hits - 1
    for k in range(DEFAULT_CFG.min_hits):
        filt.update(k, [gc], ["gate"], FX)
    gap_k = last_k + (DEFAULT_CFG.window - 1)  # < window: track survives
    ok, why = filt.update(gap_k, [gc], ["gate"], FX)[0]
    assert ok is False
    assert why != "persistence hits=1"  # old hits still partly in the window


def test_persistence_gap_of_window_resets_track():
    filt = glf.LocalizeFilter()
    gc = make_gc()
    last_k = DEFAULT_CFG.min_hits - 1
    for k in range(DEFAULT_CFG.min_hits):
        filt.update(k, [gc], ["gate"], FX)
    gap_k = last_k + DEFAULT_CFG.window  # == window: track is dropped
    ok, why = filt.update(gap_k, [gc], ["gate"], FX)[0]
    assert (ok, why) == (False, "persistence hits=1")


def test_two_far_apart_gates_form_two_tracks_and_both_pass():
    filt = glf.LocalizeFilter()
    gc_a = make_gc(center=(300.0, 300.0))
    gc_b = make_gc(center=(1600.0, 800.0))
    results = None
    for k in range(DEFAULT_CFG.min_hits):
        results = filt.update(k, [gc_a, gc_b], ["gate", "gate"], FX)
    assert len(filt.tracks) == 2
    assert results == [(True, "ok hits=%d" % DEFAULT_CFG.min_hits)] * 2


def test_range_jump_breaks_match_creates_new_track():
    filt = glf.LocalizeFilter()
    gc_near = make_gc(range_m=10.0, center=(700.0, 700.0))
    filt.update(0, [gc_near], ["gate"], FX)
    assert len(filt.tracks) == 1
    gc_far = make_gc(range_m=15.0, center=(700.0, 700.0))  # 1.5x range jump
    ok, why = filt.update(1, [gc_far], ["gate"], FX)[0]
    assert len(filt.tracks) == 2  # did not match the existing track
    assert (ok, why) == (False, "persistence hits=1")


def test_dedup_keeps_lower_reprojection_marks_other_duplicate():
    filt = glf.LocalizeFilter()
    center = (500.0, 500.0)
    size = FX * OUTER_M / 10.0
    # seed a track that already has min_hits - 1 hits so this frame's pair of
    # overlapping detections becomes the confirming hit for both
    filt.tracks = [glf._Track(cx=center[0], cy=center[1], size=size,
                               range_m=10.0, hits=list(range(DEFAULT_CFG.min_hits - 1)))]
    offset = 0.1 * size  # well within match_frac * size: overlapping
    gc_good = make_gc(range_m=10.0, center=center, reproj=0.4)
    gc_worse = make_gc(range_m=10.0, center=(center[0] + offset, center[1]), reproj=1.8)
    k = DEFAULT_CFG.min_hits - 1
    out = filt.update(k, [gc_good, gc_worse], ["gate", "gate"], FX)
    assert out[0] == (True, "ok hits=%d" % DEFAULT_CFG.min_hits)
    assert out[1] == (False, "duplicate")
