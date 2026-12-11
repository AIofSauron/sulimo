"""The V3 x-ray arm's acceptance gates 1-2 (native/detector_v2/xray_v3.cpp, docs/V3_XRAY.md) on
synthetic candidates, against a numpy reference of the same rule (`ref_eval` below: the Python
reference kept next to the C++).

The scene, at the 960 px tap: a NEAR gate whose opening is the rect ENCL, its frame red outside
it; a FAR gate of outer side 100 px (opening k x 100 = 55.5 px) seen through that opening.

  A  clean: the far gate wholly inside ENCL                    -> both gates pass
  B  cut on the right by the near frame (occluded_sides 4); the hole segmentation hands over is
     truncated at ENCL's right edge, 38 px wide                -> the predicted ring is the true
     one, every missing pixel is behind the near frame: explained 1.0, both gates pass
  B2 as B, but the two inner corners the corner stage put on the near opening's edge (the
     0123 failure, nested_candidate_mechanism.md section 2: 76 of 77 fits) are offered as
     measured                                                  -> gate 2 refuses: centre unstable
  C  half the ring missing IN THE OPEN (nothing red there)     -> gate 1 refuses
  D  as B with one refiner-confirmed corner                   -> gate 2 refuses on the count
  E  a 4 px sliver of the opening visible, the rest behind the near frame (fill 0.346)
                                                               -> gate 1 passes, gate 2 refuses
"""
import math
import types

import numpy as np
import pytest

gv = pytest.importorskip("_gate_v2_native")

W, H = 960, 540
K = 1.4986 / 2.69875
ENCL = (300, 100, 300, 300)                  # x, y, w, h of the near gate's opening
SPEED = dict(xr_enable=True, xr_gates=True, xr_explained_min=0.85, xr_min_confirmed=2,
             xr_fill_min=0.35, xr_centre_tol_frac=0.10, xr_max_per_frame=4)


def raster(x1, y1, x2, y2):
    """Pixels whose centre lies in [x1, x2) x [y1, y2) -- the rule xray_v3.cpp uses."""
    xs = np.arange(W) + 0.5
    ys = np.arange(H) + 0.5
    return (ys[:, None] >= y1) & (ys[:, None] < y2) & (xs[None, :] >= x1) & (xs[None, :] < x2)


def encl_mask():
    x, y, w, h = ENCL
    return raster(x, y, x + w, y + h)


def near_frame():
    x, y, w, h = ENCL
    bar = 0.5 * (1 - K) / K * w                # the near gate's own bar, from its opening
    return raster(x - bar, y - bar, x + w + bar, y + h + bar) & ~encl_mask()


def model(s):
    h = 0.5 * K if s < 4 else 0.5
    q = s & 3
    return (-h if q in (0, 3) else h), (-h if q in (0, 1) else h)


def far_scene(cx, cy, side=100.0, drop=None):
    """(candidate mask, hole rect in pixels [x1, y1, x2, y2), true corner positions)."""
    so = K * side
    outer = raster(cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2)
    opening = raster(cx - so / 2, cy - so / 2, cx + so / 2, cy + so / 2)
    ring = outer & ~opening
    if drop is not None:
        ring &= ~drop
    vis = ring & encl_mask()
    grown = raster(cx - 0.58 * side, cy - 0.58 * side, cx + 0.58 * side, cy + 0.58 * side)
    mask = vis | (near_frame() & grown)        # the nested carve takes the near frame's pixels too
    hole = opening & encl_mask()
    ys, xs = np.nonzero(hole)
    rect = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
    corners = [(cx + side * model(s)[0], cy + side * model(s)[1]) for s in range(8)]
    return mask.astype(np.uint8) * 255, rect, corners


def make_gc(mask, rect, corners, measured, confirmed):
    x1, y1, x2, y2 = rect
    hole = np.array([[x1, y1], [x2 - 1, y1], [x2 - 1, y2 - 1], [x1, y2 - 1]], np.float32)
    ys, xs = np.nonzero(mask)
    cand = types.SimpleNamespace(
        cid=1, outer_pts=np.zeros((0, 2), np.float32), outer_all_pts=np.zeros((0, 2), np.float32),
        hole_pts=hole, bbox=(int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1),
        area_px=float(len(xs)), hole_area_px=float((x2 - x1) * (y2 - y1)), touches={},
        clipped=False, opening_ok=True, est_outer_side_px=100.0, split_from=None, merged_junk=False,
        mask=mask, trace=[], nested_in=0)
    uv = np.full((8, 2), np.nan, np.float32)
    vis = np.zeros(8, np.int64)
    src = ["none"] * 8
    for s, p in measured.items():
        uv[s] = p
        vis[s] = 2 if s in confirmed else 1
        src[s] = "line+refined" if s in confirmed else "line"
    for s in range(8):                         # the rest DERIVED, as the concentric model does
        if s not in measured:
            uv[s] = corners[s]
            vis[s] = 1
            src[s] = "derived"
    return types.SimpleNamespace(uv8=uv, vis8=vis, src8=src, pose=None, pose_trusted=False,
                                 demoted=[], reasons=[], cand=cand)


def ref_eval(gc, occ, parent):
    """numpy reference of xray_v3.cpp xr_evaluate (gate 1, the fill, the 2-of-N centre)."""
    hp = gc.cand.hole_pts
    if hp is not None:
        r = [hp[:, 0].min(), hp[:, 1].min(), hp[:, 0].max() + 1.0, hp[:, 1].max() + 1.0]
    else:
        r = [float(v) for v in gc.cand.bbox]
    cut_x = bool(occ & 1) != bool(occ & 4)
    cut_y = bool(occ & 2) != bool(occ & 8)
    mw, mh = r[2] - r[0], r[3] - r[1]
    lx, ly = mw, mh
    if cut_x and not cut_y:
        lx = max(mw, mh)
    elif cut_y and not cut_x:
        ly = max(mw, mh)
    elif cut_x and cut_y:
        lx = ly = max(mw, mh)

    def place(lo, hi, cut_lo, cut_hi, ln):
        if cut_hi and not cut_lo:
            return lo, lo + ln
        if cut_lo and not cut_hi:
            return hi - ln, hi
        c = 0.5 * (lo + hi)
        return c - ln / 2, c + ln / 2
    ax1, ax2 = place(r[0], r[2], occ & 1, occ & 4, lx)
    ay1, ay2 = place(r[1], r[3], occ & 2, occ & 8, ly)
    cx, cy = 0.5 * (ax1 + ax2), 0.5 * (ay1 + ay2)
    s_in, s_out = (1.0, 1.0 / K) if hp is not None else (K, 1.0)
    inner = raster(cx - s_in * lx / 2, cy - s_in * ly / 2, cx + s_in * lx / 2, cy + s_in * ly / 2)
    side = s_out * max(lx, ly)
    ring = raster(cx - s_out * lx / 2, cy - s_out * ly / 2, cx + s_out * lx / 2, cy + s_out * ly / 2) & ~inner
    red = (gc.cand.mask > 0) | (parent > 0)
    thr = encl_mask()
    own = (ring & thr & red).sum()
    expl = (ring & ~thr & red).sum()
    unex = (ring & ~red).sum()
    # the ring pixels outside the image count as explained (none in these scenes)
    explained = expl / (expl + unex) if expl + unex else 1.0
    accounted = (own + expl) / ring.sum()
    fill = own / ring.sum()
    meas = [s for s in range(8) if not gc.src8[s].startswith("derived") and gc.src8[s] != "none"]
    cs = []
    for i in range(len(meas)):
        for j in range(i + 1, len(meas)):
            ma, mb = complex(*model(meas[i])), complex(*model(meas[j]))
            za, zb = complex(*gc.uv8[meas[i]]), complex(*gc.uv8[meas[j]])
            A = (za - zb) / (ma - mb)
            cs.append(za - A * ma)
    med = complex(np.median([c.real for c in cs]), np.median([c.imag for c in cs])) if cs else None
    spread = max((abs(a - b) for i, a in enumerate(cs) for b in cs[i + 1:]), default=0.0) / side if cs else math.inf
    return dict(explained=explained, accounted=accounted, fill=fill, side=side, spread=spread, centre=med, n_meas=len(meas))


def run(case_gc, occ):
    parent = near_frame().astype(np.uint8) * 255
    got = gv.xr_evaluate(case_gc, ENCL, parent, occ, SPEED)
    ref = ref_eval(case_gc, occ, parent)
    # C++ and the numpy reference count the same pixels and solve the same similarities
    assert abs(got["explained"] - ref["explained"]) < 1e-12, (got, ref)
    assert abs(got["accounted"] - ref["accounted"]) < 1e-12, (got, ref)
    assert abs(got["fill"] - ref["fill"]) < 1e-12, (got, ref)
    assert abs(got["side_px"] - ref["side"]) < 1e-9, (got, ref)
    assert got["n_meas"] == ref["n_meas"], (got, ref)
    if ref["n_meas"] >= 2:
        assert abs(got["spread_frac"] - ref["spread"]) < 1e-5, (got, ref)
        assert abs(got["centre"][0] - ref["centre"].real) < 1e-3 and abs(got["centre"][1] - ref["centre"].imag) < 1e-3
    return got


def test_a_clean_far_gate_passes_both():
    mask, rect, cs = far_scene(450.0, 250.0)
    gc = make_gc(mask, rect, cs, {s: cs[s] for s in range(8)}, set(range(8)))
    e = run(gc, 0)
    assert e["explained"] == 1.0 and e["fill"] > 0.95, e      # nothing missing, the ring is whole
    assert e["side_px"] == pytest.approx(100.0, abs=2.0), e   # the outer side from the 55-56 px hole
    assert e["gate1"] and e["gate2"], e["why"]
    assert e["centre"][0] == pytest.approx(450.0, abs=1e-3) and e["centre"][1] == pytest.approx(250.0, abs=1e-3)


def test_cut_by_the_near_frame_is_explained_and_passes():
    mask, rect, cs = far_scene(590.0, 250.0)
    assert rect[2] - rect[0] == 38, rect                      # the truncated hole: 562..600
    left = {0: cs[0], 3: cs[3], 4: cs[4], 7: cs[7]}
    e = run(make_gc(mask, rect, cs, left, set(left)), 4)
    assert e["explained"] == 1.0, e                           # every missing pixel is behind the near frame
    # the visible share of the ring: x < 600 of the 540..640 square minus the 562..618 opening
    vis = (60 * 100 - 38 * 56) / (100 * 100 - 56 * 56)
    assert e["fill"] == pytest.approx(vis, abs=0.02), e
    assert e["gate1"] and e["gate2"], e["why"]
    assert e["centre"][0] == pytest.approx(590.0, abs=1e-3), e


def test_corners_on_the_near_opening_edge_make_the_centre_unstable():
    mask, rect, cs = far_scene(590.0, 250.0)
    meas = {0: cs[0], 3: cs[3], 4: cs[4], 7: cs[7],
            1: (600.0, cs[1][1]), 2: (600.0, cs[2][1])}       # inner TR/BR on the near edge, 17.75 px short
    e = run(make_gc(mask, rect, cs, meas, set(meas)), 4)
    assert e["gate1"], e["why"]
    assert not e["gate2"] and "unstable" in e["why"], e["why"]
    assert e["spread_frac"] > 0.10, e


def test_ring_missing_in_the_open_fails_gate1():
    drop = raster(0, 0, W, 250.0)                             # the top half of the far ring is not there
    mask, rect, cs = far_scene(450.0, 250.0, drop=drop)
    gc = make_gc(mask, rect, cs, {s: cs[s] for s in range(8)}, set(range(8)))
    e = run(gc, 0)
    assert e["explained"] < 0.05, e                           # nothing red where the ring is missing
    assert not e["gate1"] and "gate 1" in e["why"], e["why"]


def test_one_confirmed_corner_fails_gate2():
    mask, rect, cs = far_scene(590.0, 250.0)
    left = {0: cs[0], 3: cs[3], 4: cs[4], 7: cs[7]}
    e = run(make_gc(mask, rect, cs, left, {4}), 4)
    assert e["gate1"] and e["confirmed"] == 1, e
    assert not e["gate2"] and "confirmed" in e["why"], e["why"]


def test_mostly_hidden_fails_gate2_on_fill():
    # outer 574..674, opening 596.25..651.75: a 4 px sliver of the opening and 26 px of ring
    # columns are visible left of the near edge at x = 600 -> (26 x 100 - 4 x 56) / 6864 = 0.346
    mask, rect, cs = far_scene(624.0, 250.0)
    meas = {0: cs[0], 3: cs[3], 4: cs[4], 7: cs[7]}
    e = run(make_gc(mask, rect, cs, meas, set(meas)), 4)
    assert e["gate1"] and e["explained"] == 1.0, e["why"]
    assert 0.33 < e["fill"] < 0.35, e
    assert not e["gate2"] and "fill" in e["why"], e["why"]


def test_no_admitted_opening_predicts_from_the_bbox():
    # a far gate whose opening segmentation did not admit (hole_pts None): the ring is predicted
    # from the candidate's bbox, the outer extent, k x it for the opening -- the same ring
    mask, rect, cs = far_scene(450.0, 250.0)
    gc = make_gc(mask, rect, cs, {s: cs[s] for s in range(8)}, set(range(8)))
    gc.cand.hole_pts = None
    gc.cand.bbox = (400, 200, 500, 300)
    e = gv.xr_evaluate(gc, ENCL, near_frame().astype(np.uint8) * 255, 0, SPEED)
    assert not e["has_opening"] and "from bbox" in e["why"], e
    assert e["side_px"] == pytest.approx(100.0, abs=1e-9), e
    assert e["explained"] == 1.0 and e["fill"] > 0.97, e
    assert e["gate1"] and e["gate2"], e["why"]


def test_a_few_eroded_pixels_do_not_fail_gate1():
    # why gate 1 reads ACCOUNTED, not explained / missing: a whole ring with a 2 px strip eroded
    # off its outer left edge (in the open, nothing red there) has missing > 0 and none of it
    # explained -- the literal ratio is 0 -- while 98 % of the ring is there
    drop = raster(400.0, 0, 402.0, H)
    mask, rect, cs = far_scene(450.0, 250.0, drop=drop)
    gc = make_gc(mask, rect, cs, {s: cs[s] for s in range(8)}, set(range(8)))
    e = run(gc, 0)
    assert e["explained"] == 0.0, e
    assert e["accounted"] > 0.95 and e["gate1"], e["why"]
