"""Tests for gate_corners_v2: synthetic 1080p gates through gollum's camera.

(Written against bilbo's calibration, fx 1270.7; this repository carries only
calibration/gollum/camera_intrinsics.json, fx 1267.5 at the same 1920x1080, so
it runs on that file since 2026-09-24. Every truth below is projected through
whichever file is loaded, so the change of camera moves no expected pixel.)

THE RENDERER IS THE TRUTH. Every frame here is the 8-point gate model
(`gate_corners_v2._obj_gate8`) projected through a known pose with the drone's
measured K and radtan distortion, so the exact pixel each corner should land
on is `cv2.projectPoints` of that same model -- no hand-placed corners, no
tolerance on the ground truth itself. The gate is drawn as a DENSE polyline
(128 points per edge, projected individually) at 4x supersampling: a straight
3D edge is a CURVE in the distorted image, and a 4-vertex fillPoly would bend
every edge by a pixel or two and quietly cap the accuracy these tests claim
to measure.

The GateCandidate is built here from the rendered mask, the way the contract
says `gate_segment_v2` will build it -- outer boundary, free (non-border)
subset, the opening's boundary -- so these tests do not depend on that module
existing. The opening is found as "inside the outer contour and not red",
NOT as a findContours child: when the top of the ring leaves the frame the
opening is no longer enclosed and has no child contour, yet it still has a
boundary and the line method still wants it.
"""

import gc as _gc
import os
import time

# THE CAMERA IS LOADED HERE, NOT TAKEN FROM camera_model's SINGLETONS.
# Every number in this file -- the bisected poses, the distances at which a
# gate clips the frame, the 30 px far gate -- is arithmetic on gollum's
# measured intrinsics (fx 1267.5, 1920x1080, radtan; bilbo's fx 1270.7 before). `camera_model` resolves
# its module-level FX/CAMERA_MATRIX ONCE at first import, from AIGP_DRONE and
# DET_CALIB as they stood at that moment, and falls back to the sim pinhole
# (fx 320 at 640x360) when they say so. Setting those variables here is
# therefore worthless the moment any other test module in the suite is
# collected first and imports camera_model ahead of us -- which is exactly
# what `pytest -q` in this directory does.
#
# So the calibration is read straight from gollum's file with
# `camera_model.load_calibration`, a pure function of its path, and K/dist are
# passed EXPLICITLY to `extract_corners` and `detect_gates_v2` everywhere
# below. Nothing in this file reads a camera_model singleton, so it does not
# care what the rest of the suite did to them, or in what order.

import cv2                                            # noqa: E402
import numpy as np                                    # noqa: E402
import pytest                                         # noqa: E402

import camera_model as cm                             # noqa: E402
import gate_corners_v2 as gc                          # noqa: E402

W, H = 1920, 1080
INNER_M, OUTER_M = 1.4986, 2.69875
CALIB = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "calibration", "gollum", "camera_intrinsics.json")   # the one calibration here (bilbo's until 2026-09-24)
_cal = cm.load_calibration(CALIB)                     # pure: path in, numbers out
if _cal is None:
    K = DIST = None
    _why = "cannot read %s" % CALIB
else:
    _fx, _fy, _cx, _cy, _w, _h, _dist = _cal[:7]
    K = np.array([[_fx, 0.0, _cx], [0.0, _fy, _cy], [0.0, 0.0, 1.0]])
    DIST = np.asarray(_dist, dtype=np.float64).reshape(1, -1)
    _why = ("%s is not the 1920x1080 camera these tests are written against "
            "(fx %.1f at %dx%d)" % (CALIB, _fx, _w, _h)
            if (_w, _h) != (W, H) else None)
# A SKIP, not a collection error: a missing or replaced calibration is a
# reason not to run these tests, never a reason to break the suite around them.
pytestmark = pytest.mark.skipif(_why is not None, reason=str(_why))
if _cal is None:                                      # keep module import clean
    K = np.eye(3)
    DIST = np.zeros((1, 5))
BG = (40, 40, 40)
RED = (0, 0, 220)
SS = 4                                                # supersampling factor
_R0 = np.diag([1.0, -1.0, -1.0])                      # fronto-parallel, facing us
_SS_BUF = None                                        # the render scratch buffer


# ---------------------------------------------------------------- geometry

def _rx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)


def _ry(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)


def _square3(size_m):
    h = size_m / 2.0
    return np.array([[-h, +h, 0.0], [+h, +h, 0.0],
                     [+h, -h, 0.0], [-h, -h, 0.0]], dtype=np.float64)


def _dense(corners3, n=128):
    """Densify a 3D quad's outline so its PROJECTION follows the lens curve."""
    out = []
    for i in range(4):
        a, b = corners3[i], corners3[(i + 1) % 4]
        for t in np.linspace(0.0, 1.0, n, endpoint=False):
            out.append(a + t * (b - a))
    return np.asarray(out, dtype=np.float64)


def truth8(R, t):
    """(8,2) the exact distorted pixels of the 8 slots under this pose."""
    obj = np.vstack([_square3(INNER_M), _square3(OUTER_M)])
    rvec, _ = cv2.Rodrigues(np.asarray(R, np.float64))
    uv, _ = cv2.projectPoints(obj, rvec, np.asarray(t, np.float64).reshape(3, 1),
                              K, DIST)
    return uv.reshape(8, 2)


def render(R, t, outer_corners3=None):
    """A 1080p frame with the gate drawn through (R, t). `outer_corners3`
    overrides the OUTER square's 3D corners (the corrupted-corner test)."""
    # supersampled pixel centres: original coord u lands at SS*u + (SS-1)/2,
    # which is what INTER_AREA averages back down. Scaling K alone would
    # shift the whole render by (SS-1)/(2*SS) px and cap the accuracy below.
    Kss = K.copy()
    Kss[0, 0] *= SS
    Kss[1, 1] *= SS
    Kss[0, 2] = SS * K[0, 2] + 0.5 * (SS - 1)
    Kss[1, 2] = SS * K[1, 2] + 0.5 * (SS - 1)
    # ONE supersample buffer, reused. A fresh (4320, 7680, 3) array per
    # render is 100 MB, and churning a couple of GB through the allocator
    # over a test session leaves every later cv2 call faulting in new pages
    # -- it read as a 5x slowdown in the timing test, none of it the module.
    global _SS_BUF
    if _SS_BUF is None:
        _SS_BUF = np.empty((H * SS, W * SS, 3), dtype=np.uint8)
    img = _SS_BUF
    img[:] = BG
    rvec, _ = cv2.Rodrigues(np.asarray(R, np.float64))
    tv = np.asarray(t, np.float64).reshape(3, 1)
    outer3 = _square3(OUTER_M) if outer_corners3 is None else np.asarray(
        outer_corners3, np.float64).reshape(4, 3)
    for corners3, col in ((outer3, RED), (_square3(INNER_M), BG)):
        uv, _ = cv2.projectPoints(_dense(corners3), rvec, tv, Kss, DIST)
        poly = np.round(uv.reshape(-1, 2) * 16.0).astype(np.int32)
        cv2.fillPoly(img, [poly], col, lineType=cv2.LINE_8, shift=4)
    img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(img, (3, 3), 1.0)


def _bisect(make_pose, probe, want, lo=-0.7, hi=0.7, iters=60):
    """Find the camera angle that puts `probe(R, t)` at `want` pixels."""
    def f(a):
        R, t = make_pose(a)
        return probe(R, t) - want
    flo, fhi = f(lo), f(hi)
    for _ in range(8):                     # widen rather than give up
        if flo * fhi < 0:
            break
        lo, hi = lo - 0.5 * abs(lo or 1.0), hi + 0.5 * abs(hi or 1.0)
        flo, fhi = f(lo), f(hi)
    assert flo * fhi < 0, (
        "no camera angle in [%.2f, %.2f] puts the probe at %.1f px "
        "(f(lo)=%.1f, f(hi)=%.1f)" % (lo, hi, want, flo, fhi))
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if f(mid) * flo > 0:
            lo, flo = mid, f(mid)
        else:
            hi = mid
    R, t = make_pose(0.5 * (lo + hi))
    return R, t


def pose(Z=6.0, yaw_deg=0.0, pitch_cam_deg=0.0, yaw_cam_deg=0.0):
    """Gate `Z` m ahead, yawed about its own vertical, then the CAMERA
    pitched/yawed (which rotates both R and t, as a real camera does)."""
    R = _R0 @ _ry(np.radians(yaw_deg))
    t = np.array([0.0, 0.0, float(Z)])
    C = _rx(np.radians(pitch_cam_deg)) @ _ry(np.radians(yaw_cam_deg))
    return C @ R, C @ t


# ------------------------------------------------------- candidate building

class Cand(object):
    """The GateCandidate of gate_segment_v2's contract, built from a mask."""

    def __init__(self, **kw):
        self.__dict__.update(kw)


def build_candidate(img, merged_junk=False, band_frac=None, margin=2.0,
                    cid=0, merge_opening=False):
    """Rendered frame -> GateCandidate, the way the contract describes one."""
    dom = gc.red_dominance_f32(img)
    mask = (dom > 60.0).astype(np.uint8) * 255
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    assert cnts, "nothing red was rendered"
    c = max(cnts, key=cv2.contourArea)
    outer_all = c.reshape(-1, 2).astype(np.float32)

    # The opening = inside the ring's CONVEX HULL and not red. A child
    # contour would do for a whole ring, but once the top bar leaves the
    # frame the ring is a U and its opening is not enclosed by anything --
    # there is no child contour, yet the opening still has a boundary and
    # the line method still wants it.
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, [cv2.convexHull(c)], -1, 255, -1)
    opening = cv2.bitwise_and(filled, cv2.bitwise_not(mask))
    ocs, _ = cv2.findContours(opening, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    hole_pts, hole_area, hole_region = None, 0.0, None
    if ocs:
        oc = max(ocs, key=cv2.contourArea)
        if cv2.contourArea(oc) > 40.0:
            hole_pts = oc.reshape(-1, 2).astype(np.float32)
            hole_area = float(cv2.contourArea(oc))
            # the OPENING only: the hull also leaves staircase slivers along
            # every outer edge, and dilating those would shred the outer
            # boundary into dozens of two-pixel runs.
            hole_region = np.zeros_like(mask)
            cv2.drawContours(hole_region, [oc], -1, 255, -1)

    # When the ring's top bar leaves the frame the ring is a U, so ONE
    # external contour traces the outer boundary AND comes back around the
    # opening. `outer_*_pts` is the OUTER ring boundary by the contract, so
    # the stretch that hugs the opening is taken out here (the opening is
    # >= the ring's thickness away from every outer edge, so a 2 px dilation
    # separates them without touching the outer boundary).
    if merge_opening:
        # THE CLIPPED RING WITH NO CHILD CONTOUR. Once the top bar leaves the
        # frame `findContours` returns ONE chain that traces the outer border
        # and comes back around the opening, and there is no `hole_pts` to
        # hand over -- both squares' edges arrive as `outer_pts`, two rails
        # per side, which is what the segmenter really emits on the approach.
        hole_pts, hole_area, hole_region = None, 0.0, None
    if hole_pts is not None:
        near_hole = cv2.dilate(hole_region, np.ones((5, 5), np.uint8))
        xs = np.clip(outer_all[:, 0].astype(int), 0, W - 1)
        ys = np.clip(outer_all[:, 1].astype(int), 0, H - 1)
        outer_all = outer_all[near_hole[ys, xs] == 0]

    free = outer_all[(outer_all[:, 0] >= margin) & (outer_all[:, 1] >= margin)
                     & (outer_all[:, 0] <= W - 1 - margin)
                     & (outer_all[:, 1] <= H - 1 - margin)]
    if band_frac is not None:                       # the merged-junk band
        ys = outer_all[:, 1]
        mid = 0.5 * (ys.min() + ys.max())
        half = band_frac * (ys.max() - ys.min())
        free = free[np.abs(free[:, 1] - mid) <= half]

    x, y, bw, bh = cv2.boundingRect(c)
    # (x0, y0, x1, y1) exclusive max, the convention gate_segment_v2 emits
    # (:685) -- NOT boundingRect's (x, y, w, h).
    return Cand(cid=cid, outer_pts=free, outer_all_pts=outer_all,
                hole_pts=hole_pts, bbox=(x, y, x + bw, y + bh),
                area_px=float(cv2.contourArea(c)), hole_area_px=hole_area,
                touches={"left": x <= 1, "top": y <= 1,
                         "right": x + bw >= W - 1, "bottom": y + bh >= H - 1},
                clipped=bool(x <= 1 or y <= 1 or x + bw >= W - 1
                             or y + bh >= H - 1),
                opening_ok=hole_pts is not None,
                est_outer_side_px=float(max(bw, bh)), split_from=None,
                merged_junk=bool(merged_junk), mask=mask, trace=[])


def run(img, cand, cfg=None):
    return gc.extract_corners(img, cand, K, DIST, cfg)


def err(res, tr, slot):
    return float(np.linalg.norm(res.uv8[slot].astype(np.float64) - tr[slot]))


def report(name, res, tr):
    lines = ["", "--- %s ---" % name]
    for k in range(8):
        e = err(res, tr, k) if res.vis8[k] else float("nan")
        lines.append("  %-9s vis %d  src %-16s err %6.2f px"
                     % (gc.SLOT_NAMES[k], res.vis8[k], res.src8[k], e))
    if res.pose is not None:
        lines.append("  pose %.3f m, %.2f px max, n=%d, trusted %s, demoted %s"
                     % (res.pose.range_m, res.pose.reproj_max_px,
                        res.pose.n_pts, res.pose_trusted, res.demoted))
    else:
        lines.append("  pose None, demoted %s" % (res.demoted,))
    print("\n".join(lines))


# =========================================================================
# 1. fronto-parallel at 6 m -- also the D-38 IPPE singularity (trace R = -1)
# =========================================================================

def test_fronto_6m_all_eight_confirmed():
    R, t = pose(Z=6.0)
    img = render(R, t)
    tr = truth8(R, t)
    res = run(img, build_candidate(img))
    report("fronto 6 m", res, tr)
    assert np.all(res.vis8 == 2), res.reasons
    worst = max(err(res, tr, k) for k in range(8))
    assert worst < 0.5, "worst corner %.3f px" % worst
    assert res.pose is not None and res.pose_trusted, res.reasons
    assert abs(res.pose.range_m - 6.0) / 6.0 < 0.01, res.pose.range_m


# =========================================================================
# 2. 8 m, yawed 45 deg
# =========================================================================

def test_yaw45_8m():
    R, t = pose(Z=8.0, yaw_deg=45.0)
    img = render(R, t)
    tr = truth8(R, t)
    res = run(img, build_candidate(img))
    report("yaw 45 deg, 8 m", res, tr)
    assert np.all(res.vis8 >= 1), res.reasons
    worst = max(err(res, tr, k) for k in range(8))
    assert worst < 1.0, "worst corner %.3f px" % worst
    assert res.pose is not None and res.pose_trusted, res.reasons


# =========================================================================
# 3. 4 m, outer top clipped, inner fully visible
#    NOTE the spec said "top 25 % of the outer square above the frame with
#    the inner fully visible", which is geometrically impossible: the outer
#    half-height is 428 px at 4 m and the inner half-height 238 px, so the
#    outer top may leave the frame by at most 190 px = 22 % before it takes
#    the inner top with it. This places the INNER top at 45 px, which clips
#    the outer by ~17 % -- the same case, at the largest clip that still
#    satisfies both halves of the requirement.
# =========================================================================

def _clipped_top(Z, want_inner_top_px):
    def mk(a):
        R = _R0
        t = np.array([0.0, 0.0, float(Z)])
        C = _rx(a)
        return C @ R, C @ t
    return _bisect(mk, lambda R, t: truth8(R, t)[0][1], want_inner_top_px)


def test_outer_top_clipped_inner_whole_4m():
    R, t = _clipped_top(4.0, 45.0)
    img = render(R, t)
    tr = truth8(R, t)
    outer_h = tr[7][1] - tr[4][1]
    print("\n  outer top at %.0f px, clipped by %.0f%% of its height"
          % (tr[4][1], -100.0 * tr[4][1] / outer_h))
    res = run(img, build_candidate(img))
    report("4 m, outer top clipped", res, tr)
    assert np.all(res.vis8[0:4] == 2), res.reasons
    for k in (6, 7):                                   # outer BR, BL
        assert res.vis8[k] >= 1, gc.SLOT_NAMES[k]
        assert err(res, tr, k) < 1.5, "%s %.2f px" % (gc.SLOT_NAMES[k],
                                                      err(res, tr, k))
    assert res.vis8[4] == 0 and res.vis8[5] == 0, "outer TL/TR must be absent"
    assert res.pose is not None and res.pose_trusted, res.reasons


# =========================================================================
# 4. 3 m, top 40 % off frame INCLUDING the inner top edge
# =========================================================================

def test_top_40pct_off_frame_3m():
    Z = 3.0

    def mk(a):
        return _rx(a) @ _R0, _rx(a) @ np.array([0.0, 0.0, Z])
    # outer top 40 % of the outer height above y = 0
    R0_, t0_ = mk(0.0)
    tr0 = truth8(R0_, t0_)
    outer_h = tr0[7][1] - tr0[4][1]
    R, t = _bisect(mk, lambda R, t: truth8(R, t)[4][1], -0.40 * outer_h)
    img = render(R, t)
    tr = truth8(R, t)
    assert tr[0][1] < 0 and tr[1][1] < 0, "the inner top must be off frame too"
    res = run(img, build_candidate(img))
    report("3 m, top 40 % off", res, tr)
    for k in (2, 3, 6, 7):                             # inner BR/BL, outer BR/BL
        assert res.vis8[k] >= 1, "%s missing: %s" % (gc.SLOT_NAMES[k], res.reasons)
        assert err(res, tr, k) < 2.0, "%s %.2f px" % (gc.SLOT_NAMES[k],
                                                      err(res, tr, k))
    assert res.pose is not None, res.reasons


# =========================================================================
# 5. only the left half in frame
# =========================================================================

def test_left_half_only():
    Z = 5.0

    def mk(a):                       # the gate slides right, camera unmoved
        return _R0, np.array([float(a), 0.0, Z])
    tr0 = truth8(*mk(0.0))
    outer_w = tr0[5][0] - tr0[4][0]
    # put the outer LEFT edge half an outer width in from the right border:
    # everything right of the gate's centre then leaves the frame.
    R, t = _bisect(mk, lambda R, t: truth8(R, t)[4][0], W - 0.5 * outer_w,
                   lo=-1.0, hi=8.0)
    img = render(R, t)
    tr = truth8(R, t)
    assert tr[5][0] > W and tr[1][0] > W, "the right side must be off frame"
    res = run(img, build_candidate(img))
    report("left half only", res, tr)
    for k in (0, 3, 4, 7):                             # inner TL/BL, outer TL/BL
        assert res.vis8[k] >= 1, "%s missing: %s" % (gc.SLOT_NAMES[k], res.reasons)
    assert res.pose is not None, res.reasons


# =========================================================================
# 6. a far, tiny gate.  NOTE: "30 px outer side" and "15 m+" disagree by a
#    factor of 7 with the camera's focal length (fx = 1268 px, outer 2.69875 m ->
#    30 px is 114 m, and 15 m is 229 px). The pixel size is the operative
#    constraint, so the gate is placed where the outer side really is ~30 px.
# =========================================================================

def test_far_tiny_gate():
    Z = float(K[0, 0] * OUTER_M / 30.0)                # ~114 m
    R, t = pose(Z=Z)
    img = render(R, t)
    tr = truth8(R, t)
    side = float(np.linalg.norm(tr[5] - tr[4]))
    print("\n  outer side %.1f px at %.1f m" % (side, Z))
    res = run(img, build_candidate(img))
    report("far tiny gate", res, tr)
    assert np.all(res.vis8[4:8] >= 1), res.reasons
    assert res.pose is not None, res.reasons


# =========================================================================
# 7. one corrupted outer corner -> demoted, the pose trusted from the rest
#
#    The corner is displaced in the OBJECT, so the rendered gate really is
#    not a square there: every quad candidate sees it, the refiner converges
#    onto the moved edges, and only the PnP can catch it. (Moving it in the
#    candidate's point list alone would be undone by the refiner, which reads
#    the image, not the list.)
#
#    FINDING, worth knowing before trusting `demoted` as "the bad corner":
#    `cv2.minAreaRect` is a RECTANGLE, and a rectangle reprojects as a square
#    at ~0 px for SOME pose, whatever the blob under it looks like -- so on a
#    genuinely non-square blob the IPPE residual cannot rank it below the
#    honest polygon fit, and the minrect candidate wins with all four corners
#    pulled out to the bounding box. One displaced corner therefore lands as
#    two or three disagreeing corners, and the leave-one-out drops them all.
#    The corners are all still returned, which is the contract; the module
#    just cannot say WHICH one moved. `multigate_seeder.quad_candidates`
#    (:576) avoids this by refining every candidate onto the image edges
#    BEFORE scoring it; the spec here scores the coarse quads directly.
# =========================================================================

def test_corrupted_corner_is_demoted():
    Z = 9.0
    R, t = pose(Z=Z)
    d = 20.0 * Z / K[0, 0] / np.sqrt(2.0)              # ~20 px, diagonally out
    outer3 = _square3(OUTER_M).copy()
    outer3[0] += np.array([-d, +d, 0.0])               # outer TL
    img = render(R, t, outer_corners3=outer3)
    tr = truth8(R, t)
    res = run(img, build_candidate(img))
    report("corrupted outer TL", res, tr)
    assert np.all(res.vis8 >= 1), "a corner was deleted: %s" % list(res.vis8)
    assert 4 in res.demoted, "outer TL not demoted: %s" % (res.demoted,)
    assert res.pose is not None and res.pose_trusted, res.reasons
    assert res.pose.n_pts >= 4
    assert abs(res.pose.range_m - Z) / Z < 0.01, res.pose.range_m
    # the inner square never saw the corruption and must survive it
    for k in range(4):
        assert k not in res.demoted, "%s wrongly demoted" % gc.SLOT_NAMES[k]
        assert err(res, tr, k) < 1.0, "%s %.2f px" % (gc.SLOT_NAMES[k],
                                                      err(res, tr, k))


# =========================================================================
# 8. merged_junk: the outer boundary is a band, the hole is intact
# =========================================================================

def test_merged_junk_outer_derived_then_refined():
    R, t = pose(Z=6.0)
    img = render(R, t)
    tr = truth8(R, t)
    cand = build_candidate(img, merged_junk=True, band_frac=0.10)
    res = run(img, cand)
    report("merged_junk, outer band only", res, tr)
    assert np.all(res.vis8[0:4] >= 1), res.reasons
    assert int(np.sum(res.vis8 == 2)) >= 6, (
        "only %d confirmed: %s" % (int(np.sum(res.vis8 == 2)), res.reasons))
    assert any(s.startswith("derived") for s in res.src8[4:8]), res.src8
    for k in range(8):
        if res.vis8[k] == 2:
            assert err(res, tr, k) < 1.5, "%s %.2f px" % (gc.SLOT_NAMES[k],
                                                          err(res, tr, k))


# =========================================================================
# 9. composition with gate_segment_v2, when it exists
# =========================================================================

def test_detect_gates_v2_smoke():
    pytest.importorskip("gate_segment_v2")
    R, t = pose(Z=6.0)
    img = render(R, t)
    tr = truth8(R, t)
    out = gc.detect_gates_v2(img, K=K, dist=DIST)
    assert isinstance(out, list)
    for r in out:
        assert r.uv8.shape == (8, 2) and r.vis8.shape == (8,)
    assert len(out) == 1, "one gate was rendered, %d came back" % len(out)
    res = out[0]
    report("detect_gates_v2, fronto 6 m", res, tr)
    assert np.all(res.vis8 == 2), res.reasons
    assert max(err(res, tr, k) for k in range(8)) < 1.0
    assert res.pose_trusted and abs(res.pose.range_m - 6.0) / 6.0 < 0.01


def test_detect_gates_v2_clipped():
    """The composition on a gate the classical path would have skipped."""
    pytest.importorskip("gate_segment_v2")
    R, t = _clipped_top(4.0, 45.0)
    img = render(R, t)
    tr = truth8(R, t)
    out = gc.detect_gates_v2(img, K=K, dist=DIST)
    assert len(out) == 1
    res = out[0]
    report("detect_gates_v2, 4 m outer top clipped", res, tr)
    assert np.all(res.vis8[0:4] == 2) and res.vis8[6] and res.vis8[7]
    assert res.vis8[4] == 0 and res.vis8[5] == 0
    assert max(err(res, tr, k) for k in (0, 1, 2, 3, 6, 7)) < 1.0
    assert res.pose_trusted and abs(res.pose.range_m - 4.0) / 4.0 < 0.01


# =========================================================================
# timing
# =========================================================================

def test_timing_ms_per_gate():
    cases = []
    R, t = pose(Z=6.0)
    cases.append(("fronto 6 m", render(R, t), build_candidate(render(R, t))))
    R2, t2 = pose(Z=8.0, yaw_deg=45.0)
    i2 = render(R2, t2)
    cases.append(("yaw 45 deg 8 m", i2, build_candidate(i2)))
    R3, t3 = _clipped_top(4.0, 45.0)
    i3 = render(R3, t3)
    cases.append(("clipped 4 m", i3, build_candidate(i3)))
    # Run this test ALONE for the honest number. At the end of the full
    # suite it reads 4-5x high (16 -> 80 ms) and none of that is the module:
    # the 4x-supersampled renderer has churned a couple of GB through the
    # allocator by then and every cv2 buffer after it faults in fresh pages.
    _gc.collect()
    print("")
    for name, img, cand in cases:
        for _ in range(3):                             # warm cv2 and the heap
            run(img, cand)
        n = 10
        t0 = time.perf_counter()
        for _ in range(n):
            run(img, cand)
        ms = 1000.0 * (time.perf_counter() - t0) / n
        print("  extract_corners, %-16s %6.1f ms/gate (1080p)" % (name, ms))


# =========================================================================
# regression: a pose must not be fitted to its own derived corners
# (0078 frame 1603: a blob with no opening contour derived four inner
# corners through a 10.96 px outer fit, the leave-one-out dropped the four
# MEASURED corners as the worst offenders, and the four derived ones
# reproduced the pose that made them at 0.00 px, `pose_trusted` True.)
# =========================================================================

def test_pose_is_not_fitted_to_its_own_derived_corners():
    R, t = pose(Z=6.0)
    img = render(R, t)
    cand = build_candidate(img)
    cand.hole_pts = None                      # no opening contour to measure
    cand.opening_ok = False
    res = run(img, cand, gc.CornerConfig(refine=False))   # nothing gets confirmed
    report("no opening contour, refine off", res, truth8(R, t))
    assert all(s == "derived" for s in res.src8[0:4]), res.src8
    assert res.pose is not None
    # the fit may use only the measured outer square, never the derived inner
    assert not res.pose.used_mask[0:4].any(), (
        "derived corners entered the fit: %s" % res.pose.used_mask)
    assert res.pose.n_pts == 4 and res.pose.used_mask[4:8].all()
    assert any("model" in r for r in res.reasons), res.reasons


def test_all_derived_pose_is_never_trusted():
    R, t = pose(Z=6.0)
    img = render(R, t)
    cand = build_candidate(img)
    cand.outer_pts = np.empty((0, 2), np.float32)   # outer unmeasurable
    cand.outer_all_pts = cand.outer_all_pts[:4]
    cand.merged_junk = True
    res = run(img, cand, gc.CornerConfig(refine=False))
    if res.pose is not None and res.src8[0:4] == ["quad"] * 4:
        assert res.pose.used_mask[4:8].sum() == 0 or not res.pose_trusted


# ------------------------------------------------- the approach: a near gate

_NEAR_SLOTS = (2, 3, 6, 7)          # inner BR, inner BL, outer BR, outer BL


def _near_gate(merge_opening=False, stand=False):
    """A 4 m gate cut off by the top of the frame, as on 0044's approach.

    The gate fills the frame (860 px of outer side) and its top bar is metres
    above the camera, so only the BOTTOM corner of each square is on screen --
    four points of one rigid object, which is a pose. Two details of the real
    frames matter and are modelled here:

    * the mask's last rows are RAGGED. The blob does not end in a clean line
      at y = 0; on 0044 frames 1200-1262 the surviving boundary ran along
      y = 13-17, far enough inside the frame to pass for an edge.
    * the gate STANDS ON PLATES that the red mask swallows, so the bottom
      corners have a foreign blob hanging off them (`stand`).
    """
    R, t = pose(Z=4.0)
    t = t + np.array([0.0, -1.0, 0.0])          # the top bar leaves the frame
    img = render(R, t)
    for x0, x1, h in ((560, 700, 15), (760, 900, 12),
                      (1040, 1180, 16), (1290, 1395, 13)):
        img[0:h, x0:x1] = BG
    tr = truth8(R, t)
    if stand:
        x0, y0 = int(tr[7][0]), int(tr[7][1])
        cv2.rectangle(img, (x0 - 120, y0 - 4), (x0 + 260, y0 + 34), RED, -1)
    return img, tr, t, build_candidate(img, merge_opening=merge_opening)


def _check_near_gate(res, tr, t, name):
    report(name, res, tr)
    assert res.cand.touches["top"]
    for s in (0, 1, 4, 5):
        assert res.vis8[s] == 0, (
            "%s was emitted at %s although that side of the square is off the "
            "frame; the only thing there is the FOV cutting the mask"
            % (gc.SLOT_NAMES[s], res.uv8[s]))
    for s in _NEAR_SLOTS:
        assert res.vis8[s] == 2, "%s is %d, not confirmed" % (gc.SLOT_NAMES[s], res.vis8[s])
        assert err(res, tr, s) <= 1.0, "%s off by %.2f px" % (gc.SLOT_NAMES[s], err(res, tr, s))
    assert res.pose is not None and res.pose.n_pts == 4
    assert res.pose.reproj_max_px <= 3.0, res.pose.reproj_max_px
    assert res.pose_trusted, res.reasons
    assert abs(res.pose.range_m - float(np.linalg.norm(t))) <= 0.05


def test_near_gate_cut_by_the_frame_grows_no_corner_on_the_border():
    img, tr, t, cand = _near_gate()
    _check_near_gate(run(img, cand), tr, t, "near gate, top cut by the frame")


def test_near_gate_with_no_opening_contour_finds_the_second_rail():
    # A ring cut at the top is a U: ONE contour traces the outer border and
    # comes back around the opening, so both squares arrive as `outer_pts`
    # and the opening is the rail a ring's thickness inside each outer edge.
    img, tr, t, cand = _near_gate(merge_opening=True)
    assert cand.hole_pts is None
    _check_near_gate(run(img, cand), tr, t, "near gate, one contour, two rails")


def test_an_unconfirmed_corner_cannot_demote_the_confirmed_ones():
    # The stand plate merged into the blob takes outer BL a long way off the
    # gate, and the refiner refuses it. The fit has to include it -- there
    # are only three confirmed corners and a pose needs four -- and comes out
    # badly, but that is the unconfirmed corner's fault, not the other
    # three's, and the result must say so rather than downgrade everything.
    img, tr, t, cand = _near_gate(stand=True)
    res = run(img, cand)
    report("near gate standing on a plate the mask swallowed", res, tr)
    assert res.vis8[7] == 1 and err(res, tr, 7) > 20.0, (
        "the stand was supposed to corrupt outer BL: vis %d, %.1f px"
        % (res.vis8[7], err(res, tr, 7)))
    for s in (2, 3, 6):
        assert res.vis8[s] == 2, (
            "%s was measured on the image and then demoted on the strength of "
            "a fit that had to include the unconfirmed outer BL" % gc.SLOT_NAMES[s])
        assert err(res, tr, s) <= 1.0
    assert not res.pose_trusted, "a fit through a refused corner looks valid"
