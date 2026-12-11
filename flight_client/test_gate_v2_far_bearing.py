"""DET_V2_FAR_BEARING: far gates come back as BEARING-ONLY results instead of nothing.

The flag (gate_v2_core.hpp SpeedConfig::far_bearing_only, env DET_V2_FAR_BEARING) changes
what happens to a candidate the C++ speed prune keeps OUT of the corner extractor -- one
whose size-implied range is past `prune_max_range_m` (25 m), or one past the
`max_candidates` area cap. Today such a candidate is a detection with no output at all.
With the flag on it comes back with a CENTRE and a `far_bearing_only` tag, and nothing else:
no corners, no pose, no refiner.

What is checked here, and only this:

  1. OFF IS OFF. With the flag unset, not one GateCorners carries the tag or a centre, and
     the pruned candidate's `reasons` are the ones it always had. (The bit-exactness of the
     whole frame under the flag off is checked by tools/native/bench_gate_v2.py --against,
     which digests every field of every stage; this is the cheap in-suite guard.)
  2. THE CENTRE IS THE GATE'S. A gate rendered at 40 m is pruned, and the centre that comes
     back is within 2 px of where the gate's own 3D centre projects. That is the whole
     value of the feature: the bearing must point at the gate, not at a bounding box.
  3. NOTHING LEAKED. uv8 stays all-NaN, pose stays None, pose_trusted stays False -- the
     emit is cheap by construction and must not quietly start extracting corners.
  4. THE CAP HOLDS. Six far gates in one frame yield at most `far_bearing_max` emits, and
     they are the LARGEST ones (the segmenter's order), so a frame full of distant clutter
     cannot blow the per-frame budget.
  5. THE FILTER RENAMES, IT DOES NOT ADMIT. LocalizeFilter.update refuses a far emit --
     it has no pose, it cannot localize -- but says "bearing_only", which is what
     tools/replay/v2_quicklook.py draws as a grey bearing box.

Native only: the emit lives in the C++ (the frozen Python reference has no such path), so
the module is skipped without DET_V2_NATIVE=1 and a built module.
"""
import os

import params                                         # noqa: E402

if params.get("AIGP_DRONE", live=True) is None:       # was os.environ.setdefault: AIGP_DRONE is a parameter now
    params.override({"AIGP_DRONE": "gollum"}, "test: test_gate_v2_far_bearing")   # gollum: the one calibration in this repository

import numpy as np                                    # noqa: E402
import pytest                                         # noqa: E402

pytest.importorskip("gate_segment_v2")
pytest.importorskip("cv2")

import params  # noqa: E402
if not params.get("DET_V2_NATIVE", live=True):
    pytest.skip("DET_V2_NATIVE=1 only (the far-bearing emit is the native path)",
                allow_module_level=True)

import cv2                                            # noqa: E402

import gate_v2_native as v2n                          # noqa: E402

try:
    v2n._native_module()
except ImportError as e:                              # not built for this interpreter
    pytest.skip(str(e), allow_module_level=True)

import gate_corners_v2 as gc2                         # noqa: E402
import gate_localize_filter_v2 as glf                 # noqa: E402
import gate_verdict_v2 as gv2                         # noqa: E402
from test_gate_corners_v2 import BG, DIST, K, OUTER_M, pose, render   # noqa: E402

TAG = "far_bearing_only"
FAR_Z_M = 40.0      # past prune_max_range_m (25 m), and still ~85 px of outer side at this K
CAP = 4             # SpeedConfig::far_bearing_max default


@pytest.fixture(autouse=True)
def _fresh_env(monkeypatch):
    """Each test owns the flag. The core cache is keyed on `speed_config()` among other
    things (gate_v2_native._key), so flipping the variable really does build a new core
    rather than reusing one made under the other setting."""
    params.override({"DET_V2_FAR_BEARING": False, "DET_V2_FAR_BEARING_MAX": None}, "test: each test owns the flag")
    v2n.install()


def _far_frame(n=1, z=FAR_Z_M, spread_m=12.0):
    """A frame with `n` gates at `z` metres, spread across the image, and the true pixel
    centre of each (the projection of the gate's own 3D origin)."""
    R, t0 = pose(Z=z)
    img = np.empty((0,))
    centres = []
    for i in range(n):
        dx = (i - (n - 1) / 2.0) * spread_m
        t = t0 + np.array([dx, 0.0, 0.0])
        one = render(R, t)
        if img.shape == (0,):
            img = one.copy()
        else:
            # Composite: a rendered gate is the only thing that differs from the flat
            # background, so "not background" is exactly the gate's pixels. Taking a
            # per-channel maximum instead would invent a colour (RED is DARKER than BG in
            # blue and green) and the red mask would not see it.
            painted = np.any(one != np.asarray(BG, np.uint8), axis=2)
            img[painted] = one[painted]
        rvec, _ = cv2.Rodrigues(np.asarray(R, np.float64))
        uv, _ = cv2.projectPoints(np.zeros((1, 3)), rvec,
                                  np.asarray(t, np.float64).reshape(3, 1), K, DIST)
        centres.append(uv.reshape(2))
    return img, centres


def _emits(gcs):
    return [g for g in gcs if g.reasons and g.reasons[0] == TAG]


# =========================================================================
# 1. the flag OFF
# =========================================================================

def test_off_emits_nothing_and_keeps_the_old_reasons():
    img, _ = _far_frame()
    gcs = gc2.detect_gates_v2(img, K=K, dist=DIST)
    assert gcs, "the far gate was not even segmented"
    assert not _emits(gcs), "the flag is off and something was still tagged"
    for g in gcs:
        assert getattr(g, "centre_uv", None) is None
        assert not np.isfinite(np.asarray(g.uv8)).any(), "40 m should have been pruned"
        # the reason pair a pruned candidate has always carried
        assert g.reasons[0].startswith("prune: size-implied range"), g.reasons
        assert g.reasons[1].startswith("result: 0 corner(s)"), g.reasons


# =========================================================================
# 2. the flag ON: one far gate
# =========================================================================

def test_far_gate_becomes_a_bearing_only_result_at_the_gate_centre(monkeypatch):
    params.override({"DET_V2_FAR_BEARING": True}, "test")
    img, centres = _far_frame()
    gcs = gc2.detect_gates_v2(img, K=K, dist=DIST)
    emits = _emits(gcs)
    assert len(emits) == 1, [g.reasons for g in gcs]
    g = emits[0]

    # cheap by construction: nothing was extracted, nothing was solved
    assert not np.isfinite(np.asarray(g.uv8)).any(), "corners leaked into a far emit"
    assert list(g.vis8) == [0] * 8
    assert g.pose is None and g.pose_trusted is False
    assert g.demoted == []
    # the tag first, then the prune reason that produced it -- and nothing else
    assert g.reasons[0] == TAG and g.reasons[1].startswith("prune: size-implied range")
    assert len(g.reasons) == 2, g.reasons

    # the centre is the GATE's centre, not a bounding box's
    assert g.centre_uv is not None
    err = float(np.linalg.norm(np.asarray(g.centre_uv) - centres[0]))
    print("\n  far-bearing centre error %.2f px at %.0f m" % (err, FAR_Z_M))
    assert err < 2.0, "centre off by %.2f px" % err


def test_the_size_implied_range_is_the_gate_s(monkeypatch):
    """The range the Python half derives from `est_outer_side_px` -- the only range a far
    emit ever has, and never a trusted one -- must at least be the right order."""
    params.override({"DET_V2_FAR_BEARING": True}, "test")
    img, _ = _far_frame()
    g = _emits(gc2.detect_gates_v2(img, K=K, dist=DIST))[0]
    r = float(K[0, 0]) * OUTER_M / float(g.cand.est_outer_side_px)
    assert abs(r - FAR_Z_M) / FAR_Z_M < 0.15, r


# =========================================================================
# 3. the cap
# =========================================================================

def test_six_far_gates_yield_at_most_the_cap(monkeypatch):
    params.override({"DET_V2_FAR_BEARING": True}, "test")
    img, _ = _far_frame(n=6)
    gcs = gc2.detect_gates_v2(img, K=K, dist=DIST)
    emits = _emits(gcs)
    assert len(gcs) >= 5, "six gates were drawn, %d were segmented" % len(gcs)
    assert len(emits) <= CAP, "%d emits past the cap of %d" % (len(emits), CAP)
    # largest first: the emits are a PREFIX of the candidate order, which the segmenter
    # sorts by area, so nothing small jumped the queue while something large was dropped
    idx = [i for i, g in enumerate(gcs) if g.reasons and g.reasons[0] == TAG]
    areas = [gcs[i].cand.area_px for i in idx]
    assert areas == sorted(areas, reverse=True), areas
    dropped = [g.cand.area_px for i, g in enumerate(gcs)
               if i not in idx and g.pose is None and not np.isfinite(np.asarray(g.uv8)).any()]
    if dropped and areas:
        assert min(areas) >= max(dropped), (areas, dropped)


def test_the_cap_is_a_knob(monkeypatch):
    params.override({"DET_V2_FAR_BEARING": True}, "test")
    params.override({"DET_V2_FAR_BEARING_MAX": 2}, "test")
    img, _ = _far_frame(n=6)
    assert len(_emits(gc2.detect_gates_v2(img, K=K, dist=DIST))) <= 2


# =========================================================================
# 4. the localize filter
# =========================================================================

def test_the_filter_refuses_it_as_bearing_only(monkeypatch):
    params.override({"DET_V2_FAR_BEARING": True}, "test")
    img, _ = _far_frame()
    gcs = gc2.detect_gates_v2(img, K=K, dist=DIST)
    verdicts = gv2.judge_all(gcs, img_bgr=img, K=K)
    out = glf.LocalizeFilter().update(0, gcs, verdicts, float(K[0, 0]), img_bgr=img, K=K)
    for g, (ok, why) in zip(gcs, out):
        if g.reasons and g.reasons[0] == TAG:
            assert ok is False, "a pose-less emit must never be localizable"
            assert why == "bearing_only", why


# =========================================================================
# 5. the consumer: map_fusion must actually take it
# =========================================================================

def test_map_fusion_accepts_the_sighting_with_the_classical_bearing_noise(monkeypatch):
    """The end of the chain, on a real emit rather than a hand-built one.

    `MapFusion._offer_at` drops a sighting silently in two places -- a non-finite `pos_body`
    and `range_m < 1e-3` -- which is why the emit carries a size-implied range at all even
    though only the DIRECTION of `pos_body` is ever used. And the noise must be the one the
    classical bearing-only regimes already get: `Noise.V`'s bearing branch reads neither
    `reproj_px` nor `range_sigma_m` nor `area_px`, so a v2 emit and a classical `nf-*`
    sighting fuse identically. If that ever stops being true this test says so."""
    mf = pytest.importorskip("map_fusion")
    import gate_detector as gd

    params.override({"DET_V2_FAR_BEARING": True}, "test")
    monkeypatch.setattr(gd, "DET_CORNERS_V2", True)
    monkeypatch.setattr(gd, "DET_V2_FAR_BEARING", True)
    img, centres = _far_frame()
    det = gd.GateDetector(backend="hsv")
    far = [o for o in det.detect_and_observe_v2(img) if o.far_bearing]
    assert far, "no far emit on a 40 m gate"
    o = far[0]
    assert o.range_trusted is False and o.center_px is not None

    s = mf.Sighting.from_observation(o, t_cap=1.0, frame=0, det=0)
    assert s.range_trusted is False
    assert np.all(np.isfinite(s.pos_body)), "_offer_at drops a non-finite pos_body"
    assert s.range_m >= 1e-3, "_offer_at drops |pos_body| < 1e-3"

    fus = mf.MapFusion(gates={})
    assert fus.bearing_only is True, "the default that lets a bearing-only sighting in"

    u = np.asarray(s.pos_body, float) / float(np.linalg.norm(s.pos_body))
    classical = mf.Sighting(t_cap=1.0, pos_body=s.pos_body, range_trusted=False,
                            reproj_px=float("nan"), area_px=12000.0, method="nf-pair",
                            opening_center=True)
    assert np.allclose(fus.noise.V(s, r=30.0, u=u), fus.noise.V(classical, r=30.0, u=u)), \
        "a v2 bearing-only sighting must fuse exactly as a classical one"


def test_the_filter_says_range_again_with_the_flag_off():
    """The rename is the flag's, not the filter's: with it off a far detection is refused
    exactly as it always was."""
    img, _ = _far_frame()
    gcs = gc2.detect_gates_v2(img, K=K, dist=DIST)
    verdicts = gv2.judge_all(gcs, img_bgr=img, K=K)
    out = glf.LocalizeFilter().update(0, gcs, verdicts, float(K[0, 0]), img_bgr=img, K=K)
    assert all(why != "bearing_only" for _ok, why in out), out
