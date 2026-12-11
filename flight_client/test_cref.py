"""DET_V3_CREF (docs/V3_CANDIDATE.md section 9): the chromaticity corner refinement.

  1. Off is off: both switches default false, no segment key and no publish key is sent (the dicts are
     what they were), and _v2_cap's output is the flown one.
  2. The publish rule (Python mirror of publish_v2.cpp): a re-refined (kV3CREF) sighting goes out when
     the only published sighting of its blob has a TILTED normal, and is dropped when one is upright;
     a chroma sighting is no longer blocked by a tilted flown copy, still blocked by an upright one.
  3. The native refiner on a synthetic outD scene (the bottom bar in shadow, warm ground below): with
     the arm off the chroma candidate's bottom corners sit far above the true edge; refined on
     chromaticity they land on it.
"""
import types

import params                                         # noqa: E402

if params.get("AIGP_DRONE", live=True) is None:
    params.override({"AIGP_DRONE": "gollum"}, "test: test_cref")

import numpy as np                                    # noqa: E402
import pytest                                         # noqa: E402

import gate_detector as gd                            # noqa: E402
import gate_v2_native as v2n                          # noqa: E402


def ob(box, tag=None, nz=None, ranged=True):
    cand = types.SimpleNamespace(trace=[tag] if tag else [])
    return types.SimpleNamespace(bbox_used=box, _v2_gc=types.SimpleNamespace(cand=cand), method="v2",
                                 range_trusted=ranged, normal_body_xyz=None if nz is None else
                                 np.array([np.sqrt(1 - nz * nz), 0.0, nz]))


def cap(obs):
    det = types.SimpleNamespace()
    return gd.GateDetector._v2_cap(det, list(obs))


def test_off_is_off():
    for k in ("DET_V3_CREF_CHROMA_CANDS", "DET_V3_CREF_FALLBACK"):
        assert params.default(k) is False, k
    assert v2n.cref_segment() == {}
    assert gd.cref_tilt_sin() == 0.0 and gd.cref_publish_cfg() == {}
    flown = ob((0, 0, 100, 100), nz=0.6)
    cr = ob((0, 0, 100, 100), tag=gd._V3_CREF_TAG, nz=0.05)
    ch = ob((2, 2, 100, 100), tag=gd._V3_CHROMA_TAG, nz=0.05)
    out = cap([flown, ch, cr])
    assert out == [flown], [id(o) for o in out]          # off: the re-refined row is never published,
                                                         # and the chroma one is blocked by the tilted flown


def test_publish_rule(monkeypatch):
    monkeypatch.setattr(gd, "DET_V3_CREF_FALLBACK", True)
    s = gd.cref_tilt_sin()
    assert abs(s - np.sin(np.radians(15.0))) < 1e-12, s
    assert gd.cref_publish_cfg() == {"cref_tilt_sin": s, "chroma_bypass_tilted": 1.0}
    tilted = ob((0, 0, 100, 100), nz=0.6)
    upright = ob((0, 0, 100, 100), nz=0.1)
    cr = ob((1, 1, 100, 100), tag=gd._V3_CREF_TAG, nz=0.05)
    ch = ob((2, 2, 100, 100), tag=gd._V3_CHROMA_TAG, nz=0.05)
    far = ob((500, 500, 600, 600), tag=gd._V3_CREF_TAG, nz=0.05)
    # tilted flown: the chroma sighting goes out, and then blocks the re-refined one (it is upright)
    assert cap([tilted, ch, cr]) == [tilted, ch]
    # tilted flown, no chroma: the re-refined one goes out beside it
    assert cap([tilted, cr]) == [tilted, cr]
    # upright flown blocks both
    assert cap([upright, ch, cr]) == [upright]
    # a disjoint re-refined sighting is never blocked
    assert cap([upright, far]) == [upright, far]


def _scene(shade, H=540, W=960, seed=0):
    import cv2
    import camera_model as cm
    K = np.array(cm.CAMERA_MATRIX, float).copy()
    K[:2] *= W / 1920.0
    cx, cy = K[0, 2], K[1, 2]
    so = 217.0                                       # gate 1 at ~8 m on the 960 tap (outD, 108-118 s)
    si = so * 1.4986 / 2.69875
    img = np.zeros((H, W, 3), np.float32)
    hz = int(cy + 20)
    img[:hz] = (200, 170, 140)                       # sky: dom -60, r 0.27
    img[hz:] = (30, 40, 60)                          # warm ground: dom 20, r 0.46 (outD measured 18 / 0.50)
    yy, xx = np.mgrid[0:H, 0:W] + 0.5
    inside = lambda h: (np.abs(xx - cx) < h) & (np.abs(yy - cy) < h)   # noqa: E731
    ring = inside(so / 2) & ~inside(si / 2)
    img[ring] = (15, 20, 130)                        # lit bars
    img[ring & (yy >= cy + si / 2)] = (1, 1, shade)  # the shaded bottom bar: dom 21, r 0.92 (outD 21 / 0.90)
    img = cv2.GaussianBlur(img, (0, 0), 1.0) + np.random.default_rng(seed).normal(0, 2.0, img.shape)
    truth = np.array([[cx - so / 2, cy - so / 2], [cx + so / 2, cy - so / 2],
                      [cx + so / 2, cy + so / 2], [cx - so / 2, cy + so / 2]])
    return np.clip(img, 0, 255).astype(np.uint8), K, truth


def _detect(monkeypatch, over):
    real = params.get
    monkeypatch.setattr(params, "get", lambda k, live=False, derived=None:
                        over[k] if k in over else real(k, live=live, derived=derived))
    img, K, truth = _scene(22)
    gcs = v2n.detect_gates_v2(img, K=K, dist=np.zeros(5))
    out = {}
    for g in gcs:
        tr = [str(t) for t in (g.cand.trace or [])]
        tag = "chroma" if any(t.startswith("v3-chroma") for t in tr) else "flown"
        uv = np.asarray(g.uv8, float).reshape(8, 2)[4:]
        out[tag] = ("".join(str(int(v)) for v in g.vis8), np.abs(uv - truth).max(axis=0), g.pose)
    return out


def test_native_synthetic(monkeypatch):
    try:
        v2n._native_module()
    except Exception as e:                                # noqa: BLE001
        pytest.skip("no native v2 module here: %r" % (e,))
    chroma = {"DET_V3_SEG_CHROMA": True, "DET_V3_SEG_CHROMA_GAIN_MIN": 0.0}   # the shaded bar is 1/4 of the ring
    off = _detect(monkeypatch, chroma)
    on = _detect(monkeypatch, dict(chroma, DET_V3_CREF_CHROMA_CANDS=True))
    # the flown fit loses the shaded bar, as outD's normal_tilted fits do (measured 2026-10-10: 48.6 / 54.6 px
    # high at BR / BL, the bar is 48 px), identically with the arm on (it never touches a flown candidate)
    assert off["flown"][1][1] > 40.0 and on["flown"][1][1] == off["flown"][1][1], (off["flown"][1], on["flown"][1])
    # the chroma candidate's coarse quad is right, but on R - max(G, B) the shaded corners are not confirmed:
    # measured vis 22112211 (outer BR, BL = 1)
    assert off["chroma"][0] == "22112211", off["chroma"][0]
    # refined on chromaticity, all eight are confirmed and every outer corner is within 1 px of the truth
    # (measured 0.8 px x, 0.3 px y; the half-level of r itself, before the linear crossing, put them 2-3 px in)
    assert on["chroma"][0] == "22222222", on["chroma"][0]
    assert on["chroma"][1].max() <= 1.0, on["chroma"][1]
    assert abs(on["chroma"][2].normal_cam[1]) < 0.02, on["chroma"][2].normal_cam
