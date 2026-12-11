"""flight_client/gate_net.py -- the learned detector's runtime, against what it must be.

    python3 -m pytest -q flight_client/test_gate_net.py

Laptop-runnable (numpy, cv2). One test needs more and skips without it:
  test_decode_matches_the_eager_model    the I8 head-only graph and its eager reference
                                         (tools/learned/export/export_rtmo_head_only.py wrote both,
                                         gitignored; the exporter is at the tag archive/pq2-full-research)
                                         and onnxruntime
What each asserts is a number, and each was broken on purpose once to see it fail (the module's
commit message lists the breaks).
"""
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import gate_net as gn  # noqa: E402

N_RTMO = 1200                         # priors at 640x384, strides 16/32
EAGER_REF = os.path.join(REPO, "tools", "learned", "export", "out", "i8_head_only",
                         "rtmo_i8e16_head_640x384_op17.eager_ref.npz")
HEAD_ONNX = os.path.join(REPO, "tools", "learned", "export", "out", "i8_head_only",
                         "rtmo_i8e16_head_640x384_op17.onnx")


# ------------------------------------------------------------------ the letterbox --------
def test_the_tap_letterbox_is_two_thirds_and_twelve_rows_of_pad():
    s, px, py = gn.letterbox_affine(960, 540, 640, 384)
    assert (s, px, py) == (640 / 960, 0.0, 12.0), (s, px, py)
    # the plan's x960 = 1.5 x640, y960 = 1.5 (y640 - 12), exactly, on a grid of canvas points
    g = np.stack(np.meshgrid(np.arange(0, 640, 7.25), np.arange(12, 372, 5.5)), -1).reshape(-1, 2)
    back = gn.canvas_to_src(g, s, px, py)
    assert np.max(np.abs(back[:, 0] - 1.5 * g[:, 0])) < 1e-12
    assert np.max(np.abs(back[:, 1] - 1.5 * (g[:, 1] - 12.0))) < 1e-12
    # and the two directions are inverses
    assert np.max(np.abs(gn.src_to_canvas(back, s, px, py) - g)) < 1e-12


def test_the_letterbox_puts_a_tap_point_where_the_inverse_says():
    """A bright Gaussian at tap (u, v): its intensity centroid on the canvas, mapped back, is (u, v).
    A pad_y of 0 instead of 12 reads 18 px off in v; a wrong scale reads off in proportion."""
    import cv2
    yy, xx = np.mgrid[0:540, 0:960].astype(np.float64)
    for u, v in ((100.3, 80.7), (480.0, 270.0), (901.6, 455.2)):
        img = (200.0 * np.exp(-((xx - u) ** 2 + (yy - v) ** 2) / (2 * 4.0 ** 2)))
        tap = np.repeat(np.clip(img, 0, 255).astype(np.uint8)[..., None], 3, axis=2)
        can = gn.letterbox_960(tap).astype(np.float64)[..., 0]
        assert can.shape == (384, 640)
        assert can[:12].max() == 114.0 and can[372:].max() == 114.0, "the pad rows are the border value"
        w = np.clip(can - 1.0, 0, None)
        w[:12] = 0
        w[372:] = 0
        cy, cx = np.mgrid[0:384, 0:640]
        c = np.array([(w * cx).sum() / w.sum(), (w * cy).sum() / w.sum()])
        back = gn.canvas_to_src(c, *gn.letterbox_affine(960, 540, 640, 384))
        assert np.hypot(*(back - (u, v))) < 0.05, (u, v, back)
    assert cv2 is not None


# ------------------------------------------------------------------ the decoders ---------
def _head(entries, n=N_RTMO):
    """A head-only output with `entries` = [(prior, score, box xyxy)], every other prior at 0.01."""
    sc = np.full((1, n), 0.01, np.float32)
    bb = np.tile(np.array([0, 0, 1, 1], np.float32), (1, n, 1))
    kp = np.zeros((1, n, 8, 2), np.float32)
    kc = np.full((1, n, 8), 0.9, np.float32)
    for p, s, b in entries:
        sc[0, p] = s
        bb[0, p] = b
        kp[0, p] = np.array(b[:2], np.float32) + np.arange(16, dtype=np.float32).reshape(8, 2)
    return dict(scores=sc, bboxes=bb, kpts=kp, kpt_scores=kc)


def test_head_decode_tau_is_strict_and_nms_suppresses_only_above_the_bar():
    d = gn.RtmoHead(score_min=0.4, nms_iou=0.65, max_inst=6)
    box = [100.0, 100.0, 200.0, 200.0]
    # IoU of [100,100,200,200] and [100,100,200,y2] is (y2-100)/100: 0.66 suppressed, 0.65 kept
    out = d.decode(_head([(10, 0.9, box), (11, 0.8, [100, 100, 200, 166]), (12, 0.7, [100, 100, 200, 165]),
                          (13, 0.4, [400, 100, 500, 200]), (14, 0.41, [400, 100, 500, 200])]))
    assert out["n_raw"] == 4, "0.4 is not > tau 0.4: four above it (0.9, 0.8, 0.7, 0.41)"
    np.testing.assert_allclose(out["scores"], [0.9, 0.7, 0.41], rtol=1e-6)   # 0.8 at IoU 0.66 suppressed
    assert out["kpts"].shape == (3, 8, 2) and out["kpt_scores"].shape == (3, 8)
    np.testing.assert_array_equal(out["bboxes"][1], [100, 100, 200, 165])


def test_head_decode_ties_keep_prior_order_and_the_cap_keeps_the_best():
    d = gn.RtmoHead(score_min=0.4, nms_iou=0.65, max_inst=3)
    ents = [(p, 0.5, [p * 10.0, 0, p * 10.0 + 5, 5]) for p in (50, 7, 900, 300, 2)]   # disjoint, tied
    ents.append((600, 0.95, [0, 100, 10, 110]))
    out = d.decode(_head(ents))
    assert out["n_raw"] == 6
    # the 0.95 first, then the tied 0.5s in PRIOR order (2, 7, 50 ...), capped at 3
    np.testing.assert_array_equal(out["bboxes"][:, 0], [0.0, 20.0, 70.0])


def test_yolo_decoder_refuses_an_rtmo_graph_and_the_reverse():
    shapes_rtmo = {k: v.shape for k, v in _head([]).items()}
    gn.RtmoHead(0.4, 0.65, 6).check_shapes(shapes_rtmo, (640, 384))
    with pytest.raises(gn.NetConfigError, match="wrong DET_NET_DECODE"):
        gn.YoloHead(0.4, 0.65, 6).check_shapes(shapes_rtmo, (640, 384))
    shapes_yolo = {k: v.shape for k, v in _head([], n=5040).items()}
    gn.YoloHead(0.4, 0.65, 6).check_shapes(shapes_yolo, (640, 384))
    with pytest.raises(gn.NetConfigError, match="wrong DET_NET_DECODE"):
        gn.RtmoHead(0.4, 0.65, 6).check_shapes(shapes_yolo, (640, 384))
    assert gn.RtmoHead(0, 0, 0).n_priors((640, 384)) == 1200
    assert gn.YoloHead(0, 0, 0).n_priors((640, 384)) == 5040


def test_rtmo_ort_drops_the_spurious_last_row_only_under_the_cap():
    d = gn.RtmoOrt(score_min=0.1, nms_iou=0.65, max_inst=50)

    def ort(n):
        dets = np.zeros((1, n, 5), np.float32)
        dets[0, :, 4] = np.linspace(0.9, 0.2, n)
        kp = np.zeros((1, n, 8, 3), np.float32)
        return dict(dets=dets, keypoints=kp)
    assert len(d.decode(ort(10))["scores"]) == 9, "10 rows < 50: the last is the -1 pad gather"
    assert len(d.decode(ort(50))["scores"]) == 50, "50 rows: the cap was hit, nothing appended"


# ------------------------------------------------------------------ refusals -------------
def test_the_model_refusals_happen_at_construction(tmp_path):
    with pytest.raises(gn.NetConfigError, match="DET_NET_ENGINE is not set"):
        gn.build_net(gn.NetConfig(DET_NET_ENGINE=None))
    with pytest.raises(gn.NetConfigError, match="no such file"):
        gn.build_net(gn.NetConfig(DET_NET_ENGINE=str(tmp_path / "missing.onnx")))
    f = tmp_path / "m.onnx"
    f.write_bytes(b"not a graph")
    with pytest.raises(gn.NetConfigError, match="DET_NET_ENGINE_SHA256 says"):
        gn.build_net(gn.NetConfig(DET_NET_ENGINE=str(f), DET_NET_ENGINE_SHA256="0" * 64))
    (tmp_path / "m.onnx.json").write_text('{"sha256": "%s"}' % ("1" * 64))
    with pytest.raises(gn.NetConfigError, match="its sidecar"):
        gn.build_net(gn.NetConfig(DET_NET_ENGINE=str(f)))
    with pytest.raises(gn.NetConfigError, match="DET_NET_BACKEND 'cuda'"):
        gn.build_net(gn.NetConfig(DET_NET_ENGINE=str(f), DET_NET_BACKEND="cuda"))
    with pytest.raises(gn.NetConfigError, match="DET_NET_DECODE 'yolo'"):
        gn.build_net(gn.NetConfig(DET_NET_ENGINE=str(f), DET_NET_DECODE="yolo"))
    with pytest.raises(gn.NetConfigError, match="cannot run on DET_NET_BACKEND trt"):
        gn.build_net(gn.NetConfig(DET_NET_ENGINE=str(f), DET_NET_DECODE="rtmo_ort", DET_NET_BACKEND="trt"))
    with pytest.raises(gn.NetConfigError, match="unknown key"):
        gn.NetConfig(DET_NET_ENGIN="x")


def test_the_detector_refuses_learned_with_no_engine_when_it_is_built(monkeypatch):
    """The registry refusal: --gate-detector learned with no model is an exception when the
    GateDetector is CONSTRUCTED (PREFLIGHT / the worker's start), not a classical flight."""
    import gate_detector as gd
    monkeypatch.setattr(gd, "detector_mode", lambda: "learned")
    monkeypatch.setattr(gd, "DET_CORNERS_V2", True)
    with pytest.raises(gn.NetConfigError, match="DET_NET_ENGINE is not set"):
        gd.GateDetector(backend="hsv")


def test_selftest_reports_a_refusal_instead_of_raising():
    r = gn.selftest(n=3, cfg=gn.NetConfig(DET_NET_ENGINE=None))
    assert r["ok"] is False and "DET_NET_ENGINE is not set" in r["error"]
    r = gn.selftest(n=3, cfg=gn.NetConfig(DET_NET_ENGINE=None, DET_NET_FALLBACK="sometimes"))
    assert r["ok"] is False and "DET_NET_FALLBACK 'sometimes'" in r["error"]


def test_the_worker_selftest_makes_the_stage_s_refusals_before_the_arm(monkeypatch):
    """PREFLIGHT's self-test (worker=True) refuses DET_CORNERS_V2 off before it looks at the model,
    and a missing v2 module after it -- the refusals LearnedStage would make on the first frame."""
    from types import SimpleNamespace as NS
    import gate_detector as gd
    monkeypatch.setattr(gd, "DET_CORNERS_V2", False)
    r = gn.selftest(n=3, cfg=gn.NetConfig(DET_NET_ENGINE=None), worker=True)
    assert r["ok"] is False and "DET_CORNERS_V2 must be on" in r["error"], r
    r = gn.selftest(n=3, cfg=gn.NetConfig(DET_NET_ENGINE=None), worker=False)
    assert "DET_NET_ENGINE is not set" in r["error"], "by hand (worker=False) the yaml has no derived DET_CORNERS_V2"
    with pytest.raises(gn.NetConfigError, match="DET_CORNERS_V2"):
        gn.check_corners_v2(NS(DET_CORNERS_V2=False))
    gn.check_corners_v2(NS(DET_CORNERS_V2=True))
    import gate_v2_native

    def gone():
        raise ImportError("no _gate_v2_native")
    monkeypatch.setattr(gate_v2_native, "_native_module", gone)
    with pytest.raises(gn.NetConfigError, match="needs the C\\+\\+ v2 module"):
        gn.check_v2_module()
    monkeypatch.setattr(gn, "build_net", lambda cfg: NS(describe=dict))      # a model that builds
    r = gn.selftest(n=3, cfg=gn.NetConfig(DET_NET_ENGINE=None), worker=False)
    assert r["ok"] is False and "needs the C++ v2 module" in r["error"], r


def test_the_mode_lists_name_learned_in_every_copy():
    import gate_detector as gd
    sys.path.insert(0, os.path.join(REPO, "onboard"))
    import gate_hold as gh
    assert "learned" in gd.GATE_DETECTOR_MODES and tuple(gh.GATE_DETECTOR_MODES) == tuple(gd.GATE_DETECTOR_MODES)
    assert gd.resolve_mode("learned") == "learned" == gh.resolve_mode("learned")


# ------------------------------------------------------------------ the fallback ---------
def test_the_fallback_policies():
    F = gn.FALLBACKS
    assert sorted(F) == ["gap", "merge", "no_instances", "no_publish", "off"]
    assert [F[k].merge for k in sorted(F)] == [True, True, False, False, False]
    assert [F["gap"]().needed(n, p) for n, p in ((0, []), (3, []), (3, ["o"]))] == [False, False, False]
    assert [F["merge"]().needed(n, p) for n, p in ((0, []), (3, []), (3, ["o"]))] == [False, False, False]
    assert [F["off"]().needed(n, p) for n, p in ((0, []), (3, []))] == [False, False]
    assert [F["no_instances"]().needed(n, p) for n, p in ((0, []), (3, []), (3, ["o"]))] == [True, False, False]
    assert [F["no_publish"]().needed(n, p) for n, p in ((0, []), (3, []), (3, ["o"]))] == [True, True, False]


class _Net:
    sha256 = "abcdef0123456789" * 4

    def __init__(self, n):
        self.n = n

    def infer(self, img):
        k = self.n
        return gn.NetFrame(np.linspace(0.9, 0.5, k), np.zeros((k, 4)), np.zeros((k, 8, 2)), np.ones((k, 8)),
                           k + 2, dict(total=1.0))


class _Sub:
    def __init__(self, published):
        self.published = published
        self._v2_frame = self._v2_gcs = None
        self.seen = None

    def _v2_published(self, img):
        self.seen = (self._v2_frame is img, self._v2_gcs)
        return list(self.published)

    def _far_bound(self, obs):
        return obs


class _Det:
    def __init__(self):
        self.calls = 0

    def _observe_all_v1pv2(self, detections, img):
        self.calls += 1
        return ["v1pv2-row"]


def _stage(n_inst, published, fallback, monkeypatch):
    from types import SimpleNamespace as NS
    monkeypatch.setattr(gn, "gate_corners", lambda nf, img, K, dist, cc: [
        NS(name="gc%d" % i, vis8=np.array([2, 2, 2, 2, 0, 0, 0, 0]), pose_trusted=i == 0) for i in range(len(nf))])
    st = gn.LearnedStage.__new__(gn.LearnedStage)
    st.cfg = gn.NetConfig(DET_NET_FALLBACK=fallback)
    st.fallback = gn.FALLBACKS[fallback]()
    st.net, st.engine8, st.sub = _Net(n_inst), "abcdef01", _Sub(published)
    st.n_frames = st.n_fallback = st.n_net = 0
    st.last = None
    return st


def test_the_net_s_sightings_are_tagged_and_stay_v2(monkeypatch):
    from types import SimpleNamespace as NS
    rows = [NS(method="v2+pnp"), NS(method="v2+corners+mixed"), NS(method="v2+net+pnp")]
    st = _stage(1, rows, "no_publish", monkeypatch)
    out = st.observe(_Det(), [], np.zeros((540, 960, 3), np.uint8))
    assert [o.method for o in out] == ["v2+net+pnp", "v2+net+corners+mixed", "v2+net+pnp"]
    assert all(o.method.startswith("v2") for o in out), "map_fusion's v2 rules key on the 'v2' prefix"


@pytest.mark.parametrize("n_inst, published, fallback, used, out, calls", [
    (2, ["net-row"], "no_publish", "net", ["net-row"], 0),
    (2, [], "no_publish", "fallback", ["v1pv2-row"], 1),            # instances, all withheld
    (0, [], "no_publish", "fallback", ["v1pv2-row"], 1),
    (2, [], "no_instances", "net", [], 0),                          # instances: no fallback, nothing out
    (0, [], "no_instances", "fallback", ["v1pv2-row"], 1),
    (0, [], "off", "net", [], 0),
])
def test_the_fallback_triggers_and_the_netdet_record(n_inst, published, fallback, used, out, calls, monkeypatch):
    import gate_detector as gd
    st = _stage(n_inst, published, fallback, monkeypatch)
    det, img = _Det(), np.zeros((540, 960, 3), np.uint8)
    obs = st.observe(det, [], img)
    assert obs == out and det.calls == calls
    assert st.sub.seen[0] and [g.name for g in st.sub.seen[1]] == ["gc%d" % i for i in range(n_inst)], \
        "the publisher saw THIS frame's net corners"
    assert st.sub._v2_frame is None and st.sub._v2_gcs is None, "the memo is cleared after the frame"
    nd = st.last
    assert set(nd) == set(gn.NETDET_FIELDS)
    assert (nd["used"], nd["n_inst"], nd["n_raw"], nd["n_net_pub"], nd["n_pub"], nd["engine"]) == \
        (used, n_inst, n_inst + 2, len(published), len(out), "abcdef01")
    assert (nd["n_corners"], nd["n_pose"]) == (4 * n_inst, min(n_inst, 1))
    assert (nd["top_score"] == 0.9) if n_inst else (nd["top_score"] != nd["top_score"])
    assert (nd["fallback_ms"] > 0.0) == (calls == 1)
    assert st.stats()["fallback"] == calls
    assert gd is not None


# ------------------------------------------------------------------ the learned publish rules (0185) --
def _row(verdict, ranged, score, area=100.0, box=(0, 0, 10, 10), method="v2+net+pnp"):
    from types import SimpleNamespace as NS
    cand = NS(trace=["net score %.4f" % score] if score is not None else ["seg"])
    return NS(verdict=verdict, range_trusted=ranged, _v2_gc=NS(cand=cand), area_px=area, bbox_used=box,
              method=method, name="%s/%s/%s" % (verdict, ranged, score))


def test_the_learned_publish_rules():
    rows = [_row("gate", True, 0.33), _row("gate", False, 0.49), _row("gate", False, 0.50),
            _row("uncertain", False, 0.95), _row("uncertain", True, 0.31), _row("gate", False, None)]
    assert gn.net_publish_rule(rows) is rows, "both rules off: the list as it came"
    assert gn.instance_score(rows[2]) == 0.5 and gn.instance_score(rows[5]) != gn.instance_score(rows[5])
    keep = [o.name for o in gn.net_publish_rule(rows, require_gate=True)]
    assert keep == ["gate/True/0.33", "gate/False/0.49", "gate/False/0.5", "gate/False/None"], keep
    keep = [o.name for o in gn.net_publish_rule(rows, bearing_min_score=0.5)]
    # the ranged rows stay whatever their score; a bearing under 0.5 (or with no score) goes
    assert keep == ["gate/True/0.33", "gate/False/0.5", "uncertain/False/0.95", "uncertain/True/0.31"], keep
    keep = [o.name for o in gn.net_publish_rule(rows, require_gate=True, bearing_min_score=0.5)]
    assert keep == ["gate/True/0.33", "gate/False/0.5"], keep


def _gc(side, reproj, n_pts=6, normal=(0.0, 0.0, 1.0), reasons=()):
    from types import SimpleNamespace as NS
    x0, y0 = 100.0, 50.0
    outer = [[x0, y0], [x0 + side, y0], [x0 + side, y0 + side], [x0, y0 + side]]
    uv8 = np.array([[np.nan, np.nan]] * 4 + outer, np.float32)
    pose = NS(reproj_max_px=reproj, n_pts=n_pts, normal_cam=np.array(normal))
    return NS(uv8=uv8, pose=pose, pose_trusted=False, reasons=list(reasons))


def test_the_size_relative_trust_bar_numbers():
    # 400 px outer side: frac 0.01 -> bar max(4, 4.0) = 4 px, 0.015 -> 6 px
    g = [_gc(400, 5.0), _gc(400, 6.5), _gc(200, 4.5), _gc(400, 5.0, n_pts=3), _gc(400, 5.0, normal=(0.0, 0.9, 0.44)),
         _gc(400, 5.0, reasons=["pose NOT trusted: only 3 of its 6 point(s) are independent of the concentric model"])]
    assert gn.retrust_by_side(g, 0.0) == 0 and not any(x.pose_trusted for x in g)
    assert gn.retrust_by_side(g, 0.01) == 0, "at 400 px, 1 % is the 4 px floor: 5 px stays untrusted"
    assert [x.pose_trusted for x in g] == [False] * 6
    n = gn.retrust_by_side(g, 0.015)
    # 5.0 <= 6: trusted; 6.5 > 6: not; 200 px -> bar max(4, 3) = 4 < 4.5: not; 3 points, a tilted normal
    # (|n_y| 0.9 > 0.45) and the concentric-independence refusal: not
    assert n == 1 and [x.pose_trusted for x in g] == [True, False, False, False, False, False], [x.pose_trusted for x in g]
    assert "DET_NET_TRUST_SIDE_FRAC 0.0150" in g[0].reasons[-1] and "bar 6.00" in g[0].reasons[-1]
    # the 4 px floor: at 200 px, 1.5 % is 3 px, and the bar stays 4
    h = _gc(200, 3.5)
    assert gn.retrust_by_side([h], 0.015) == 1 and "bar 4.00" in h.reasons[-1], h.reasons


class _MergeDet:
    def __init__(self, first):
        self.first = first
        self.calls = []

    def _classical_dets(self, detections, img):
        self.calls.append("dets")
        return detections

    def _observe_all_classical(self, detections, img_bgr=None):
        self.calls.append("classical")
        return list(self.first)

    def _stacked_pair_demote(self, frame_all, first):
        return first

    def _far_bound(self, obs):
        return obs

    def _observe_all_v1pv2(self, detections, img):
        raise AssertionError("merge never runs the whole V1pV2")


def test_merge_is_v1pv2_s_per_blob_rule_with_the_net_in_v2_s_place(monkeypatch):
    import gate_detector as gd
    monkeypatch.setattr(gd, "V3_LOOSE_FIT_YIELDS", False)
    monkeypatch.setattr(gd, "DET_V3_NF_PAD_SUPPRESS", False)
    a, b, c = (0, 0, 100, 100), (300, 0, 400, 100), (600, 0, 700, 100)
    cls = [_row("gate", True, None, area=900.0, box=a, method="hsv+partial"),
           _row("gate", False, None, area=800.0, box=b, method="hsv+bbox-only")]
    net = [_row("gate", True, 0.9, area=950.0, box=a),        # same blob as a ranged classical row: dropped
           _row("gate", True, 0.8, area=850.0, box=b),        # ranged on a blob classical could not range: added
           _row("gate", False, 0.7, area=700.0, box=c),       # a blob classical never saw: added
           _row("gate", False, 0.6, area=820.0, box=b)]       # a bearing on b, classical has a row there: dropped
    st = _stage(4, net, "merge", monkeypatch)
    det = _MergeDet(cls)
    out = st.observe(det, [], np.zeros((540, 960, 3), np.uint8))
    assert [o.name for o in out] == ["gate/True/None", "gate/True/0.8", "gate/False/None", "gate/False/0.7"], \
        [o.name for o in out]
    assert det.calls == ["dets", "classical"] and st.last["used"] == "merge" and st.last["n_net_pub"] == 4
    assert st.stats()["fallback"] == 0
    det = _MergeDet([])
    st = _stage(4, net, "merge", monkeypatch)
    assert [o.name for o in st.observe(det, [], np.zeros((540, 960, 3), np.uint8))] == [o.name for o in net], \
        "no classical rows: the net's list as published"


def test_gap_keeps_every_net_row_and_fills_only_its_gaps(monkeypatch):
    import gate_detector as gd
    monkeypatch.setattr(gd, "DET_V3_NF_PAD_SUPPRESS", False)
    monkeypatch.setattr(gd, "MERGE_IOU", 0.6)
    a, b, c, e = (0, 0, 100, 100), (300, 0, 400, 100), (600, 0, 700, 100), (800, 0, 900, 100)
    a2 = (5, 0, 105, 100)                                   # IoU with a = 95/105 = 0.905 > 0.6
    cls = [_row("gate", True, None, area=900.0, box=a2, method="hsv+partial"),     # a blob the net ranged: dropped
           _row("gate", True, None, area=880.0, box=b, method="hsv+edges+solvepnp"),  # the net has only a bearing: added
           _row("gate", False, None, area=870.0, box=c, method="hsv+bbox-only"),   # the net never saw it: added
           _row("gate", True, None, area=500.0, box=e, method="hsv+inner-solvepnp")]  # the net never saw it: added
    net = [_row("gate", True, 0.9, area=950.0, box=a),        # kept, and it blocks the classical row on a
           _row("gate", False, 0.8, area=850.0, box=b)]       # kept (a bearing: does NOT block classical's b)
    st = _stage(2, net, "gap", monkeypatch)
    out = st.observe(_MergeDet(cls), [], np.zeros((540, 960, 3), np.uint8))
    names = [(o.method, o.name) for o in out]
    assert names == [("v2+net+pnp", "gate/True/0.9"), ("hsv+edges+solvepnp", "gate/True/None"),
                     ("hsv+bbox-only", "gate/False/None"), ("v2+net+pnp", "gate/False/0.8"),
                     ("hsv+inner-solvepnp", "gate/True/None")], names
    assert st.last["used"] == "gap" and st.last["n_net_pub"] == 2
    # merge on the same frame drops the net's ranged row on a (the classical row there is ranged)
    st = _stage(2, net, "merge", monkeypatch)
    monkeypatch.setattr(gd, "V3_LOOSE_FIT_YIELDS", False)
    out = st.observe(_MergeDet(cls), [], np.zeros((540, 960, 3), np.uint8))
    assert ("v2+net+pnp", "gate/True/0.9") not in [(o.method, o.name) for o in out]


class _GapV2Det(_MergeDet):
    def __init__(self, first, v2):
        super().__init__(first)
        self.v2 = v2

    def _v2_published(self, img):
        self.calls.append("v2")
        return list(self.v2)


def _gap_v2_frame():
    a, b, c, e = (0, 0, 100, 100), (300, 0, 400, 100), (600, 0, 700, 100), (800, 0, 900, 100)
    net = [_row("gate", False, 0.9, area=950.0, box=a),       # the net fits a but does not range it
           _row("gate", True, 0.8, area=850.0, box=b)]        # the net ranges b
    cls = [_row("gate", True, None, area=500.0, box=e, method="hsv+solvepnp")]       # v1 ranges e (the net never saw it)
    v2 = [_row("gate", True, None, area=940.0, box=(2, 0, 102, 100), method="v2+pnp"),    # ranged on a: the fill
          _row("gate", True, None, area=840.0, box=(302, 0, 402, 100), method="v2+pnp"),  # ranged on b: the net's wins
          _row("gate", True, None, area=600.0, box=c, method="v2+pnp"),                   # a blob the net never saw
          _row("gate", True, None, area=490.0, box=(802, 0, 902, 100), method="v2+pnp"),  # v1 already ranges e
          _row("gate", False, None, area=930.0, box=(4, 0, 104, 100), method="v2+corners")]  # unranged on a
    return net, cls, v2


def test_gap_v2_fill_takes_only_ranged_v2_rows_on_blobs_the_net_saw_unranged():
    import gate_detector as gd
    net, cls, v2 = _gap_v2_frame()
    keep = gn.gap_v2_fill(gd, net, v2, cls)
    assert [o.bbox_used for o in keep] == [(2, 0, 102, 100)], [o.bbox_used for o in keep]
    assert gn.gap_v2_fill(gd, net, [], cls) == [] and gn.gap_v2_fill(gd, [], v2, cls) == []


def test_gap_fill_v2_off_is_the_old_gap_and_on_adds_the_v2_row(monkeypatch):
    import gate_detector as gd
    monkeypatch.setattr(gd, "DET_V3_NF_PAD_SUPPRESS", False)
    monkeypatch.setattr(gd, "MERGE_IOU", 0.6)
    net, cls, v2 = _gap_v2_frame()
    img = np.zeros((540, 960, 3), np.uint8)
    st = _stage(2, net, "gap", monkeypatch)
    det = _GapV2Det(cls, v2)
    off = [(o.method, o.bbox_used) for o in st.observe(det, [], img)]
    assert "v2" not in det.calls, "DET_NET_GAP_FILL_V2 off: v2 never runs (the flown gap mode)"
    assert off == [("v2+net+pnp", (0, 0, 100, 100)), ("v2+net+pnp", (300, 0, 400, 100)), ("hsv+solvepnp", (800, 0, 900, 100))], off
    st = _stage(2, net, "gap", monkeypatch)
    st.cfg.gap_fill_v2 = True
    det = _GapV2Det(cls, v2)
    on = [(o.method, o.bbox_used) for o in st.observe(det, [], img)]
    assert det.calls == ["dets", "classical", "v2"], det.calls
    assert on == [("v2+net+pnp", (0, 0, 100, 100)), ("v2+pnp", (2, 0, 102, 100)), ("v2+net+pnp", (300, 0, 400, 100)),
                  ("hsv+solvepnp", (800, 0, 900, 100))], on


def test_gap_fill_v2_needs_gap():
    with pytest.raises(gn.NetConfigError, match="DET_NET_GAP_FILL_V2 needs DET_NET_FALLBACK gap"):
        gn.LearnedStage(_Det(), cfg=gn.NetConfig(DET_NET_FALLBACK="merge", DET_NET_GAP_FILL_V2=True), net=_Net(1))
    assert gn.NetConfig().gap_fill_v2 is False, "the default is the old gap mode"


def test_the_amodal_pick():
    def d(score, rng, acc, side, idx):
        q = np.array([[0, 0], [side, 0], [side, side], [0, side]], float)
        return dict(uv8=np.vstack([q * 0.5 + side * 0.25, q]), flag=np.full(8, 2), score=score, range_m=rng,
                    accepted=acc, idx=idx)
    dets = [d(0.9, 2.5, True, 300, 0), d(0.9, 2.0, True, 500, 1), d(0.49, 1.0, True, 900, 2),
            d(0.9, 3.1, True, 900, 3), d(0.9, 1.0, False, 900, 4)]
    assert gn.aux_pick(dets, 3.0, 0.5)["idx"] == 1, "the largest of those within 3 m, at score 0.5, accepted"
    assert gn.aux_pick(dets[2:], 3.0, 0.5) is None
    assert gn.aux_pick(dets, 3.5, 0.5)["idx"] == 3


# ------------------------------------------------------------------ the corners ----------
def test_a_corner_is_present_iff_confident_finite_and_inside_the_tap():
    kp = np.array([[10, 10], [20, 10], [20, 20], [10, 20],
                   [-0.5, 5], [959.0, 5], [5, 539.5], [np.nan, 5]], np.float64)
    kc = np.array([0.3, 0.2999, 0.9, 0.31, 0.9, 0.9, 0.9, 0.9])
    uv8, vis8, src8 = gn.corner_slots(kp, kc, 960, 540, 0.3)
    want = [True, False, True, True, False, True, False, False]    # 0.3 inclusive; -0.5 / 539.5 / NaN out
    assert list(vis8 > 0) == want and set(vis8[vis8 > 0]) == {2}
    assert [s_ == "net" for s_ in src8] == want and np.isnan(uv8[~np.array(want)]).all()
    assert uv8.dtype == np.float32 and np.array_equal(uv8[0], [10, 10])


# ------------------------------------------------------------------ decode vs the eager model --
def test_decode_matches_the_eager_model():
    """The head-only graph through onnxruntime and this module's decode (tau 0.1, NMS 0.65, cap 50:
    the model's test_cfg) against MMPose's own eager head.predict on 20 fixed frames (10 of 0185,
    10 of 0044): every frame the same instance count, every kept corner within 0.01 px."""
    if not (os.path.exists(EAGER_REF) and os.path.exists(HEAD_ONNX)):
        pytest.skip("the I8 head-only graph / eager reference (export_rtmo_head_only.py) are not here")
    ort = pytest.importorskip("onnxruntime")
    ref = np.load(EAGER_REF)
    sess = ort.InferenceSession(HEAD_ONNX, providers=["CPUExecutionProvider"])
    names = [o.name for o in sess.get_outputs()]
    dec = gn.RtmoHead(score_min=0.1, nms_iou=0.65, max_inst=50)
    n_inst, worst = 0, 0.0
    for i, can in enumerate(ref["canvases"]):
        x = np.ascontiguousarray(can.transpose(2, 0, 1)[None].astype(np.float32))
        got = dec.decode(dict(zip(names, sess.run(None, {"input": x}))))
        want_k = ref["kpts_%d" % i][:50]
        assert len(got["scores"]) == len(want_k), (str(ref["names"][i]), len(got["scores"]), len(want_k))
        if len(want_k):
            worst = max(worst, float(np.abs(got["kpts"] - want_k).max()))
            np.testing.assert_allclose(got["scores"], ref["scores_%d" % i][:50], atol=1e-5)
        n_inst += len(want_k)
    assert n_inst == 395, n_inst            # what export_rtmo_head_only.py's check.json recorded
    assert worst < 0.01, worst


# ------------------------------------------------------------------ the label pixel convention --
def _model_with_sidecar(tmp_path, name, **sidecar_fields):
    f = tmp_path / name
    f.write_bytes(b"not a graph")
    sc = dict(sha256=gn.sha256_file(str(f)), **sidecar_fields)
    import json
    (tmp_path / (name + ".json")).write_text(json.dumps(sc))
    return str(f)


class _StubSession:
    """onnxruntime's InferenceSession.run, answering a fixed head-only output."""

    def __init__(self, out):
        self.out = out

    def run(self, _names, _feed):
        return [self.out[k] for k in ("scores", "bboxes", "kpts", "kpt_scores")]


class _StubDriver:
    """_gate_net_native.LearnedFrameDriver.infer: the SAME decode, mapped to tap pixels in C++ (so, unshifted)."""

    def __init__(self, out):
        self.out = out

    def infer(self, tap):
        d = gn.RtmoHead(0.4, 0.65, 6).decode(self.out)
        s, px, py = gn.letterbox_affine(tap.shape[1], tap.shape[0], 640, 384)
        return (d["scores"], gn.canvas_to_src(d["bboxes"].reshape(-1, 2, 2), s, px, py).reshape(-1, 4),
                gn.canvas_to_src(d["kpts"], s, px, py), d["kpt_scores"], d["n_raw"], {"total": 0.0})


def _stub_net(kind, tmp_path, convention):
    out = _head([(10, 0.9, [100.0, 100.0, 200.0, 200.0])])
    cfg = gn.NetConfig(DET_NET_ENGINE=str(tmp_path / "x"), DET_NET_DECODE="rtmo_head")
    fields = {} if convention is None else dict(label_pixel_convention=convention)
    path = _model_with_sidecar(tmp_path, "m.onnx" if kind == "ort" else "m.engine", **fields)
    net = object.__new__(gn.OrtCornerNet if kind == "ort" else gn.TrtCornerNet)
    net.cfg, net.path = cfg, path
    net.decoder = gn.RtmoHead(0.4, 0.65, 6)
    net.label_convention, net.shift_canvas = gn.label_shift_canvas(path)
    if kind == "ort":
        net.sess, net.inp, net.outs = _StubSession(out), "input", ["scores", "bboxes", "kpts", "kpt_scores"]
    else:
        net.drv = _StubDriver(out)
    return net


TAP = np.full((540, 960, 3), 100, np.uint8)


@pytest.mark.parametrize("kind", ["ort", "trt"])
def test_corner_aligned_v1_shifts_decoded_corners_by_a_third_of_a_canvas_pixel(kind, tmp_path):
    """The old-label model answers content + 1/3 canvas px: the runtime subtracts exactly 1/3 canvas px, which at the tap's
    2/3 letterbox is 0.5 tap px, in x and y, and not in the boxes. The pixel-centre model is unshifted."""
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    old = _stub_net(kind, tmp_path / "a", "corner-aligned-v1").infer(TAP)
    new = _stub_net(kind, tmp_path / "b", "pixel-centre").infer(TAP)
    assert old.kpts.shape == (1, 8, 2)
    d = new.kpts - old.kpts
    np.testing.assert_allclose(d, 0.5, atol=1e-9, err_msg="old labels: -0.5 tap px = -1/3 canvas px, x and y, every corner")
    np.testing.assert_array_equal(old.bboxes, new.bboxes)
    # the pixel-centre model's corners are the plain decode mapped to the tap: 1.5 x, 1.5 (y - 12)
    raw = gn.RtmoHead(0.4, 0.65, 6).decode(_head([(10, 0.9, [100.0, 100.0, 200.0, 200.0])]))["kpts"]
    np.testing.assert_allclose(new.kpts[..., 0], 1.5 * raw[..., 0], atol=1e-9)
    np.testing.assert_allclose(new.kpts[..., 1], 1.5 * (raw[..., 1] - 12.0), atol=1e-9)
    assert gn.LABEL_SHIFT_CANVAS_PX["corner-aligned-v1"] == pytest.approx(1.0 / 3.0, abs=1e-12)
    assert gn.LABEL_SHIFT_CANVAS_PX["pixel-centre"] == 0.0


def test_the_ort_and_trt_paths_give_the_same_corrected_corners(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    a = _stub_net("ort", tmp_path / "a", "corner-aligned-v1").infer(TAP)
    b = _stub_net("trt", tmp_path / "b", "corner-aligned-v1").infer(TAP)
    np.testing.assert_allclose(a.kpts, b.kpts, atol=1e-9)


def test_a_model_without_a_known_label_pixel_convention_is_refused_at_construction(tmp_path):
    for i, (backend, name, fields) in enumerate((("ort", "m.onnx", {}), ("trt", "m.engine", {}),
                                                 ("ort", "m.onnx", {"label_pixel_convention": "centre-ish"}))):
        d = tmp_path / str(i)
        d.mkdir()
        f = _model_with_sidecar(d, name, **fields)
        with pytest.raises(gn.NetConfigError, match=r"label_pixel_convention.*(missing|unknown)") as e:
            gn.build_net(gn.NetConfig(DET_NET_ENGINE=f, DET_NET_BACKEND=backend, DET_NET_DECODE="rtmo_head"))
        assert name + ".json" in str(e.value), "the error names the sidecar file"
    # no sidecar at all
    f = tmp_path / "bare.onnx"
    f.write_bytes(b"not a graph")
    with pytest.raises(gn.NetConfigError, match="no sidecar"):
        gn.build_net(gn.NetConfig(DET_NET_ENGINE=str(f), DET_NET_DECODE="rtmo_head"))


# ------------------------------------------------------------------ DET_NET_AUX_POSE_PUBLISH --
def _wh(gd):
    """The picture the detector's camera matrix is for (1920 x 1080 at the module's defaults, the 960 tap on a board)."""
    return (1920, 1080) if gd.CAMERA_MATRIX[0, 2] > 700 else (960, 540)


def _aux_pose_det(gd, t, score=0.9, rel=0.05, idx=0, yaw_deg=10.0):
    """A synthetic amodal detection with its own pose: a vertical gate (normal horizontal in the body, `yaw_deg` off the
    body's forward axis) at t (OpenCV camera frame), its 8 corners projected with the detector's camera."""
    import cv2
    B = gn._cv_to_body_rot(gd)
    y = np.radians(yaw_deg)
    n_cv = B.T @ np.array([np.cos(y), np.sin(y), 0.0])            # the normal, horizontal in the body
    z = n_cv / np.linalg.norm(n_cv)
    x = np.cross(B.T @ np.array([0.0, 0.0, 1.0]), z)              # body-down x normal: the gate's right
    x /= np.linalg.norm(x)
    R = np.stack([x, np.cross(z, x), z], 1)
    hi, ho = gn.AUX_GATE_INNER_M / 2, gn.AUX_GATE_OUTER_M / 2
    model = np.array([[-hi, -hi, 0], [hi, -hi, 0], [hi, hi, 0], [-hi, hi, 0],
                      [-ho, -ho, 0], [ho, -ho, 0], [ho, ho, 0], [-ho, ho, 0]], float)
    uv, _ = cv2.projectPoints(model, cv2.Rodrigues(R)[0], np.asarray(t, float).reshape(3, 1), gd.CAMERA_MATRIX, gd._dist())
    uv = uv.reshape(8, 2)
    w, h = _wh(gd)
    flag = np.where((uv[:, 0] >= 0) & (uv[:, 0] <= w - 1) & (uv[:, 1] >= 0) & (uv[:, 1] <= h - 1), 2, 0)
    rng = float(np.linalg.norm(t))
    cov_t = np.diag([0.02, 0.03, 0.4]) * (rel * rng) ** 2 * 3 / 0.45     # trace / 3 = (rel * |t|)^2
    return dict(uv8=uv, flag=flag, score=score, range_m=rng, rel_sigma=rel, accepted=rel <= 0.0868, idx=idx,
                t=np.asarray(t, float), R=R, cov_t=cov_t, cov_n_deg=1.2)


def test_aux_pose_pick_gates_score_rel_range_and_needs_a_pose():
    import gate_detector as gd
    near = _aux_pose_det(gd, [0.3, 0.1, 2.0], idx=0)                      # the largest
    far = _aux_pose_det(gd, [0.3, 0.1, 4.0], idx=1)
    dets = [dict(near, score=0.49, idx=2), dict(near, rel_sigma=0.121, idx=3), dict(near, rel_sigma=float("nan"), idx=4),
            _aux_pose_det(gd, [0.3, 0.1, 6.1], idx=5), dict(near, t=None, idx=6), far]
    assert gn.aux_pose_pick(dets, 0.12, 6.0, 0.5)["idx"] == 1, "score 0.5, rel_sigma 0.12, 6 m and a pose; then the largest"
    assert gn.aux_pose_pick(dets + [near], 0.12, 6.0, 0.5)["idx"] == 0
    assert gn.aux_pose_pick([dict(near, rel_sigma=0.121)], 0.15, 6.0, 0.5) is not None
    assert gn.aux_pose_pick([dets[3]], 0.12, 6.0, 0.5) is None
    assert gn.aux_pose_pick(dets + [near], 0.12, 6.0, 0.5, min_range_m=3.0)["idx"] == 1, "DET_NET_AUX_POSE_MIN_RANGE_M"
    c = gn.NetConfig()
    assert (c.aux_pose_publish, c.aux_rel_max, c.aux_pose_max_range_m, c.aux_pose_min_range_m,
            c.aux_pose_sigma_frac) == (True, 0.06, 6.0, 0.0, 0.15), "params.yaml's defaults: on (2026-10-23, run11)"
    assert gn.AUX_SOURCE is None, "nothing in the flight stack sets AUX_SOURCE: on the board the option is a no-op"


def test_aux_pose_observation_is_the_pose_in_the_body_with_its_own_covariance():
    import gate_detector as gd
    import map_fusion as mf
    import pose_uncertainty as pu
    t = np.array([0.6, 0.0, 2.0])                      # close: the outer square runs out of the picture
    d = _aux_pose_det(gd, t)
    W, H = _wh(gd)
    assert 2 <= int((d["flag"] == 2).sum()) < 8, d["flag"]
    o, why = gn.aux_pose_observation(gd, d, W, H)
    assert why is None and o.range_trusted and o.method == gn.AUX_POSE_METHOD
    assert o.method.startswith("v2") and "+pnp" in o.method
    want = np.array([t[2], t[0], t[1]])                # OpenCV -> (fwd, right, down), then the mount tilt and lever arm
    ct, st = np.cos(gd.CAMERA_TILT), np.sin(gd.CAMERA_TILT)
    want = np.array([ct * want[0] + st * want[2], want[1], -st * want[0] + ct * want[2]])
    want = want + (gd.CAM_OFFSET_BODY if gd._CAM_OFFSET_ACTIVE else 0.0)
    np.testing.assert_allclose(o.pos_body_xyz, want, atol=1e-9)
    n = o.normal_body_xyz
    assert abs(n[2]) < 1e-9 and abs(np.degrees(np.arctan2(n[1], n[0])) - 10.0) < 1e-6, n
    C, nsig = o.external_pose_cov
    B = gn._cv_to_body_rot(gd)
    np.testing.assert_allclose(C, B @ d["cov_t"] @ B.T, atol=1e-12)
    u = o.pos_body_xyz / np.linalg.norm(o.pos_body_xyz)
    assert abs(o.range_sigma_m - np.sqrt(u @ C @ u)) < 1e-12 and abs(nsig - np.radians(1.2)) < 1e-12
    assert o.reproj_error_px < 1e-6, o.reproj_error_px            # exact corners: the fit reprojects onto them
    assert list(o.vis8) == [2 if f == 2 else 1 for f in d["flag"]] and np.isfinite(o.uv8).all()
    assert o._aux_idx == 0
    # what map_fusion gets: the measured covariance passed through (pose_cov), the floor on the normal
    unc = pu.from_noise_file(os.path.join(HERE, "corner_noise_pq2.json"))
    s = mf.Sighting.from_observation(o, 1.0, unc=unc)
    assert s.range_trusted and s.pos_cov_body is not None and abs(s.normal_sigma - np.radians(1.2)) < 1e-12
    np.testing.assert_allclose(s.pos_cov_body, C, atol=1e-12)
    nz = mf.Noise(pose_cov=True, cov_normal_floor_deg=3.0)
    assert abs(nz.normal_sigma_of(s)[1] - np.radians(3.0)) < 1e-12
    np.testing.assert_allclose(nz.V(s), C + np.eye(3) * (nz.cov_floor_m ** 2 + nz.cov_map_sigma ** 2), atol=1e-12)
    o2, _ = gn.aux_pose_observation(gd, d, W, H, sigma_frac=0.15)    # DET_NET_AUX_POSE_SIGMA_FRAC
    r = np.linalg.norm(o.pos_body_xyz)
    np.testing.assert_allclose(o2.external_pose_cov[0], C + np.eye(3) * (0.15 * r) ** 2, atol=1e-12)
    assert abs(o2.range_sigma_m - np.sqrt(o.range_sigma_m ** 2 + (0.15 * r) ** 2)) < 1e-9
    s0 = mf.Sighting.from_observation(o, 1.0)          # the fixed model: the along-ray sigma
    assert s0.pos_cov_body is None and abs(s0.range_sigma_m - o.range_sigma_m) < 1e-12
    # a tilted normal is refused (the detector's horizontality guard; map_fusion would drop it as normal_tilted)
    d2 = dict(d, R=d["R"] @ np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float))
    assert gn.aux_pose_observation(gd, d2, W, H) == (None, "normal tilted")


def test_aux_pose_publish_on_the_stage(monkeypatch):
    import gate_detector as gd
    d = _aux_pose_det(gd, [0.6, 0.0, 2.0])
    calls = []
    monkeypatch.setattr(gn, "AUX_SOURCE", lambda: [dict(d, score=0.3, idx=7), d])
    monkeypatch.setattr(gn, "aux_gate_corners", lambda *a, **k: calls.append("chain"))
    st = gn.LearnedStage.__new__(gn.LearnedStage)
    st.cfg = gn.NetConfig(DET_NET_AUX_POSE_PUBLISH=False)
    W, H = _wh(gd)
    img = np.zeros((H, W, 3), np.uint8)
    from types import SimpleNamespace as NS
    row = NS(method="v2+net+corners+mixed", area_px=50.0, range_trusted=False)
    assert st._aux(None, img, [row]) == [row] and calls == ["chain"], "off: the old chain, nothing else"
    st.cfg = gn.NetConfig(DET_NET_AUX_POSE_PUBLISH=True)
    out = st._aux(None, img, [row])
    assert calls == ["chain"], "on: a published pose never reaches the chain"
    assert [o.method for o in out] == [gn.AUX_POSE_METHOD, row.method] and out[0]._aux_idx == 0
    monkeypatch.setattr(gn, "AUX_SOURCE", lambda: [dict(d, rel_sigma=0.2)])
    assert st._aux(None, img, [row]) == [row] and calls == ["chain", "chain"], "on, nothing passes: the old chain"


# ------------------------------------------------------------------ DET_NET_AUX_HEAD_POSE --
def _head_det(gd, t, sig=(0.05, 0.08, 0.6), score=0.9, idx=0, pnp_rel=0.3):
    d = _aux_pose_det(gd, [0.3, 0.1, 2.0], score=score, rel=pnp_rel, idx=idx)
    R = d["R"]
    s = np.asarray(sig, float)
    return dict(d, head_t=list(t), head_R=R, head_cov_t=(R @ np.diag(s ** 2) @ R.T), head_cov_n_deg=2.0, head_sig=list(s))


def test_aux_head_pick_gates_and_shapes():
    import gate_detector as gd
    a = _head_det(gd, [0.2, -0.3, 0.4], idx=0)                           # 0.5 m, a gate beside the camera
    b = _head_det(gd, [0.2, -0.3, -0.2], sig=(0.03, 0.06, 0.4), idx=1)   # its centre behind the image plane: allowed
    bad = [_head_det(gd, [0.2, -0.3, 0.4], sig=(0.05, 0.2, 0.3), idx=2), _head_det(gd, [0.2, -0.3, 0.4], sig=(0.05, 0.1, 1.5), idx=3),
           _head_det(gd, [0.2, -0.3, 0.4], score=0.4, idx=4), _head_det(gd, [5.0, 0.0, 4.0], idx=5), dict(a, head_t=None, idx=6)]
    assert gn.aux_head_pick(bad, 0.15, 1.0, 6.0) is None
    p = gn.aux_head_pick(bad + [a, b], 0.15, 1.0, 6.0)
    assert p["idx"] == 1 and p["method"] == gn.AUX_HEAD_METHOD and p["method"].startswith("v2") and "+pnp" in p["method"]
    np.testing.assert_allclose(p["t"], [0.2, -0.3, -0.2])
    W, H = _wh(gd)
    o, why = gn.aux_pose_observation(gd, p, W, H)
    assert why is None and o.method == gn.AUX_HEAD_METHOD and o.range_trusted and np.all(np.isfinite(o.center_px))
    c = gn.NetConfig()
    assert (c.aux_head_pose, c.aux_head_sig_max, c.aux_head_sig_big, c.aux_head_max_range_m) == (True, 0.15, 1.0, 4.8), \
        "default on since 2026-10-23 (the passing ML config, pv4e1)"


def test_aux_head_first_prefers_head_when_both_offer(monkeypatch):
    """DET_NET_AUX_HEAD_FIRST: both a passing PnP pose and a passing head pose -> the head's; only one -> that one."""
    import gate_detector as gd
    pnp = _aux_pose_det(gd, [0.6, 0.0, 2.0], rel=0.05, idx=0)
    head = _head_det(gd, [0.2, -0.3, 0.4], idx=1)
    monkeypatch.setattr(gn, "aux_gate_corners", lambda *a, **k: None)
    st = gn.LearnedStage.__new__(gn.LearnedStage)
    W, H = _wh(gd)
    img = np.zeros((H, W, 3), np.uint8)
    kw = dict(DET_NET_AUX_POSE_PUBLISH=True, DET_NET_AUX_HEAD_POSE=True, DET_NET_AUX_HEAD_MAX_RANGE_M=6.0)
    assert gn.NetConfig().aux_head_first is False, "params.yaml: off (runs/candidates/ml.yaml and sim_ml.yaml turn it on)"
    st.cfg = gn.NetConfig(DET_NET_AUX_HEAD_FIRST=True, **kw)
    monkeypatch.setattr(gn, "AUX_SOURCE", lambda: [pnp, head])
    assert [o.method for o in st._aux(None, img, [])] == [gn.AUX_HEAD_METHOD], "both offer: the head first"
    monkeypatch.setattr(gn, "AUX_SOURCE", lambda: [pnp])
    assert [o.method for o in st._aux(None, img, [])] == [gn.AUX_POSE_METHOD], "only run11 offers: run11's"
    monkeypatch.setattr(gn, "AUX_SOURCE", lambda: [head])
    assert [o.method for o in st._aux(None, img, [])] == [gn.AUX_HEAD_METHOD], "only the head offers: the head's"
    st.cfg = gn.NetConfig(DET_NET_AUX_HEAD_FIRST=False, **kw)
    monkeypatch.setattr(gn, "AUX_SOURCE", lambda: [pnp, head])
    assert [o.method for o in st._aux(None, img, [])] == [gn.AUX_POSE_METHOD], "off: run11 first, as before"


def test_aux_pub_says_what_was_published_and_projects_it(monkeypatch):
    """_aux_pub (the logs' pub_* fields): the published source and ITS pose -- the head's head_t / head_R for a head pick, not the
    row's regressed corners; aux_pose_uv8 is that pose through the lens (the synthetic row's own corners for a PnP pick), NaN behind."""
    import gate_detector as gd
    pnp = _aux_pose_det(gd, [0.6, 0.0, 2.0], rel=0.05, idx=0)
    head = _head_det(gd, [0.2, -0.3, 0.4], idx=1)
    monkeypatch.setattr(gn, "aux_gate_corners", lambda *a, **k: None)
    st = gn.LearnedStage.__new__(gn.LearnedStage)
    W, H = _wh(gd)
    img = np.zeros((H, W, 3), np.uint8)
    st.cfg = gn.NetConfig(DET_NET_AUX_POSE_PUBLISH=True, DET_NET_AUX_HEAD_POSE=True, DET_NET_AUX_HEAD_MAX_RANGE_M=6.0, DET_NET_AUX_HEAD_FIRST=True)
    monkeypatch.setattr(gn, "AUX_SOURCE", lambda: [pnp, head])
    (o,) = st._aux(None, img, [])
    p = o._aux_pub
    assert p["src"] == "pose_head" and p["idx"] == 1
    assert np.allclose(p["t"], head["head_t"]) and np.allclose(p["R"], head["head_R"]) and np.allclose(p["cov_t"], head["head_cov_t"])
    monkeypatch.setattr(gn, "AUX_SOURCE", lambda: [pnp])
    (o,) = st._aux(None, img, [])
    assert o._aux_pub["src"] == "corner_pnp" and np.allclose(o._aux_pub["t"], pnp["t"]) and o._aux_pub["rel_sigma"] == pnp["rel_sigma"]
    uv = gn.aux_pose_uv8(gd, pnp["t"], pnp["R"])
    assert np.abs(uv - pnp["uv8"]).max() < 1e-6, "the PnP pose's projection is the synthetic row's corners"
    near = gn.aux_pose_uv8(gd, [0.0, 0.0, 0.3], np.eye(3))                  # 0.3 m ahead: the outer corners are fine, nothing behind
    assert np.isfinite(near).all()
    beside = gn.aux_pose_uv8(gd, [0.0, 0.0, 0.0], np.array([[0.0, 0, 1], [0, 1, 0], [-1, 0, 0]]))    # edge-on through the camera
    assert np.isnan(beside[:, 0]).sum() >= 4, "corners at or behind the camera are NaN"


def test_aux_head_pose_only_when_no_pnp_pose_passes(monkeypatch):
    import gate_detector as gd
    pnp = _aux_pose_det(gd, [0.6, 0.0, 2.0], rel=0.05, idx=0)
    head = _head_det(gd, [0.2, -0.3, 0.4], idx=1)
    monkeypatch.setattr(gn, "aux_gate_corners", lambda *a, **k: None)
    st = gn.LearnedStage.__new__(gn.LearnedStage)
    W, H = _wh(gd)
    img = np.zeros((H, W, 3), np.uint8)
    st.cfg = gn.NetConfig(DET_NET_AUX_POSE_PUBLISH=True, DET_NET_AUX_HEAD_POSE=True, DET_NET_AUX_HEAD_MAX_RANGE_M=6.0)
    monkeypatch.setattr(gn, "AUX_SOURCE", lambda: [head, pnp])
    assert [o.method for o in st._aux(None, img, [])] == [gn.AUX_POSE_METHOD], "a passing PnP pose first"
    monkeypatch.setattr(gn, "AUX_SOURCE", lambda: [head])
    assert [o.method for o in st._aux(None, img, [])] == [gn.AUX_HEAD_METHOD]
    st.cfg = gn.NetConfig(DET_NET_AUX_POSE_PUBLISH=True, DET_NET_AUX_HEAD_POSE=False)
    assert st._aux(None, img, []) == [], "off: never the head"
    st.cfg = gn.NetConfig(DET_NET_AUX_POSE_PUBLISH=True, DET_NET_AUX_HEAD_POSE=True, DET_NET_AUX_HEAD_MAX_RANGE_M=6.0,
                          DET_NET_AUX_HEAD_MIN_SCORE=0.7)
    monkeypatch.setattr(gn, "AUX_SOURCE", lambda: [dict(head, score=0.6)])
    assert st._aux(None, img, []) == [], "DET_NET_AUX_HEAD_MIN_SCORE: a 0.6 head detection is not published at 0.7"
    monkeypatch.setattr(gn, "AUX_SOURCE", lambda: [head])
    assert [o.method for o in st._aux(None, img, [])] == [gn.AUX_HEAD_METHOD]
    assert gn.NetConfig().aux_head_min_score == 0.7, "params.yaml's default: the passing config's 0.7"
    far = _head_det(gd, [0.5, -0.3, 3.9], sig=(0.08, 0.2, 0.3), idx=7)          # 4 m, middle sigma 0.2 > 0.15
    assert gn.aux_head_pick([far], 0.15, 1.0, 6.0) is None
    assert gn.aux_head_pick([far], 0.15, 1.0, 6.0, sig_rel=0.06)["idx"] == 7, "DET_NET_AUX_HEAD_SIG_REL: 0.2 <= 0.06 x 4 m"
    assert gn.aux_head_pick([far], 0.15, 1.0, 6.0, sig_rel=0.04) is None
    assert gn.NetConfig().aux_head_sig_rel == 0.06, "default: the passing config's 0.06"


def test_aux_head_pose_default_cap_publishes_nothing(monkeypatch):
    import gate_detector as gd
    monkeypatch.setattr(gn, "aux_gate_corners", lambda *a, **k: None)
    monkeypatch.setattr(gn, "AUX_SOURCE", lambda: [_head_det(gd, [0.2, -0.3, 0.4])])
    st = gn.LearnedStage.__new__(gn.LearnedStage)
    W, H = _wh(gd)
    st.cfg = gn.NetConfig(DET_NET_AUX_POSE_PUBLISH=True, DET_NET_AUX_HEAD_POSE=True, DET_NET_AUX_HEAD_MAX_RANGE_M=0.0)
    assert st._aux(None, np.zeros((H, W, 3), np.uint8), []) == [], "DET_NET_AUX_HEAD_MAX_RANGE_M 0: no head fix"


def test_aux_publish_normal_off():
    """DET_NET_AUX_PUBLISH_NORMAL false: the fallback's observation is the same position fix with no normal."""
    import gate_detector as gd
    d = dict(t=[0.2, -0.1, 2.5], R=np.eye(3).tolist(), cov_t=(np.eye(3) * 0.01).tolist(), cov_n_deg=3.0, rel_sigma=0.04, score=0.9,
             uv8=np.full((8, 2), np.nan).tolist(), flag=[0] * 8, method=gn.AUX_POSE_METHOD)
    on, _ = gn.aux_pose_observation(gd, d, 960, 540, publish_normal=True)
    off, _ = gn.aux_pose_observation(gd, d, 960, 540, publish_normal=False)
    assert on is not None and off is not None
    assert on.normal_body_xyz is not None and off.normal_body_xyz is None
    assert np.allclose(on.pos_body_xyz, off.pos_body_xyz) and on.range_sigma_m == off.range_sigma_m and off.range_trusted
    assert gn.NetConfig().aux_publish_normal is False and gn.NetConfig(DET_NET_AUX_PUBLISH_NORMAL=True).aux_publish_normal is True


# ------------------------------------------------------------------ DET_NET_AUX_PER_GATE --
def _ranged_at(gd, t_cv, method="v2+net+pnp"):
    """A range-trusted sighting whose centre is the OpenCV camera point t_cv (as aux_pose_observation places one)."""
    from types import SimpleNamespace as NS
    p = np.asarray(gd._camera_pos_to_body(gd._cv_cam_to_module_cam(np.asarray(t_cv, float))), float)
    return NS(method=method, area_px=500.0, range_trusted=True, pos_body_xyz=p)


def test_aux_asked_per_frame_off_per_gate_on():
    """Off (params.yaml, as flown): the fallback is asked only on a frame with no range-trusted sighting. On: on every frame,
    with the ranged sightings it must not duplicate."""
    import gate_detector as gd
    from types import SimpleNamespace as NS
    bearing = NS(method="v2+net+corners", range_trusted=False, pos_body_xyz=np.array([9.0, 0.0, 0.0]))
    far = _ranged_at(gd, [0.5, 0.0, 12.0])
    assert gn.NetConfig().aux_per_gate is False, "params.yaml: off"
    off, on = gn.NetConfig(), gn.NetConfig(DET_NET_AUX_PER_GATE=True)
    assert gn.aux_asked(off, []) == (True, None) and gn.aux_asked(off, [bearing]) == (True, None)
    assert gn.aux_asked(off, [bearing, far]) == (False, None), "off: a far ranged gate takes the frame's fallback"
    assert gn.aux_asked(on, [bearing]) == (True, None), "on, nothing ranged: exactly the flown call"
    ask, taken = gn.aux_asked(on, [bearing, far])
    assert ask and taken == [far]


def test_aux_asked_a_freed_sighting_keeps_the_fallback():
    """det-fargate (DET_V3_EXT_BG_BEHIND): a ranged sighting the verdict freed from printed_on_red (first reason
    "ext_bg_behind") does not take the frame's fallback away; only its own gate is withheld. Any other ranged sighting
    still does, as flown."""
    import gate_detector as gd
    far = _ranged_at(gd, [0.5, 0.0, 12.0])
    freed = _ranged_at(gd, [-0.5, 0.0, 9.0])
    freed.verdict_reason = gn.AUX_FREED_REASON
    off = gn.NetConfig()
    assert gn.AUX_FREED_REASON == "ext_bg_behind"
    ask, taken = gn.aux_asked(off, [freed])
    assert ask and taken == [freed], "only freed sightings ranged: asked, the freed gate withheld"
    assert gn.aux_asked(off, [freed, far]) == (False, None), "another ranged sighting: the flown rule"


def test_aux_near_owner_asks_and_keeps_only_gates_nearer_than_the_ranged_ones(monkeypatch):
    """gap185 DET_NET_AUX_NEAR_OWNER: a frame with a ranged FAR gate (12 m) still asks the fallback; the near gate's detection
    (2 m) is offered, a detection of a third gate FARTHER than the ranged one (16 m) is not (the main net's domain), nor the
    ranged gate's own, nor one with no pose. Off (params.yaml): the flown per-frame rule."""
    import gate_detector as gd
    from types import SimpleNamespace as NS
    assert gn.NetConfig().aux_near_owner is False, "params.yaml: off"
    on = gn.NetConfig(DET_NET_AUX_NEAR_OWNER=True)
    far_ranged = _ranged_at(gd, [0.5, 0.0, 12.0])
    bearing = NS(method="v2+net+corners", range_trusted=False, pos_body_xyz=np.array([9.0, 0.0, 0.0]))
    assert gn.aux_asked(on, [bearing]) == (True, None), "nothing ranged: exactly the flown call"
    ask, taken = gn.aux_asked(on, [bearing, far_ranged])
    assert ask and taken == [far_ranged]
    near = _aux_pose_det(gd, [0.6, 0.0, 2.0], rel=0.05, idx=0)
    beyond = dict(_aux_pose_det(gd, [-4.0, 0.0, 16.0], rel=0.05, idx=1))      # another gate, farther than the ranged one
    same = dict(_aux_pose_det(gd, [0.4, 0.1, 11.4], rel=0.05, idx=2))        # the ranged gate again
    nopose = dict(near, t=None, idx=3)
    dets = [near, beyond, same, nopose]
    assert [d["idx"] for d in gn.aux_free(gd, dets, taken, near_owner=True)] == [0]
    assert [d["idx"] for d in gn.aux_free(gd, dets, taken)] == [0, 1, 3], "per-gate alone keeps the farther gate"


def test_aux_same_gate_is_half_an_outer_width():
    import gate_detector as gd
    assert abs(gn.AUX_SAME_GATE_M - 2.69875 / 2) < 1e-12
    o = _ranged_at(gd, [0.0, 0.0, 5.0])
    p = np.asarray(o.pos_body_xyz)
    assert gn.aux_same_gate(p + [1.3, 0, 0], [o]) and not gn.aux_same_gate(p + [0, 1.36, 0], [o])
    assert not gn.aux_same_gate([np.nan, 0, 0], [o]) and not gn.aux_same_gate(p, [])


def test_aux_per_gate_keeps_the_near_gate_and_drops_the_ranged_one(monkeypatch):
    """A frame whose net ranged a FAR gate (12 m): per gate, the near clipped gate's fallback is still published; a detection of
    the far gate itself (its own pose or its head pose within 1.349 m of the ranged centre) is not, even when it is the largest."""
    import gate_detector as gd
    near = _aux_pose_det(gd, [0.6, 0.0, 2.0], rel=0.05, idx=0)
    far_t = np.array([0.5, 0.0, 12.0])
    far_ranged = _ranged_at(gd, far_t)
    same = dict(_aux_pose_det(gd, [0.4, 0.1, 11.4], rel=0.05, idx=1))        # the far gate again, 0.6 m off
    big_same = dict(near, t=[0.5, 0.2, 12.5], idx=2)                          # the largest quad, but its pose is the far gate's
    head_same = dict(_head_det(gd, [0.2, -0.3, 0.4], idx=3), head_t=[0.6, 0.0, 12.3])
    monkeypatch.setattr(gn, "aux_gate_corners", lambda *a, **k: None)
    st = gn.LearnedStage.__new__(gn.LearnedStage)
    st.cfg = gn.NetConfig(DET_NET_AUX_POSE_PUBLISH=True, DET_NET_AUX_POSE_MAX_RANGE_M=15.0, DET_NET_AUX_REL_MAX=0.12,
                          DET_NET_AUX_PER_GATE=True)
    W, H = _wh(gd)
    img = np.zeros((H, W, 3), np.uint8)
    assert [d["idx"] for d in gn.aux_free(gd, [near, same, big_same, head_same], [far_ranged])] == [0]
    monkeypatch.setattr(gn, "AUX_SOURCE", lambda: [big_same, same, near])
    out = st._aux(None, img, [far_ranged], taken=[far_ranged])
    assert [o.method for o in out] == [gn.AUX_POSE_METHOD, far_ranged.method] and out[0]._aux_idx == 0
    assert np.linalg.norm(out[0].pos_body_xyz - far_ranged.pos_body_xyz) > gn.AUX_SAME_GATE_M
    monkeypatch.setattr(gn, "AUX_SOURCE", lambda: [same, big_same])
    assert st._aux(None, img, [far_ranged], taken=[far_ranged]) == [far_ranged], "only the ranged gate's own detections: nothing"
    # the chain path: its sightings are tested as published; a bearing-only one never joins a ranged frame
    from types import SimpleNamespace as NS
    st.cfg = gn.NetConfig(DET_NET_AUX_POSE_PUBLISH=False, DET_NET_AUX_PER_GATE=True)
    chained = []

    class _Pub:
        def _far_bound(self, x):
            return x

        def _v2_published(self, img, **k):
            return list(chained)
    st.sub_aux = _Pub()
    monkeypatch.setattr(gn, "aux_gate_corners", lambda *a, **k: NS(vis8=np.zeros(8)))
    monkeypatch.setattr(gn, "AUX_SOURCE", lambda: [dict(near, t=None, accepted=True)])
    monkeypatch.setattr(gn, "aux_pick", lambda dets: dets[0] if dets else None)
    near_obs = _ranged_at(gd, [0.6, 0.0, 2.0], method="v2+pnp")
    chained[:] = [near_obs, NS(method="v2+corners", area_px=10.0, range_trusted=False, pos_body_xyz=np.array([2.0, 0.6, 0.0])),
                  _ranged_at(gd, [0.7, 0.0, 12.2], method="v2+pnp")]
    out = st._aux(None, img, [far_ranged], taken=[far_ranged])
    assert sorted(o.method for o in out) == ["v2+amodal+pnp", far_ranged.method], [o.method for o in out]
